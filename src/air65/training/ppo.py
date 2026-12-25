"""Learning by trying, for any kind of race: PPO (Schulman et al., 2017).

Fly every drone for a third of a second, see which actions did better than expected, make those a
little likelier, and go again.
"""

import math
import time
from abc import ABC, abstractmethod
from collections.abc import Callable, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import torch
from torch import Tensor

from air65.pilots.policy import Policy
from air65.pilots.real import GoBetween
from air65.tracks.circuit_race import CircuitRace
from air65.tracks.race import Outcome, Race

from .history import KEEP_AFTER, History
from .journal import NUMBERS, Journal, where_from
from .logs import Log
from .rival import Rival
from .saving import write_whole

FRAMES = 32  # flown between updates
PASSES = 4  # over those frames, each update
BATCHES = 4  # in each pass
DISCOUNT, TRACE = 0.99, 0.95  # what a reward is worth a frame later, so it looks a second ahead
CLIP = 0.2
KL_TARGET = 0.02
ENTROPY = 0.01  # reward for trying things out; fades to nothing by the end, as does the step size
FADES_FROM = 0.5  # share of the training
FIRST_STEP, LEAST_STEP, MAX_STEP = 1e-3, 1e-5, 2e-3
SPREADS = (-2.3, 0.0)  # logarithms of the least and the most it may try things out
LAST_SPREAD = 1.0  # the most by the end, not as a logarithm: as much as at any other time
SHOW_EVERY_S = 10.0


class Env[R: (Race, CircuitRace)](ABC):
    """Many races at once, as PPO wants them.

    `race` is through gates or round pipes, and `link` stands between it and the policy, as in
    real.py. A subclass says what is worth a reward in its kind of race.
    """

    crash: Tensor  # the reward for a crash, which changes during the training
    flight_s: float  # flights are cut short at random, after this long on average

    def __init__(self, race: R, link: GoBetween, first_crash: float, flight_s: float) -> None:
        self.race, self.link, self.flight_s = race, link, flight_s
        self.crash = torch.tensor(first_crash, device=race.sim.device)
        everyone = torch.ones(race.sim.n, dtype=torch.bool, device=race.sim.device)
        race.restart(everyone)
        link.forget(everyone)

    @abstractmethod
    def truth(self) -> Tensor:
        """What only the judge is shown, (n, any)."""

    @abstractmethod
    def before(self) -> tuple[Tensor, ...]:
        """Whatever reward() needs to know about how things were before the move."""

    @abstractmethod
    def reward(
        self, before: tuple[Tensor, ...], action: Tensor, last: Tensor, out: Outcome
    ) -> Tensor:
        """What each drone earned with its last move, (n,). `last` is the action before this one."""

    def judged(self, out: Outcome) -> Outcome:
        """What a move did, if more ends a flight than the rules of the race."""
        return out

    @torch.no_grad()
    def observe(self) -> Tensor:
        """What the policy is told, and after that the truth, for the judge only."""
        return torch.cat((self.link.see(), self.truth()), -1)

    @torch.no_grad()
    def step(self, action: Tensor) -> tuple[Tensor, Tensor, Tensor, Tensor, Tensor]:
        """Returns the reward, and who passed, crashed or gave up, and whose flight was cut short.
        The last three start again."""
        race = self.race
        action = action.clamp(-2.0, 2.0)
        before, last = self.before(), self.link.actions[:, 0]
        out = self.judged(race.step(self.link.send(action)))
        reward = self.reward(before, action, last, out)
        cut = torch.rand_like(reward) < race.sim.stick_dt / self.flight_s
        cut = cut & ~out.done
        again = out.done | cut
        race.restart(again)
        self.link.forget(again)
        return reward, out.passed, out.crashed, out.gave_up, cut


@dataclass(frozen=True)
class Budget:
    """How long to train: for so many minutes, or for so many updates however long they take."""

    minutes: float = math.inf
    updates: float = math.inf

    def spent(self, elapsed_s: float, updates: int) -> float:
        """The share that is used up; 1 or more at the end."""
        return max(elapsed_s / 60 / self.minutes, updates / self.updates)


@dataclass(frozen=True)
class Crashes:
    """The reward for a crash. If it costs a lot from the start, the policy learns to hover and
    never dares to move, so it grows between two shares of the training."""

    first: float = -1.0
    last: float = -10.0
    grows: tuple[float, float] = (0.3, 0.7)

    def at(self, spent: float) -> float:
        start, end = self.grows
        share = min(max((spent - start) / (end - start), 0.0), 1.0)
        return self.first + (self.last - self.first) * share

    def settled(self, spent: float) -> bool:
        """Whether a crash costs as much by then as it will at the end."""
        return self.first == self.last or spent >= self.grows[1]


@dataclass
class Progress:
    """Everything needed to go on with a training that was interrupted, beside the policy file."""

    settings: str
    policy: dict[str, Any]
    adam: dict[str, Any]
    rate: float
    updates: int
    elapsed_s: float


def save_policy(policy: Policy, out: Path) -> None:
    write_whole({k: v.cpu() for k, v in policy.state_dict().items()}, out)


def save_progress(out: Path, progress: Progress) -> None:
    write_whole(vars(progress), out.with_suffix(".progress"))


def load_progress(out: Path, settings: str) -> Progress | None:
    """What save_progress wrote, or None if there is nothing to resume."""
    path = out.with_suffix(".progress")
    if not path.exists():
        return None
    saved = Progress(**torch.load(path, map_location="cpu", weights_only=True))
    if saved.settings != settings:
        raise ValueError(f"{path} was trained with other settings: {saved.settings}")
    return saved


def most_spread(spent: float, last: float) -> float:
    """The logarithm of the most it may try things out when this share of the training is over. It
    falls evenly to that of `last`, and is there when the steps begin to fade."""
    least, most = SPREADS
    return max(least, most + (math.log(last) - most) * min(1.0, spent / FADES_FROM))


def log_likelihood(action: Tensor, mean: Tensor, log_std: Tensor) -> Tensor:
    z = (action - mean) * torch.exp(-log_std)
    return (-0.5 * z.square() - log_std - 0.5 * math.log(2 * math.pi)).sum(-1)


def line_of_progress(
    elapsed_s: float,
    updates: int,
    frames_a_second: float,
    each_second: Sequence[float],
    spread: float,
    rate: float,
) -> str:
    """What a training prints every SHOW_EVERY_S, and the dashboard reads. `each_second` is what a
    drone got in a second of flying: its reward, gates and crashes, and how often it gave up."""
    reward, gates, crashes, idle = each_second
    return (
        f"{elapsed_s:5.0f} s  update {updates:5}  {frames_a_second / 1e6:4.1f} M "
        f"frames/s  each second: reward {reward:6.2f}, gates {gates:5.2f}, crashes "
        f"{crashes:6.3f}, gave up {idle:6.3f}  spread {spread:.2f} step {rate:.0e}"
    )


class Learner:
    """Improves a policy in an environment. Call learn()."""

    def __init__(
        self,
        env: Env[Race] | Env[CircuitRace],
        policy: Policy,
        out: Path,
        settings: str,
        saved: Progress | None = None,
        entropy: float = ENTROPY,
        discount: float = DISCOUNT,
        last_spread: float = LAST_SPREAD,
        rival: Rival | None = None,
    ) -> None:
        self.env, self.policy, self.out, self.settings = env, policy, out, settings
        self.entropy, self.discount, self.last_spread = entropy, discount, last_spread
        self.rival, self.log = rival, Log()
        self.updates, self.rate, self.resumed = 0, FIRST_STEP, saved is not None
        self.adam = torch.optim.Adam(policy.parameters(), lr=self.rate, fused=True)
        elapsed = 0.0
        if saved:
            policy.load_state_dict(saved.policy)
            self.adam.load_state_dict(saved.adam)
            self.updates, self.rate, elapsed = saved.updates, saved.rate, saved.elapsed_s
            print(f"resuming after {elapsed:.0f} s, update {self.updates}", flush=True)

        n, device = env.race.sim.n, env.race.sim.device
        self.now = env.observe()
        self.seen = torch.zeros(FRAMES, *self.now.shape, device=device)
        self.actions = torch.zeros(FRAMES, n, 4, device=device)
        self.means = torch.zeros_like(self.actions)
        self.chances, self.rewards, self.values = (
            torch.zeros(FRAMES, n, device=device) for _ in range(3)
        )
        self.ended = torch.zeros(FRAMES, n, dtype=torch.bool, device=device)
        self.tally = torch.zeros(4, device=device)  # reward, gates, crashes, give-ups
        self.inner = torch.zeros(len(NUMBERS), device=device)  # the journal's, summed over updates
        self.journal = Journal(out)
        self.start = time.perf_counter() - elapsed

    @property
    def elapsed_s(self) -> float:
        return time.perf_counter() - self.start

    def learn(
        self,
        budget: Budget,
        crashes: Crashes,
        watch: Callable[[], None] | None = None,
    ) -> None:
        """Trains until the budget is used up, saving every ten seconds. `watch` is called before
        each update. Raises FellBehind if it is given up before that, with everything saved."""
        self.journal.begin(self.updates, **where_from(), torch=torch.__version__)
        shown, since = time.perf_counter(), 0
        while (spent := budget.spent(self.elapsed_s, self.updates)) < 1.0:
            if watch:
                watch()
            fade = 1.0 - max(0.0, (spent - FADES_FROM) / (1.0 - FADES_FROM))
            self.env.crash.fill_(crashes.at(spent))
            self.fly()
            self.improve(fade, most_spread(spent, self.last_spread))
            self.updates, since = self.updates + 1, since + 1
            if time.perf_counter() - shown > SHOW_EVERY_S:
                self.show(since, time.perf_counter() - shown)
                self.note(since)
                self.save()
                # While a crash still gets dearer, how many there are says little of the end.
                if self.rival and crashes.settled(spent):
                    self.rival.check(self.log.steps, budget.updates)
                shown, since = time.perf_counter(), 0
        self.save()

    def learn_and_keep(self, budget: Budget, crashes: Crashes, path: Path) -> None:
        """As learn(), and keeps copies of the policy along the way in this file, for live.py."""
        history = History(self.env.race.sim.n, FRAMES)
        if self.resumed and path.exists():
            history = History.load(path)

        def keep() -> None:
            history.keep(self.policy, self.updates, self.elapsed_s)
            history.save(path)

        self.learn(budget, crashes, lambda: keep() if self.updates in KEEP_AFTER else None)
        keep()

    def save(self) -> None:
        if not all(weights.isfinite().all() for weights in self.policy.parameters()):
            raise FloatingPointError(f"the training broke down; {self.out} is from before that")
        save_policy(self.policy, self.out)
        state = self.policy.state_dict(), self.adam.state_dict()
        progress = Progress(self.settings, *state, self.rate, self.updates, self.elapsed_s)
        save_progress(self.out, progress)

    def show(self, updates: int, seconds: float) -> None:
        frames = updates * FRAMES * self.env.race.sim.n
        flown = frames * self.env.race.sim.stick_dt  # drone-seconds
        each_second = (self.tally / flown).tolist()
        spread = self.policy.log_std.exp().mean().item()
        said = line_of_progress(
            self.elapsed_s, self.updates, frames / seconds, each_second, spread, self.rate
        )
        print(said, flush=True)
        self.log.take(said)
        self.tally.zero_()

    def note(self, updates: int) -> None:
        """Adds to the journal how the learning itself went in the updates since the last line."""
        numbers = (self.inner / updates).tolist()
        self.journal.add("step", update=self.updates, **dict(zip(NUMBERS, numbers, strict=True)))
        self.inner.zero_()

    @torch.no_grad()
    def fly(self) -> None:
        """Flies FRAMES frames and remembers them."""
        policy = self.policy
        for t in range(FRAMES):
            mean = policy.act(self.now[:, : policy.inputs])
            action = mean + policy.log_std.exp() * torch.randn_like(mean)
            self.seen[t], self.actions[t], self.means[t] = self.now, action, mean
            self.chances[t] = log_likelihood(action, mean, policy.log_std)
            self.values[t] = policy.judge(self.now)[:, 0]
            reward, passed, crashed, gave_up, cut = self.env.step(action)
            self.ended[t] = crashed | gave_up | cut
            self.tally += torch.stack((reward.sum(), passed.sum(), crashed.sum(), gave_up.sum()))
            # Nothing went wrong in a flight cut short: count what was still expected of it.
            self.rewards[t] = reward + self.discount * self.values[t] * cut
            self.now = self.env.observe()

    @torch.no_grad()
    def judged(self) -> tuple[Tensor, Tensor]:
        """How much better each action did than expected, and what the judge should have said."""
        better = torch.zeros_like(self.rewards)
        ahead = torch.zeros_like(self.rewards[0])
        following = self.policy.judge(self.now)[:, 0]
        for t in reversed(range(FRAMES)):
            going = ~self.ended[t]
            surprise = self.rewards[t] + self.discount * following * going - self.values[t]
            ahead = surprise + self.discount * TRACE * going * ahead
            better[t], following = ahead, self.values[t]
        targets = (better + self.values).flatten()
        return ((better - better.mean()) / (better.std() + 1e-8)).flatten(), targets

    def improve(self, fade: float, most: float) -> None:
        """Learns from the frames that fly() remembered, and keeps for the journal how that went.
        `most` is the logarithm of the most it may try things out from now on."""
        policy = self.policy
        better, targets = self.judged()
        # What the last batch leaves for the journal stands under these names: nothing, before one.
        ratio = miss = pull = targets.new_zeros(())
        old_std = policy.log_std.detach().clone()
        seen, actions, means = (x.flatten(0, 1) for x in (self.seen, self.actions, self.means))
        old_chance, old_value = self.chances.flatten(), self.values.flatten()
        for _ in range(PASSES):
            change = torch.zeros_like(old_std)  # before the first step it is the same policy
            for pick in torch.randperm(len(targets), device=targets.device).chunk(BATCHES):
                mean = policy.act(seen[pick][:, : policy.inputs])
                value = policy.judge(seen[pick])[:, 0]
                chance = log_likelihood(actions[pick], mean, policy.log_std)
                ratio = (chance - old_chance[pick]).exp()
                gain = torch.minimum(
                    ratio * better[pick], ratio.clamp(1 - CLIP, 1 + CLIP) * better[pick]
                )
                near = old_value[pick] + (value - old_value[pick]).clamp(-CLIP * 5, CLIP * 5)
                miss = torch.maximum(
                    (value - targets[pick]).square(), (near - targets[pick]).square()
                )
                curious = fade * self.entropy * policy.log_std.sum()
                loss = -gain.mean() + 0.5 * miss.mean() - curious
                self.adam.zero_grad(set_to_none=True)
                loss.backward()
                pull = torch.nn.utils.clip_grad_norm_(policy.parameters(), 1.0)
                self.adam.step()
                with torch.no_grad():
                    policy.log_std.clamp_(SPREADS[0], most)
                    change = _divergence(means[pick], old_std, mean, policy.log_std)
            self._set_rate(change.mean().item(), fade)
        with torch.no_grad():  # for the journal: its NUMBERS in order, as the last batch left them
            foreseen = 1 - (targets - old_value).var() / targets.var()
            held = ((ratio - 1).abs() > CLIP).float().mean()
            self.inner += torch.stack((change.mean(), foreseen, held, miss.mean(), pull))

    def _set_rate(self, change: float, fade: float) -> None:
        """Bigger steps while the policy barely changes, smaller when it lurches."""
        if change > 2 * KL_TARGET:
            self.rate = self.rate / 1.5
        elif change < KL_TARGET / 2:
            self.rate = self.rate * 1.5
        self.rate = max(LEAST_STEP, min(MAX_STEP * fade, self.rate))
        for group in self.adam.param_groups:
            group["lr"] = self.rate


def _divergence(old_mean: Tensor, old_std: Tensor, mean: Tensor, std: Tensor) -> Tensor:
    """How far apart the old and the new chances of each action are (KL), from log spreads."""
    spread = (2 * old_std).exp() + (old_mean - mean).square()
    return (std - old_std + spread / (2 * (2 * std).exp()) - 0.5).sum(-1)
