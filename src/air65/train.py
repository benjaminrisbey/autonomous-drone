"""Teaches a policy to race: python -m air65.train --minutes 8 --out runs/mine.pt

PPO (Schulman et al., 2017): fly every drone for a third of a second, see which actions did better
than expected, make those a little likelier, and go again.

If it is interrupted, run the same command again with --resume.
"""

import argparse
import math
import time
from pathlib import Path

import torch
from torch import Tensor

from .course import Room, random_tracks
from .evaluate import evaluate
from .fast import FastSim
from .history import KEEP_AFTER, History, write_whole
from .params import AIR65
from .policy import LOOK, Policy, look
from .race import Race
from .real import EXACT, REAL, Conditions, Link, assorted
from .seeing import Sight, fly

FRAMES = 32  # flown between updates
PASSES = 4  # over those frames, each update
BATCHES = 4  # in each pass
DISCOUNT, TRACE = 0.99, 0.95
CLIP = 0.2
KL_TARGET = 0.02
ENTROPY = 0.01  # reward for trying things out; fades to nothing by the end, as does the step size
FADES_FROM = 0.5  # share of the training
MAX_STEP = 2e-3

# Rewards. Metres flown towards the gate earn one each.
GATE = 1.0
# A crash costs little at first. If it costs a lot from the start, the policy learns to hover and
# never dares to move. It rises between these shares of the training, to make it careful later.
CRASH_FIRST, CRASH_LAST = -1.0, -10.0
CRASH_RISES = (0.3, 0.7)
# Giving up is not punished: the policy isn't told how long it has left, so that would be noise.
PATIENCE_S = 4.0  # shorter than in a race: less time wasted on lost drones
# A good policy hardly ever crashes, so it would hardly ever practise taking off. Flights are cut
# short at random, after this long on average, and half of the new ones start from the floor.
FLIGHT_S = 10.0
FLOOR_STARTS = 0.5
TOO_FAST = -0.05  # for each m/s over the limit, each frame
SPIN = -0.0005  # per (rad/s)^2, each frame
JERKY = -0.002  # per unit^2 the action changes, each frame
LOOK_AWAY = -0.01  # each frame, times 0 facing the gate to 2 facing away: the camera must see it


class Env:
    """Many races at once, as PPO wants them."""

    def __init__(self, race: Race, link: Link | Sight, speed_limit_mps: float):
        self.race, self.link = race, link
        self.speed_limit = speed_limit_mps
        self.crash = torch.tensor(CRASH_FIRST, device=race.sim.device)
        self._look = torch.compile(look)
        self._reward = torch.compile(self._reward)
        everyone = torch.ones(race.sim.n, dtype=torch.bool, device=race.sim.device)
        race.restart(everyone)
        link.forget(everyone)

    @torch.no_grad()
    def observe(self) -> Tensor:
        """What the policy is told, and after that the truth, for the judge only."""
        return torch.cat((self.link.see(), self._look(self.race, self.race.mine)), -1)

    @torch.no_grad()
    def step(self, action: Tensor) -> tuple[Tensor, Tensor, Tensor, Tensor, Tensor]:
        """Returns the reward, and who passed, crashed or gave up, and whose flight was cut short.
        The last three start again."""
        race = self.race
        action = action.clamp(-2.0, 2.0)
        row = race.next_gate[:, None, None].expand(-1, 1, 3)
        gate = race.mine.middles.gather(1, row)[:, 0]
        before = race.sim.position.clone()
        last = self.link.actions[:, 0]
        out = race.step(self.link.send(action))
        reward = self._reward(before, gate, action, last, out.passed, out.crashed, self.crash)
        cut = torch.rand_like(reward) < race.sim.stick_dt / FLIGHT_S
        cut = cut & ~out.done
        again = out.done | cut
        race.restart(again)
        self.link.forget(again)
        return reward, out.passed, out.crashed, out.gave_up, cut

    def _reward(self, before, gate, action, last, passed, crashed, crash) -> Tensor:
        sim = self.race.sim
        to_gate = gate - sim.position
        closer = (gate - before).norm(dim=-1) - to_gate.norm(dim=-1)
        w, x, y, z = sim.attitude.unbind(-1)
        nose = torch.stack((1 - 2 * (y * y + z * z), 2 * (x * y + w * z)), -1)
        facing = torch.nn.functional.cosine_similarity(nose, to_gate[:, :2], dim=-1)
        return (
            closer
            + GATE * passed
            + crash * crashed
            + TOO_FAST * (sim.velocity.norm(dim=-1) - self.speed_limit).clamp(min=0.0)
            + SPIN * sim.rate.square().sum(-1)
            + JERKY * (action - last).square().sum(-1)
            + LOOK_AWAY * (1 - facing)
        )


def log_likelihood(action: Tensor, mean: Tensor, log_std: Tensor) -> Tensor:
    z = (action - mean) * torch.exp(-log_std)
    return (-0.5 * z.square() - log_std - 0.5 * math.log(2 * math.pi)).sum(-1)


def train(
    minutes: float,
    drones: int,
    seed: int,
    out: Path,
    speed_limit_mps: float = 5.0,
    carry_on: Path | None = None,
    conditions: Conditions = REAL,
    resume: bool = False,
    by_camera: bool = False,
    entropy: float = ENTROPY,
    keep_history: Path | None = None,
) -> Policy:
    """Saves to `out` every ten seconds. `carry_on` starts from a saved policy, and with the full
    cost for a crash. `resume` picks up a training that was interrupted, if there is one. `by_camera`
    tells it only what the filter in estimator.py works out from the gates it sees. `keep_history`
    is a file for copies of the policy along the way, for live.py to show."""
    settings = repr(
        (minutes, drones, seed, speed_limit_mps, carry_on, conditions, by_camera, entropy)
    )
    saved = load_progress(out, settings) if resume else None
    updates = saved["updates"] if saved else 0
    device = "cuda"
    torch.set_float32_matmul_precision("high")
    fresh_seed = seed + 7919 * updates  # so that resuming doesn't repeat the same chances
    torch.manual_seed(fresh_seed)
    policy = (Policy.load(carry_on) if carry_on else Policy()).to(device)
    race = Race(
        FastSim(AIR65 if conditions == EXACT else assorted(AIR65, drones, seed), drones),
        random_tracks(Room(), 20000, seed, device),
        patience_s=PATIENCE_S,
        floor_starts=FLOOR_STARTS,
        seed=fresh_seed,
    )
    link = (Sight if by_camera else Link)(race, policy.history, conditions, fresh_seed)
    env = Env(race, link, speed_limit_mps)
    rate = 1e-3
    adam = torch.optim.Adam(policy.parameters(), lr=rate, fused=True)
    if saved:
        policy.load_state_dict(saved["policy"])
        adam.load_state_dict(saved["adam"])
        rate = saved["rate"]
        print(f"resuming after {saved['elapsed_s']:.0f} s, update {updates}", flush=True)

    seen = torch.zeros(FRAMES, drones, policy.inputs + LOOK, device=device)
    actions = torch.zeros(FRAMES, drones, 4, device=device)
    means = torch.zeros_like(actions)
    chances, rewards, values = (torch.zeros(FRAMES, drones, device=device) for _ in range(3))
    ended = torch.zeros(FRAMES, drones, dtype=torch.bool, device=device)
    tally = torch.zeros(4, device=device)  # reward, gates, crashes, give-ups

    history = History(drones, FRAMES)
    if saved and keep_history and keep_history.exists():
        history = History.load(keep_history)

    def keep() -> None:
        if keep_history:
            history.keep(policy, updates, time.perf_counter() - start)
            history.save(keep_history)

    now = env.observe()
    shown = time.perf_counter()
    start = shown - (saved["elapsed_s"] if saved else 0.0)
    since = 0
    while time.perf_counter() - start < minutes * 60:
        if updates in KEEP_AFTER:
            keep()
        done = (time.perf_counter() - start) / (minutes * 60)
        fade = 1.0 - max(0.0, (done - FADES_FROM) / (1.0 - FADES_FROM))
        rise = (done - CRASH_RISES[0]) / (CRASH_RISES[1] - CRASH_RISES[0])
        rise = 1.0 if carry_on else min(max(rise, 0.0), 1.0)
        env.crash.fill_(CRASH_FIRST + (CRASH_LAST - CRASH_FIRST) * rise)
        with torch.no_grad():
            for t in range(FRAMES):
                mean = policy.act(now[:, : policy.inputs])
                action = mean + policy.log_std.exp() * torch.randn_like(mean)
                seen[t], actions[t], means[t] = now, action, mean
                chances[t] = log_likelihood(action, mean, policy.log_std)
                values[t] = policy.judge(now)[:, 0]
                rewards[t], passed, crashed, gave_up, cut = env.step(action)
                ended[t] = crashed | gave_up | cut
                tally += torch.stack((rewards[t].sum(), passed.sum(), crashed.sum(), gave_up.sum()))
                # Nothing went wrong in a flight cut short: count what was still expected of it.
                rewards[t] += DISCOUNT * values[t] * cut
                now = env.observe()
            # How much better each action did than expected.
            better = torch.zeros_like(rewards)
            ahead, following = torch.zeros(drones, device=device), policy.judge(now)[:, 0]
            for t in reversed(range(FRAMES)):
                going = ~ended[t]
                surprise = rewards[t] + DISCOUNT * following * going - values[t]
                ahead = surprise + DISCOUNT * TRACE * going * ahead
                better[t], following = ahead, values[t]
            targets = (better + values).flatten()
            better = ((better - better.mean()) / (better.std() + 1e-8)).flatten()
            old_std = policy.log_std.detach().clone()
        flat = [x.flatten(0, 1) for x in (seen, actions, means)]
        old_chance, old_value = chances.flatten(), values.flatten()

        for _ in range(PASSES):
            for pick in torch.randperm(len(targets), device=device).chunk(BATCHES):
                obs, action, old_mean = (x[pick] for x in flat)
                mean, value = policy.act(obs[:, : policy.inputs]), policy.judge(obs)[:, 0]
                ratio = (log_likelihood(action, mean, policy.log_std) - old_chance[pick]).exp()
                gain = torch.minimum(
                    ratio * better[pick], ratio.clamp(1 - CLIP, 1 + CLIP) * better[pick]
                )
                near = old_value[pick] + (value - old_value[pick]).clamp(-CLIP * 5, CLIP * 5)
                miss = torch.maximum(
                    (value - targets[pick]).square(), (near - targets[pick]).square()
                )
                loss = -gain.mean() + 0.5 * miss.mean() - fade * entropy * policy.log_std.sum()
                adam.zero_grad(set_to_none=True)
                loss.backward()
                torch.nn.utils.clip_grad_norm_(policy.parameters(), 1.0)
                adam.step()
                with torch.no_grad():
                    policy.log_std.clamp_(-2.3, 0.0)
                    change = (
                        policy.log_std
                        - old_std
                        + ((2 * old_std).exp() + (old_mean - mean).square())
                        / (2 * (2 * policy.log_std).exp())
                        - 0.5
                    )
                    kl = change.sum(-1).mean().item()
            # Bigger steps while the policy barely changes, smaller when it lurches.
            if kl > 2 * KL_TARGET:
                rate = max(1e-5, rate / 1.5)
            elif kl < KL_TARGET / 2:
                rate = rate * 1.5
            rate = max(1e-5, min(MAX_STEP * fade, rate))
            for group in adam.param_groups:
                group["lr"] = rate

        updates, since = updates + 1, since + 1
        if time.perf_counter() - shown > 10:
            flown = since * FRAMES * drones / 100  # drone-seconds
            reward, gates, crashes, idle = (tally / flown).tolist()
            millions = since * FRAMES * drones / (time.perf_counter() - shown) / 1e6
            print(
                f"{time.perf_counter() - start:5.0f} s  update {updates:5}  {millions:4.1f} M frames/s"
                f"  each second: reward {reward:6.2f}, gates {gates:5.2f}, crashes {crashes:6.3f},"
                f" gave up {idle:6.3f}  spread {policy.log_std.exp().mean().item():.2f} step {rate:.0e}",
                flush=True,
            )
            tally.zero_()
            shown, since = time.perf_counter(), 0
            save(policy, out)
            save_progress(out, settings, policy, adam, rate, updates, shown - start)
    save(policy, out)
    save_progress(out, settings, policy, adam, rate, updates, time.perf_counter() - start)
    keep()
    return policy


def save(policy: Policy, out: Path) -> None:
    write_whole({k: v.cpu() for k, v in policy.state_dict().items()}, out)


def save_progress(
    out: Path,
    settings: str,
    policy: Policy,
    adam: torch.optim.Optimizer,
    rate: float,
    updates: int,
    elapsed_s: float,
) -> None:
    """Everything needed to go on training, beside the policy itself."""
    write_whole(
        {
            "settings": settings,
            "policy": policy.state_dict(),
            "adam": adam.state_dict(),
            "rate": rate,
            "updates": updates,
            "elapsed_s": elapsed_s,
        },
        out.with_suffix(".progress"),
    )


def load_progress(out: Path, settings: str) -> dict | None:
    """What save_progress wrote, or None if there is nothing to resume."""
    path = out.with_suffix(".progress")
    if not path.exists():
        return None
    saved = torch.load(path, map_location="cpu", weights_only=True)
    if saved["settings"] != settings:
        raise ValueError(f"{path} was trained with other settings: {saved['settings']}")
    return saved


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("--minutes", type=float, default=8.0)
    parser.add_argument("--drones", type=int, default=16384)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--speed-limit", type=float, default=5.0, help="m/s")
    parser.add_argument("--carry-on", type=Path, help="start from this saved policy")
    parser.add_argument("--exact", action="store_true", help="no delays, errors or differences")
    parser.add_argument("--by-camera", action="store_true", help="know only what it can see")
    parser.add_argument("--entropy", type=float, default=ENTROPY, help="how much to try things out")
    parser.add_argument("--resume", action="store_true", help="go on if it was interrupted")
    parser.add_argument("--keep-history", type=Path, help="also keep copies along the way here")
    parser.add_argument("--out", type=Path, default=Path("runs/policy.pt"))
    args = parser.parse_args()
    conditions = EXACT if args.exact else REAL
    train(
        args.minutes,
        args.drones,
        args.seed,
        args.out,
        args.speed_limit,
        args.carry_on,
        conditions,
        args.resume,
        args.by_camera,
        args.entropy,
        args.keep_history,
    )
    print(fly(args.out) if args.by_camera else evaluate(args.out, conditions=conditions))


if __name__ == "__main__":
    main()
