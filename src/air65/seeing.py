"""Flying by camera: pictures in, corners found, position worked out, sticks sent.

    python -m air65.seeing policies/real.pt            1,000 drones, with a stand-in detector
    python -m air65.seeing policies/real.pt --draw     64 drones, with every picture really drawn

Drawing all the pictures for 1,000 drones would take over an hour. The stand-in works out where the
corners are and then misses, shifts and invents as many as the real detector was measured to.
"""

import argparse
import math
from dataclasses import dataclass, replace
from pathlib import Path

import torch
from torch import Tensor

from . import quat
from .camera import HEIGHT, WIDTH, Lens, View
from .course import Room, Tracks
from .detector import Detector, Found, corners_in
from .estimator import Filter
from .evaluate import LONGEST_S, UNSEEN, unseen_race
from .landing import Lander, gentle
from .mapping import GATES, LOOP_PATIENCE_S, SLOW_LAP_PATIENCE_S, Explorer
from .params import AIR65
from .paths import DETECTOR
from .policy import Policy, look, policy_input
from .race import PATIENCE_S, Race
from .real import REAL, Conditions, Link, assorted
from .render import Renderer, find_corners, random_scenes
from .video import Settings, analog

READOUT_S = 0.009
LAND_WITHIN_S = 10.0  # of the last lap, or it doesn't count
VOLTAGE_ERROR_V = 0.02  # typical error of the battery reading
ORANGE = (1.0, 0.18, 0.02)

# The trained detector, measured on 3,840 pictures with a fairly good link and orange gates: by how
# large the opening looks in pixels, the share of corners found, and the typical error of a corner
# and of the way to the gate's middle, in pixels.
SIZES = (2.0, 5.0, 7.5, 11.0, 19.0, 37.0, 75.0, 200.0)
FOUND = (0.10, 0.66, 0.84, 0.935, 0.963, 0.97, 0.977, 0.87)
OFF = (1.40, 0.72, 0.51, 0.39, 0.35, 0.38, 0.42, 0.63)
OFF_MIDDLE = (1.4, 1.1, 0.9, 0.8, 0.9, 1.3, 2.0, 6.4)
WILD = 0.08  # share of errors that are five times as large
INVENTED = 0.21  # answers in each picture that belong to nothing
UNSEEABLE = 0.015  # gates that it hardly ever finds, such as those in front of an orange wall


def between(x: Tensor, xs: tuple[float, ...], ys: tuple[float, ...]) -> Tensor:
    """Straight lines between the points of a table."""
    a, b = (torch.tensor(v, device=x.device, dtype=x.dtype) for v in (xs, ys))
    i = torch.searchsorted(a, x.contiguous()).clamp(1, len(a) - 1)
    share = ((x - a[i - 1]) / (a[i] - a[i - 1])).clamp(0, 1)
    return b[i - 1] + (b[i] - b[i - 1]) * share


class Eyes:
    """Takes 60 pictures a second from each drone and says what was found in them, late."""

    detector_path = DETECTOR

    def __init__(self, race: Race, seed: int, draw: bool | str):
        self.race, sim = race, race.sim
        n, device = sim.n, sim.device
        self.random = torch.Generator(device=device).manual_seed(seed + 1)
        self.kept: Tensor | None = None  # (n, frames, 13), newest first

        def near(middle: float, error: float) -> Tensor:
            wrong = 2 * torch.rand(n, generator=self.random, device=device) - 1
            return middle + error * wrong

        # The filter believes in the plain Lens(); a real one is measured with small errors.
        self.lens = Lens(
            near(160, 1.6), near(0, 0.005), near(WIDTH / 2, 1), near(HEIGHT / 2, 1), near(32, 0.5)
        )
        self.readout = near(READOUT_S, 0.002)
        self.scene = random_scenes(n, race.room, self.random, testing=True)
        self.edges = torch.tensor([float(WIDTH), float(HEIGHT)], device=device)
        self._prepare()
        self.draw = draw
        # The first drone's last drawn picture and what was found in it.
        self.latest: tuple[Tensor, Found] | None = None
        if draw:
            self.settings = Settings.random(n, self.random)
            self.detector = Detector.load(self.detector_path).to(device)
            if n == 1 or draw == "first":
                self.detector = torch.compile(self.detector)
            self.renderer = Renderer()
            self.at_once = 1 if n == 1 or draw == "first" else 16  # always as many: it is compiled

    # What there is to see. A subclass can change these three.

    def _prepare(self) -> None:
        scene, gates = self.scene, self.race.mine.headings
        paint = scene.gate_colours.clone()  # the numbers above are for gates that stand out
        paint[:, 0] = torch.tensor(ORANGE)
        stripe = torch.zeros_like(scene.gate_stripe)
        self.scene = replace(scene, gate_colours=paint, gate_stripe=stripe)
        self.hard = torch.rand(gates.shape, generator=self.random, device=gates.device)
        self._stand_in = torch.compile(self._stand_in) if gates.is_cuda else self._stand_in

    def _gates(self) -> Tracks:
        """What stands round each drone, for the renderer."""
        return self.race.mine

    def _guess(self, view: View) -> Found:
        """What the detector might find in these pictures, without drawing them."""
        n, g = self.hard.shape
        like = {"generator": self.random, "device": self.hard.device}
        chance = torch.rand(n, g + 3, 8, **like)
        normal = torch.randn(n, g + 1, 4, 4, **like)
        mine = self.race.mine
        return self._stand_in(view, mine.middles, mine.headings, mine.count, chance, normal)

    def then(self, delay: Tensor, fresh: Tensor) -> tuple[Tensor, ...]:
        """Position, attitude, velocity and rate `delay` frames ago, also keeping today's."""
        sim = self.race.sim
        now = torch.cat((sim.position, sim.attitude, sim.velocity, sim.rate), -1)[:, None]
        if self.kept is None:
            self.kept = now.expand(-1, 8, -1).clone()
        older = torch.where(fresh[:, None, None], now, self.kept[:, :-1])
        self.kept = torch.cat((now, older), 1)
        old = self.kept.gather(1, delay[:, None, None].expand(-1, 1, 13))[:, 0]
        return old[:, :3], old[:, 3:7], old[:, 7:10], old[:, 10:]

    @torch.no_grad()
    def picture(self, state: tuple[Tensor, ...], mask: Tensor) -> Found:
        """What is found in a picture taken from this state, for the drones in `mask`."""
        view = View(*state, self.readout)
        if self.draw is True:
            return self._drawn(view, mask)
        found = self._guess(view)
        if self.draw == "first" and mask[0]:
            only = torch.zeros_like(mask)
            only[0] = True
            drawn = self._drawn(view, only, found.sure.shape[1])
            for name in ("spot", "middle", "sure"):
                getattr(found, name)[0] = getattr(drawn, name)[0]
        return found

    def _stand_in(
        self, view: View, middles, headings, count, chance: Tensor, normal: Tensor
    ) -> Found:
        g = headings.shape[1]
        tracks = Tracks(self.race.room, middles, headings, count)
        c = find_corners(self.scene, tracks, view, self.lens)
        size = c.size.clamp(0, 400)[..., None].expand(-1, -1, 4)
        share = between(size, SIZES, FOUND) / (1 - UNSEEABLE)
        share = torch.where(self.hard[..., None] < UNSEEABLE, 0.05, share)
        found = c.seen & (chance[:, :g, :4] < share)
        wild = 1 + 4 * (chance[:, :g, 4:, None] < WILD)
        spot = c.spot + between(size, SIZES, OFF)[..., None] * wild * normal[:, :g, :, :2]
        near = between(size, SIZES, OFF_MIDDLE)[..., None] * normal[:, :g, :, 2:]
        made_up = chance[:, g : g + 2, :2] * self.edges
        return Found(
            torch.cat((spot.flatten(1, 2), made_up), 1),
            torch.cat(
                ((c.middle[:, :, None] + near).flatten(1, 2), made_up + 20 * normal[:, g, :2, :2]),
                1,
            ),
            torch.cat((found.flatten(1).float(), (chance[:, g + 2, :2] < INVENTED / 2).float()), 1),
        )

    def _drawn(self, view: View, mask: Tensor, most: int = 32) -> Found:
        n, device = len(mask), mask.device
        spot, middle = (torch.zeros(n, most, 2, device=device) for _ in range(2))
        sure = torch.zeros(n, most, device=device)
        exposure = torch.full((n,), 0.004, device=device)
        wanted = (mask & ~self.race.sim.crashed).nonzero()[:, 0]  # those on the floor need none
        if not len(wanted):
            return Found(spot, middle, sure)
        spare = -len(wanted) % self.at_once
        for some in torch.cat((wanted, wanted[:1].expand(spare))).split(self.at_once):

            def pick(thing, some=some):
                values = (getattr(thing, f) for f in thing.__dataclass_fields__)
                return type(thing)(*(v[some] for v in values))

            light = self.renderer.draw(
                pick(self.scene),
                self._gates().pick(some),
                pick(view),
                pick(self.lens),
                exposure[some],
                self.random,
            )
            video = analog(light, self.random, 0.15, self.settings.pick(some))
            found = corners_in(self.detector(video), most)
            self.latest = video[0], Found(found.spot[0], found.middle[0], found.sure[0])
            spot[some], middle[some], sure[some] = found.spot, found.middle, found.sure
        return Found(spot, middle, sure)


@dataclass
class _Belief:
    """What look() needs of a race, but as the filter sees it."""

    sim: object
    next_gate: Tensor


def _tell(belief: _Belief, gates: Tracks, actions: Tensor) -> Tensor:
    return policy_input(look(belief, gates), actions)


def _through(before: Tensor, after: Tensor, gates: Tracks, next_gate: Tensor) -> Tensor:
    """Whether a move from `before` to `after` goes through the next gate."""
    i = next_gate[:, None, None]
    middle = gates.middles.gather(1, i.expand(-1, 1, 3))[:, 0]
    ahead = gates.ahead.gather(1, i.expand(-1, 1, 2))[:, 0]
    was = ((before - middle)[:, :2] * ahead).sum(-1)
    off = after - middle
    now = (off[:, :2] * ahead).sum(-1)
    return (was < 0) & (now >= 0) & (off.norm(dim=-1) < 0.6)


class Sight:
    """Stands where Link does, between the policy and the drones, but tells the policy only what can be
    worked out from pictures, the sticks sent, the battery's voltage, a map of the gates and a rough
    idea of where it starts."""

    link_type, eyes_type = Link, Eyes

    def __init__(
        self,
        race: Race,
        history: int,
        conditions: Conditions = REAL,
        seed: int = 0,
        draw: bool | str = False,  # every picture, or with "first" only the first drone's
        on_truth: bool = False,  # let the policy fly on the truth and the filter only watch
        find_gates: bool = False,  # no map: it has to make one on a slow first lap
        loop: bool = False,  # and before that, fly round the room rather than turn on the spot
    ):
        self.race, sim = race, race.sim
        self.history = history
        self.link = self.link_type(race, history, conditions, seed)
        self.eyes = self.eyes_type(race, seed, draw)
        self.explorer = Explorer(sim.n, sim.position, loop) if find_gates else None
        self.on_truth = on_truth
        self._set_up()
        # Every picture has arrived after this many frames, even the latest ones.
        self.wait = conditions.video_frames[1] / 2 + conditions.video_frames[0] / 2 + 1
        self.expected = self.wait + sum(conditions.stick_frames) / 2
        self.sent = torch.zeros(sim.n, 12, 4, device=sim.device, dtype=sim.dtype)
        self.tick = 0
        self.age = torch.zeros(sim.n, device=sim.device)
        self.next_gate = race.next_gate.clone()
        self.passed = torch.zeros_like(self.next_gate)  # gates it believes it has flown through
        self.fresh = torch.ones(sim.n, dtype=torch.bool, device=sim.device)
        self.truth: tuple[Tensor, ...] | None = None  # at the time of what the filter believes
        # For the flight log: what the filter was last started from (position, velocity, attitude and
        # charge), and what was found in the pictures that have just arrived, and for which drones.
        self.began: tuple[Tensor, ...] | None = None
        self.found: tuple[Found, Tensor] | None = None

    # What depends on the kind of track. A subclass can change these, and map().

    def _set_up(self) -> None:
        sim, own = self.race.sim, GATES if self.explorer else 0
        self.filter = Filter(sim.n, sim.device, self.race.room, Lens(), READOUT_S, own_map=own)
        self._tell, self._through = _tell, _through
        if sim.position.is_cuda:
            self._tell, self._through = torch.compile(_tell), torch.compile(_through)

    def _take_in(self, found: Found, gates: Tracks, taken: Tensor) -> None:
        self.filter.correct(found, gates, taken)

    def _count_of(self, gates: Tracks) -> Tensor:
        """How many gates there are in a lap."""
        return gates.count

    def _told(self, gates: Tracks) -> Tensor:
        """What the policy is told, by what the filter believes."""
        belief = _Belief(self.filter, self.next_gate)
        return self._tell(belief, gates, self.actions[:, : self.history])

    @torch.no_grad()
    def forget(self, mask: Tensor) -> None:
        """Call for drones that have been put back."""
        self.link.forget(mask)
        self.fresh = self.fresh | mask

    def _begin(self) -> None:
        sim, some, random = self.race.sim, self.fresh, self.eyes.random

        def wrong(size: float) -> Tensor:
            like = sim.position
            if self.explorer:  # wherever it stands is where its map begins
                return torch.zeros_like(like)
            return size * torch.randn(like.shape, generator=random, device=like.device)

        flying = (~sim.on_ground)[:, None]
        flat = torch.tensor([1.0, 1.0, 0.0], device=sim.device)
        turn = math.radians(3) * wrong(1.0) * torch.where(flying, 1.0, 1 - flat)
        self.began = (
            sim.position + wrong(0.05) * torch.where(flying, 1.0, flat),
            sim.velocity + wrong(0.05) * flying,
            quat.integrate(sim.attitude, turn, 1.0),
            sim.charge.clone(),
        )
        self.filter.reset(some, *self.began)
        self.sent = self.sent.masked_fill(some[:, None, None], 0.0)
        self.age = self.age.masked_fill(some, 0.0)
        self.next_gate = torch.where(some, self.race.next_gate, self.next_gate)
        self.passed = self.passed.masked_fill(some, 0)
        if self.explorer:
            w, _, _, z = sim.attitude.unbind(-1)
            self.explorer.begin(some, sim.position, 2 * torch.atan2(z, w))

    def map(self) -> Tracks:
        """Where it has been told the gates are, or has found them."""
        if self.explorer:
            return self.explorer.tracks(self.filter)
        mine, link = self.race.mine, self.link
        return Tracks(
            self.race.room,
            mine.middles + link.gate_off,
            mine.headings + link.gate_turned,
            mine.count,
        )

    @torch.no_grad()
    def see(self) -> Tensor:
        """What the policy is told now."""
        if self.fresh.any():
            self._begin()
        delay = self.link.video_delay + 1
        self.truth = self.eyes.then(delay, self.fresh)
        self.fresh = torch.zeros_like(self.fresh)
        gates, f = self.map(), self.filter

        before = f.position.clone()
        f.predict(self.sent, self.expected, moving=self.age > self.wait)
        self.age = self.age + 1

        taken = (3 * (self.tick - delay)) % 5 < 3  # 60 pictures for 100 radio frames
        self.tick += 1
        self.found = None
        if taken.any():
            self.found = self.eyes.picture(self.truth, taken), taken
            self._take_in(self.found[0], gates, taken)
        self._count(before, gates)

        noise = torch.randn(self.race.sim.n, generator=self.eyes.random, device=before.device)
        f.read_voltage(self.race.sim.voltage + VOLTAGE_ERROR_V * noise)
        if self.on_truth:
            return self.link.see()
        return self._told(gates)

    def _count(self, before: Tensor, gates: Tracks) -> None:
        """Moves on to the next gate when it believes it has flown through this one."""
        through = self._through(before, self.filter.position, gates, self.next_gate)
        if self.explorer:
            through = through & self.explorer.done
        self.next_gate = (self.next_gate + through) % self._count_of(gates)
        self.passed = self.passed + through

    @torch.no_grad()
    def send(self, action: Tensor) -> Tensor:
        """Takes the policy's action and returns the sticks that reach the drones now."""
        self.sent = torch.cat((action.clamp(-2.0, 2.0)[:, None], self.sent[:, :-1]), 1)
        return self.link.send(action)

    @property
    def actions(self) -> Tensor:
        """The last actions, newest first."""
        return self.link.actions


class SeeingPilot:
    """Flies a race with a trained policy, by camera. With `laps`, it lands after that many."""

    def __init__(
        self,
        race: Race,
        policy: Policy,
        conditions: Conditions = REAL,
        seed: int = 0,
        laps: int | None = None,
        **sight,
    ):
        self.laps, self.lander = laps, Lander(race.sim.n, race.sim.position)
        self.policy = policy.to(race.sim.device, race.sim.dtype)
        self.sight = Sight(race, policy.history, conditions, seed, **sight)

    def forget(self, mask: Tensor) -> None:
        """Call for drones that have been put back."""
        self.sight.forget(mask)
        self.lander.forget(mask)

    @property
    def late_s(self) -> float:
        """How much older what the filter believes is than the moment the sticks take effect."""
        return self.sight.expected * self.sight.filter.model.stick_dt

    @torch.no_grad()
    def warm_up(self) -> None:
        """Compiles the landing now, and not in the middle of the first one."""
        self.lander.action(self.sight.filter, self.sight.map(), self.late_s)

    @torch.no_grad()
    def sticks(self) -> Tensor:
        sight, lander = self.sight, self.lander
        action = self.policy.act(sight.see())
        late = self.late_s
        if (explorer := sight.explorer) and not (was := explorer.done).all():
            slowly = explorer.action(sight.filter, late)
            sight.filter.keep(explorer.been())
            action = torch.where(was[:, None], action, slowly)
            new = explorer.done & ~was  # it is just past its first gate again
            sight.next_gate = torch.where(new, 1, sight.next_gate)
            sight.passed = torch.where(new, 1, sight.passed)
            sight.filter.finish_map(new)
        if self.laps is not None:
            gates = sight.map()
            new = (sight.passed > self.laps * gates.count) & ~lander.down
            if new.any():
                lander.begin(new, sight.filter, gates, (sight.next_gate - 1) % gates.count)
            if lander.down.any():
                landing = lander.action(sight.filter, gates, late)
                action = torch.where(lander.down[:, None], landing, action)
        return sight.send(action)


@dataclass(frozen=True)
class Flown:
    drones: int
    laps: int
    finished: int
    crashed: int
    landed: int
    seeable: tuple[int, int] | None  # tracks with no gate the detector is blind to; those landed
    lap_s: float
    place_cm: tuple[float, float]  # error of the filter's position: the middle one, and 95 in 100
    speed_mps: tuple[float, float]
    tilt_deg: tuple[float, float]

    def __str__(self) -> str:
        def two(name: str, pair: tuple[float, float], unit: str) -> str:
            return f"{name} {pair[0]:.2f} {unit} (95 % under {pair[1]:.2f})"

        errors = ", ".join(
            (
                two("position", self.place_cm, "cm"),
                two("speed", self.speed_mps, "m/s"),
                two("tilt", self.tilt_deg, "degrees"),
            )
        )
        return (
            f"{self.finished} of {self.drones} flew {self.laps} clean laps, and {self.landed} "
            f"of those then landed. {self.crashed} crashed before that, "
            f"typical lap {self.lap_s:.2f} s. Typical errors: {errors}."
            + (
                " On the {} tracks with no gate the detector is blind to, {} landed.".format(
                    *self.seeable
                )
                if self.seeable
                else ""
            )
        )


@torch.no_grad()
def fly(
    path: Path,
    n: int = 1000,
    laps: int = 10,
    draw: bool = False,
    on_truth: bool = False,
    seed: int = UNSEEN,
    conditions: Conditions = REAL,
    room: Room | None = None,
    find_gates: bool = False,
    loop: bool = False,
    logs: Path | None = None,
    logged: int = 1,
) -> Flown:
    """Laps from a standstill on the floor and then a landing, each drone on its own unseen track.
    With `find_gates` it isn't told where the gates are, and flies a slow lap before the others.
    With `logs`, the first `logged` drones each write a flight log in that folder."""
    patience_s = PATIENCE_S
    if find_gates:
        patience_s = LOOP_PATIENCE_S if loop else SLOW_LAP_PATIENCE_S
    race = unseen_race(n, seed, assorted(AIR65, n, seed), room, patience_s)
    pilot = SeeingPilot(
        race,
        Policy.load(path),
        conditions,
        seed,
        laps,
        draw=draw,
        on_truth=on_truth,
        find_gates=find_gates,
        loop=loop,
    )
    recorder = None
    if logs:
        from .recorder import Recorder  # it needs this module

        about = {"policy": path.name, "seed": seed, "drawn": draw}
        recorder = Recorder(pilot, logs, list(range(min(logged, n))), **about)
    finished, failed, crashed, landed, over = (torch.zeros_like(race.sim.crashed) for _ in range(5))
    since = torch.zeros_like(race.time)  # s since the last lap
    lap_time, slow = race.lap_time.clone(), race.gates_passed.clone()
    errors = []
    for frame in range(round(LONGEST_S / race.sim.stick_dt)):
        sticks = pilot.sticks()
        if recorder:
            recorder.frame()
        flying = ~finished & ~failed
        if frame % 7 == 0:
            f, (place, attitude, velocity, _) = pilot.sight.filter, pilot.sight.truth
            turn = quat.multiply(attitude * attitude.new_tensor([1, -1, -1, -1]), f.attitude)
            tilt = 2 * torch.rad2deg(torch.atan2(turn[:, 1:].norm(dim=-1), turn[:, 0].abs()))
            off = (f.position - place).norm(dim=-1) * 100, (f.velocity - velocity).norm(dim=-1)
            errors.append(torch.stack((*off, tilt), -1)[flying])
        sim = race.sim
        before = [x.clone() for x in (sim.position, sim.velocity, sim.attitude)]
        out = race.step(sticks)
        if recorder:
            recorder.outcome(out, before)
        if find_gates:  # only the fast laps count
            slow = torch.where(pilot.sight.explorer.done, slow, race.gates_passed)
            enough = race.gates_passed - slow >= laps * race.mine.count
        else:
            enough = race.laps >= laps
        new = enough & flying
        lap_time = torch.where(new, race.lap_time, lap_time)
        finished |= new
        crashed |= out.crashed & ~finished & ~failed
        failed |= out.done & ~finished
        # Then down: gently, on the floor, and in time.
        landed |= out.crashed & finished & ~over & gentle(*before)
        since += finished * sim.stick_dt
        over |= finished & (out.crashed | (since > LAND_WITHIN_S))
        if frame % 100 == 0 and (over | failed).all():
            break
    if recorder:
        recorder.close()
    every = torch.cat(errors)
    used = race.mine.middles[..., 2] < 0
    clear = ~((pilot.sight.eyes.hard < UNSEEABLE) & used).any(-1)
    middle, most = (every.kthvalue(int(q * len(every)) + 1, 0)[0].tolist() for q in (0.5, 0.95))
    return Flown(
        n,
        laps,
        int(finished.sum()),
        int(crashed.sum()),
        int(landed.sum()),
        (int(clear.sum()), int((landed & clear).sum())) if find_gates and not draw else None,
        lap_time[finished].median().item() if finished.any() else math.nan,
        *((a, b) for a, b in zip(middle, most, strict=True)),
    )


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("policy", type=Path)
    parser.add_argument("--draw", action="store_true", help="draw every picture, for 64 drones")
    parser.add_argument("--drones", type=int)
    parser.add_argument("--laps", type=int, default=10)
    parser.add_argument("--on-truth", action="store_true", help="the filter only watches")
    parser.add_argument("--set", type=int, default=0, help="another set of tracks and drones")
    parser.add_argument("--gate", type=float, default=Room().gate_opening_m, help="opening, m")
    parser.add_argument("--find-gates", action="store_true", help="fly without being given a map")
    parser.add_argument(
        "--loop", action="store_true", help="and look at the room from a loop round it"
    )
    parser.add_argument("--log", type=Path, metavar="FOLDER", help="write flight logs there")
    parser.add_argument("--logged", type=int, default=1, help="how many of the drones do")
    args = parser.parse_args()
    n = args.drones or (64 if args.draw else 1000)
    print(
        fly(
            args.policy,
            n,
            args.laps,
            args.draw,
            args.on_truth,
            UNSEEN + args.set,
            room=Room().with_gates(args.gate),
            find_gates=args.find_gates or args.loop,
            loop=args.loop,
            logs=args.log,
            logged=args.logged,
        )
    )


if __name__ == "__main__":
    main()
