"""Tests a policy that flies by camera:

    air65 seeing policies/real.pt            1,000 drones, with a stand-in detector
    air65 seeing policies/real.pt --draw     64 drones, with every picture really drawn

The flying itself is in sight.py, and the pictures and the stand-in are in eyes.py.
"""

import argparse
import math
from dataclasses import dataclass
from pathlib import Path
from typing import override

import torch
from torch import Tensor

from air65.navigation.eyes import UNSEEABLE, Draw
from air65.navigation.landing import gentle
from air65.navigation.mapping import LOOP_PATIENCE_S, SLOW_LAP_PATIENCE_S
from air65.navigation.sight import GateSight, SeeingPilot, wanted_by
from air65.physics import quat
from air65.physics.params import AIR65
from air65.pilots.policy import Policy
from air65.pilots.real import REAL, Conditions, assorted
from air65.records.recorder import Recorder
from air65.tracks.course import Room
from air65.tracks.race import PATIENCE_S, Outcome, Race

from .evaluate import LONGEST_S, UNSEEN, unseen_race

LAND_WITHIN_S = 10.0  # of the last lap, or it doesn't count
CHECK_EVERY = 7  # frames, between looks at how wrong the filter is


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

    @override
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


class _Errors:
    """How far what the filter believes is from the truth."""

    def __init__(self) -> None:
        self.rows: list[Tensor] = []

    def note(self, sight: GateSight, which: Tensor) -> None:
        f, (place, attitude, velocity, _) = sight.filter, sight.truth
        off_cm = (f.position - place).norm(dim=-1) * 100
        off_mps = (f.velocity - velocity).norm(dim=-1)
        tilt = quat.degrees_between(attitude, f.attitude)
        self.rows.append(torch.stack((off_cm, off_mps, tilt), -1)[which])

    def typical(self) -> list[tuple[float, float]]:
        """Of the position, the speed and the tilt: the middle one, and what 95 in 100 are under."""
        every = torch.cat(self.rows)
        middle, most = (
            every.kthvalue(int(share * len(every)) + 1, 0)[0].tolist() for share in (0.5, 0.95)
        )
        return list(zip(middle, most, strict=True))


class _Judge:
    """Keeps count of who flies all the laps, and who then lands."""

    def __init__(self, race: Race, sight: GateSight, laps: int) -> None:
        self.race, self.sight, self.laps = race, sight, laps
        self.finished, self.failed, self.crashed, self.landed, self.over = (
            torch.zeros_like(race.sim.crashed) for _ in range(5)
        )
        self.since = torch.zeros_like(race.time)  # s since the last lap
        self.lap_time = race.lap_time.clone()
        self.slow = race.gates_passed.clone()  # gates passed on the slow lap

    @property
    def flying(self) -> Tensor:
        return ~self.finished & ~self.failed

    def _enough(self) -> Tensor:
        race, explorer = self.race, self.sight.explorer
        if explorer is None:
            return race.laps >= self.laps
        self.slow = torch.where(explorer.done, self.slow, race.gates_passed)
        return race.gates_passed - self.slow >= self.laps * race.mine.count  # the fast ones count

    def judge(self, out: Outcome, before: tuple[Tensor, Tensor, Tensor]) -> None:
        """Call after each frame. `before` is position, velocity and attitude before it."""
        new = self._enough() & self.flying
        self.lap_time = torch.where(new, self.race.lap_time, self.lap_time)
        self.finished = self.finished | new
        self.crashed = self.crashed | (out.crashed & self.flying)
        self.failed = self.failed | (out.done & ~self.finished)
        # Then down: gently, on the floor, and in time.
        down = out.crashed & self.finished & ~self.over
        self.landed = self.landed | (down & gentle(*before))
        self.since = self.since + self.finished * self.race.sim.stick_dt
        late = self.since > LAND_WITHIN_S
        self.over = self.over | (self.finished & (out.crashed | late))


@torch.no_grad()
def fly(
    path: Path,
    n: int = 1000,
    laps: int = 10,
    draw: Draw = Draw.NONE,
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
    policy = Policy.load(path)
    history, ahead = wanted_by(policy)
    sight = GateSight(
        race,
        history,
        conditions,
        seed,
        draw=draw,
        on_truth=on_truth,
        find_gates=find_gates,
        loop=loop,
        looks_ahead=ahead,
    )
    pilot = SeeingPilot(sight, policy, laps)
    recorder = None
    if logs:
        which = list(range(min(logged, n)))
        recorder = Recorder(pilot, logs, which, policy=path.name, seed=seed, drawn=draw is Draw.ALL)
    sim, errors, judge = race.sim, _Errors(), _Judge(race, pilot.sight, laps)
    for frame in range(round(LONGEST_S / sim.stick_dt)):
        sticks = pilot.sticks()
        if recorder:
            recorder.frame()
        if frame % CHECK_EVERY == 0:
            errors.note(pilot.sight, judge.flying)
        before = sim.position.clone(), sim.velocity.clone(), sim.attitude.clone()
        out = race.step(sticks)
        if recorder:
            recorder.outcome(out, before)
        judge.judge(out, before)
        if frame % 100 == 0 and (judge.over | judge.failed).all():
            break
    if recorder:
        recorder.close()

    seeable = None
    if find_gates and draw is not Draw.ALL:
        used = race.mine.middles[..., 2] < 0
        clear = ~((pilot.sight.eyes.hard < UNSEEABLE) & used).any(-1)
        seeable = int(clear.sum()), int((judge.landed & clear).sum())
    finished = judge.finished
    return Flown(
        n,
        laps,
        int(finished.sum()),
        int(judge.crashed.sum()),
        int(judge.landed.sum()),
        seeable,
        judge.lap_time[finished].median().item() if finished.any() else math.nan,
        *errors.typical(),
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
            Draw.ALL if args.draw else Draw.NONE,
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
