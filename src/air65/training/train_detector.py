"""Teaches the detector on made-up pictures: air65 train-detector --minutes 15

If it is interrupted, run the same command again with --resume. With --test it only tests:
air65 train-detector --test policies/detector.pt
"""

import argparse
import math
import sys
import time
from abc import ABC, abstractmethod
from collections.abc import Sequence
from dataclasses import dataclass, replace
from pathlib import Path
from typing import Any, ClassVar, override

import torch
from torch import Tensor

from air65.paths import SAVED
from air65.physics.fast import quickest
from air65.physics.params import AIR65
from air65.pilots.policy import Policy
from air65.pilots.real import REAL, GateLink, LearnedPilot, assorted
from air65.tracks.circuit_race import CircuitRace
from air65.tracks.course import Room, Tracks, random_tracks
from air65.tracks.race import Race
from air65.trials.evaluate import UNSEEN
from air65.vision.camera import HEIGHT, WIDTH, Lens, View
from air65.vision.detector import SURE, Detector, corners_in, loss, wanted
from air65.vision.pipework import Pipework
from air65.vision.real_rooms import RealRooms, RealScene
from air65.vision.render import Corners, Renderer, Scene, find_corners, random_scenes
from air65.vision.video import analog

from .labels import RealPictures, picked, together
from .saving import new_name, write_whole

PILOT = SAVED / "real.pt"
REAL_SHARE = 0.25  # of every batch, if there are real pictures
LEARNED = "learned.pt"  # the real rooms to learn from, in a folder whose others are for testing
NEAR_PX = 3.0  # a corner counts as found if the answer is this close


class Pictures[R: (Race, CircuitRace), G: (Tracks, Pipework)](ABC):
    """Endless made-up pictures, with what a detector is to find in them. Half are seen from drones
    racing, and the rest from anywhere in the room, mostly slow and level, as on a first lap that
    looks for the gates.

    A subclass says what they are of: a race of kind R, and what stands in its room, G.
    """

    # What a training's progress file calls this kind. A training is only resumed with the kind it
    # began with, and the dashboard shows it, so it stays as it is when a class gets another name.
    known_as: ClassVar[str]

    def __init__(
        self,
        b: int,
        seed: int,
        testing: bool = False,
        flying: int = 2048,
        rooms: RealRooms | None = None,
        device: str = "cuda",
    ) -> None:
        """With real `rooms`, every other picture is taken in one of them, and if `testing`, all."""
        self.b, self.testing, self.rooms, self.device = b, testing, rooms, device
        self.random = torch.Generator(device=device).manual_seed(seed)
        self.race, self.pilot = self._race(flying, seed)
        self.room = self.race.room
        self._put_back(torch.ones(flying, dtype=torch.bool, device=device))
        self.renderer = Renderer()
        for _ in range(100):
            self._fly()

    # What the pictures are of.

    @abstractmethod
    def _race(self, flying: int, seed: int) -> tuple[R, LearnedPilot[R]]:
        """A race for so many drones, and the pilot that flies them."""

    @abstractmethod
    def _gates(self, pick: Tensor) -> G:
        """What stands round each of the drones picked."""

    @abstractmethod
    def _goal(self, gates: G) -> Tensor:
        """A place (b, 3) for the cameras that aren't racing to face."""

    @abstractmethod
    def _find(self, scene: Scene | RealScene, gates: G, view: View, lens: Lens) -> Corners:
        """Where the detector is to find something in these pictures, and what."""

    def _scenes(self, b: int) -> Scene:
        """The made-up rooms it all stands in."""
        return random_scenes(b, self.room, self.random, self.testing)

    # And how they are taken, which is the same for all of them.

    def _put_back(self, mask: Tensor) -> None:
        self.race.restart(mask)
        self.pilot.forget(mask)

    def _fly(self) -> None:
        self._put_back(self.race.step(self.pilot.sticks()).done)

    def _rand(self, *shape: int, low: float = 0.0, high: float = 1.0) -> Tensor:
        chance = torch.rand(self.b, *shape, generator=self.random, device=self.device)
        return low + (high - low) * chance

    def _randn(self, *shape: int) -> Tensor:
        return torch.randn(self.b, *shape, generator=self.random, device=self.device)

    @torch.no_grad()
    def light(self) -> tuple[Tensor, Corners]:
        """New pictures before the video link, and where the corners are in them."""
        for _ in range(3):
            self._fly()
        b, room, sim = self.b, self.room, self.race.sim
        pick = torch.randperm(sim.n, generator=self.random, device=self.device)[:b]
        gates = self._gates(pick)

        half = torch.tensor([room.length_m / 2, room.width_m / 2], device=self.device) - 0.2
        place = torch.cat((half * self._rand(2, low=-1), -self._rand(1, low=0.1, high=2.2)), -1)
        to_gate = self._goal(gates) - place  # mostly facing that, more or less
        yaw = torch.atan2(to_gate[:, 1], to_gate[:, 0]) + 0.6 * self._randn()
        roll, pitch = 0.2 * self._randn(), 0.2 * self._randn() - 0.1
        (cr, cp, cy), (sr, sp, sy) = (
            [f(angle / 2) for angle in (roll, pitch, yaw)] for f in (torch.cos, torch.sin)
        )
        attitude = torch.stack(
            (
                cr * cp * cy + sr * sp * sy,
                sr * cp * cy - cr * sp * sy,
                cr * sp * cy + sr * cp * sy,
                cr * cp * sy - sr * sp * cy,
            ),
            -1,
        )
        number = torch.arange(b, device=self.device)
        racing = (number < b // 2)[:, None]
        view = View(
            torch.where(racing, sim.position[pick], place),
            torch.where(racing, sim.attitude[pick], attitude),
            torch.where(racing, sim.velocity[pick], self._randn(3)),
            torch.where(racing, sim.rate[pick], self._randn(3)),
            self._rand(high=0.016),
        )
        lens = Lens(
            160 * (1 + 0.1 * self._rand(low=-1)),
            0.05 * self._rand(low=-1),
            WIDTH / 2 + 6 * self._rand(low=-1),
            HEIGHT / 2 + 6 * self._rand(low=-1),
            32 + 3 * self._rand(low=-1),
        )
        if self.rooms is None:
            return self._taken(self._scenes(b), gates, view, lens)
        if self.testing:
            return self._taken(self.rooms.around(view.position, self.random), gates, view, lens)
        parts = []
        for some, rooms in ((number[::2], None), (number[1::2], self.rooms)):
            mine = view.pick(some)
            place = rooms.around(mine.position, self.random) if rooms else self._scenes(len(some))
            parts.append(self._taken(place, gates.pick(some), mine, lens.pick(some)))
        lights, corners = zip(*parts, strict=True)
        return torch.cat(lights), together(list(corners))

    def _taken(
        self, scene: Scene | RealScene, gates: G, view: View, lens: Lens
    ) -> tuple[Tensor, Corners]:
        chance = torch.rand(len(view.position), generator=self.random, device=self.device)
        light = self.renderer.draw(scene, gates, view, lens, 0.012 * chance.square(), self.random)
        return light, self._find(scene, gates, view, lens)

    def next(self, badness: float | None = None) -> tuple[Tensor, Corners]:
        light, corners = self.light()
        return analog(light, self.random, badness), corners


class GatePictures(Pictures[Race, Tracks]):
    """Of gates on made-up tracks, for the detector that finds their corners."""

    known_as = "Pictures"

    @override
    def _race(self, flying: int, seed: int) -> tuple[Race, LearnedPilot[Race]]:
        tracks = random_tracks(Room(), 5000, seed, self.device)
        sim = quickest(assorted(AIR65, flying, seed), flying, self.device)
        race = Race(sim, tracks, seed=seed)
        return race, LearnedPilot(race, Policy.load(PILOT), REAL, seed, link=GateLink)

    @override
    def _gates(self, pick: Tensor) -> Tracks:
        return self.race.mine.pick(pick)

    @override
    def _goal(self, gates: Tracks) -> Tensor:
        gate = torch.floor(self._rand() * gates.count).long()
        return gates.middles[torch.arange(self.b, device=self.device), gate]

    @override
    def _find(self, scene: Scene | RealScene, gates: Tracks, view: View, lens: Lens) -> Corners:
        return find_corners(scene, gates, view, lens)


type AnyPictures = Pictures[Race, Tracks] | Pictures[CircuitRace, Pipework]


def mirrored(light: Tensor, c: Corners) -> tuple[Tensor, Corners]:
    """The same pictures the other way round."""
    flip = torch.tensor([-1.0, 1.0], device=light.device)
    side = torch.tensor([float(WIDTH), 0.0], device=light.device)
    return light.flip(-1), replace(c, spot=c.spot * flip + side, middle=c.middle * flip + side)


@dataclass(frozen=True)
class Score:
    """Of the corners it should find: how many it did. Of those it named: how many were real."""

    pictures: int
    found: float
    real: float
    middle_px: float  # the middle one of the distances from the truth, for the corners it found
    worst_px: float  # 95 in 100 are nearer than this
    together: float  # share of the found corners that point nearest to their own gate's middle
    by_distance: dict[str, float]  # found, for gates in each range of metres

    @override
    def __str__(self) -> str:
        far = ", ".join(f"{k} m {100 * v:.1f} %" for k, v in self.by_distance.items())
        return (
            f"found {100 * self.found:.1f} % ({far}), {100 * self.real:.1f} % of its answers real, "
            f"off by {self.middle_px:.2f} px (95 % under {self.worst_px:.2f}), "
            f"{100 * self.together:.1f} % given to the right gate, {self.pictures} pictures"
        )


def paired(gap: Tensor, near: float) -> tuple[Tensor, Tensor]:
    """Pairs answers off with corners, nearest first and each only once, given how far apart they
    are: (b, answers, corners). Says which answer each corner (b, corners) got, and how far off that
    is, which is infinite if there was none within `near`."""
    gap, (b, _, corners) = gap.clone(), gap.shape
    which = torch.zeros(b, corners, dtype=torch.long, device=gap.device)
    off = torch.full((b, corners), math.inf, device=gap.device)
    rows = torch.arange(b, device=gap.device)
    for _ in range(corners):
        least, at = gap.flatten(1).min(-1)
        ok = least < near
        if not ok.any():
            break
        row, answer, corner = rows[ok], at[ok] // corners, at[ok] % corners
        which[row, corner], off[row, corner] = answer, least[ok]
        gap[row, answer] = math.inf
        gap[row, :, corner] = math.inf
    return which, off


@torch.no_grad()
def test(
    detector: Detector,
    pictures: AnyPictures | RealPictures,
    batches: int = 32,
    badness: float | None = None,
) -> Score:
    detector.eval()
    hits, misses, misses_far, real, named, right = [], [], [], 0, 0, 0
    for _ in range(batches):
        x, c = pictures.next(badness)
        # Half as many bits, which only the graphics card is quicker with.
        with torch.autocast(x.device.type, dtype=torch.bfloat16, enabled=x.is_cuda):
            answer = detector(x.to(memory_format=torch.channels_last))
        found = corners_in(answer)
        sure = found.sure > SURE
        find, either = wanted(c)
        b, g, each = find.shape  # corners to each gate
        spots, find = c.spot.flatten(1, 2), find.flatten(1)
        gap = (found.spot[:, :, None] - spots[:, None]).norm(dim=-1)  # (b, most, 4g)
        there = find | either.flatten(1)
        gap = gap.masked_fill(~sure[..., None] | ~there[:, None], math.inf)
        which, off = paired(gap, NEAR_PX)
        said = found.middle.gather(1, which[..., None].expand(-1, -1, 2))
        got = off.isfinite() & find
        own = torch.arange(g, device=x.device).repeat_interleave(each)
        some = find.view(b, g, each).any(-1)
        nearest = (
            (said[:, :, None] - c.middle[:, None])
            .norm(dim=-1)
            .masked_fill(~some[:, None], 1e9)
            .argmin(-1)
        )
        right += (nearest == own)[got].sum().item()
        real, named = real + off.isfinite().sum().item(), named + sure.sum().item()
        hits.append(off[got])
        misses.append(got[find])
        misses_far.append(c.distance.repeat_interleave(each, -1)[find])
    off, got, far = torch.cat(hits), torch.cat(misses).float(), torch.cat(misses_far)
    ranges = {"0-2": (0, 2), "2-4": (2, 4), "4-6": (4, 6), "6+": (6, 99)}
    detector.train()
    # A detector that has hardly been taught finds nothing, and then nothing is any distance off.
    found_some = len(off) > 0
    return Score(
        batches * pictures.b,
        got.mean().item(),
        real / max(named, 1),
        off.median().item() if found_some else math.nan,
        off.quantile(0.95).item() if found_some else math.nan,
        right / max(len(off), 1),
        {k: got[(far >= a) & (far < z)].mean().item() for k, (a, z) in ranges.items()},
    )


def report(
    detector: Detector,
    kind: type[AnyPictures] = GatePictures,
    real: Sequence[Path] = (),
    rooms: Path | None = None,
) -> None:
    """Rooms, patterns, light and tracks it never trained on, over better and worse radio links."""
    pictures = kind(64, UNSEEN, testing=True)
    for name, badness in (("mixed", None), ("good", 0.05), ("poor", 0.3), ("awful", 0.8)):
        print(f"{name:>6} link: {test(detector, pictures, badness=badness)}", flush=True)
    if real:
        marked = RealPictures(real, 64, UNSEEN, "cuda", testing=True)
        print(f"  real video: {test(detector, marked)}", flush=True)
    for path in sorted(rooms.glob("*.pt")) if rooms else ():
        if path.name != LEARNED:
            pictures = kind(64, UNSEEN, testing=True, rooms=RealRooms.load(path, "cuda"))
            print(f"  {path.stem} real rooms: {test(detector, pictures)}", flush=True)


class Student:
    """A detector that learns, and `steady`, a running average of it that does better."""

    def __init__(self, start: Path | None) -> None:
        detector = Detector.load(start).train() if start else Detector()
        self.detector = detector.cuda().to(memory_format=torch.channels_last)
        self.steady = Detector().cuda()
        self.steady.load_state_dict(self.detector.state_dict())
        self.adam = torch.optim.AdamW(
            self.detector.parameters(), lr=1e-3, weight_decay=1e-2, fused=True
        )
        self.updates = 0
        self.answer = torch.compile(self.detector)

    def state(self) -> dict[str, Any]:
        parts = {name: getattr(self, name).state_dict() for name in ("detector", "steady", "adam")}
        return parts | {"updates": self.updates}

    def load(self, state: dict[str, Any]) -> None:
        for name in ("detector", "steady", "adam"):
            getattr(self, name).load_state_dict(state[name])
        self.updates = state["updates"]

    def learn(self, video: Tensor, corners: Corners, done: float) -> Tensor:
        """One update, at this share of the training. Returns the loss."""
        for group in self.adam.param_groups:
            group["lr"] = 2e-3 * min(1, (self.updates + 1) / 300) * (0.01 + 0.99 * (1 - done))
        with torch.autocast("cuda", dtype=torch.bfloat16):
            answer = self.answer(video.to(memory_format=torch.channels_last))
        miss = loss(answer, corners)
        self.adam.zero_grad(set_to_none=True)
        miss.backward()
        torch.nn.utils.clip_grad_norm_(self.detector.parameters(), 5.0)
        self.adam.step()
        self.updates += 1
        self._average()
        return miss.detach()

    @torch.no_grad()
    def _average(self) -> None:
        share = min(0.999, self.updates / (self.updates + 10))
        steady, latest = self.steady.state_dict(), self.detector.state_dict()
        for name, old in steady.items():
            if old.is_floating_point():
                old.lerp_(latest[name], 1 - share)
            else:  # how many batches the normalisation has seen
                old.copy_(latest[name])


def with_real(video: Tensor, corners: Corners, marked: RealPictures) -> tuple[Tensor, Corners]:
    """The same number of pictures, but the last ones are real."""
    if marked.each != corners.seen.shape[2]:
        raise ValueError("gates' corners and pipes' joints need a detector each")
    seen, own = marked.next()
    made_up = slice(len(video) - len(seen))
    return torch.cat((video[made_up], seen)), together([picked(corners, made_up), own])


def train(
    minutes: float,
    b: int,
    seed: int,
    out: Path,
    resume: bool,
    kind: type[AnyPictures] = GatePictures,
    carry_on: Path | None = None,
    real: Sequence[Path] = (),
    rooms: Path | None = None,
) -> Detector:
    """Saves to `out` every 20 seconds. `resume` picks up a training that was interrupted, if there
    is one, and without it there may be none of that name. `carry_on` starts from a saved detector.
    `real` are files of marked pictures from real videos (marking.py), to learn from as well.
    `rooms` is a folder of real rooms, that half of the made-up pictures are then taken in."""
    if not resume:
        new_name(out)
    torch.set_float32_matmul_precision("high")
    torch.backends.cudnn.benchmark = True
    progress = out.with_suffix(".progress")
    settings = [minutes, b, seed, kind.known_as, carry_on and str(carry_on), *map(str, real)]
    settings += [f"rooms: {rooms}"] if rooms else []
    saved = None
    if resume and progress.exists():
        saved = torch.load(progress, map_location="cpu", weights_only=True)
        if saved["settings"] != settings:
            raise ValueError(f"{progress} was trained with other settings: {saved['settings']}")
    torch.manual_seed(seed + (saved["updates"] if saved else 0))
    student, before_s = Student(carry_on), 0.0
    if saved:
        student.load(saved["student"])
        before_s = saved["elapsed_s"]
        print(f"resuming after {before_s:.0f} s, update {student.updates}", flush=True)
    learned = RealRooms.load(rooms / LEARNED, "cuda") if rooms else None
    pictures = kind(b, seed + 7919 * student.updates, rooms=learned)
    marked = RealPictures(real, round(b * REAL_SHARE), student.updates, "cuda") if real else None

    def keep(elapsed: float) -> None:
        write_whole({k: v.cpu() for k, v in student.steady.state_dict().items()}, out)
        now = {"settings": settings, "updates": student.updates, "elapsed_s": elapsed}
        write_whole(now | {"student": student.state()}, progress)

    shown = time.perf_counter()
    start = shown - before_s
    total, since = torch.zeros((), device="cuda"), 0
    while (done := (time.perf_counter() - start) / (60 * minutes)) < 1:
        light, corners = pictures.light()
        # Drawing is the slow part, so each picture is used twice, with different faults.
        for x, c in ((light, corners), mirrored(light, corners)):
            lesson = analog(x, pictures.random), c
            if marked:
                lesson = with_real(*lesson, marked)
            total += student.learn(*lesson, done)
            since += 1
        if time.perf_counter() - shown > 20:
            rate = since * b / (time.perf_counter() - shown)
            shown = time.perf_counter()
            print(
                f"{shown - start:5.0f} s  update {student.updates:6}  {rate:5.0f} pictures/s"
                f"  loss {total.item() / since:.3f}",
                flush=True,
            )
            if not total.isfinite():
                raise FloatingPointError(f"the training broke down; {out} is from before that")
            total.zero_()
            since = 0
            keep(shown - start)
    keep(time.perf_counter() - start)
    return student.steady


def run(about: str, kind: type[AnyPictures], out: Path) -> None:
    """The command line, for training on this kind of pictures."""
    parser = argparse.ArgumentParser(description=about.split("\n", maxsplit=1)[0])
    parser.add_argument("--minutes", type=float, default=15.0)
    parser.add_argument("--batch", type=int, default=64)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--carry-on", type=Path, help="start from this saved detector")
    parser.add_argument("--resume", action="store_true", help="go on if it was interrupted")
    parser.add_argument("--out", type=Path, default=out)
    parser.add_argument("--test", type=Path, help="only test this one")
    parser.add_argument(
        "--real", type=Path, nargs="+", default=(), help="marked pictures from real videos, too"
    )
    parser.add_argument(
        "--rooms", type=Path, help="the folder that air65 rooms made: draw pipes in those, too"
    )
    args = parser.parse_args()
    if args.test:
        report(Detector.load(args.test).cuda(), kind, args.real, args.rooms)
        return
    how = args.minutes, args.batch, args.seed, args.out, args.resume, kind, args.carry_on
    try:
        detector = train(*how, args.real, args.rooms)
    except FileExistsError as error:
        sys.exit(str(error))
    report(detector, kind, args.real, args.rooms)


def main() -> None:
    run(__doc__, GatePictures, Path("runs/detector.pt"))


if __name__ == "__main__":
    main()
