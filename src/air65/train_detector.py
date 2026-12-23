"""Teaches the detector on made-up pictures: python -m air65.train_detector --minutes 15

If it is interrupted, run the same command again with --resume. With --test it only tests:
python -m air65.train_detector --test policies/detector.pt
"""

import argparse
import math
import time
from dataclasses import dataclass, replace
from pathlib import Path

import torch
from torch import Tensor

from .camera import HEIGHT, WIDTH, Lens, View
from .course import Room, Tracks, random_tracks
from .detector import SURE, Detector, corners_in, loss, wanted
from .evaluate import UNSEEN
from .fast import FastSim
from .history import write_whole
from .params import AIR65
from .paths import SAVED
from .policy import Policy
from .race import Race
from .real import REAL, LearnedPilot, assorted
from .render import Corners, Renderer, Scene, find_corners, random_scenes
from .video import analog

PILOT = SAVED / "real.pt"
NEAR_PX = 3.0  # a corner counts as found if the answer is this close


class Pictures:
    """Endless pictures with their corners. Half are seen from drones racing, and the rest from
    anywhere in the room, mostly slow and level, as on a first lap that looks for the gates."""

    def __init__(self, b: int, seed: int, testing: bool = False, flying: int = 2048):
        self.b, self.testing = b, testing
        self.random = torch.Generator(device="cuda").manual_seed(seed)
        self.race, self.pilot = self._race(flying, seed)
        self._put_back(torch.ones(flying, dtype=torch.bool, device="cuda"))
        self.renderer = Renderer()
        for _ in range(100):
            self._fly()

    # What the pictures are of. A subclass can change these four.

    def _race(self, flying: int, seed: int) -> tuple[Race, LearnedPilot]:
        self.room = Room()
        tracks = random_tracks(self.room, 5000, seed, "cuda")
        race = Race(FastSim(assorted(AIR65, flying, seed), flying), tracks, seed=seed)
        return race, LearnedPilot(race, Policy.load(PILOT), REAL, seed)

    def _gates(self, pick: Tensor) -> Tracks:
        """What stands round each of the drones picked."""
        return self.race.mine.pick(pick)

    def _goal(self, gates: Tracks) -> Tensor:
        """A place (b, 3) for the cameras that aren't racing to face."""
        gate = torch.floor(self._rand() * gates.count).long()
        return gates.middles[torch.arange(self.b, device="cuda"), gate]

    def _find(self, scene: Scene, gates: Tracks, view: View, lens: Lens) -> Corners:
        return find_corners(scene, gates, view, lens)

    def _put_back(self, mask: Tensor) -> None:
        self.race.restart(mask)
        self.pilot.forget(mask)

    def _fly(self) -> None:
        self._put_back(self.race.step(self.pilot.sticks()).done)

    def _rand(self, *shape, low=0.0, high=1.0) -> Tensor:
        return low + (high - low) * torch.rand(self.b, *shape, generator=self.random, device="cuda")

    def _randn(self, *shape) -> Tensor:
        return torch.randn(self.b, *shape, generator=self.random, device="cuda")

    @torch.no_grad()
    def light(self) -> tuple[Tensor, Corners]:
        """New pictures before the video link, and where the corners are in them."""
        for _ in range(3):
            self._fly()
        b, room, sim = self.b, self.room, self.race.sim
        pick = torch.randperm(sim.n, generator=self.random, device="cuda")[:b]
        gates = self._gates(pick)

        half = torch.tensor([room.length_m / 2, room.width_m / 2], device="cuda") - 0.2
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
        racing = (torch.arange(b, device="cuda") < b // 2)[:, None]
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
        scene = random_scenes(b, room, self.random, self.testing)
        exposure = 0.012 * self._rand().square()
        light = self.renderer.draw(scene, gates, view, lens, exposure, self.random)
        return light, self._find(scene, gates, view, lens)

    def next(self, badness: float | None = None) -> tuple[Tensor, Corners]:
        light, corners = self.light()
        return analog(light, self.random, badness), corners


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

    def __str__(self) -> str:
        far = ", ".join(f"{k} m {100 * v:.1f} %" for k, v in self.by_distance.items())
        return (
            f"found {100 * self.found:.1f} % ({far}), {100 * self.real:.1f} % of its answers real, "
            f"off by {self.middle_px:.2f} px (95 % under {self.worst_px:.2f}), "
            f"{100 * self.together:.1f} % given to the right gate, {self.pictures} pictures"
        )


@torch.no_grad()
def test(
    detector: Detector, pictures: Pictures, batches: int = 32, badness: float | None = None
) -> Score:
    detector.eval()
    hits, misses, misses_far, real, named, right = [], [], [], 0, 0, 0
    for _ in range(batches):
        x, c = pictures.next(badness)
        with torch.autocast("cuda", dtype=torch.bfloat16):
            answer = detector(x.to(memory_format=torch.channels_last))
        found = corners_in(answer)
        sure = found.sure > SURE
        find, either = wanted(c)
        b, g, each = find.shape  # corners to each gate
        spots, find = c.spot.flatten(1, 2), find.flatten(1)
        gap = (found.spot[:, :, None] - spots[:, None]).norm(dim=-1)  # (b, most, 4g)
        # Pair them off, nearest first, each only once.
        open_gap = gap.masked_fill(~sure[..., None] | ~(find | either.flatten(1))[:, None], 1e9)
        taken = torch.zeros_like(find)
        off = torch.full_like(spots[..., 0], 1e9)
        answered = torch.zeros_like(sure)
        said = torch.zeros_like(spots)
        rows = torch.arange(b, device=x.device)
        for _ in range(each * g):
            least, at = open_gap.flatten(1).min(-1)
            i, j = at // (each * g), at % (each * g)
            ok = least < NEAR_PX
            if not ok.any():
                break
            r, i, j = rows[ok], i[ok], j[ok]
            taken[r, j], off[r, j], answered[r, i] = True, least[ok], True
            said[r, j] = found.middle[r, i]
            open_gap[r, i] = 1e9
            open_gap[r, :, j] = 1e9
        got = taken & find
        own = torch.arange(g, device=x.device).repeat_interleave(each)
        some = find.view(b, g, each).any(-1)
        nearest = (
            (said[:, :, None] - c.middle[:, None])
            .norm(dim=-1)
            .masked_fill(~some[:, None], 1e9)
            .argmin(-1)
        )
        right += (nearest == own)[got].sum().item()
        real, named = real + (answered & sure).sum().item(), named + sure.sum().item()
        hits.append(off[got])
        misses.append(got[find])
        misses_far.append(c.distance.repeat_interleave(each, -1)[find])
    off, got, far = torch.cat(hits), torch.cat(misses).float(), torch.cat(misses_far)
    ranges = {"0-2": (0, 2), "2-4": (2, 4), "4-6": (4, 6), "6+": (6, 99)}
    detector.train()
    return Score(
        batches * pictures.b,
        got.mean().item(),
        real / max(named, 1),
        off.median().item(),
        off.quantile(0.95).item() if len(off) < 1e7 else math.nan,
        right / max(len(off), 1),
        {k: got[(far >= a) & (far < z)].mean().item() for k, (a, z) in ranges.items()},
    )


def report(detector: Detector, kind: type[Pictures] = Pictures) -> None:
    """Rooms, patterns, light and tracks it never trained on, over better and worse radio links."""
    pictures = kind(64, UNSEEN, testing=True)
    for name, badness in (("mixed", None), ("good", 0.05), ("poor", 0.3), ("awful", 0.8)):
        print(f"{name:>6} link: {test(detector, pictures, badness=badness)}", flush=True)


def train(
    minutes: float,
    b: int,
    seed: int,
    out: Path,
    resume: bool,
    kind: type[Pictures] = Pictures,
    carry_on: Path | None = None,
) -> Detector:
    """Saves to `out` every 20 seconds. `carry_on` starts from a saved detector."""
    torch.set_float32_matmul_precision("high")
    torch.backends.cudnn.benchmark = True
    progress = out.with_suffix(".progress")
    settings = [minutes, b, seed, kind.__name__, carry_on and str(carry_on)]
    saved = None
    if resume and progress.exists():
        saved = torch.load(progress, map_location="cpu", weights_only=True)
        if saved["settings"] != settings:
            raise ValueError(f"{progress} was trained with other settings: {saved['settings']}")
    updates = saved["updates"] if saved else 0
    torch.manual_seed(seed + updates)
    pictures = kind(b, seed + 7919 * updates)
    detector = Detector.load(carry_on).train() if carry_on else Detector()
    detector = detector.cuda().to(memory_format=torch.channels_last)
    steady = Detector().cuda()  # a running average of the one being trained: it does better
    steady.load_state_dict(detector.state_dict())
    adam = torch.optim.AdamW(detector.parameters(), lr=1e-3, weight_decay=1e-2, fused=True)
    if saved:
        detector.load_state_dict(saved["detector"])
        steady.load_state_dict(saved["steady"])
        adam.load_state_dict(saved["adam"])
        print(f"resuming after {saved['elapsed_s']:.0f} s, update {updates}", flush=True)
    learner = torch.compile(detector)

    def keep(elapsed: float) -> None:
        write_whole({k: v.cpu() for k, v in steady.state_dict().items()}, out)
        write_whole(
            {
                "settings": settings,
                "detector": detector.state_dict(),
                "steady": steady.state_dict(),
                "adam": adam.state_dict(),
                "updates": updates,
                "elapsed_s": elapsed,
            },
            progress,
        )

    shown = time.perf_counter()
    start = shown - (saved["elapsed_s"] if saved else 0.0)
    total, since = torch.zeros((), device="cuda"), 0
    while (done := (time.perf_counter() - start) / (60 * minutes)) < 1:
        light, corners = pictures.light()
        # Drawing is the slow part, so each picture is used twice, with different faults.
        for x, c in ((light, corners), mirrored(light, corners)):
            for group in adam.param_groups:
                group["lr"] = 2e-3 * min(1, (updates + 1) / 300) * (0.01 + 0.99 * (1 - done))
            video = analog(x, pictures.random).to(memory_format=torch.channels_last)
            with torch.autocast("cuda", dtype=torch.bfloat16):
                answer = learner(video)
            miss = loss(answer, c)
            adam.zero_grad(set_to_none=True)
            miss.backward()
            torch.nn.utils.clip_grad_norm_(detector.parameters(), 5.0)
            adam.step()
            updates, since = updates + 1, since + 1
            total += miss.detach()
            with torch.no_grad():
                share = min(0.999, updates / (updates + 10))
                for a, z in zip(
                    steady.state_dict().values(), detector.state_dict().values(), strict=True
                ):
                    if a.is_floating_point():
                        a.lerp_(z, 1 - share)
                    else:
                        a.copy_(z)
        if time.perf_counter() - shown > 20:
            rate = since * b / (time.perf_counter() - shown)
            shown = time.perf_counter()
            print(
                f"{shown - start:5.0f} s  update {updates:6}  {rate:5.0f} pictures/s"
                f"  loss {total.item() / since:.3f}",
                flush=True,
            )
            if not total.isfinite():
                raise FloatingPointError(f"the training broke down; {out} is from before that")
            total.zero_()
            since = 0
            keep(shown - start)
    keep(time.perf_counter() - start)
    return steady


def run(about: str, kind: type[Pictures], out: Path) -> None:
    """The command line, for training on this kind of pictures."""
    parser = argparse.ArgumentParser(description=about.split("\n")[0])
    parser.add_argument("--minutes", type=float, default=15.0)
    parser.add_argument("--batch", type=int, default=64)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--carry-on", type=Path, help="start from this saved detector")
    parser.add_argument("--resume", action="store_true", help="go on if it was interrupted")
    parser.add_argument("--out", type=Path, default=out)
    parser.add_argument("--test", type=Path, help="only test this one")
    args = parser.parse_args()
    if args.test:
        report(Detector.load(args.test).cuda(), kind)
        return
    detector = train(
        args.minutes, args.batch, args.seed, args.out, args.resume, kind, args.carry_on
    )
    report(detector, kind)


if __name__ == "__main__":
    run(__doc__, Pictures, Path("runs/detector.pt"))
