"""Works out where the camera was in every picture of a video, once the flight is over.

It needs a plan of what stands in the room and what the detector found in each picture, but no
sticks, so someone can have flown by hand. The pilot has to know at once where it is. Here there is
time: what comes after a picture tells as much about it as what came before, so where the camera was
is known far better than any single picture shows.
"""

import math
from collections.abc import Sequence
from dataclasses import dataclass, fields, replace

import torch
from torch import Tensor

from air65.navigation.estimator import Filter
from air65.physics import quat
from air65.tracks.circuit import Circuits
from air65.tracks.course import Tracks
from air65.vision.camera import Lens, View
from air65.vision.detector import SURE, Found
from air65.vision.pipework import find_joints, of_circuits
from air65.vision.render import Corners, find_corners

PLACE, TILT, SPEED, RATE = slice(0, 3), slice(3, 6), slice(6, 9), slice(9, 12)
STEPS = (0.005, 0.005, 0.05, 0.05)  # to find slopes with: m, rad, m/s, rad/s
ANSWER_PX = 1.0  # typical error of an answer
STRANGE_PX = 3.0  # an answer this far off counts for half
PUSH_MPS2, TWIST_RPS2 = 25.0, 250.0  # how hard a drone typically speeds up and turns
BEGIN = (0.05, 0.05, 0.5, 1.0)  # typical errors of the first place, in the units of STEPS

FLOOR_M = 0.25  # between the places on the floor that are tried, when it isn't said where it stands
FLOOR_DEG = 10.0
TRIED = 200_000  # places all over the room, once it is in the air
LEANS_DEG = 15.0  # typically, in those
LOOKS = 40  # of all these places, the best ones that are looked at closely
NEEDS, NEEDS_SHARE = 5, 0.6  # answers that have to fit a place, and which share of all of them
CLEAR_PX = 3.6  # what looks this large should be found
ABSENT = 0.5  # what such a thing takes away that wasn't
CLEARLY = 1.0  # so many more answers have to fit it than fit any other place
LOST_S = 0.3  # if fewer than half of the answers fit for this long, it is lost
LOST_M = 0.3  # and if it can't tell any better than this where it is
AGAIN_S = 0.1  # until the next picture is tried
SHORTEST_S, FITTING = 0.7, 0.7  # a stretch shorter than this, or with fewer that fit, may be wrong
THERE = 0.7  # and which share of what it should see clearly the detector has to have found
LATELY_S = 0.4  # and where so few fitted for this long, it may have been wrong all that while
WIDER = 100.0  # how much less is known, squared, where a stretch begins, as it may be flying there

CALIBRATED_ON = 400  # pictures
LENS_OFF = {"diagonal_deg": 6.0, "bend": 0.05, "middle_x": 4.0, "middle_y": 4.0}
MARK_OFF_M = 0.01


@dataclass(frozen=True)
class Scenery:
    """The joints of one circuit's pipes, or the corners of one track's gates."""

    what: Circuits | Tracks
    points: Tensor  # (k, 3)

    @classmethod
    def of(cls, course: Circuits | Tracks) -> "Scenery":
        if isinstance(course, Circuits):
            return cls(course, course.joints[0])
        return cls(course, course.corners()[0].flatten(0, 1))

    def find(self, view: View, lens: Lens) -> Corners:
        """Where they are in b pictures, and which of them nothing hides."""
        same = torch.zeros(len(view.position), dtype=torch.long)
        if isinstance(self.what, Tracks):
            return find_corners(None, self.what.pick(same), view, lens)
        random = torch.Generator().manual_seed(0)  # only for the colours, which don't matter here
        work = replace(of_circuits(self.what, random), joints=self.points[None])
        return find_joints(None, work.pick(same), view, lens)


@dataclass(frozen=True)
class Poses:
    """Where the camera was in b pictures, as in View, in double precision."""

    position: Tensor
    attitude: Tensor
    velocity: Tensor
    rate: Tensor

    def __getitem__(self, some: Tensor | slice | list[int]) -> "Poses":
        return Poses(*(getattr(self, f.name)[some] for f in fields(self)))

    def moved(self, by: Tensor) -> "Poses":
        """`by` (b, 12) holds steps along north, east and down, turns about the drone's own axes,
        and changes of speed and rate."""
        return Poses(
            self.position + by[:, PLACE],
            quat.integrate(self.attitude, by[:, TILT], 1.0),
            self.velocity + by[:, SPEED],
            self.rate + by[:, RATE],
        )

    def beyond(self, other: "Poses") -> Tensor:
        """The step from `other` to here."""
        back = other.attitude * other.attitude.new_tensor([1, -1, -1, -1])
        turn = quat.multiply(back, self.attitude)
        turn = turn * torch.where(turn[:, :1] < 0, -1.0, 1.0)
        size = turn[:, 1:].norm(dim=-1, keepdim=True)
        angle = 2 * torch.atan2(size, turn[:, :1]) / size.clamp(min=1e-12)
        return torch.cat(
            (
                self.position - other.position,
                turn[:, 1:] * torch.where(size > 1e-12, angle, 2.0),
                self.velocity - other.velocity,
                self.rate - other.rate,
            ),
            -1,
        )

    def after(self, dt: float) -> "Poses":
        turned = quat.integrate(self.attitude, self.rate, dt)
        return replace(self, position=self.position + dt * self.velocity, attitude=turned)

    def view(self, readout_s: float) -> View:
        own = (getattr(self, f.name).float() for f in fields(self))
        return View(*own, torch.full((len(self.position),), readout_s))


def joined(poses: Sequence[Poses]) -> Poses:
    return Poses(*(torch.cat([getattr(p, f.name) for p in poses]) for f in fields(Poses)))


def slopes(poses: Poses, points: Tensor, lens: Lens, readout_s: float) -> tuple[Tensor, Tensor]:
    """Where points (k, 3) are in the pictures (b, k, 2), and how they move there with each part of
    a step (b, k, 2, 12)."""
    b, k = len(poses.position), len(points)
    steps = torch.tensor(STEPS).double().repeat_interleave(3)
    ways = torch.cat((torch.zeros(1, 12).double(), torch.diag(steps), -torch.diag(steps)))
    every = poses[torch.arange(b).repeat_interleave(25)].moved(ways.repeat(b, 1))
    spots = every.view(readout_s).find(points.expand(25 * b, -1, -1), lens)[0].double()
    spots = spots.view(b, 25, k, 2)
    return spots[:, 0], ((spots[:, 1:13] - spots[:, 13:]) / (2 * steps[:, None, None])).movedim(
        1, -1
    )


def paired(found: Found, corners: Corners, spots: Tensor, spread: Tensor) -> tuple[Tensor, Tensor]:
    """Which answer belongs to each point (b, k), and whether one does."""
    own = corners.middle[:, :, None].expand_as(corners.spot).flatten(1, 2)
    each = corners.spot.shape[2]
    middle = found.spot if each == 1 else found.middle  # a joint has no other middle
    seen = replace(found, middle=middle)
    own = spots if each == 1 else own
    return Filter.pair(seen, spots.float(), own, corners.seen.flatten(1), spread.float())


def clear(corners: Corners) -> Tensor:
    """The things (b, k) that a detector should find."""
    each = corners.seen.shape[2]
    return corners.seen.flatten(1) & (corners.size > CLEAR_PX).repeat_interleave(each, -1)


@dataclass
class Trace:
    """A stretch of the video in which it never lost its way."""

    pictures: Tensor  # (t,), which ones
    poses: Poses  # (t,)
    cov: Tensor  # (t, 12, 12), of its errors
    which: Tensor  # (t, k), the answer that belongs to each point
    fits: Tensor  # (t, k), whether one does


@dataclass(frozen=True)
class Tracer:
    scenery: Scenery
    lens: Lens
    readout_s: float

    # One picture after another, as a Kalman filter for something that nobody steers.

    def _take_in(
        self, found: Found, before: Poses, cov: Tensor, near: Poses, spread_px: float | None = None
    ) -> tuple[Poses, Tensor, Tensor, Tensor]:
        """What is known after one picture. `near` is where the slopes are taken at first."""
        points, info = self.scenery.points, torch.linalg.inv(cov)
        there, after = near, cov
        for _ in range(3):
            spots, h = (x[0] for x in slopes(there, points, self.lens, self.readout_s))
            corners = self.scenery.find(there.view(self.readout_s), self.lens)
            doubt = torch.einsum("kpi,ij,kpj->k", h, after, h) / 2
            spread = (doubt + ANSWER_PX**2).sqrt()
            if spread_px is not None:
                spread = torch.full_like(spread, spread_px)
            which, fits = (x[0] for x in paired(found, corners, spots[None], spread[None]))
            off = found.spot[0].double()[which] - spots
            weight = fits / (1 + (off.norm(dim=-1) / STRANGE_PX).square()) / ANSWER_PX**2
            hw = h * weight[:, None, None]
            after = torch.linalg.inv(info + torch.einsum("kpi,kpj->ij", hw, h))
            off = off + torch.einsum("kpi,i->kp", h, there.beyond(before)[0])
            there = before.moved((after @ torch.einsum("kpi,kp->i", hw, off))[None])
        return there, after, which, fits

    def _along(self, poses: Poses, cov: Tensor, dt: float) -> tuple[Poses, Tensor, Tensor]:
        """What is known before the next picture, and how that depends on what was."""
        step = torch.eye(12).double()
        step[PLACE, SPEED] = step[TILT, RATE] = dt * torch.eye(3).double()
        turned = quat.integrate(torch.tensor([[1.0, 0, 0, 0]]).double(), poses.rate, dt)
        step[TILT, TILT] = quat.rotate_inverse(turned.expand(3, 4), torch.eye(3).double()).T
        noise = torch.zeros(12, 12).double()
        for size, a, b in ((PUSH_MPS2, PLACE, SPEED), (TWIST_RPS2, TILT, RATE)):
            shake = size**2 * torch.eye(3).double()
            noise[a, a], noise[b, b] = shake * dt**4 / 4, shake * dt**2
            noise[a, b] = noise[b, a] = shake * dt**3 / 2
        return poses.after(dt), step @ cov @ step.T + noise, step

    def _smooth(self, found: Found, times: Tensor, trace: Trace, begin: Tensor) -> Trace:
        """Goes through a stretch once more, forwards and then back. `trace` says where the slopes
        are taken, and is as good a guess as there is."""
        known, foreseen, kept = [], [], []
        poses, cov = trace.poses[:1], begin
        for i, picture in enumerate(trace.pictures.tolist()):
            if i:
                dt = (times[picture] - times[trace.pictures[i - 1]]).item()
                poses, cov, step = self._along(poses, cov, dt)
                foreseen.append((poses, cov, step))
            now = pick(found, [picture])
            poses, cov, which, fits = self._take_in(now, poses, cov, trace.poses[i : i + 1], 1.0)
            known.append((poses, cov))
            kept.append((which, fits))
        after = [known[-1]]
        for (poses, cov), (then, wide, step) in zip(known[-2::-1], foreseen[::-1], strict=True):
            back = cov @ torch.linalg.solve(wide, step).T
            by = (back @ after[-1][0].beyond(then)[0])[None]
            after.append((poses.moved(by), cov + back @ (after[-1][1] - wide) @ back.T))
        after.reverse()
        which, fits = (torch.stack(x) for x in zip(*kept, strict=True))
        all_poses = joined([p for p, _ in after])
        return Trace(trace.pictures, all_poses, torch.stack([c for _, c in after]), which, fits)

    # Finding out where it is from one picture.

    def _look_from(self, found: Found, places: Poses) -> Poses | None:
        """The one of these places from which it would see this, if there is only one."""
        spots = found.spot[0][found.sure[0] > SURE].float()
        if len(spots) < NEEDS:
            return None
        costs = []
        for some in torch.arange(len(places.position)).split(4096):
            there = self.scenery.points - places.position[some, None].float()
            ways = places.attitude[some, None].float().expand(-1, there.shape[1], -1)
            seen, inside = self.lens.pixels(quat.rotate_inverse(ways, there))
            seen = seen.masked_fill(~inside[..., None], 1e4)
            costs.append(torch.cdist(spots.expand(len(some), -1, -1), seen).amin(-1))
        order = torch.cat(costs).clamp(max=30.0).mean(-1).argsort()
        best: list[tuple[float, Poses]] = []
        wide = torch.diag(torch.tensor([0.3, 0.3, 0.01, 0.01]).double().repeat_interleave(3) ** 2)
        for i in order[:LOOKS].tolist():
            place = places[[i]]
            for spread in (8.0, 3.0, 1.0):
                place, _, _, fits = self._take_in(found, place, wide, place, spread)
            seen = self.scenery.find(place.view(self.readout_s), self.lens)
            absent = clear(seen)[0] & ~fits
            fitting = fits.sum().item() - ABSENT * absent.sum().item()
            if any((place.position - p.position).norm() < 0.1 and f >= fitting for f, p in best):
                continue
            best = [(f, p) for f, p in best if (place.position - p.position).norm() >= 0.1] + [
                (fitting, place)
            ]
        best.sort(key=lambda x: -x[0])
        fitting, place = best[0]
        if fitting < max(NEEDS, NEEDS_SHARE * len(spots)):
            return None
        if len(best) > 1 and best[1][0] > fitting - CLEARLY:
            return None
        return replace(place, velocity=0 * place.velocity, rate=0 * place.rate)

    def _on_the_floor(self, stands: Tensor | None) -> Poses:
        """Everywhere it may stand, or around (north, east, heading) if someone has said that."""
        if stands is None:
            most = self.scenery.points[self.scenery.points[:, 2] < 0.1].abs().amax(0) + 0.5
            north, east = (torch.arange(-x, x + FLOOR_M, FLOOR_M) for x in most[:2].tolist())
            turn = torch.arange(0.0, 360.0, FLOOR_DEG)
        else:
            near = torch.linspace(-0.4, 0.4, 7)
            north, east, turn = near + stands[0], near + stands[1], 40 * near + stands[2]
        spots = torch.cartesian_prod(north, east, turn).double()
        position = torch.cat((spots[:, :2], torch.zeros(len(spots), 1).double()), -1)
        still = torch.zeros_like(position)
        return Poses(position, quat.from_heading(torch.deg2rad(spots[:, 2])), still, still)

    def _anywhere(self) -> Poses:
        random = torch.Generator().manual_seed(0)
        points = self.scenery.points[self.scenery.points[:, 2].abs() < 10]  # spare ones are lower
        low, high = points.amin(0) - 0.5, points.amax(0) + 0.5
        high[2] = 0.0
        spots = low + (high - low) * torch.rand(TRIED, 3, generator=random)
        heading = 2 * math.pi * torch.rand(TRIED, generator=random).double()
        lean = math.radians(LEANS_DEG) * torch.randn(TRIED, 3, generator=random).double()
        still = torch.zeros(TRIED, 3).double()
        ways = quat.integrate(quat.from_heading(heading), lean, 1.0)
        return Poses(spots.double(), ways, still, still)

    # The whole of it.

    @torch.no_grad()
    def trace(self, times: Tensor, found: Found, stands: Tensor | None = None) -> list[Trace]:
        """Every stretch of the video in which it is clear where the camera was. `times` (t,) are
        in seconds. It has to begin on the floor."""
        begin = torch.diag(torch.tensor(BEGIN).double().repeat_interleave(3) ** 2)
        traces, places, anywhere, t = [], self._on_the_floor(stands), self._anywhere(), 0
        while t < len(times):
            now = pick(found, [t])
            place = self._look_from(now, places) or self._look_from(now, anywhere)
            if place is None:
                t = int(torch.searchsorted(times, times[t] + AGAIN_S))
                continue
            first = traces[-1].pictures[-1].item() + 1 if traces else 0
            after = self._follow(times, found, range(t, len(times)), place, begin)
            before = self._follow(times, found, range(t, first - 1, -1), place, begin)
            rows = before[:0:-1] + after
            columns = list(zip(*rows, strict=True))
            rough = Trace(
                torch.arange(len(rows)) + t - len(before) + 1,
                joined(columns[0]),
                *(torch.stack(x) for x in columns[1:]),
            )
            told = rough.fits.sum() / (found.sure[rough.pictures] > SURE).sum()
            expected = clear(self.scenery.find(rough.poses.view(self.readout_s), self.lens))
            there = (rough.fits & expected).sum() / expected.sum().clamp(min=1)
            took = times[rough.pictures[-1]] - times[rough.pictures[0]]
            if took < SHORTEST_S or told < FITTING or there < THERE:
                t = int(torch.searchsorted(times, times[t] + AGAIN_S))
                continue
            traces.append(self._smooth(found, times, rough, WIDER * begin))
            t, places = t + len(after), anywhere
        return traces

    def _follow(
        self, times: Tensor, found: Found, pictures: range, poses: Poses, cov: Tensor
    ) -> list[tuple[Poses, Tensor, Tensor, Tensor]]:
        """From one picture to the next, or back, until it is lost."""
        rows, counts, t = [], [], pictures[0]
        fitted = told = t
        for i in pictures:
            if i != t:
                dt = (times[i] - times[i - pictures.step]).item()
                poses, cov, _ = self._along(poses, cov, dt)
            now = pick(found, [i])
            poses, cov, which, fits = self._take_in(now, poses, cov, poses)
            rows.append((poses, cov, which, fits))
            answers, fitting = (now.sure > SURE).sum().item(), fits.sum().item()
            counts.append((times[i], answers, fitting))
            if fitting >= answers / 2:
                fitted = i
                told = i if fitting >= 3 else told
            doubt = cov[PLACE, PLACE].trace().sqrt()
            if abs(times[i] - times[fitted]) > LOST_S or doubt > LOST_M:
                break
            lately = [(a, f) for when, a, f in counts if abs(times[i] - when) < LATELY_S]
            if sum(f for _, f in lately) < FITTING * sum(a for a, _ in lately):
                told = min(told, i - pictures.step * len(lately), key=lambda x: abs(x - t))
                break
        return rows[: max(abs(told - t) + 1, 1)] if (told - t) * pictures.step >= 0 else rows[:1]


def pick(found: Found, some: list[int]) -> Found:
    return Found(found.spot[some], found.middle[some], found.sure[some])


def calibrated(tracer: Tracer, found: Found, traces: list[Trace]) -> Tracer:
    """The same with the lens, and the places of what it sees, where they fit all pictures best."""
    return fitted(tracer, found, traces, tracer, MARK_OFF_M)[0]


@torch.no_grad()
def fitted(
    tracer: Tracer, found: Found, traces: list[Trace], plan: Tracer, mark_off_m: float
) -> tuple[Tracer, Tensor]:
    """The tracer with the lens, and the places of what it sees, moved to where they fit all
    pictures best: each a little from where the plan has it, typically `mark_off_m`. Every picture's
    place may move for that as well. The camera's tilt can't be told from a video alone, as the
    drone may be tilted instead. Also how the errors that are left in the places go together,
    (3k, 3k), in square metres."""
    poses, which, fits = (
        joined([t.poses for t in traces]),
        torch.cat([t.which for t in traces]),
        torch.cat([t.fits for t in traces]),
    )
    pictures = torch.cat([t.pictures for t in traces])
    good = (fits.sum(-1) >= NEEDS).nonzero()[:, 0]
    some = good[torch.linspace(0, len(good) - 1, min(CALIBRATED_ON, len(good))).long()]
    poses, which, fits = poses[some], which[some], fits[some]
    seen = found.spot[pictures[some]].double()
    seen = seen.gather(1, which[..., None].expand(-1, -1, 2))
    points, lens, names = tracer.scenery.points, tracer.lens, list(LENS_OFF)
    k, m = len(points), len(names)
    size = m + 3 * k
    off_by = torch.tensor([*LENS_OFF.values(), *[mark_off_m] * (3 * k)]).double()
    lens_moved = torch.tensor([getattr(lens, n) - getattr(plan.lens, n) for n in names]).double()
    total = torch.cat((lens_moved, (points - plan.scenery.points).double().flatten()))
    left_over = torch.diag(off_by**2)
    for _ in range(6):
        spots, h = slopes(poses, points, lens, tracer.readout_s)
        by_lens = []
        for name, off in LENS_OFF.items():
            step = 0.02 * off
            ends = [
                poses.view(tracer.readout_s)
                .find(points.expand(len(some), -1, -1), replace(lens, **{name: value}))[0]
                .double()
                for value in (getattr(lens, name) + step, getattr(lens, name) - step)
            ]
            by_lens.append((ends[0] - ends[1]) / (2 * step))
        shared = torch.zeros(len(some), k, 2, size).double()
        shared[..., :m] = torch.stack(by_lens, -1)
        for j in range(k):  # a point that moves is like a camera that moves the other way
            shared[:, j, :, m + 3 * j : m + 3 * j + 3] = -h[:, j, :, PLACE]
        off = seen - spots
        weight = fits / (1 + (off.norm(dim=-1) / STRANGE_PX).square()) / ANSWER_PX**2
        own = h[..., :6]
        a = torch.einsum("bk,bkpi,bkpj->ij", weight, shared, shared) + torch.diag(off_by**-2)
        b = torch.einsum("bk,bkpi,bkpj->bij", weight, shared, own)
        c = torch.einsum("bk,bkpi,bkpj->bij", weight, own, own) + 1.0 * torch.eye(6).double()
        pull = torch.einsum("bk,bkpi,bkp->i", weight, shared, off) - total / off_by**2
        pull_own = torch.einsum("bk,bkpi,bkp->bi", weight, own, off)
        bc = torch.linalg.solve(c, b.transpose(1, 2)).transpose(1, 2)
        left_over = torch.linalg.inv(a - torch.einsum("bij,bkj->ik", bc, b))
        by = left_over @ (pull - torch.einsum("bij,bj->i", bc, pull_own))
        total = total + by
        left = pull_own - torch.einsum("bij,i->bj", b, by)
        turn = torch.linalg.solve(c, left[..., None])[..., 0]
        poses = poses.moved(torch.cat((turn, torch.zeros_like(turn)), -1))
        lens = replace(
            lens, **{n: getattr(lens, n) + d for n, d in zip(names, by[:m].tolist(), strict=True)}
        )
        points = points + by[m:].view(k, 3).float()
    better = replace(tracer, lens=lens, scenery=replace(tracer.scenery, points=points))
    return better, left_over[m:, m:]
