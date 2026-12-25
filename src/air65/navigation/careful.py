"""Careful flying along a known line, by what the filter believes. Nothing here is learned.

It takes off, hovers, flies slow laps and lands, for the first flights of a real drone. It also
takes over from a racing policy after the last lap among pipes: it slows down along the guide, flies
on to where the flight started, turns the way it faced there, and lands on that spot. Asked to land
at once, it only goes on until there is free air all the way to the floor.
"""

import copy
import math
from dataclasses import dataclass, replace

import torch
from torch import Tensor

from air65.physics.quat import rotate
from air65.pilots.pilot import steer
from air65.pilots.policy import to_action
from air65.tracks.circuit import Circuits, nearest_on
from air65.tracks.circuit_race import apart
from air65.tracks.course import FAR_BELOW_M, Tracks
from air65.vision.camera import Lens

from .estimator import Filter
from .foresee import foresee
from .landing import GAINS, PAST_M  # it steers and touches down as a landing after a race does

SLOW_MPS = 1.3
SPEED_UP_MPS2, STOP_MPS2 = 0.8, 1.2
ASIDE_MPS2 = 5.0  # in a bend
BRAKE_MPS2 = 8.0  # from racing speed
SINK_MPS = 0.3
RISE_S, SETTLE_S = 1.5, 0.6
HOME_S = 1.5  # to settle over the spot where it started, and to turn there
NEAR_M = 1.0  # how far from where it should be on its line it looks for the nearest place
JUMP_S, JUMP_MPS2 = 0.15, 4.0  # so that a drone weaker than it thinks doesn't touch the floor again
FREE_M = 0.25  # from the drone's middle to the nearest pipe, all the way down
PASS_M, MOVES = 0.3, 200  # how near its line passes a pipe, and steps to move it so far away
GATE_FREE_M = 0.6  # and to the middle of a gate, seen from above
CALM = 4.0  # 1/s: how quickly it gets onto its line
# After a race it may face away from the pipes, and half as quickly it saw none for over a second.
TURN_RPS = 5.0
POINTS = 512  # in a lap

# Which way it faces: wherever its camera sees most of what it knows its place by.
WAYS, STOPS = 24, 128  # to look, and places in a lap to choose at
SEES_M = (0.25, 3.0)  # how near and how far away those can be
TURNING = 0.3  # what turning by one of the WAYS costs, in things seen

# What it is doing.
WAITING, RISING, HOVERING, FLYING, SETTLING, SINKING, OFF = range(7)


@dataclass(frozen=True)
class Home:
    """Where each of n drones started and is to land."""

    along: Tensor  # (n,), how far round its line, m
    spot: Tensor  # (n, 3), on the floor
    facing: Tensor  # (n,), rad


@dataclass(frozen=True)
class Line:
    """A closed line for each of n drones, evenly spaced points on it, and what to do there."""

    points: Tensor  # (n, POINTS, 3)
    length: Tensor  # (n,), m
    free: Tensor  # (n, POINTS): nothing is between here and the floor, so it can land
    look: Tensor  # (n, STOPS): which way to face, rad
    pace: Tensor  # (n, POINTS): the most it should do there, m/s
    home: Home | None = None  # none among gates: there it lands wherever there is free air

    @classmethod
    def through(cls, course: Tracks | Circuits, lens: Lens) -> "Line":
        if isinstance(course, Circuits):
            points = _clear_of(course.guide, course.pipes)
            floor = points * points.new_tensor([1.0, 1.0, 0.0])
            start, end = course.pipes[:, None, :, 0], course.pipes[:, None, :, 1]
            free = apart(points[:, :, None], floor[:, :, None], start, end).amin(-1) > FREE_M
            length = (points.roll(-1, 1) - points).norm(dim=-1).sum(1)
            views = best_views(points, course.joints, lens)
            line = cls(points, length, free, views, _slow_enough(points, length))
            over = torch.cat((course.start[:, :2], course.guide[:, 0, 2:]), -1)
            return replace(line, home=Home(line.nearest(over), course.start, course.facing))
        fine = 4 * POINTS
        share = torch.arange(fine + 1, device=course.count.device) / fine
        there, _, _ = course.line(share * course.count[:, None])
        along = (there[:, 1:] - there[:, :-1]).norm(dim=-1).cumsum(1)
        along = torch.cat((torch.zeros_like(along[:, :1]), along), 1)
        points = _evenly(there, along)
        gates = course.middles[:, None, :, :2]
        used = torch.arange(gates.shape[2], device=share.device) < course.count[:, None, None]
        near = (points[:, :, None, :2] - gates).norm(dim=-1).masked_fill(~used, math.inf)
        used = torch.arange(gates.shape[2], device=share.device) < course.count[:, None]
        corners = course.corners().masked_fill(~used[..., None, None], FAR_BELOW_M).flatten(1, 2)
        free, length = near.amin(-1) > GATE_FREE_M, along[:, -1]
        views = best_views(points, corners, lens)
        return cls(points, length, free, views, _slow_enough(points, length))

    def at(self, along: Tensor) -> Tensor:
        """The place (n, 3) this many metres round it."""
        place = along / self.length * POINTS
        whole = torch.floor(place)
        first = whole.long() % POINTS
        rows = torch.arange(len(first), device=first.device)
        start, end = self.points[rows, first], self.points[rows, (first + 1) % POINTS]
        return start + (end - start) * (place - whole)[:, None]

    def motion(self, along: Tensor) -> tuple[Tensor, Tensor, Tensor]:
        """The place, the way on (length 1), and how that changes for each metre."""
        h = 0.06
        before, here, after = (self.at(along + d) for d in (-h, 0.0, h))
        way = after - before
        way = way / way.norm(dim=-1, keepdim=True).clamp(min=1e-6)
        return here, way, (after - 2 * here + before) / h**2

    def nearest(self, place: Tensor, flat: bool = False, near: Tensor | None = None) -> Tensor:
        """How far round it the nearest point is, seen from above if `flat`. With `near`, only what
        is within NEAR_M of being that far round it counts."""
        axes = place.new_tensor([1.0, 1.0, 0.0 if flat else 1.0])
        off = ((self.points - place[:, None]) * axes).square().sum(-1)
        if near is not None:
            each = torch.arange(POINTS, device=off.device) / POINTS * self.length[:, None]
            gap = self.shorter(each - near[:, None]).abs()
            off = off.masked_fill(gap > NEAR_M, math.inf)
        return off.argmin(-1) / POINTS * self.length

    def shorter(self, along: Tensor) -> Tensor:
        """This many metres round it, or backwards if that is the shorter way."""
        length = self.length.view(-1, *[1] * (along.dim() - 1))
        return torch.remainder(along + length / 2, length) - length / 2

    def pace_at(self, along: Tensor) -> Tensor:
        return self.pace.gather(1, (along / self.length * POINTS).long()[:, None] % POINTS)[:, 0]

    def facing(self, along: Tensor) -> Tensor:
        stop = (along / self.length * STOPS).round().long() % STOPS
        return self.look.gather(1, stop[:, None])[:, 0]

    def landing_after(self, along: Tensor) -> Tensor:
        """The first place at or beyond this one that it can land from."""
        step = self.length / POINTS
        first = torch.ceil(along / step - 1e-3)
        slots = torch.arange(POINTS, device=along.device)
        free = self.free.gather(1, (first.long()[:, None] + slots) % POINTS)
        return (first + free.int().argmax(1)) * step


def _clear_of(points: Tensor, pipes: Tensor) -> Tensor:
    """A closed line (n, k, 3) moved a little, to pass no nearer to a pipe than PASS_M if it can."""
    start, end = pipes[:, None, :, 0], pipes[:, None, :, 1]
    for _ in range(MOVES):
        near, _ = nearest_on(points[:, :, None], start, end)
        away = points[:, :, None] - near
        gap = away.norm(dim=-1, keepdim=True).clamp(min=1e-6)
        push = (away / gap * (PASS_M - gap).clamp(min=0.0)).sum(2)
        points = points + 0.5 * push
        points = points + 0.25 * (points.roll(1, 1) - 2 * points + points.roll(-1, 1))
    along = torch.cat((points, points[:, :1]), 1).diff(dim=1).norm(dim=-1).cumsum(1)
    along = torch.cat((torch.zeros_like(along[:, :1]), along), 1)
    return _evenly(torch.cat((points, points[:, :1]), 1), along)


def _evenly(there: Tensor, along: Tensor) -> Tensor:
    """POINTS evenly spaced ones on an open line (n, k, 3), given how far along it each is."""
    want = torch.arange(POINTS).to(along) / POINTS * along[:, -1:]
    i = torch.searchsorted(along, want, right=True).clamp(1, along.shape[1] - 1)
    before, after = along.gather(1, i - 1), along.gather(1, i)
    share = ((want - before) / (after - before).clamp(min=1e-9))[..., None]
    start, end = (there.gather(1, at[..., None].expand(-1, -1, 3)) for at in (i - 1, i))
    return start + (end - start) * share


def _slow_enough(points: Tensor, length: Tensor) -> Tensor:
    """The pace for each point of a closed line, slow enough for this bend and the next."""
    step, k = length[:, None] / POINTS, 3  # over a few points, as they aren't quite smooth
    bend = (points.roll(k, 1) - 2 * points + points.roll(-k, 1)).norm(dim=-1) / (k * step) ** 2
    square = (ASIDE_MPS2 / bend.clamp(min=1e-3)).clamp(max=SLOW_MPS**2)
    for _ in range(POINTS):  # slowing down begins early enough
        square = torch.minimum(square, square.roll(-1, 1) + 2 * STOP_MPS2 * step)
    return square.sqrt()


def best_views(points: Tensor, marks: Tensor, lens: Lens) -> Tensor:
    """Which way a level drone should face all round a closed line (n, POINTS, 3) to see most of the
    `marks` (n, k, 3) without turning too quickly: (n, STOPS), rad."""
    n = len(points)
    there = marks[:, None] - points[:, :: POINTS // STOPS, None]  # (n, STOPS, k, 3)
    near = there.norm(dim=-1)
    near = (near > SEES_M[0]) & (near < SEES_M[1])
    ways = torch.arange(WAYS).to(points) * 2 * math.pi / WAYS
    seen = []
    for way in ways:
        c, s = torch.cos(way), torch.sin(way)
        north, east, down = there.unbind(-1)
        body = torch.stack((c * north + s * east, c * east - s * north, down), -1)
        inside = lens.pixels(body.flatten(0, 1))[1].view(n, STOPS, -1)
        seen.append((inside & near).sum(-1).to(points).sqrt())  # the first few matter most
    seen = torch.stack(seen, -1)  # (n, STOPS, WAYS)

    # The best way round for each way to end up: by one of WAYS at most from stop to stop. It is the
    # second of three rounds, where neither the beginning nor the end matters any more, so that it
    # ends the way it begins.
    total, came = torch.zeros(n, WAYS).to(points), []
    for stop in range(3 * STOPS):
        options = torch.stack(
            (total.roll(1, -1) - TURNING, total, total.roll(-1, -1) - TURNING), -1
        )
        best = options.max(-1)
        total = best.values + seen[:, stop % STOPS]
        came.append(best.indices - 1)  # -1, 0 or 1: from which side
    way = total.argmax(-1)
    chosen = []
    for stop in reversed(range(3 * STOPS)):
        chosen.append(way)
        way = (way + came[stop].gather(1, way[:, None])[:, 0]) % WAYS
    return ways[torch.stack(chosen[::-1][STOPS : 2 * STOPS], 1)]


def _alike(one: object, other: object) -> bool:
    """Whether two courses, two lenses, or two pairs of them hold the same numbers."""
    if isinstance(one, Tensor) and isinstance(other, Tensor):
        return one.device == other.device and one.dtype == other.dtype and torch.equal(one, other)
    if type(one) is not type(other):
        return False
    if isinstance(one, tuple) and isinstance(other, tuple):
        return len(one) == len(other) and all(map(_alike, one, other))
    if isinstance(one, Tracks | Circuits | Lens):
        return all(map(_alike, vars(one).values(), vars(other).values()))
    return one == other


class Careful:
    """Stands where Lander does, for circuits. It can also do the whole of a slow flight."""

    def __init__(self, n: int, like: Tensor) -> None:
        def zeros(*shape: int, dtype: torch.dtype = like.dtype) -> Tensor:
            return torch.zeros(n, *shape, device=like.device, dtype=dtype)

        self.phase = zeros(dtype=torch.long)
        self.time = zeros()  # s in this phase
        self.hover_s = zeros()
        self.along, self.goal, self.pace = zeros(), zeros(), zeros()  # m, m, m/s
        self.on_line = zeros(dtype=torch.bool)  # else it only rises and comes down
        self.spot = zeros(3)  # where it hovers, or stands
        self.high = zeros()  # how high it rises, m
        self.off_by, self.off_pace = zeros(3), zeros(3)  # from where it is to be, when that changed
        self.homing = zeros(dtype=torch.bool)  # whether it is to land where it started
        self.facing = zeros()
        self.down = zeros(dtype=torch.bool)  # whether this flies the drone, and no policy
        self.off = zeros(dtype=torch.bool)  # has landed and stopped its motors
        self._line: Line | None = None
        self._planned_for: tuple[Tracks | Circuits, Lens] | None = None

    def plan(self, course: Tracks | Circuits, lens: Lens) -> Line:
        """The line round `course`, for a camera with this lens.

        Working it out takes a tenth of a second among pipes, and a real drone's sticks can't wait
        that long. So it is kept, and worked out again only for a course or a lens with other
        numbers. Ask for it before a flight, and no take-off or landing in it has to wait.
        """
        if self._line is None or not _alike(self._planned_for, (course, lens)):
            self._line = Line.through(course, lens)
            self._planned_for = copy.deepcopy((course, lens))  # they may change where they are
        return self._line

    @property
    def line(self) -> Line:
        """The line it flies along. A take-off or a landing plans one, if none is planned yet."""
        if self._line is None:
            raise ValueError("no line is planned yet: plan(), take_off() or begin() does that")
        return self._line

    def forget(self, mask: Tensor) -> None:
        self.down, self.off = self.down & ~mask, self.off & ~mask
        self.phase = self.phase.masked_fill(mask, WAITING)

    def _put(self, new: Tensor, **values: Tensor | float) -> None:
        for name, value in values.items():
            old = getattr(self, name)
            mask = new.view(-1, *[1] * (old.dim() - 1))
            put = torch.as_tensor(value, dtype=old.dtype, device=old.device)
            setattr(self, name, torch.where(mask, put, old))

    def _heading(self, f: Filter) -> Tensor:
        ahead = rotate(f.attitude, torch.tensor([1.0, 0.0, 0.0]).to(f.position).expand(f.n, 3))
        return torch.atan2(ahead[:, 1], ahead[:, 0])

    def take_off(
        self, new: Tensor, f: Filter, course: Tracks | Circuits, laps: int, hover_s: float
    ) -> None:
        """Has the drones in `new`, which stand on the floor, rise and hover. Then they fly this
        many slow laps and land, or land at once."""
        line = self.plan(course, f.lens)
        start = line.nearest(f.position, flat=True)
        spot = f.position * f.position.new_tensor([1.0, 1.0, 0.0])
        goal = line.landing_after(start + laps * line.length)
        if line.home:
            goal = start + laps * line.length + line.shorter(line.home.along - start)
        self._put(
            new,
            phase=RISING,
            time=0.0,
            hover_s=hover_s,
            along=start,
            goal=goal,
            pace=0.0,
            on_line=laps > 0,
            homing=line.home is not None,
            spot=spot,
            high=-line.at(start)[:, 2],
            facing=self._heading(f),
            down=True,
        )

    def begin(
        self, new: Tensor, f: Filter, course: Tracks | Circuits, near: Tensor | None = None
    ) -> None:
        """Has the drones in `new`, which are racing, slow down and land: as soon as they can, or
        where they started if it is told how far round the guide they are, `near`."""
        line = self.plan(course, f.lens)
        if near is not None and isinstance(course, Circuits):
            near = near / course.lap_m * line.length
        along = line.nearest(f.position, near=near)
        here, way, _ = line.motion(along)
        pace = (f.velocity * way).sum(-1).clamp(min=0.3)
        needs = (pace**2 - SLOW_MPS**2).clamp(min=0.0) / (2 * BRAKE_MPS2)
        needs = needs + SLOW_MPS**2 / (2 * STOP_MPS2) + 0.2
        off_by = f.position - here
        homing = near is not None and line.home is not None
        goal = line.landing_after(along + needs)
        if homing and line.home:
            goal = along + needs + torch.remainder(line.home.along - along - needs, line.length)
        self._put(
            new,
            phase=FLYING,
            time=0.0,
            along=along,
            goal=goal,
            homing=homing,
            pace=pace,
            on_line=True,
            off_by=off_by,
            off_pace=f.velocity - way * pace[:, None] + CALM * off_by,
            facing=self._heading(f),
            down=True,
        )

    def action(self, f: Filter, sent: Tensor, expected: float) -> Tensor:
        """What to send now. `sent` and `expected` are as in foresee(). Call once per frame."""
        dt = f.model.stick_dt
        self.time = self.time + dt
        flying = self.phase == FLYING

        # Along the line: slower if it is too fast, and to a stop at the goal.
        left = (self.goal - self.along).clamp(min=0.0)
        most = torch.minimum(self.pace + SPEED_UP_MPS2 * dt, (2 * STOP_MPS2 * left).sqrt())
        slower = torch.where(self.pace > SLOW_MPS, self.pace - BRAKE_MPS2 * dt, 0.0)
        pace = torch.maximum(torch.minimum(most, self.line.pace_at(self.along)), slower)
        speeding = (pace - self.pace) / dt
        self.pace = torch.where(flying, pace, self.pace)
        self.along = self.along + self.pace * dt * flying
        here, way, bend = self.line.motion(self.along)
        # And onto it, from wherever it was when it began.
        fade = torch.exp(-CALM * self.time)[:, None]
        ramp = self.off_pace * self.time[:, None]
        aside = (self.off_by + ramp) * fade
        aside_pace = (self.off_pace - CALM * (self.off_by + ramp)) * fade
        aside_accel = (CALM**2 * (self.off_by + ramp) - 2 * CALM * self.off_pace) * fade
        flat_out = self.pace[:, None]

        # On the spot.
        rise = (self.time / RISE_S).clamp(max=1.0)
        rising, sinking = self.phase == RISING, self.phase == SINKING
        up = self.high * rise * (2 - rise)
        climb = self.high * 2 * (1 - rise) / RISE_S
        height = torch.where(rising, -up, self.spot[:, 2] + SINK_MPS * self.time * sinking)
        vertical = torch.where(rising, -climb, SINK_MPS * sinking)
        zero = torch.zeros_like(height)

        def pick(on_line: Tensor, on_spot: Tensor) -> Tensor:
            return torch.where(flying[:, None], on_line, on_spot)

        over = (self.homing & (self.phase == SETTLING))[:, None]  # to the spot from the line
        aside, aside_pace, aside_accel = (
            torch.where(flying[:, None] | over, x, 0.0) for x in (aside, aside_pace, aside_accel)
        )
        still = torch.stack((zero, zero, vertical), -1)
        position = pick(here, torch.cat((self.spot[:, :2], height[:, None]), -1)) + aside
        velocity = pick(way * flat_out, still) + aside_pace
        accel = bend * flat_out**2 + way * speeding[:, None]
        jump = torch.where(rising & (self.time < JUMP_S), -JUMP_MPS2, 0.0)
        accel = pick(accel, torch.stack((zero, zero, jump), -1)) + aside_accel

        look = self.line.facing(self.along)
        if self.line.home:
            landing = self.homing & ((self.phase == SETTLING) | (self.phase == SINKING))
            look = torch.where(landing, self.line.home.facing, look)
        off = look - self.facing
        off = torch.remainder(off + math.pi, 2 * math.pi) - math.pi
        yaw_rate = (4.0 * off).clamp(-TURN_RPS, TURN_RPS)
        self.facing = self.facing + yaw_rate * dt
        ahead = torch.stack((self.facing.cos(), self.facing.sin(), zero), -1)
        then = foresee(f, sent, expected)
        sticks = steer(f.model, then, position, velocity, accel, ahead, yaw_rate, GAINS)
        self._go_on(position, height)
        cut = torch.zeros_like(sticks)
        return to_action(torch.where(self.off[:, None], cut, sticks))

    def _go_on(self, position: Tensor, height: Tensor) -> None:
        """To the next phase, once this one is over."""
        was, time = self.phase, self.time
        hover = (was == RISING) & (time >= RISE_S)
        leave = (was == HOVERING) & (time >= self.hover_s) & self.on_line
        there = (was == FLYING) & (self.goal - self.along < 0.02)
        sink = (was == HOVERING) & (time >= self.hover_s) & ~self.on_line
        settled = time >= torch.where(self.homing, HOME_S, SETTLE_S)
        sink = sink | ((was == SETTLING) & settled)
        stop = (was == SINKING) & (height > PAST_M)

        self._put(hover | there, spot=position)
        if self.line.home:
            over = torch.cat((self.line.home.spot[:, :2], position[:, 2:]), -1)
            off_by = position - over
            home = there & self.homing
            self._put(home, spot=over, off_by=off_by, off_pace=CALM * off_by)
        here, _, _ = self.line.motion(self.along)
        off_by = self.spot - here
        self._put(leave, off_by=off_by, off_pace=CALM * off_by)
        for now, then in (
            (hover, HOVERING), (leave, FLYING), (there, SETTLING), (sink, SINKING), (stop, OFF)
        ):  # fmt: skip
            self._put(now, phase=then, time=0.0)
        self.off = self.off | stop
