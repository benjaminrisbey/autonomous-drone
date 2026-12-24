"""The slow first lap round a track nobody told it about. Nothing here is learned.

The drone takes off, looks once all the way round, and then flies slowly through one gate after the
other until it is back at the first. The filter puts the gates it sees on a map. Which gate comes
next, and which way to go through it, is whatever makes the easiest path on from here.
"""

import math

import torch
from torch import Tensor

from air65.pilots.pilot import steer
from air65.pilots.policy import to_action
from air65.tracks.course import FAR_BELOW_M, Motion, Room, Tracks, curve, follow

from .estimator import Filter
from .landing import soon

GATES = 8  # room for this many on a map
HEIGHT_M, RISE_S, LOOK_S = 1.1, 1.5, 6.0
SLOW_MPS, SPEED_UP_MPS2 = 1.2, 1.0
GAINS = (10.0, 6.0, 12.0)
WALLS_M, LOOP_MPS = 0.6, 1.2  # or a loop round the whole room, this far from its walls
BEND_COSTS = 1.0  # how much longer a path may be to save it a bend of 1 m radius
LOOK_AHEAD_M, TURN_RPS = 0.7, 2.5
CHANGE_MIND = 0.3  # share of the way to the next gate during which it may still pick another
STOP_M = 0.7
ROUNDS = 3  # slow laps at most
SLOW_LAP_PATIENCE_S = 30.0  # looking round and flying slowly take longer than racing
LOOP_PATIENCE_S = 60.0  # and a loop round the room longer still
HAND_OVER = 0.2  # and how far beyond the first gate the fast laps begin


def _level(heading: Tensor) -> Tensor:
    return torch.stack((heading.cos(), heading.sin(), torch.zeros_like(heading)), -1)


def next_gate(
    place: Tensor, way: Tensor, middles: Tensor, headings: Tensor, allowed: Tensor
) -> tuple[Tensor, Tensor, Tensor]:
    """The gate (n,) that is easiest to fly to from `place` in direction `way`, 1 or -1 for which
    way through, and whether there is one."""
    n, g = headings.shape
    both = torch.cat((_level(headings), -_level(headings)), 1)  # (n, 2 * g, 3)
    goal = middles.repeat(1, 2, 1)
    u = torch.linspace(0, 1, 25).to(place).expand(n, 2 * g, -1)
    _, first, second = curve(
        *(x[:, :, None] for x in (place[:, None], way[:, None], goal, both)), u
    )
    pace = first.norm(dim=-1).clamp(min=1e-3)
    bend = (torch.linalg.cross(first, second).norm(dim=-1) / pace**3).clamp(max=20.0)
    cost = (pace * (1 + BEND_COSTS * bend**2)).mean(-1)
    best = cost.masked_fill(~allowed.repeat(1, 2), torch.inf).argmin(-1)
    return best % g, torch.where(best < g, 1.0, -1.0), allowed.any(-1)


def _eased(t: Tensor, whole: float, ramp: float = 1.0) -> Tensor:
    """From 0 to 1 in `whole` seconds, at an even pace but for speeding up and slowing down."""
    t = t.clamp(0, whole)
    pace = 1 / (whole - ramp)
    first, last = 0.5 * pace * t**2 / ramp, 1 - 0.5 * pace * (whole - t) ** 2 / ramp
    middle = pace * (t - 0.5 * ramp)
    return torch.where(t < ramp, first, torch.where(t > whole - ramp, last, middle))


def _loop_s(room: Room) -> float:
    """How long a loop round the room takes, about."""
    a, b = room.length_m / 2 - WALLS_M, room.width_m / 2 - WALLS_M
    return math.pi * (a + b) * 1.1 / LOOP_MPS


def _loop_at(t: Tensor, home: Tensor, way: Tensor, room: Room) -> Tensor:
    """Where it is t seconds into its loop round the room, whose middle is 0. From `home` it moves
    out to the ellipse just inside the walls, and stays there: coming back in would take it across
    the track. It goes round the way that it faced on the floor."""
    turn = _eased(t, _loop_s(room))
    sign = torch.sign(home[:, 0] * way[:, 1] - home[:, 1] * way[:, 0])
    axes = home.new_tensor([room.length_m / 2 - WALLS_M, room.width_m / 2 - WALLS_M])
    flat = home[:, :2] / axes
    angle = torch.atan2(flat[:, 1], flat[:, 0]) + sign * 2 * math.pi * turn
    out = (turn / 0.12).clamp(max=1.0)
    out = out * out * (3 - 2 * out)
    k = flat.norm(dim=-1) * (1 - out) + out
    at = axes * torch.stack((angle.cos(), angle.sin()), -1) * k[:, None]
    return torch.cat((at, home[:, 2:]), -1)


class Explorer:
    """With `loop` it doesn't look round on the spot, but on a loop just inside the walls. For that
    it has to be told how large the room is and where in it it stands."""

    def __init__(self, n: int, like: Tensor, loop: bool = False) -> None:
        self.loop = loop

        def zeros(*shape: int, dtype: torch.dtype = like.dtype) -> Tensor:
            return torch.zeros(n, *shape, device=like.device, dtype=dtype)

        self.time, self.u, self.pace, self.sign = (zeros() for _ in range(4))
        self.start, self.way = zeros(3), zeros(3)  # where this stretch of path began
        self.facing = zeros()
        self.now, self.heading_for = zeros(3), zeros(3)  # where it is on its path, and which way
        self.past = zeros()  # m beyond the last gate, when it has none to go to
        self.target = zeros(dtype=torch.long) - 1
        self.tour = zeros(GATES, dtype=torch.long)
        self.signs = zeros(GATES)
        self.count = zeros(dtype=torch.long)  # gates flown through
        self.rounds = zeros(dtype=torch.long)
        self.checked = zeros(dtype=torch.long)
        self.doubtful = zeros(dtype=torch.bool)
        self.closed, self.done = zeros(dtype=torch.bool), zeros(dtype=torch.bool)
        if like.is_cuda:
            self.action = torch.compile(self.action)

    def begin(self, new: Tensor, position: Tensor, heading: Tensor) -> None:
        for name in ("time", "u", "pace", "count", "rounds", "past", "closed", "done"):
            old = getattr(self, name)
            setattr(self, name, torch.where(new, torch.zeros_like(old), old))
        self.target = self.target.masked_fill(new, -1)
        hover = torch.cat((position[:, :2], torch.full_like(position[:, 2:], -HEIGHT_M)), -1)
        self.start = torch.where(new[:, None], hover, self.start)
        self.way = torch.where(new[:, None], _level(heading), self.way)
        self.facing = torch.where(new, heading, self.facing)

    def been(self) -> Tensor:
        """Which gates on the map (n, GATES) it has flown through."""
        flown = torch.arange(GATES, device=self.tour.device) < self.count[:, None]
        return torch.zeros_like(self.signs).scatter_add(1, self.tour, flown.to(self.signs)) > 0

    def tracks(self, f: Filter) -> Tracks:
        """The map as a track: the gates in the order flown, facing the way flown."""
        used = torch.arange(GATES, device=self.tour.device) < self.count[:, None]
        far = f.middles.new_tensor([0.0, 0.0, FAR_BELOW_M])
        middles = f.middles.gather(1, self.tour[..., None].expand(-1, -1, 3))
        headings = f.headings.gather(1, self.tour) + torch.where(self.signs < 0, math.pi, 0.0)
        middles = torch.where(used[..., None], middles, far)
        return Tracks(f.room, middles, headings, self.count.clamp(min=1))

    def action(self, f: Filter, late_s: float) -> Tensor:
        """What to send now. Call once per radio frame."""
        dt, was = f.model.stick_dt, self.done
        kept = self.tour, self.signs, self.count
        self.time = self.time + dt
        if self.loop:
            self._end_loop(f)
        self._drop_lost_target(f)
        best, sign, some = self._look_for_next(f)
        self._change_target(f, best, sign, some)

        going = self.target >= 0
        faster = (self.pace + SPEED_UP_MPS2 * dt).clamp(max=SLOW_MPS)
        self.pace = torch.where(going, faster, 0.0)
        middle, through = self._goal(f)
        position, first, second = curve(self.start, self.way, middle, through, self.u)
        motion = follow(first, second, self.pace)
        self.now = torch.where(going[:, None], position, self.start)
        self.heading_for = torch.where(going[:, None], motion.along, self.way)
        sticks, position, velocity = self._fly(
            f, late_s, going, position, motion, self._turn_to(f, middle, through)
        )

        self.u = self.u + motion.turn * dt * going
        self._arrive(going, middle, through)
        self._finish_lap(position, velocity, was)
        # Once done, the map's order stays as it is.
        self.tour = torch.where(was[:, None], kept[0], self.tour)
        self.signs = torch.where(was[:, None], kept[1], self.signs)
        self.count = torch.where(was, kept[2], self.count)
        return to_action(sticks)

    def _look_s(self, f: Filter) -> float:
        return _loop_s(f.room) if self.loop else LOOK_S

    def _has_looked(self, f: Filter) -> Tensor:
        """Whether it has seen the room, and may go to a gate."""
        return self.time > RISE_S + self._look_s(f)

    def _end_loop(self, f: Filter) -> None:
        """Where its loop round the room ends, its path to the first gate begins."""
        look_s = self._look_s(f)
        just_now = self._has_looked(f) & (self.time - f.model.stick_dt <= RISE_S + look_s)
        end = _loop_at(torch.full_like(self.time, look_s), self.start, self.way, f.room)
        level = end * end.new_tensor([1.0, 1.0, 0.0])
        sign = torch.sign(level[:, 0] * self.way[:, 1] - level[:, 1] * self.way[:, 0])
        axes = level.new_tensor([f.room.length_m, f.room.width_m]) / 2 - WALLS_M
        along = torch.stack(
            (-level[:, 1] * axes[0] / axes[1], level[:, 0] * axes[1] / axes[0], 0 * sign), -1
        )
        along = along * sign[:, None] / along.norm(dim=-1, keepdim=True).clamp(min=1e-3)
        self.start = torch.where(just_now[:, None], end, self.start)
        self.way = torch.where(just_now[:, None], along, self.way)

    def _goal(self, f: Filter) -> tuple[Tensor, Tensor]:
        """The middle of the gate it is flying to, and the way through."""
        i = self.target.clamp(min=0)[:, None]
        turned = f.headings.gather(1, i)[:, 0] + torch.where(self.sign < 0, math.pi, 0.0)
        return f.middles.gather(1, i[..., None].expand(-1, -1, 3))[:, 0], _level(turned)

    def _drop_lost_target(self, f: Filter) -> None:
        """If the gate it was flying to is not there after all, it goes on from where it is."""
        target = self.target.clamp(min=0)[:, None]
        gone = (self.target >= 0) & ~f.known.gather(1, target)[:, 0]
        self.start = torch.where(gone[:, None], self.now, self.start)
        self.way = torch.where(gone[:, None], self.heading_for, self.way)
        self.target = self.target.masked_fill(gone, -1)
        self.u = self.u.masked_fill(gone, 0.0)

    def _look_for_next(self, f: Filter) -> tuple[Tensor, Tensor, Tensor]:
        """What next_gate() says from where this stretch of path began.

        Back at the first gate, it goes over its choices again instead, one each frame, with all it
        knows by then, and notes whether it would now choose otherwise."""
        slots = torch.arange(GATES, device=self.tour.device)
        # Not a gate it has been through, except the first to finish the lap.
        first_one = (slots == self.tour[:, :1]) & (self.count >= 3)[:, None]
        allowed = f.firm & (~self.been() | first_one)
        leg = self.checked % self.count.clamp(min=1)
        here = self.tour.gather(1, leg[:, None])
        faces = f.headings.gather(1, here)[:, 0]
        faces = faces + torch.where(self.signs.gather(1, leg[:, None])[:, 0] < 0, math.pi, 0.0)
        gate = f.middles.gather(1, here[..., None].expand(-1, -1, 3))[:, 0]
        best, sign, some = next_gate(
            torch.where(self.closed[:, None], gate, self.start),
            torch.where(self.closed[:, None], _level(faces), self.way),
            f.middles,
            f.headings,
            torch.where(self.closed[:, None], f.firm & (slots != here), allowed),
        )
        after = ((leg + 1) % self.count.clamp(min=1))[:, None]
        differs = best != self.tour.gather(1, after)[:, 0]
        differs = differs | (sign != self.signs.gather(1, after)[:, 0])
        differs = differs | (f.firm.sum(-1) > self.count)
        self.doubtful = self.closed & (self.doubtful | differs)
        self.checked = torch.where(self.closed, self.checked + 1, 0)
        return best, sign, some

    def _change_target(self, f: Filter, best: Tensor, sign: Tensor, some: Tensor) -> None:
        """Flies to gate `best` from now on, if it has none yet or it is early enough to change its
        mind, as new gates come into view."""
        having = self.target >= 0
        ready = self._has_looked(f)
        change = ready & some & ~self.closed & (~having | (self.u < CHANGE_MIND))
        change = change & ((best != self.target) | (sign != self.sign))
        # Without one to go to, it stopped a little past the last gate.
        stop = self.start + self.way * self.past[:, None]
        self.start = torch.where((change & ~having)[:, None], stop, self.start)
        self.past = torch.where(change, 0.0, self.past)
        now, first, _ = curve(self.start, self.way, *self._goal(f), self.u)
        moved = (change & having & (self.u > 0))[:, None]
        self.way = torch.where(moved, first / first.norm(dim=-1, keepdim=True), self.way)
        self.start = torch.where(moved, now, self.start)
        self.u = torch.where(change, 0.0, self.u)
        self.target = torch.where(change, best, self.target)
        self.sign = torch.where(change, sign, self.sign)

    def _turn_to(self, f: Filter, middle: Tensor, through: Tensor) -> Tensor:
        """How fast to turn, rad/s, to look at the gate it is flying to and not the way it moves:
        with no gate in view it soon loses track of where it is."""
        there = middle - f.position
        near = (there[:, :2].norm(dim=-1) < LOOK_AHEAD_M)[:, None]
        there = torch.where(near, through, there)
        at = torch.atan2(there[:, 1], there[:, 0])
        off = torch.remainder(at - self.facing + math.pi, 2 * math.pi) - math.pi
        return (4.0 * off).clamp(-TURN_RPS, TURN_RPS)

    def _fly(
        self,
        f: Filter,
        late_s: float,
        going: Tensor,
        position: Tensor,
        motion: Motion,
        yaw_rate: Tensor,
    ) -> tuple[Tensor, Tensor, Tensor]:
        """The sticks, and the place and velocity they aim for: along the path for drones that are
        `going` to a gate. The rest rise and look round on the spot until there is one."""
        dt = f.model.stick_dt
        rise = (self.time / RISE_S).clamp(max=1.0)
        climb = 2 * (1 - rise) / RISE_S * HEIGHT_M  # quickly off the floor, where it could trip
        rise = rise * (2 - rise)
        waiting = ~going & (self.count > 0)
        self.past = torch.where(waiting, (self.past + SLOW_MPS * dt).clamp(max=STOP_M), self.past)
        spot = self.start + self.way * self.past[:, None]
        spot = torch.cat((spot[:, :2], spot[:, 2:] * rise[:, None]), -1)
        spin = 2 * math.pi / LOOK_S
        here = going[:, None]
        up = torch.stack((torch.zeros_like(climb), torch.zeros_like(climb), -climb), -1)
        spin = spin * (self.time > RISE_S)
        slowing = torch.zeros_like(up)
        if self.loop:
            spot, up, slowing, spin = self._round_the_room(f, spot, up, spin)
        position = torch.where(here, position, spot)
        velocity = torch.where(here, motion.velocity, up)
        accel = torch.where(here, motion.accel, slowing)
        yaw_rate = torch.where(going, yaw_rate, spin)
        self.facing = self.facing + yaw_rate * dt
        along = _level(self.facing)
        sticks = steer(f.model, soon(f, late_s), position, velocity, accel, along, yaw_rate, GAINS)
        return sticks, position, velocity

    def _round_the_room(
        self, f: Filter, spot: Tensor, velocity: Tensor, spin: Tensor
    ) -> tuple[Tensor, Tensor, Tensor, Tensor]:
        """Where to be, how fast to move, speed up and turn: for drones on their loop round the
        room, facing its middle. The rest keep what they were given, and don't speed up."""
        looking = (self.time > RISE_S) & ~self._has_looked(f)
        t, h = self.time - RISE_S, 0.02
        p0, p1, p2 = (_loop_at(t + d, self.start, self.way, f.room) for d in (-h, 0.0, h))
        spot = torch.where(looking[:, None], p1, spot)
        velocity = torch.where(looking[:, None], (p2 - p0) / (2 * h), velocity)
        accel = torch.where(looking[:, None], (p2 - 2 * p1 + p0) / h**2, 0.0)
        there = torch.atan2(-spot[:, 1], -spot[:, 0])
        off = torch.remainder(there - self.facing + math.pi, 2 * math.pi) - math.pi
        spin = torch.where(looking, (3.0 * off).clamp(-TURN_RPS, TURN_RPS), spin)
        return spot, velocity, accel, spin

    def _arrive(self, going: Tensor, middle: Tensor, through: Tensor) -> None:
        """Through the gate: notes it and goes on to the next, or closes the lap at the first."""
        arrived = going & (self.u >= 1.0)
        home = arrived & (self.count >= 3) & (self.target == self.tour[:, 0])
        self.closed = self.closed | home
        add = arrived & ~home & (self.count < GATES)
        slots = torch.arange(GATES, device=self.tour.device)
        at = (slots == self.count[:, None]) & add[:, None]
        self.tour = torch.where(at, self.target[:, None], self.tour)
        self.signs = torch.where(at, self.sign[:, None], self.signs)
        self.count = self.count + add
        self.start = torch.where(arrived[:, None], middle, self.start)
        self.way = torch.where(arrived[:, None], through, self.way)
        self.u = torch.where(arrived, 0.0, self.u)
        self.target = torch.where(home, self.tour[:, 1], self.target)
        self.sign = torch.where(home, self.signs[:, 1], self.sign)
        self.target = torch.where(arrived & ~home, -1, self.target)

    def _finish_lap(self, position: Tensor, velocity: Tensor, was: Tensor) -> None:
        """Ends the slow laps a little past the first gate.

        If it would now choose otherwise, or knows of gates it never flew through, it picked its way
        before it had seen them all. Then it goes round once more, from the first gate."""
        ending = self.closed & (self.u > HAND_OVER)
        again = ending & self.doubtful & (self.rounds < ROUNDS - 1) & ~was
        self.done = self.done | (ending & ~again)
        self.rounds = self.rounds + again
        self.closed = self.closed & ~again
        self.count = torch.where(again, 1, self.count)
        self.target = torch.where(again, -1, self.target)
        self.start = torch.where(again[:, None], position, self.start)
        self.way = torch.where(again[:, None], velocity / SLOW_MPS, self.way)
