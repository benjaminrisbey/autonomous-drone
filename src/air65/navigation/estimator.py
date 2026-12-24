"""Works out how each drone is moving, from the gate corners in its pictures and the sticks sent.

An extended Kalman filter for n drones at once. Between pictures it flies the simulator's own model
of a typical Air65 with the sticks that were sent. Each picture then pulls that guess towards what
was seen. It is not told how strong its drone is, how much the air slows it, nor how late its
sticks arrive: it works those out on the way. Nothing here is learned.

Given no map, it makes one: gates it finds join what it keeps track of, with their own errors, and
every picture improves both the drone's place and theirs.
"""

import math
from typing import NamedTuple

import torch
from torch import Tensor

from air65.physics import quat
from air65.physics.fast import FastSim
from air65.physics.params import AIR65, GRAVITY, Drone, Value
from air65.physics.sim import Sim
from air65.pilots.policy import to_sticks
from air65.tracks.course import FAR_BELOW_M, Room, Tracks
from air65.vision.camera import Lens, View
from air65.vision.detector import SURE, Found

# The errors it keeps track of, by their place in the covariance: position (m, world), velocity
# (m/s, world), attitude (rad, body), rate (rad/s, body), log of the strength, stick delay (radio
# frames), and log of the drag.
PLACE, SPEED, TILT, RATE = slice(0, 3), slice(3, 6), slice(6, 9), slice(9, 12)
STRENGTH, DELAY, DRAG, SIZE = 12, 13, 14, 15

# What the model of a drone that isn't moving yet keeps from one radio frame to the next.
HELD = ("position", "velocity", "attitude", "rate", "rotor", "on_ground")

RATE_LAG_S = 0.03  # roughly how long the flight controller takes to reach a new rate
# How far the model may be out after each radio frame.
SLOWLY = {STRENGTH: 0.002, DELAY: 0.01, DRAG: 0.001}
DRIFT = {PLACE: 0.001, SPEED: 0.02, TILT: 0.002, RATE: 0.25} | SLOWLY
MOST_LATE = 4.0  # radio frames that the delay may be from the expected one, either way
OF_THE_DRONE = {STRENGTH: 0.12, DELAY: 0.9, DRAG: 0.2}
START = {PLACE: 0.08, SPEED: 0.05, TILT: 0.05, RATE: 0.1} | OF_THE_DRONE
# But a drone on the floor is as high as that, and stands about level.
HEIGHT, LEAN = slice(2, 3), slice(6, 8)
STANDING = {HEIGHT: 0.0, LEAN: 0.02}

# The first moments off the floor are the hardest to foresee.
TAKE_OFF_FRAMES, TAKE_OFF_SPEED, TAKE_OFF_TILT, TAKE_OFF_RATE = 60, 0.05, 0.02, 0.8
# If most answers fit nothing on the map, it has lost its way: it doubts itself more, by this much
# with each picture, until they fit again.
LOST = 0.5
LOST_M, LOST_MPS, LOST_RAD = 0.08, 0.3, 0.05

CORNER_PX = 0.8  # typical error of the detector
MAP_M = 0.03  # typical error of the gate positions it is given
TRUST_PX = 5.0  # how far off an answer may be without cause, before it is taken for something else
AIM_PX, AIM_SHARE = 2.5, 0.35  # and the same for the way to its gate's middle
AIM_WEIGHT = 1.0
# Telling the joints of pipes apart, see _suppose(): how many pairs it tries, what an answer costs
# that fits nothing (as much as one that is 3 standard errors off), and how far off a joint may be
# from having been moved in a straight line.
TRIES, STRAY, SLACK_PX, SLACK = 16, 4.5, 1.0, 0.1
NEAREST_M = 0.2  # anything nearer than this is too close to be of use

# Making the map. Its zero is where the drone stands at the start, so that is known.
FIRST = {PLACE: 0.002, SPEED: 0.01, TILT: 0.01, RATE: 0.05} | OF_THE_DRONE
OWN_CORNER_PX, OWN_MAP_M = 1.0, 0.01  # larger as the lens is slightly wrong; the map is not
FIND_PX = 10.0  # how large an opening has to look before it is put on the map
MIRROR_PX, MIRRORED = 1.6, 8.0  # when to think that a gate faces the other way, see _mirror()
APART_M = 1.0  # another gate can't be this near to one on the map
# The detector now and then takes a poster or a spot on a wall for a gate. So a gate only counts
# once FIRM more pictures showed it than failed to, and is dropped after DROP the other way.
FIRM, MOST, DROP = 5.0, 15.0, -4.0
MISSED = 1.0  # what a picture without it costs
CLEAR_PX, CLEAR_WIDE_PX = 12.0, 6.0  # an opening of this size should be seen


def _cross_matrix(v: Tensor) -> Tensor:
    x, y, z = v.unbind(-1)
    o = torch.zeros_like(x)
    return torch.stack((o, -z, y, z, o, -x, -y, x, o), -1).view(*v.shape[:-1], 3, 3)


def _rotation(q: Tensor) -> Tensor:
    """Body to world, as matrices."""
    axes = torch.eye(3, device=q.device, dtype=q.dtype)
    return quat.rotate(q[:, None], axes[None].expand(len(q), 3, 3)).transpose(1, 2)


def _turn(q: Tensor, by: Tensor) -> Tensor:
    """q turned by a small rotation given in body axes."""
    return quat.integrate(q, by, 1.0)


def _inverse(a: Tensor) -> Tensor:
    """Of symmetric 2 by 2 matrices."""
    x, y, z = a[..., 0, 0], a[..., 0, 1], a[..., 1, 1]
    turned = torch.stack((z, -y, -y, x), -1).unflatten(-1, (2, 2))
    return turned / (x * z - y * y)[..., None, None]


def _solve(a: Tensor, b: Tensor) -> Tensor:
    return torch.linalg.solve_ex(a, b)[0]


class _Beliefs(NamedTuple):
    """What the filter believes about each drone after a picture."""

    position: Tensor
    velocity: Tensor
    attitude: Tensor
    rate: Tensor
    strength: Tensor
    delay: Tensor
    drag: Tensor
    cov: Tensor
    unfit: Tensor
    used: Tensor  # (n,), corners that an answer was paired with


class _Taken(NamedTuple):
    """What came of comparing a picture with where some points should be in it."""

    beliefs: _Beliefs
    move: Tensor  # (n, size), all the changes to what it keeps track of
    paired: Tensor  # (n, k), the points that were seen
    which: Tensor  # (n, k), and in which answers


class _Correction(NamedTuple):
    """What a picture makes of the filter's beliefs, and what it says about the map."""

    beliefs: _Beliefs
    middles: Tensor
    headings: Tensor
    spare: Tensor  # (n, answers), those that belong to nothing on the map
    shown: Tensor  # (n, gates), those in the picture
    clear: Tensor  # (n, gates), those that should be


class Filter:
    def __init__(
        self,
        n: int,
        device: str | torch.device,
        room: Room | None,  # with the size of the gates, if there are any
        lens: Lens,
        readout_s: float,
        drone: Drone[Value] = AIR65,
        own_map: int = 0,  # how many gates it can find by itself; 0 is flying by a given map
        map_m: float = MAP_M,  # typical error of the places it is given
    ) -> None:
        self.n, self._room, self.lens, self.drone = n, room, lens, drone
        self.model = (FastSim if torch.device(device).type == "cuda" else Sim)(
            drone, n, device=device
        )
        like = self.model.position
        self.readout = torch.full((n,), readout_s).to(like)
        self.mass = self.model.quad.mass_kg.clone()
        self.strength = torch.zeros_like(self.mass)  # log of how much stronger than typical
        self.delay = torch.zeros_like(self.mass)  # frames more than expected
        self.drag = torch.zeros_like(self.mass)  # log of how much more than typical
        size = SIZE + 4 * own_map  # each gate has a place and a heading
        self.cov = torch.zeros(n, size, size).to(like)
        self.eye = torch.eye(size).to(like)
        self.own_map, self.map_m = own_map, map_m
        self.middles = torch.zeros(n, own_map, 3).to(like)
        self.headings = torch.zeros(n, own_map).to(like)
        self.known = torch.zeros(n, own_map, dtype=torch.bool, device=like.device)
        self.score = torch.zeros(n, own_map).to(like)  # pictures that showed it, less those without
        self.firm = torch.zeros_like(self.known)  # surely a gate
        self.needed = torch.zeros_like(self.known)  # not to be dropped, as it was flown through
        self.mirror = torch.zeros(n, own_map).to(like)  # how much speaks for its mirror image
        self.whole = torch.zeros(n, dtype=torch.bool, device=like.device)  # has every gate
        self.used = torch.zeros(n, dtype=torch.long, device=like.device)  # corners, last picture
        self.voltage = self.model.voltage.clone()  # as the drone last reported it
        self.unfit = torch.zeros_like(self.mass)  # share of late answers that fit nothing
        self.flown = torch.zeros_like(self.mass)  # frames since it left the floor
        self.drift, self.start = (torch.zeros(size).to(like) for _ in range(2))
        for part, v in DRIFT.items():
            self.drift[part] = v**2
        for part, v in (FIRST if own_map else START).items():
            self.start[part] = v**2
        self.standing = torch.full_like(self.start, math.inf)  # the most, on the floor
        for part, v in STANDING.items():
            self.standing[part] = v**2

        if self.model.position.is_cuda:
            # A GPU that has other work to do as well makes every single sum wait its turn.
            self._in_force = torch.compile(self._in_force)
            self._drift_on = torch.compile(self._drift_on)
            self._start_over = torch.compile(self._start_over)
            self._correct = torch.compile(self._correct)
            self._correct_by_points = torch.compile(self._correct_by_points)
            self._find_gate = torch.compile(self._find_gate)
            self._mirror = torch.compile(self._mirror)
            self._weigh = torch.compile(self._weigh)

    # What it believes. look() in policy.py reads these like a simulator's.
    position = property(lambda self: self.model.position)
    velocity = property(lambda self: self.model.velocity)
    attitude = property(lambda self: self.model.attitude)
    rate = property(lambda self: self.model.rate)

    @property
    def room(self) -> Room:
        """The room, with the size of its gates. Only what deals with gates asks for it."""
        if self._room is None:
            raise ValueError("this filter was given no room: it flies by points, not by gates")
        return self._room

    @property
    def doubt(self) -> Tensor:
        """How far out it thinks each position typically is, m."""
        return self.doubt_of(PLACE)

    def doubt_of(self, which: slice) -> Tensor:
        """How far out it thinks one of its beliefs typically is, such as PLACE or SPEED."""
        return self.cov.diagonal(dim1=1, dim2=2)[:, which].sum(-1).clamp(min=0).sqrt()

    def reset(
        self, mask: Tensor, position: Tensor, velocity: Tensor, attitude: Tensor, charge: Tensor
    ) -> None:
        """Starts the drones in `mask` afresh from roughly known places."""
        self._start_over(mask, position, velocity, attitude, charge)

    def _start_over(
        self, mask: Tensor, position: Tensor, velocity: Tensor, attitude: Tensor, charge: Tensor
    ) -> None:
        self.model.reset(mask, position, velocity, attitude, charge)
        self.strength = self.strength.masked_fill(mask, 0.0)
        self.delay = self.delay.masked_fill(mask, 0.0)
        self.drag = self.drag.masked_fill(mask, 0.0)
        self.unfit = self.unfit.masked_fill(mask, 0.0)
        self.flown = self.flown.masked_fill(mask, 0.0)
        floor = self.start.minimum(self.standing)
        start = torch.where(self.model.on_ground[:, None], floor, self.start)
        self.cov = torch.where(mask[:, None, None], torch.diag_embed(start), self.cov)
        far = self.middles.new_tensor([0.0, 0.0, FAR_BELOW_M])
        self.middles = torch.where(mask[:, None, None], far, self.middles)
        self.headings = self.headings.masked_fill(mask[:, None], 0.0)
        self.mirror = self.mirror.masked_fill(mask[:, None], 0.0)
        self.score = self.score.masked_fill(mask[:, None], 0.0)
        self.firm, self.needed = self.firm & ~mask[:, None], self.needed & ~mask[:, None]
        self.known, self.whole = self.known & ~mask[:, None], self.whole & ~mask

    def read_voltage(self, voltage: Tensor) -> None:
        """Takes in the battery voltage (n,) that the drones report."""
        self.voltage = voltage

    def keep(self, gates: Tensor) -> None:
        """Never drops these gates (n, own_map) from the map, as they were flown through."""
        self.needed = gates

    def finish_map(self, mask: Tensor) -> None:
        """Call for drones that have every gate on their map: no more are dropped."""
        self.whole = self.whole | mask

    @torch.no_grad()
    def predict(self, sent: Tensor, expected: float, moving: Tensor | None = None) -> None:
        """One radio frame on. `sent` (n, k, 4) are the actions sent lately, newest first, and
        `expected` which of them we expect to have been in force: 5.5 is between 5 and 6. Drones
        outside `moving` stay as they are, because nothing they were sent has had any effect yet."""
        m = self.model
        sticks, change = self._in_force(sent, expected)
        before = {name: getattr(m, name).clone() for name in HELD}
        m.step(sticks)
        if moving is None:
            moving = torch.ones_like(m.crashed)
        self._drift_on(before, change, moving)

    def _in_force(self, sent: Tensor, expected: float) -> tuple[Tensor, Tensor]:
        """The sticks that the drones should be obeying now, and how much the rate they ask for
        would change if they were a frame older. It also gives the model each drone's strength
        and drag."""
        m = self.model
        at = (expected + self.delay).clamp(0, sent.shape[1] - 1.001)
        low = at.floor()
        share = (at - low)[:, None]
        row = low.long()[:, None, None].expand(-1, 1, 4)
        newer, older = sent.gather(1, row)[:, 0], sent.gather(1, row + 1)[:, 0]
        sticks = to_sticks(newer * (1 - share) + older * share)
        control = m.controller
        wants = [
            torch.deg2rad(control.rates_for(to_sticks(a)[:, :3] * control.demand_sign))
            for a in (newer, older)
        ]

        m.set_mass(self.mass * torch.exp(-self.strength))
        m.set_drag(torch.exp(self.drag))
        return sticks, wants[1] - wants[0]

    def _drift_on(self, before: dict[str, Tensor], change: Tensor, moving: Tensor) -> None:
        """Doubts more after the model's move from `before`. Drones outside `moving` go back."""
        m = self.model
        # The model stops dead when it touches the floor. The filter may just have been too low.
        m.crashed = torch.zeros_like(m.crashed)
        cov, self.flown = self._doubt(
            before["attitude"], before["rate"], before["velocity"], change
        )
        for name, old in before.items():
            mask = moving.view(-1, *[1] * (old.dim() - 1))
            setattr(m, name, torch.where(mask, getattr(m, name), old))
        self.cov = torch.where(moving[:, None, None], cov, self.cov)

    def _doubt(
        self, attitude: Tensor, rate: Tensor, before: Tensor, change: Tensor
    ) -> tuple[Tensor, Tensor]:
        """The covariance one radio frame on, and how long each drone has been off the floor."""
        m, dt = self.model, self.model.stick_dt
        held, turned = m.on_ground[:, None], _rotation(attitude)
        push = (m.velocity - before) / dt - m.gravity
        push = torch.where(held, 0.0, push)  # what an accelerometer would feel, world axes

        f = self.eye.expand(self.n, -1, -1).clone()
        keep = math.exp(-dt / RATE_LAG_S)
        steps = torch.eye(3).to(rate) * dt
        f[:, PLACE, SPEED] = steps
        f[:, SPEED, TILT] = -_cross_matrix(push) @ turned * dt
        f[:, SPEED, STRENGTH] = push * dt
        f[:, TILT, TILT] -= _cross_matrix(rate) * dt
        f[:, TILT, RATE] = steps
        f[:, RATE, RATE] *= keep
        f[:, RATE, DELAY] = change * (1 - keep)
        back = turned.transpose(1, 2)
        load = (-(back @ push[..., None])[:, 2, 0] / GRAVITY).clamp(min=0)
        slowed = turned @ m.drag((back @ before[..., None])[..., 0], load)[..., None]
        f[:, SPEED, DRAG] = torch.where(held, 0.0, slowed[..., 0] / m.quad.mass_kg[:, None] * dt)
        drift = torch.where(held, 0.01 * self.drift, self.drift)
        flown = torch.where(m.on_ground, 0.0, self.flown + 1)
        rising = (flown > 0) & (flown < TAKE_OFF_FRAMES)
        drift[:, SPEED] += rising[:, None] * TAKE_OFF_SPEED**2
        drift[:, TILT] += rising[:, None] * TAKE_OFF_TILT**2
        drift[:, RATE] += rising[:, None] * TAKE_OFF_RATE**2
        return f @ self.cov @ f.transpose(1, 2) + torch.diag_embed(drift), flown

    def _in_picture(self, places: Tensor) -> tuple[Tensor, Tensor]:
        """Where these should be in the picture, and whether inside it."""
        m = self.model
        view = View(m.position, m.attitude, m.velocity, m.rate, self.readout)
        spot, inside, _ = view.find(places, self.lens)
        return spot, inside

    def _expected(self, corners: Tensor, tracks: Tracks) -> tuple[Tensor, Tensor, Tensor]:
        """Where the corners and the gates' middles should be in the picture, and inside it."""
        spot, inside = self._in_picture(torch.cat((corners, tracks.middles), 1))
        g = tracks.middles.shape[1]
        return spot[:, :-g], spot[:, -g:], inside[:, :-g]

    @torch.no_grad()
    def correct(self, found: Found, tracks: Tracks | None, mask: Tensor) -> None:
        """Takes in a picture. `tracks` is the map: where we think the gates are, unless it makes
        its own. Drones outside `mask` have no new picture."""
        if self.own_map:
            self.headings, self.mirror, self.cov = self._mirror(found, mask)
            tracks = Tracks(self.room, self.middles, self.headings, self.known.sum(-1))
        elif tracks is None:
            raise ValueError("a filter that makes no map of its own has to be given one")
        c = self._correct(found, tracks.middles, tracks.headings, tracks.count, mask, self.whole)
        self._believe(c.beliefs)
        if self.own_map:
            self.middles, self.headings = c.middles, c.headings
            (
                self.middles,
                self.headings,
                self.mirror,
                self.score,
                self.known,
                self.firm,
                self.cov,
            ) = self._weigh(c.shown, c.clear)
            self.middles, self.headings, self.known, self.cov = self._find_gate(found, c.spare)

    @torch.no_grad()
    def correct_by_points(self, found: Found, points: Tensor, mask: Tensor) -> None:
        """Takes in a picture of single points (n, k, 3), such as the joints of pipes."""
        self._believe(self._correct_by_points(found, points, mask))

    def _believe(self, b: _Beliefs) -> None:
        m = self.model
        m.position, m.velocity, m.attitude, m.rate = b.position, b.velocity, b.attitude, b.rate
        self.strength, self.delay, self.drag, self.cov = b.strength, b.delay, b.drag, b.cov
        self.unfit, self.used = b.unfit, b.used

    def _slopes(self, points: Tensor) -> tuple[Tensor, Tensor, Tensor, Tensor]:
        """How points (n, k, 3) would move in the picture if what the filter believes were a little
        different, (n, k, 2, size), or if they were elsewhere, (n, k, 2, 3), how far off they are,
        and how much being elsewhere blurs them, (pixels per metre)^2."""
        m = self.model
        turned = _rotation(m.attitude)
        body = quat.rotate_inverse(m.attitude[:, None], points - m.position[:, None])
        far = body.norm(dim=-1).clamp(min=0.15)
        step = 0.01 * far[..., None]
        base, _ = self.lens.pixels(body)
        axes = torch.eye(3).to(body)
        by_body = torch.stack(
            [(self.lens.pixels(body + step * axes[i])[0] - base) / step for i in range(3)], -1
        )  # (n, k, 2, 3)
        by_world = by_body @ turned.transpose(1, 2)[:, None]
        h = torch.zeros(*base.shape, len(self.eye)).to(base)
        h[..., PLACE] = -by_world
        h[..., TILT] = by_body @ _cross_matrix(body)
        return h, by_world, far, by_body.square().sum((-1, -2)) / 2

    def _map_slopes(self, by_world: Tensor, tracks: Tracks, gate: Tensor) -> Tensor:
        """The same for its own map: how corners would move if their gates were elsewhere or turned,
        (n, k, 2, 4 * gates)."""
        each = torch.nn.functional.one_hot(gate, self.own_map).to(by_world)[None, :, None, :, None]
        side = torch.cat((-tracks.ahead, torch.zeros_like(tracks.ahead[..., :1])), -1)[:, gate]
        half = self.room.gate_opening_m / 2 * torch.tensor([-1.0, 1.0, 1.0, -1.0]).to(by_world)
        side = side * half.repeat(self.own_map)[None, :, None]  # how it moves as the gate turns
        to_gate = torch.cat((by_world, by_world @ side[..., None]), -1)
        return (to_gate[..., None, :] * each).flatten(-2)

    @staticmethod
    def pair(
        found: Found, spot: Tensor, own: Tensor, inside: Tensor, spread: Tensor
    ) -> tuple[Tensor, Tensor]:
        """Which answer (n, k) belongs to which corner, and whether any does.

        It has to be near the corner, and have its gate's middle the same way and as far off. That
        second part hardly depends on where the drone thinks it is, and tells the corners of one
        gate apart. `spread` is how far off the corner may be, in pixels."""
        gap = (found.spot[:, :, None] - spot[:, None]).norm(dim=-1)
        to_middle = own - spot
        aim = ((found.middle - found.spot)[:, :, None] - to_middle[:, None]).norm(dim=-1)
        reach = (TRUST_PX + 3 * spread).clamp(max=60.0)
        aim_reach = AIM_PX + AIM_SHARE * to_middle.norm(dim=-1)
        cost = gap / reach[:, None] + AIM_WEIGHT * aim / aim_reach[:, None]
        never = (found.sure <= SURE)[..., None] | ~inside[:, None]
        never = never | (gap > reach[:, None]) | (aim > aim_reach[:, None])
        cost = cost.masked_fill(never, 1e9)
        best, which = cost.min(1)  # for each corner
        back = cost.argmin(2).gather(1, which)  # and that answer's own first choice
        return which, (best < 1e8) & (back == torch.arange(spot.shape[1], device=back.device))

    def _lose_trust(
        self, found: Found, paired: Tensor, mask: Tensor, whole: Tensor
    ) -> tuple[Tensor, Tensor]:
        """The share of late answers that fit nothing, and the covariance: larger for drones that
        have lost their way."""
        answers = (found.sure > SURE).sum(-1)
        fits = (paired.sum(-1) / answers.clamp(min=1)).clamp(max=1.0)
        telling = mask & (answers >= 3)
        unfit = torch.where(telling, 0.7 * self.unfit + 0.3 * (1 - fits), self.unfit)
        if self.own_map:  # until it has them all, a gate that fits nothing is just a new one
            telling = telling & whole
        lost = (telling & (unfit > LOST))[:, None]
        doubts = torch.zeros_like(self.cov[:, 0])
        doubts[:, PLACE], doubts[:, SPEED], doubts[:, TILT] = LOST_M**2, LOST_MPS**2, LOST_RAD**2
        for part in STANDING:
            doubts[:, part] *= ~self.model.on_ground[:, None]
        return unfit, self.cov + torch.diag_embed(doubts * lost)

    def _update(self, h: Tensor, off: Tensor, weight: Tensor, cov: Tensor) -> tuple[Tensor, Tensor]:
        """The Kalman update: how far to move each belief, and the covariance after it."""
        hw = h * weight[..., None, None]
        info = torch.einsum("nkpi,nkpj->nij", hw, h)
        pull = torch.einsum("nkpi,nkp->ni", hw, off)
        # (P^-1 + info)^-1, without inverting P.
        new = _solve(self.eye + cov @ info, cov)
        move = (new @ pull[..., None])[..., 0]
        # Skip an update that makes no sense, rather than be lost for good.
        fine = (move.isfinite() & (move.abs() < 5.0)).all(-1)[:, None]
        fine = fine & new.isfinite().all(-1).all(-1)[:, None]
        return torch.where(fine, move, 0.0), torch.where(fine[..., None], new, self.cov)

    @staticmethod
    def _in_view(
        spot: Tensor, inside: Tensor, paired: Tensor, mask: Tensor
    ) -> tuple[Tensor, Tensor]:
        """Which gates (n, g) this picture shows, and which it clearly should."""
        shown = paired.unflatten(1, (-1, 4)).sum(-1) >= 3
        four = spot.unflatten(1, (-1, 4))
        wide = (four[:, :, 1] - four[:, :, 0]).norm(dim=-1)
        high = (four[:, :, 3] - four[:, :, 0]).norm(dim=-1)
        clear = inside.unflatten(1, (-1, 4)).all(-1) & mask[:, None]
        return shown, clear & (wide > CLEAR_WIDE_PX) & (high > CLEAR_PX)

    def _correct(
        self,
        found: Found,
        middles: Tensor,
        headings: Tensor,
        count: Tensor,
        mask: Tensor,
        whole: Tensor,
    ) -> _Correction:
        tracks = Tracks(self.room, middles, headings, count)
        corners = tracks.corners().flatten(1, 2)
        spot, middle, inside = self._expected(corners, tracks)
        gate = torch.arange(corners.shape[1], device=corners.device) // 4
        h, by_world, far, blur = self._slopes(corners)
        noise = CORNER_PX**2 + self.map_m**2 * blur
        if self.own_map:
            h[..., SIZE:] = self._map_slopes(by_world, tracks, gate)
            noise = OWN_CORNER_PX**2 + OWN_MAP_M**2 * blur
        pairs = self.pair(found, spot, middle[:, gate], inside, self._spread(h, noise))
        taken = self._take_in(found, spot, pairs, far, h, noise, mask, whole)

        spare = (found.sure > SURE) & mask[:, None]
        if self.own_map:
            step = taken.move[:, SIZE:].unflatten(-1, (-1, 4))
            middles, headings = middles + step[..., :3], headings + step[..., 3]
            used = torch.zeros_like(found.sure)
            used = used.scatter_add(1, taken.which, taken.paired.to(found.sure))
            spare = spare & (used == 0)
        shown, clear = self._in_view(spot, inside, taken.paired, mask)
        return _Correction(taken.beliefs, middles, headings, spare, shown, clear)

    def _correct_by_points(self, found: Found, points: Tensor, mask: Tensor) -> _Beliefs:
        spot, inside = self._in_picture(points)
        h, _, far, blur = self._slopes(points)
        noise = CORNER_PX**2 + self.map_m**2 * blur
        likely, spread = self._suppose(found, spot, inside & (far > NEAREST_M), h, noise)
        pairs = self.pair(found, likely, likely, inside, spread)
        return self._take_in(found, spot, pairs, far, h, noise, mask, mask).beliefs

    def _spread(self, h: Tensor, noise: Tensor) -> Tensor:
        """How far off in the picture each point may be, in pixels: by the errors of the beliefs
        and by `noise`, the squared error to expect in the picture itself."""
        return torch.sqrt(noise + ((h @ self.cov[:, None]) * h).sum(-1).amax(-1))

    def _suppose(
        self, found: Found, spot: Tensor, inside: Tensor, h: Tensor, noise: Tensor
    ) -> tuple[Tensor, Tensor]:
        """Where the points most likely are in the picture, and how far off they may be then.

        After a hard turn with nothing in view the beliefs can be out by as much as two points are
        apart, and the answer nearest to a point is then its neighbour's. So it supposes that an
        answer and a point belong together, which says how far out the beliefs would be and where
        all the other points then are. It tries the likeliest such pairs, and keeps the one under
        which everything it sees fits best."""
        n, k = spot.shape[:2]
        shared = torch.einsum("nij,nkpj->nkip", self.cov, h)
        spread = torch.einsum("nkpi,nkiq->nkpq", h, shared) + torch.diag_embed(
            noise[..., None].expand(-1, -1, 2)
        )
        sure = _inverse(spread)
        off = found.spot[:, :, None] - spot[:, None]  # (n, answers, k, 2)
        real = found.sure > SURE
        odds = 0.5 * torch.einsum("nakp,nkpq,nakq->nak", off, sure, off)
        odds = odds.masked_fill(~real[..., None] | ~inside[:, None], 1e6).flatten(1)
        cost, pair = odds.topk(min(TRIES, odds.shape[1]), largest=False)
        row, answer, point = torch.arange(n, device=pair.device)[:, None], pair // k, pair % k
        pull = torch.einsum("nmpq,nmq->nmp", sure[row, point], off[row, answer, point])
        move = torch.einsum("nmip,nmp->nmi", shared[row, point], pull)
        # Or the beliefs are right as they are.
        cost, move = (torch.cat((torch.zeros_like(x[:, :1]), x), 1) for x in (cost, move))

        shift = torch.einsum("nkpi,nmi->nmkp", h, move)
        there = spot[:, None] + shift
        gap = (found.spot[:, None, :, None] - there[:, :, None]).square().sum(-1)
        slack = noise[:, None] + (SLACK_PX + SLACK * shift.norm(dim=-1)).square()  # (n, tries, k)
        misfit = (0.5 * gap / slack[:, :, None]).masked_fill(~inside[:, None, None], STRAY)
        misfit = misfit.amin(-1).clamp(max=STRAY) * real[:, None]
        best = (cost + misfit.sum(-1)).argmin(1)
        return there[row[:, 0], best], slack[row[:, 0], best].sqrt()

    def _take_in(
        self,
        found: Found,
        spot: Tensor,  # where the points should be in the picture
        pairs: tuple[Tensor, Tensor],  # which answers are theirs, see pair()
        far: Tensor,
        h: Tensor,
        noise: Tensor,  # the squared error to expect in each, pixels^2
        mask: Tensor,
        whole: Tensor,
    ) -> _Taken:
        which, paired = pairs
        paired = paired & mask[:, None] & (far > NEAREST_M)
        unfit, cov = self._lose_trust(found, paired, mask, whole)

        seen = found.spot.gather(1, which[..., None].expand(-1, -1, 2))
        off = torch.where(paired[..., None], seen - spot, 0.0)
        # Answers further off than they should be count for less.
        strange = off.norm(dim=-1) / self._spread(h, noise)
        weight = paired * (2.0 / strange.clamp(min=2.0)) / noise
        move, new = self._update(h, off, weight, cov)

        m = self.model
        place, held = m.position + move[:, PLACE], m.on_ground[:, None]
        height = torch.where(held, m.position[:, 2:], place[:, 2:].clamp(max=-1e-6))
        beliefs = _Beliefs(
            position=torch.cat((place[:, :2], height), -1),
            velocity=torch.where(held, m.velocity, m.velocity + move[:, SPEED]),
            attitude=_turn(m.attitude, move[:, TILT]),
            rate=torch.where(held, m.rate, m.rate + move[:, RATE]),
            strength=(self.strength + move[:, STRENGTH]).clamp(-0.4, 0.4),
            delay=(self.delay + move[:, DELAY]).clamp(-MOST_LATE, MOST_LATE),
            drag=(self.drag + move[:, DRAG]).clamp(-0.7, 0.7),
            cov=0.5 * (new + new.transpose(1, 2)),
            unfit=unfit,
            used=paired.sum(-1),
        )
        return _Taken(beliefs, move, paired, which)

    def _weigh(self, shown: Tensor, clear: Tensor) -> tuple[Tensor, ...]:
        """Keeps count of how sure each gate is, and drops those that turn out not to be there."""
        change = torch.where(shown, 1.0, torch.where(clear, -MISSED, 0.0))
        score = torch.where(self.known, (self.score + change).clamp(max=MOST), 0.0)
        drop = self.known & (score <= DROP) & ~self.needed & ~self.whole[:, None]
        rows = drop.repeat_interleave(4, 1)
        rows = torch.cat((torch.zeros_like(self.cov[:, 0, :SIZE], dtype=torch.bool), rows), 1)
        far = self.middles.new_tensor([0.0, 0.0, FAR_BELOW_M])
        return (
            torch.where(drop[..., None], far, self.middles),
            self.headings.masked_fill(drop, 0.0),
            self.mirror.masked_fill(drop, 0.0),
            score.masked_fill(drop, 0.0),
            self.known & ~drop,
            (self.firm | (score >= FIRM)) & ~drop,
            self.cov.masked_fill(rows[:, :, None] | rows[:, None], 0.0),
        )

    def _mirror(self, found: Found, mask: Tensor) -> tuple[Tensor, Tensor, Tensor]:
        """Turns round gates that are on the map as their mirror image.

        From far off, a gate turned a little to the left looks the same as one turned as much to the
        right. Pictures from elsewhere tell which it is, but by then small corrections can't take it
        from one to the other. So this keeps count of how well both fit."""
        m, count = self.model, self.known.sum(-1)
        way = self.middles - m.position[:, None]
        other = 2 * torch.atan2(way[..., 1], way[..., 0]) - self.headings
        misfit, whole = [], self.known & mask[:, None]
        for headings in (self.headings, other):
            tracks = Tracks(self.room, self.middles, headings, count)
            spot, _, inside = self._expected(tracks.corners().flatten(1, 2), tracks)
            gap = (found.spot[:, None] - spot[:, :, None]).norm(dim=-1)
            gap = torch.where((found.sure > SURE)[:, None], gap, 1e6)
            near, which = gap.min(-1)
            off = found.spot.gather(1, which[..., None].expand(-1, -1, 2)) - spot
            off = off.unflatten(1, (-1, 4))
            whole = whole & ((near < 15.0) & inside).unflatten(1, (-1, 4)).all(-1)
            off = off - off.mean(2, keepdim=True)  # it may be a little out itself
            misfit.append((off.square().sum(-1) / (2 * MIRROR_PX**2)).clamp(max=4.0).sum(-1))
        more = (misfit[0] - misfit[1]).clamp(-4.0, 4.0)
        score = (self.mirror + torch.where(whole, more, 0.0)).clamp(min=-3 * MIRRORED)
        turn = score > MIRRORED
        rows = torch.zeros_like(self.cov[:, 0], dtype=torch.bool)
        rows[:, SIZE + 3 :: 4] = turn
        cov = self.cov.masked_fill(rows[:, :, None] | rows[:, None], 0.0)
        cov = cov + torch.diag_embed(0.3**2 * rows.to(cov))
        return torch.where(turn, other, self.headings), score.masked_fill(turn, 0.0), cov

    def _find_gate(self, found: Found, spare: Tensor) -> tuple[Tensor, ...]:
        """Puts a gate on each map if there are four spare corners that make one.

        Gates stand upright and are all of one size, so the nearer edge of an opening looks taller.
        That gives how far off each edge is, and so where the gate is and which way it faces."""
        m = self.model
        fine, pixels, size = self._spare_four(found, spare)
        middle, heading, ok = self._gate_through(pixels)
        fine = fine & ok & (size > FIND_PX) & ~self.known.all(-1)
        fine = fine & ((self.middles - middle[:, None]).norm(dim=-1) > APART_M).all(-1)
        slot = self.known.int().argmin(-1)
        here = torch.nn.functional.one_hot(slot, self.own_map).bool() & fine[:, None]
        return (
            torch.where(here[..., None], middle[:, None], self.middles),
            torch.where(here, heading[:, None], self.headings),
            self.known | here,
            self._with_new_gate(here, middle - m.position, size),
        )

    @staticmethod
    def _spare_four(found: Found, spare: Tensor) -> tuple[Tensor, Tensor, Tensor]:
        """Four spare corners that point to the same middle: whether there are any, where they are
        in the picture (n, 4, 2), and how large their gate looks, in pixels."""
        away = found.middle - found.spot
        reach = away.norm(dim=-1)
        apart = (found.middle[:, :, None] - found.middle[:, None]).norm(dim=-1)
        both = reach[:, :, None] + reach[:, None]
        same = apart < 2.0 + 0.2 * both
        same = same & (reach[:, :, None] < 2.5 * reach[:, None] + 2)
        same = same & spare[:, :, None] & spare[:, None]
        four = same.sum(-1) == 4
        best = torch.where(four, reach, -1.0).argmax(-1)[:, None]
        fine = four.gather(1, best)[:, 0]
        members = same.gather(1, best[..., None].expand(-1, -1, same.shape[-1]))[:, 0]
        members = members.float().topk(4).indices
        pixels = found.spot.gather(1, members[..., None].expand(-1, -1, 2))
        size = (2 * reach.gather(1, members).mean(-1) / 2**0.5).clamp(min=1.0)
        return fine, pixels, size

    def _gate_through(self, pixels: Tensor) -> tuple[Tensor, Tensor, Tensor]:
        """The middle and heading of the gate with its corners at these places in the picture, and
        whether that makes sense."""
        m, opening = self.model, self.room.gate_opening_m
        view = View(m.position, m.attitude, m.velocity, m.rate, self.readout)
        start, way = view.looking(self.lens.rays(pixels), view.line_time(pixels[..., 1]))
        level = way[..., :2].norm(dim=-1).clamp(min=1e-3)
        middle_way = (way / level[..., None]).mean(1, keepdim=True)
        sideways = middle_way[..., 0] * way[..., 1] - middle_way[..., 1] * way[..., 0]
        order = (sideways / level).argsort(-1)  # the two on the left first
        slope = (way[..., 2] / level).gather(1, order).view(-1, 2, 2)
        flat = (way[..., :2] / level[..., None]).gather(1, order[..., None].expand(-1, -1, 2))
        flat = flat.view(-1, 2, 2, 2).mean(2)
        tall = (slope[..., 0] - slope[..., 1]).abs().clamp(min=1e-3)
        off = opening / tall  # metres to each edge, along the floor
        edge = start.mean(1, keepdim=True) + torch.cat(
            (flat * off[..., None], (slope.mean(-1) * off)[..., None]), -1
        )
        middle, across = edge.mean(1), edge[:, 1] - edge[:, 0]
        width = across[:, :2].norm(dim=-1)
        heading = torch.atan2(-across[:, 0], across[:, 1])
        fine = (off.amax(-1) < 8.0) & (middle[:, 2] < -0.3)
        fine = fine & (width < 2 * opening) & (across[:, 2].abs() < opening)
        return middle, heading, fine

    def _with_new_gate(self, here: Tensor, rel: Tensor, size: Tensor) -> Tensor:
        """The covariance with a new gate in the places `here` (n, own_map), `rel` from the drone.
        Its errors come from the drone's own, and from the corners."""
        m, far = self.model, rel.norm(dim=-1)
        turned = _rotation(m.attitude)
        rel_body = quat.rotate_inverse(m.attitude, rel)
        j = torch.zeros(self.n, 4, len(self.eye)).to(rel)
        j[:, :3, PLACE] = torch.eye(3).to(rel)
        j[:, :3, TILT] = -turned @ _cross_matrix(rel_body)
        j[:, 3, TILT] = turned[:, 2]
        rows = here.repeat_interleave(4, 1)  # (n, 4 * gates)
        rows = torch.cat((torch.zeros_like(self.cov[:, 0, :SIZE], dtype=torch.bool), rows), 1)
        t = torch.where(rows[..., None], j[:, (torch.arange(len(self.eye)) - SIZE) % 4], self.eye)
        ray = rel / far[:, None]
        deep = (1.5 * far / size)[:, None, None]
        new = torch.zeros(self.n, 4, 4).to(rel)
        new[:, :3, :3] = deep**2 * ray[..., None] * ray[:, None]
        new[:, :3, :3] += (0.02 + 0.01 * far)[:, None, None] ** 2 * torch.eye(3).to(rel)
        new[:, 3, 3] = (3 * deep[:, 0, 0]).clamp(0.1, 0.8) ** 2
        place = here[:, :, None, None, None] * here[:, None, :, None, None]  # (n, g, g, 1, 1)
        blocks = (place * new[:, None, None]).permute(0, 1, 3, 2, 4).flatten(3).flatten(1, 2)
        cov = t @ self.cov @ t.transpose(1, 2)
        return cov + torch.nn.functional.pad(blocks, (SIZE, 0, SIZE, 0))
