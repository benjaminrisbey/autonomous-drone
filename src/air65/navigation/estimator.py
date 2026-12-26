"""Works out how each drone is moving, from the pipe joints in its pictures and the sticks sent.

An extended Kalman filter for n drones at once. Between pictures it flies the simulator's own model
of a typical Air65 with the sticks that were sent. Each picture then pulls that guess towards what
was seen. It is not told how strong its drone is, how much the air slows it, nor how late its
sticks arrive: it works those out on the way. Nothing here is learned.

It is told where the joints are, and also works out how far each one really is from there.
"""

import math
from typing import NamedTuple

import torch
from torch import Tensor
from torch.nn.functional import pad

from air65.physics import quat
from air65.physics.fast import FastSim
from air65.physics.params import AIR65, GRAVITY, Drone, Value
from air65.physics.sim import Sim
from air65.pilots.policy import to_sticks
from air65.vision.camera import Lens, View
from air65.vision.detector import SURE, Found

from .kalman import by_beliefs, by_points
from .matching import tell_apart
from .slopes import DELAY, DRAG, PLACE, RATE, SIZE, SPEED, STRENGTH, TILT, InPicture, Slopes, small

# What the model of a drone that isn't moving yet keeps from one radio frame to the next.
HELD = ("position", "velocity", "attitude", "rate", "rotor", "on_ground")

RATE_LAG_S = 0.03  # roughly how long the flight controller takes to reach a new rate
# How far the model may be out after each radio frame.
SLOWLY = {STRENGTH: 0.002, DELAY: 0.01, DRAG: 0.001}
DRIFT = {PLACE: 0.001, SPEED: 0.01, TILT: 0.002, RATE: 0.12} | SLOWLY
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

ANSWER_PX = 0.8  # typical error of the detector
# And what stays unknown about a point whose place it works out: the lens isn't quite as it thinks,
# and a joint has a size.
POINT_M = 0.003
NEAREST_M = 0.2  # anything nearer than this is too close to be of use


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
    used: Tensor  # (n,), points that an answer was paired with


class Filter:
    def __init__(
        self,
        n: int,
        device: str | torch.device,
        lens: Lens,
        readout_s: float,
        drone: Drone[Value] = AIR65,
        *,
        map_m: float,  # typical error of the places it is given
        points: int = 0,  # how many points it is told of, to work out where they really are too
    ) -> None:
        self.n, self.lens, self.drone = n, lens, drone
        self.model = (FastSim if torch.device(device).type == "cuda" else Sim)(
            drone, n, device=device
        )
        like = self.model.position
        self.readout = torch.full((n,), readout_s).to(like)
        self.mass = self.model.quad.mass_kg.clone()
        self.strength = torch.zeros_like(self.mass)  # log of how much stronger than typical
        self.delay = torch.zeros_like(self.mass)  # frames more than expected
        self.drag = torch.zeros_like(self.mass)  # log of how much more than typical
        size = SIZE + 3 * points
        self.cov = torch.zeros(n, size, size).to(like)
        self.eye = torch.eye(size).to(like)
        self.map_m, self.points = map_m, points
        self.astray = torch.zeros(n, points, 3).to(like)  # how far they are from where it was told
        self.used = torch.zeros(n, dtype=torch.long, device=like.device)  # points, last picture
        self.voltage = self.model.voltage.clone()  # as the drone last reported it
        self.unfit = torch.zeros_like(self.mass)  # share of late answers that fit nothing
        self.flown = torch.zeros_like(self.mass)  # frames since it left the floor
        self.drift, self.start = (torch.zeros(size).to(like) for _ in range(2))
        for part, v in DRIFT.items():
            self.drift[part] = v**2
        for part, v in START.items():
            self.start[part] = v**2
        self.standing = torch.full_like(self.start, math.inf)  # the most, on the floor
        for part, v in STANDING.items():
            self.standing[part] = v**2

        if self.model.position.is_cuda:
            # A GPU that has other work to do as well makes every single sum wait its turn.
            self._in_force = torch.compile(self._in_force)
            self._drift_on = torch.compile(self._drift_on)
            self._start_over = torch.compile(self._start_over)
            self._correct_by_points = torch.compile(self._correct_by_points)

    # What it believes. circuit_look() reads these like a simulator's.
    position = property(lambda self: self.model.position)
    velocity = property(lambda self: self.model.velocity)
    attitude = property(lambda self: self.model.attitude)
    rate = property(lambda self: self.model.rate)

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
        if self.points:
            start[:, SIZE:] = self.map_m**2
        self.cov = torch.where(mask[:, None, None], torch.diag_embed(start), self.cov)
        self.astray = self.astray.masked_fill(mask[:, None, None], 0.0)

    def read_voltage(self, voltage: Tensor) -> None:
        """Takes in the battery voltage (n,) that the drones report."""
        self.voltage = voltage

    @torch.no_grad()
    def predict(self, sent: Tensor, expected: float | Tensor, moving: Tensor | None = None) -> None:
        """One radio frame on. `sent` (n, k, 4) are the actions sent lately, newest first, and
        `expected` which of them we expect to have been in force: 5.5 is between 5 and 6. It may be
        another (n,) for each. Drones
        outside `moving` stay as they are, because nothing they were sent has had any effect yet."""
        m = self.model
        sticks, change = self._in_force(sent, expected)
        before = {name: getattr(m, name).clone() for name in HELD}
        m.step(sticks)
        if moving is None:
            moving = torch.ones_like(m.crashed)
        self._drift_on(before, change, moving)

    def _in_force(self, sent: Tensor, expected: float | Tensor) -> tuple[Tensor, Tensor]:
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
        held = m.on_ground[:, None]
        push = (m.velocity - before) / dt - m.gravity
        push = torch.where(held, 0.0, push)  # what an accelerometer would feel, world axes
        load = (-quat.rotate_inverse(attitude, push)[:, 2] / GRAVITY).clamp(min=0)
        slowed = quat.rotate(attitude, m.drag(quat.rotate_inverse(attitude, before), load))
        slowed = torch.where(held, 0.0, slowed / m.quad.mass_kg[:, None])
        leaning, turning = small(_cross_matrix(push), _rotation(attitude)), _cross_matrix(rate)
        keep = math.exp(-dt / RATE_LAG_S)

        def later(x: Tensor) -> Tensor:
            """What errors (n, SIZE, any) become in one radio frame."""
            strength, delay, drag = (x[:, i : i + 1] for i in (STRENGTH, DELAY, DRAG))
            faster = push[..., None] * strength + slowed[..., None] * drag
            faster = faster - small(leaning, x[:, TILT])
            parts = (
                x[:, PLACE] + dt * x[:, SPEED],
                x[:, SPEED] + dt * faster,
                x[:, TILT] + dt * (x[:, RATE] - small(turning, x[:, TILT])),
                keep * x[:, RATE] + (1 - keep) * change[..., None] * delay,
                x[:, STRENGTH:],
            )
            return torch.cat(parts, 1)

        drift = self.drift[:SIZE]
        drift = torch.where(held, 0.01 * drift, drift)
        flown = torch.where(m.on_ground, 0.0, self.flown + 1)
        rising = (flown > 0) & (flown < TAKE_OFF_FRAMES)
        drift[:, SPEED] += rising[:, None] * TAKE_OFF_SPEED**2
        drift[:, TILT] += rising[:, None] * TAKE_OFF_TILT**2
        drift[:, RATE] += rising[:, None] * TAKE_OFF_RATE**2
        # What is on its map stays where it is.
        own, shared = later(self.cov[:, :SIZE]).tensor_split([SIZE], 2)
        own = later(own.transpose(1, 2)) + torch.diag_embed(drift)
        above = torch.cat((own, shared), 2)
        below = torch.cat((shared.transpose(1, 2), self.cov[:, SIZE:, SIZE:]), 2)
        return torch.cat((above, below), 1), flown

    def _view(self, off_s: Tensor | None) -> View:
        """From where, by what it believes, a picture was taken this long (n,) after the moment that
        its beliefs are about."""
        m = self.model
        place, attitude = m.position, m.attitude
        if off_s is not None:
            place = place + m.velocity * off_s[:, None]
            attitude = _turn(attitude, m.rate * off_s[:, None])
        return View(place, attitude, m.velocity, m.rate, self.readout)

    @torch.no_grad()
    def correct_by_points(
        self, found: Found, points: Tensor, mask: Tensor, off_s: Tensor | None = None
    ) -> None:
        """Takes in a picture. `points` (n, k, 3), such as the joints of pipes, are roughly where it
        is told. Drones outside `mask` have no new picture. `off_s` (n,) is how long after the
        moment of the last predict() it was taken, or before that if it is less than nothing: a
        camera doesn't keep to the radio's frames."""
        beliefs, self.astray = self._correct_by_points(found, points, mask, off_s)
        self._believe(beliefs)

    def _believe(self, b: _Beliefs) -> None:
        m = self.model
        m.position, m.velocity, m.attitude, m.rate = b.position, b.velocity, b.attitude, b.rate
        self.strength, self.delay, self.drag, self.cov = b.strength, b.delay, b.drag, b.cov
        self.unfit, self.used = b.unfit, b.used

    def _slopes(self, points: Tensor, view: View) -> tuple[Slopes, Tensor, Tensor]:
        """How points (n, k, 3) would move in the picture taken from there if what the filter
        believes of the drone were a little different, how far off they are, and how much being
        elsewhere blurs them, (pixels per metre)^2."""
        body = quat.rotate_inverse(view.attitude[:, None], points - view.position[:, None])
        far = body.norm(dim=-1).clamp(min=0.15)
        step = 0.01 * far[..., None]
        base, _ = self.lens.pixels(body)
        axes = torch.eye(3).to(body)
        by_body = torch.stack(
            [(self.lens.pixels(body + step * axes[i])[0] - base) / step for i in range(3)], -1
        )  # (n, k, 2, 3)
        by_world = small(by_body, _rotation(view.attitude).transpose(1, 2)[:, None])
        slopes = Slopes(place=-by_world, tilt=small(by_body, _cross_matrix(body)))
        return slopes, far, by_body.square().sum((-1, -2)) / 2

    def _lose_trust(self, found: Found, paired: Tensor, mask: Tensor) -> tuple[Tensor, Tensor]:
        """The share of late answers that fit nothing, and what that adds to the variances of the
        beliefs about the drone (n, SIZE): one that has lost its way doubts itself more."""
        answers = (found.sure > SURE).sum(-1)
        fits = (paired.sum(-1) / answers.clamp(min=1)).clamp(max=1.0)
        telling = mask & (answers >= 3)
        unfit = torch.where(telling, 0.7 * self.unfit + 0.3 * (1 - fits), self.unfit)
        lost = (telling & (unfit > LOST))[:, None]
        doubts = torch.zeros_like(self.cov[:, 0, :SIZE])
        doubts[:, PLACE], doubts[:, SPEED], doubts[:, TILT] = LOST_M**2, LOST_MPS**2, LOST_RAD**2
        for part in STANDING:
            doubts[:, part] *= ~self.model.on_ground[:, None]
        return unfit, doubts * lost

    def _update(
        self, errors: InPicture, off: Tensor, weight: Tensor, cov: Tensor
    ) -> tuple[Tensor, Tensor]:
        """The Kalman update: how far to move each belief, and the covariance after it. `errors`
        are what `cov`, the one before it, does in the picture."""
        equations, size = errors.felt.shape[1:]
        if equations < size:
            move, new = by_points(errors.felt, errors.shared, off, weight, cov)
        else:
            move, new = by_beliefs(errors.slopes.whole(size), off, weight, cov)
        # Skip an update that makes no sense, rather than be lost for good.
        fine = (move.isfinite() & (move.abs() < 5.0)).all(-1)[:, None]
        fine = fine & new.isfinite().all(-1).all(-1)[:, None]
        return torch.where(fine, move, 0.0), torch.where(fine[..., None], new, self.cov)

    def _correct_by_points(
        self, found: Found, points: Tensor, mask: Tensor, off_s: Tensor | None
    ) -> tuple[_Beliefs, Tensor]:
        if self.points:
            points = points + self.astray
        view = self._view(off_s)
        spot, _, _ = view.find(points, self.lens)
        slopes, far, blur = self._slopes(points, view)
        noise = ANSWER_PX**2 + self.map_m**2 * blur
        if self.points:  # to move one is the same as to move the drone the other way
            slopes = slopes._replace(own=-slopes.place)
            noise = ANSWER_PX**2 + POINT_M**2 * blur
        errors = InPicture.by(slopes, self.cov)
        pairs = self.whose(found, spot, far > NEAREST_M, errors.shared, noise)
        beliefs, move = self._take_in(found, spot, pairs, far, errors, noise, mask)
        return beliefs, self.astray + move[:, SIZE:].unflatten(-1, (self.points, 3))

    def whose(
        self, found: Found, spot: Tensor, usable: Tensor, shared: Tensor, noise: Tensor
    ) -> tuple[Tensor, Tensor]:
        """Which answer (n, k) belongs to which point, and whether any surely does."""
        return tell_apart(found, spot, shared, noise, usable)

    @staticmethod
    def _spread(shared: Tensor, noise: Tensor) -> Tensor:
        """How far off in the picture each point may be, in pixels: by the errors of the beliefs,
        whose covariance in the picture is `shared` (n, 2 k, 2 k), and by `noise` (n, k), the
        squared error to expect in the picture itself."""
        own = shared.diagonal(dim1=1, dim2=2).unflatten(-1, (-1, 2))
        return torch.sqrt(noise + own.amax(-1))

    def _take_in(
        self,
        found: Found,
        spot: Tensor,  # where the points should be in the picture
        pairs: tuple[Tensor, Tensor],  # which answers are theirs, see whose()
        far: Tensor,
        errors: InPicture,
        noise: Tensor,  # the squared error to expect in each, pixels^2
        mask: Tensor,
    ) -> tuple[_Beliefs, Tensor]:
        """What comes of comparing a picture with where the points should be in it: the beliefs, and
        all the changes (n, size) to what it keeps track of."""
        which, paired = pairs
        paired = paired & mask[:, None] & (far > NEAREST_M)
        unfit, doubts = self._lose_trust(found, paired, mask)

        seen = found.spot.gather(1, which[..., None].expand(-1, -1, 2))
        off = torch.where(paired[..., None], seen - spot, 0.0)
        # Answers further off than they should be count for less.
        strange = off.norm(dim=-1) / self._spread(errors.shared, noise)
        weight = paired * (2.0 / strange.clamp(min=2.0)) / noise
        cov = self.cov + torch.diag_embed(pad(doubts, (0, self.cov.shape[1] - SIZE)))
        move, new = self._update(errors.doubting(doubts), off, weight, cov)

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
        return beliefs, move
