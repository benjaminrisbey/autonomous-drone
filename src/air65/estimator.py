"""Works out how each drone is moving from the gate corners in its pictures and the sticks it was sent.

An extended Kalman filter for n drones at once. Between pictures it flies the simulator's own model
of a typical Air65 with the sticks that were sent. Each picture then pulls that guess towards what
was seen. It is not told how strong its drone is, nor how late its sticks arrive: it works those out
on the way. Nothing here is learned.
"""

import math

import torch
from torch import Tensor

from . import quat
from .camera import Lens, View
from .course import Room, Tracks
from .detector import Found
from .fast import FastSim
from .params import AIR65, GRAVITY, Drone
from .policy import to_sticks
from .sim import Sim

# The errors it keeps track of, by their place in the covariance: position (m, world), velocity
# (m/s, world), attitude (rad, body), rate (rad/s, body), log of the strength, and stick delay
# (radio frames).
PLACE, SPEED, TILT, RATE = slice(0, 3), slice(3, 6), slice(6, 9), slice(9, 12)
STRENGTH, DELAY, SIZE = 12, 13, 14

RATE_LAG_S = 0.03  # roughly how long the flight controller takes to reach a new rate
# How far the model may be out after each radio frame.
DRIFT = {PLACE: 0.001, SPEED: 0.02, TILT: 0.002, RATE: 0.25, STRENGTH: 0.002, DELAY: 0.01}
START = {PLACE: 0.08, SPEED: 0.05, TILT: 0.05, RATE: 0.1, STRENGTH: 0.12, DELAY: 0.9}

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
SURE = 0.4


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


def _solve(a: Tensor, b: Tensor) -> Tensor:
    return torch.linalg.solve_ex(a, b)[0]


def gate_corners(tracks: Tracks) -> Tensor:
    """The four corners of every opening, (n, g * 4, 3)."""
    ahead = tracks.ahead
    right = torch.stack((-ahead[..., 1], ahead[..., 0], torch.zeros_like(ahead[..., 0])), -1)
    down = torch.zeros_like(right)
    down[..., 2] = 1.0
    half = tracks.room.gate_opening_m / 2
    corners = [tracks.middles + half * (a * right + b * down) for a, b in
               ((-1, -1), (1, -1), (1, 1), (-1, 1))]  # fmt: skip
    return torch.stack(corners, 2).flatten(1, 2)


class Filter:
    def __init__(
        self, n: int, device, room: Room, lens: Lens, readout_s: float, drone: Drone = AIR65
    ):
        self.n, self.room, self.lens = n, room, lens
        self.model = (FastSim if torch.device(device).type == "cuda" else Sim)(
            drone, n, device=device
        )
        like = self.model.position
        self.readout = torch.full((n,), readout_s).to(like)
        self.mass = self.model.quad.mass_kg.clone()
        for name in ("quad",):  # to_tensors may share one number between all drones
            params = getattr(self.model, name)
            object.__setattr__(params, "mass_kg", self.mass.clone())
        self.model._weight = self.model.quad.mass_kg * GRAVITY
        self.strength = torch.zeros_like(self.mass)  # log of how much stronger than typical
        self.delay = torch.zeros_like(self.mass)  # frames more than expected
        self.cov = torch.zeros(n, SIZE, SIZE).to(like)
        self.eye = torch.eye(SIZE).to(like)
        self.unfit = torch.zeros_like(self.mass)  # share of late answers that fit nothing
        self.flown = torch.zeros_like(self.mass)  # frames since it left the floor
        self.drift, self.start = (torch.zeros(SIZE).to(like) for _ in range(2))
        for part, v in DRIFT.items():
            self.drift[part] = v**2
        for part, v in START.items():
            self.start[part] = v**2

        if self.model.position.is_cuda:
            self._doubt, self._correct = torch.compile(self._doubt), torch.compile(self._correct)

    # What it believes. look() in policy.py reads these like a simulator's.
    position = property(lambda self: self.model.position)
    velocity = property(lambda self: self.model.velocity)
    attitude = property(lambda self: self.model.attitude)
    rate = property(lambda self: self.model.rate)

    def reset(self, mask: Tensor, position, velocity, attitude, charge) -> None:
        """Starts the drones in `mask` afresh from roughly known places."""
        self.model.reset(mask, position, velocity, attitude, charge)
        self.strength = self.strength.masked_fill(mask, 0.0)
        self.delay = self.delay.masked_fill(mask, 0.0)
        self.unfit = self.unfit.masked_fill(mask, 0.0)
        self.flown = self.flown.masked_fill(mask, 0.0)
        self.cov = torch.where(mask[:, None, None], torch.diag(self.start), self.cov)

    @torch.no_grad()
    def predict(self, sent: Tensor, expected: float) -> None:
        """One radio frame on. `sent` (n, k, 4) are the actions sent lately, newest first, and
        `expected` which of them we expect to have been in force: 5.5 is between 5 and 6."""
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

        m.quad.mass_kg.copy_(self.mass * torch.exp(-self.strength))
        m._weight.copy_(m.quad.mass_kg * GRAVITY)
        attitude, rate, before = m.attitude.clone(), m.rate.clone(), m.velocity.clone()
        m.step(sticks)
        # The model stops dead when it touches the floor. The filter may just have been too low.
        m.crashed = torch.zeros_like(m.crashed)
        self.cov, self.flown = self._doubt(attitude, rate, before, wants[1] - wants[0])

    def _doubt(self, attitude: Tensor, rate: Tensor, before: Tensor, change: Tensor):
        """The covariance one radio frame on, and how long each drone has been off the floor."""
        m, dt = self.model, self.model.stick_dt
        held, turned = m.on_ground[:, None], _rotation(attitude)
        push = (m.velocity - before) / dt - m._gravity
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
        drift = torch.where(held, 0.01 * self.drift, self.drift)
        flown = torch.where(m.on_ground, 0.0, self.flown + 1)
        rising = (flown > 0) & (flown < TAKE_OFF_FRAMES)
        drift[:, SPEED] += rising[:, None] * TAKE_OFF_SPEED**2
        drift[:, TILT] += rising[:, None] * TAKE_OFF_TILT**2
        drift[:, RATE] += rising[:, None] * TAKE_OFF_RATE**2
        return f @ self.cov @ f.transpose(1, 2) + torch.diag_embed(drift), flown

    def _expected(self, corners: Tensor, tracks: Tracks) -> tuple[Tensor, Tensor, Tensor]:
        """Where the corners and the gates' middles should be in the picture, and inside it."""
        m = self.model
        view = View(m.position, m.attitude, m.velocity, m.rate, self.readout)
        spot, inside, _ = view.find(torch.cat((corners, tracks.middles), 1), self.lens)
        g = tracks.middles.shape[1]
        return spot[:, :-g], spot[:, -g:], inside[:, :-g]

    @torch.no_grad()
    def correct(self, found: Found, tracks: Tracks, mask: Tensor) -> None:
        """Takes in a picture. `tracks` is the map: where we think the gates are. Drones outside
        `mask` have no new picture."""
        m = self.model
        (
            m.position,
            m.velocity,
            m.attitude,
            m.rate,
            self.strength,
            self.delay,
            self.cov,
            self.unfit,
            self.used,
        ) = self._correct(found, tracks.middles, tracks.headings, tracks.count, mask)

    def _correct(
        self, found: Found, middles: Tensor, headings: Tensor, count: Tensor, mask: Tensor
    ):
        m, tracks = self.model, Tracks(self.room, middles, headings, count)
        corners = gate_corners(tracks)
        spot, middle, inside = self._expected(corners, tracks)
        gate = torch.arange(corners.shape[1], device=corners.device) // 4
        own = middle[:, gate]

        # How the corners would move in the picture if the drone were elsewhere or turned.
        turned = _rotation(m.attitude)
        body = quat.rotate_inverse(m.attitude[:, None], corners - m.position[:, None])
        far = body.norm(dim=-1).clamp(min=0.15)
        step = 0.01 * far[..., None]
        base, _ = self.lens.pixels(body)
        axes = torch.eye(3).to(body)
        by_body = torch.stack(
            [(self.lens.pixels(body + step * axes[i])[0] - base) / step for i in range(3)], -1
        )  # (n, k, 2, 3)
        h = torch.zeros(*spot.shape, SIZE).to(spot)
        h[..., PLACE] = -by_body @ turned.transpose(1, 2)[:, None]
        h[..., TILT] = by_body @ _cross_matrix(body)
        blur = by_body.square().sum((-1, -2)) / 2  # (pixels per metre)^2
        noise = CORNER_PX**2 + MAP_M**2 * blur
        doubt = ((h @ self.cov[:, None]) * h).sum(-1).amax(-1)  # pixels^2, from its own error

        # Which answer belongs to which corner: near it, and with its gate's middle the same way and
        # as far off. That second part hardly depends on where the drone thinks it is, and tells
        # the corners of one gate apart.
        gap = (found.spot[:, :, None] - spot[:, None]).norm(dim=-1)
        to_middle = own - spot
        aim = ((found.middle - found.spot)[:, :, None] - to_middle[:, None]).norm(dim=-1)
        reach = (TRUST_PX + 3 * torch.sqrt(noise + doubt)).clamp(max=60.0)
        aim_reach = AIM_PX + AIM_SHARE * to_middle.norm(dim=-1)
        cost = gap / reach[:, None] + AIM_WEIGHT * aim / aim_reach[:, None]
        never = (found.sure <= SURE)[..., None] | ~inside[:, None]
        never = never | (gap > reach[:, None]) | (aim > aim_reach[:, None])
        cost = cost.masked_fill(never, 1e9)
        best, which = cost.min(1)  # for each corner
        back = cost.argmin(2).gather(1, which)  # and that answer's own first choice
        paired = (best < 1e8) & (back == torch.arange(corners.shape[1], device=back.device))
        paired &= mask[:, None] & (far > 0.2)

        answers = (found.sure > SURE).sum(-1)
        fits = (paired.sum(-1) / answers.clamp(min=1)).clamp(max=1.0)
        telling = mask & (answers >= 3)
        unfit = torch.where(telling, 0.7 * self.unfit + 0.3 * (1 - fits), self.unfit)
        lost = (telling & (unfit > LOST))[:, None]
        doubts = torch.zeros_like(self.cov[:, 0])
        doubts[:, PLACE], doubts[:, SPEED], doubts[:, TILT] = LOST_M**2, LOST_MPS**2, LOST_RAD**2
        cov = self.cov + torch.diag_embed(doubts * lost)

        seen = found.spot.gather(1, which[..., None].expand(-1, -1, 2))
        off = torch.where(paired[..., None], seen - spot, 0.0)

        # Answers further off than they should be count for less.
        strange = off.norm(dim=-1) / torch.sqrt(noise + doubt)
        weight = paired * (2.0 / strange.clamp(min=2.0)) / noise
        hw = h * weight[..., None, None]
        info = torch.einsum("nkpi,nkpj->nij", hw, h)
        pull = torch.einsum("nkpi,nkp->ni", hw, off)
        # The usual update, (P^-1 + info)^-1, without inverting P.
        new = _solve(self.eye + cov @ info, cov)
        move = (new @ pull[..., None])[..., 0]

        # Skip an update that makes no sense, rather than be lost for good.
        fine = (move.isfinite() & (move.abs() < 5.0)).all(-1)[:, None]
        fine = fine & new.isfinite().all(-1).all(-1)[:, None]
        move = torch.where(fine, move, 0.0)
        new = torch.where(fine[..., None], new, self.cov)
        place = m.position + move[:, PLACE]
        held = m.on_ground[:, None]
        return (
            torch.cat((place[:, :2], place[:, 2:].clamp(max=-1e-6)), -1),
            torch.where(held, m.velocity, m.velocity + move[:, SPEED]),
            _turn(m.attitude, move[:, TILT]),
            torch.where(held, m.rate, m.rate + move[:, RATE]),
            (self.strength + move[:, STRENGTH]).clamp(-0.4, 0.4),
            (self.delay + move[:, DELAY]).clamp(-2.0, 2.0),
            0.5 * (new + new.transpose(1, 2)),
            unfit,
            paired.sum(-1),
        )
