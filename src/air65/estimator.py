"""Works out how each drone is moving from the gate corners in its pictures and the sticks it was sent.

An extended Kalman filter for n drones at once. Between pictures it flies the simulator's own model
of a typical Air65 with the sticks that were sent. Each picture then pulls that guess towards what
was seen. It is not told how strong its drone is, nor how late its sticks arrive: it works those out
on the way. Nothing here is learned.

Given no map, it makes one: gates it finds join what it keeps track of, with their own errors, and
every picture improves both the drone's place and theirs.
"""

import math

import torch
from torch import Tensor

from . import quat
from .camera import Lens, View
from .course import FAR_BELOW_M, Room, Tracks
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

# Making the map. Its zero is where the drone stands at the start, so that is known.
FIRST = {PLACE: 0.002, SPEED: 0.01, TILT: 0.01, RATE: 0.05, STRENGTH: 0.12, DELAY: 0.9}
OWN_CORNER_PX, OWN_MAP_M = 1.0, 0.01  # larger as the lens is slightly wrong; the map is not
FIND_PX = 10.0  # how large an opening has to look before it is put on the map
MIRROR_PX, MIRRORED = 1.6, 8.0  # when to think that a gate faces the other way, see _mirror()
APART_M = 1.0  # another gate can't be this near to one on the map
# The detector now and then takes a poster or a spot on a wall for a gate. So a gate only counts once
# FIRM more pictures showed it than failed to, and is dropped after DROP the other way.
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
        self,
        n: int,
        device,
        room: Room | None,  # with the size of the gates, if there are any
        lens: Lens,
        readout_s: float,
        drone: Drone = AIR65,
        own_map: int = 0,  # how many gates it can find by itself; 0 is flying by a given map
        map_m: float = MAP_M,  # typical error of the places it is given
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
        self.unfit = torch.zeros_like(self.mass)  # share of late answers that fit nothing
        self.flown = torch.zeros_like(self.mass)  # frames since it left the floor
        self.drift, self.start = (torch.zeros(size).to(like) for _ in range(2))
        for part, v in DRIFT.items():
            self.drift[part] = v**2
        for part, v in (FIRST if own_map else START).items():
            self.start[part] = v**2

        if self.model.position.is_cuda:
            self._doubt, self._correct = torch.compile(self._doubt), torch.compile(self._correct)
            self._correct_by_points = torch.compile(self._correct_by_points)
            self._find_gate = torch.compile(self._find_gate)
            self._mirror = torch.compile(self._mirror)
            self._weigh = torch.compile(self._weigh)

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
        far = self.middles.new_tensor([0.0, 0.0, FAR_BELOW_M])
        self.middles = torch.where(mask[:, None, None], far, self.middles)
        self.headings = self.headings.masked_fill(mask[:, None], 0.0)
        self.mirror = self.mirror.masked_fill(mask[:, None], 0.0)
        self.score = self.score.masked_fill(mask[:, None], 0.0)
        self.firm, self.needed = self.firm & ~mask[:, None], self.needed & ~mask[:, None]
        self.known, self.whole = self.known & ~mask[:, None], self.whole & ~mask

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
        """Takes in a picture. `tracks` is the map: where we think the gates are, unless it makes its
        own. Drones outside `mask` have no new picture."""
        m = self.model
        if self.own_map:
            self.headings, self.mirror, self.cov = self._mirror(found, mask)
            tracks = Tracks(self.room, self.middles, self.headings, self.known.sum(-1))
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
            middles,
            headings,
            spare,
            shown,
            clear,
        ) = self._correct(found, tracks.middles, tracks.headings, tracks.count, mask, self.whole)
        if self.own_map:
            self.middles, self.headings = middles, headings
            (
                self.middles,
                self.headings,
                self.mirror,
                self.score,
                self.known,
                self.firm,
                self.cov,
            ) = self._weigh(shown, clear)
            self.middles, self.headings, self.known, self.cov = self._find_gate(found, spare)

    @torch.no_grad()
    def correct_by_points(self, found: Found, points: Tensor, mask: Tensor) -> None:
        """Takes in a picture of single points (n, k, 3), such as the joints of pipes."""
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
        ) = self._correct_by_points(found, points, mask)

    def _correct_by_points(self, found: Found, points: Tensor, mask: Tensor):
        spot, inside = self._in_picture(points)
        _, _, far, h, blur = self._moves(points)
        noise = CORNER_PX**2 + self.map_m**2 * blur
        new, *_ = self._take_in(
            found, spot, torch.zeros_like(spot), inside, far, h, noise, mask, mask
        )
        return new

    def _moves(self, points: Tensor) -> tuple[Tensor, ...]:
        """How the points would move in the picture if the drone were elsewhere or turned."""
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
        blur = by_body.square().sum((-1, -2)) / 2  # (pixels per metre)^2
        return by_body, by_world, far, h, blur

    def _correct(
        self, found: Found, middles: Tensor, headings: Tensor, count: Tensor, mask: Tensor, whole
    ):
        tracks = Tracks(self.room, middles, headings, count)
        corners = gate_corners(tracks)
        spot, middle, inside = self._expected(corners, tracks)
        gate = torch.arange(corners.shape[1], device=corners.device) // 4
        _, by_world, far, h, blur = self._moves(corners)
        if self.own_map:
            each = torch.nn.functional.one_hot(gate, self.own_map).to(h)[None, :, None, :, None]
            side = torch.cat((-tracks.ahead, torch.zeros_like(tracks.ahead[..., :1])), -1)[:, gate]
            half = self.room.gate_opening_m / 2 * torch.tensor([-1.0, 1.0, 1.0, -1.0]).to(h)
            side = side * half.repeat(self.own_map)[None, :, None]  # how it moves as the gate turns
            to_gate = torch.cat((by_world, by_world @ side[..., None]), -1)
            h[..., SIZE:] = (to_gate[..., None, :] * each).flatten(-2)
        noise = CORNER_PX**2 + self.map_m**2 * blur
        if self.own_map:
            noise = OWN_CORNER_PX**2 + OWN_MAP_M**2 * blur
        new, move, paired, which = self._take_in(
            found, spot, middle[:, gate] - spot, inside, far, h, noise, mask, whole
        )
        spare = (found.sure > SURE) & mask[:, None]
        # Which gates this picture shows, and which it clearly should.
        shown = paired.unflatten(1, (-1, 4)).sum(-1) >= 3
        four = spot.unflatten(1, (-1, 4))
        wide = (four[:, :, 1] - four[:, :, 0]).norm(dim=-1)
        high = (four[:, :, 3] - four[:, :, 0]).norm(dim=-1)
        clear = inside.unflatten(1, (-1, 4)).all(-1) & mask[:, None]
        clear = clear & (wide > CLEAR_WIDE_PX) & (high > CLEAR_PX)
        if self.own_map:
            step = move[:, SIZE:].unflatten(-1, (-1, 4))
            middles, headings = middles + step[..., :3], headings + step[..., 3]
            taken = torch.zeros_like(found.sure).scatter_add(1, which, paired.to(found.sure))
            spare = spare & (taken == 0)
        return *new, middles, headings, spare, shown, clear

    def _take_in(
        self,
        found: Found,
        spot: Tensor,  # where the points should be in the picture
        to_middle: Tensor,  # and from there to the middles of their gates
        inside: Tensor,
        far: Tensor,
        h: Tensor,
        noise: Tensor,
        mask: Tensor,
        whole: Tensor,
    ) -> tuple[tuple[Tensor, ...], Tensor, Tensor, Tensor]:
        """What it believes after a picture, all the changes that made, which points were seen, and
        in which answers."""
        m = self.model
        doubt = ((h @ self.cov[:, None]) * h).sum(-1).amax(-1)  # pixels^2, from its own error

        # Which answer belongs to which corner: near it, and with its gate's middle the same way and
        # as far off. That second part hardly depends on where the drone thinks it is, and tells
        # the corners of one gate apart.
        gap = (found.spot[:, :, None] - spot[:, None]).norm(dim=-1)
        aim = ((found.middle - found.spot)[:, :, None] - to_middle[:, None]).norm(dim=-1)
        reach = (TRUST_PX + 3 * torch.sqrt(noise + doubt)).clamp(max=60.0)
        aim_reach = AIM_PX + AIM_SHARE * to_middle.norm(dim=-1)
        cost = gap / reach[:, None] + AIM_WEIGHT * aim / aim_reach[:, None]
        never = (found.sure <= SURE)[..., None] | ~inside[:, None]
        never = never | (gap > reach[:, None]) | (aim > aim_reach[:, None])
        cost = cost.masked_fill(never, 1e9)
        best, which = cost.min(1)  # for each corner
        back = cost.argmin(2).gather(1, which)  # and that answer's own first choice
        paired = (best < 1e8) & (back == torch.arange(spot.shape[1], device=back.device))
        paired = paired & mask[:, None] & (far > 0.2)

        answers = (found.sure > SURE).sum(-1)
        fits = (paired.sum(-1) / answers.clamp(min=1)).clamp(max=1.0)
        telling = mask & (answers >= 3)
        unfit = torch.where(telling, 0.7 * self.unfit + 0.3 * (1 - fits), self.unfit)
        if self.own_map:  # until it has them all, a gate that fits nothing is just a new one
            telling = telling & whole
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
            (
                torch.cat((place[:, :2], place[:, 2:].clamp(max=-1e-6)), -1),
                torch.where(held, m.velocity, m.velocity + move[:, SPEED]),
                _turn(m.attitude, move[:, TILT]),
                torch.where(held, m.rate, m.rate + move[:, RATE]),
                (self.strength + move[:, STRENGTH]).clamp(-0.4, 0.4),
                (self.delay + move[:, DELAY]).clamp(-2.0, 2.0),
                0.5 * (new + new.transpose(1, 2)),
                unfit,
                paired.sum(-1),
            ),
            move,
            paired,
            which,
        )

    def _weigh(self, shown: Tensor, clear: Tensor):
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

    def _mirror(self, found: Found, mask: Tensor):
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
            spot, _, inside = self._expected(gate_corners(tracks), tracks)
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

    def _find_gate(self, found: Found, spare: Tensor):
        """Puts a gate on each map if there are four spare corners that make one.

        Gates stand upright and are all of one size, so the nearer edge of an opening looks taller.
        That gives how far off each edge is, and so where the gate is and which way it faces."""
        m, opening = self.model, self.room.gate_opening_m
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
        size = (2 * reach.gather(1, members).mean(-1) / 2**0.5).clamp(min=1.0)  # pixels
        far = (middle - m.position).norm(dim=-1)

        fine = fine & (size > FIND_PX) & (off.amax(-1) < 8.0)
        fine = fine & (width < 2 * opening) & (across[:, 2].abs() < opening)
        fine = fine & (middle[:, 2] < -0.3) & ~self.known.all(-1)
        fine = fine & ((self.middles - middle[:, None]).norm(dim=-1) > APART_M).all(-1)

        slot = self.known.int().argmin(-1)
        here = torch.nn.functional.one_hot(slot, self.own_map).bool() & fine[:, None]
        # Its errors come from the drone's own, and from the corners.
        turned = _rotation(m.attitude)
        rel = middle - m.position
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
        cov = cov + torch.nn.functional.pad(blocks, (SIZE, 0, SIZE, 0))
        return (
            torch.where(here[..., None], middle[:, None], self.middles),
            torch.where(here, heading[:, None], self.headings),
            self.known | here,
            cov,
        )
