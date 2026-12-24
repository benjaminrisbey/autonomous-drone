"""Flying by camera: pictures in, corners found, position worked out, sticks sent."""

import math
from dataclasses import dataclass, replace

import torch
from torch import Tensor

from air65.physics import quat
from air65.physics.params import AIR65, Drone, Value
from air65.pilots.policy import Body, Policy, look, policy_input
from air65.pilots.real import REAL, Conditions, GateLink
from air65.tracks.circuit_race import CircuitRace
from air65.tracks.course import Tracks
from air65.tracks.race import Race
from air65.vision.camera import Lens
from air65.vision.detector import SURE, Found

from .ahead import Ahead
from .careful import Careful
from .estimator import Filter
from .eyes import READOUT_S, Draw, GateEyes, State
from .landing import Lander
from .mapping import GATES, Explorer
from .standing import NEEDS, find_place

VOLTAGE_ERROR_V = 0.02  # typical error of the battery reading


@dataclass
class _Belief:
    """What look() needs of a race, but as the filter sees it."""

    sim: Body
    next_gate: Tensor


def _tell(belief: _Belief, gates: Tracks, actions: Tensor) -> Tensor:
    return policy_input(look(belief, gates), actions)


def _through(before: Tensor, after: Tensor, gates: Tracks, next_gate: Tensor) -> Tensor:
    """Whether a move from `before` to `after` goes through the next gate."""
    i = next_gate[:, None, None]
    middle = gates.middles.gather(1, i.expand(-1, 1, 3))[:, 0]
    ahead = gates.ahead.gather(1, i.expand(-1, 1, 2))[:, 0]
    was = ((before - middle)[:, :2] * ahead).sum(-1)
    off = after - middle
    now = (off[:, :2] * ahead).sum(-1)
    return (was < 0) & (now >= 0) & (off.norm(dim=-1) < 0.6)


class Sight:
    """Stands where Link does, between the policy and the drones, but tells the policy only what can
    be worked out from pictures, the sticks sent, the battery's voltage, a map of the gates and a
    rough idea of where it starts."""

    link_type: type[GateLink] = GateLink
    eyes_type: type[GateEyes] = GateEyes
    filter_type: type[Filter] = Filter

    def __init__(
        self,
        race: Race,
        history: int,
        conditions: Conditions = REAL,
        seed: int = 0,
        draw: Draw = Draw.NONE,
        on_truth: bool = False,  # let the policy fly on the truth and the filter only watch
        find_gates: bool = False,  # no map: it has to make one on a slow first lap
        loop: bool = False,  # and before that, fly round the room rather than turn on the spot
        look_first: bool = False,  # work out from the first picture where it stands
        drone: Drone[Value] = AIR65,  # what the filter takes each one to be, but for its settings
        looks_ahead: bool = False,  # tell the policy where it will be when its action takes effect
    ):
        self.race, sim, self.drone = race, race.sim, drone
        self.history = history
        self.link = self.link_type(race, history, conditions, seed)
        self.eyes = self.eyes_type(race, seed, draw, conditions)
        self.lens = Lens(tilt_deg=conditions.camera_deg)  # as the filter believes it is
        self.explorer = Explorer(sim.n, sim.position, loop) if find_gates else None
        self.on_truth, self.look_first = on_truth, look_first
        self.measured_to = conditions.measured_to
        self.placed = torch.zeros(sim.n, dtype=torch.bool, device=sim.device)
        self._set_up()
        # Every picture has arrived after this many frames, even the latest ones.
        self.wait = conditions.video_frames[1] / 2 + conditions.video_frames[0] / 2 + 1
        self.expected = self.wait + sum(conditions.stick_frames) / 2
        self.looks_ahead = looks_ahead
        self._keep_sent(conditions.video_frames[1] + 1 + conditions.stick_frames[1])
        self.tick = 0
        self.age = torch.zeros(sim.n, device=sim.device)
        self.next_gate = race.next_gate.clone()
        self.passed = torch.zeros_like(self.next_gate)  # gates it believes it has flown through
        self.fresh = torch.ones(sim.n, dtype=torch.bool, device=sim.device)
        self._truth: State | None = None
        self._began: tuple[Tensor, Tensor, Tensor, Tensor] | None = None
        # For the flight log: what was found in the pictures that have just arrived, and for which
        # drones.
        self.found: tuple[Found, Tensor] | None = None

    @property
    def truth(self) -> State:
        """Where the drones really were at the time of what the filter believes."""
        if self._truth is None:
            raise ValueError("only a simulated flight knows the truth, and only once it has seen")
        return self._truth

    @property
    def began(self) -> tuple[Tensor, Tensor, Tensor, Tensor]:
        """What the filter was last started from: position, velocity, attitude and charge. The
        flight log keeps it."""
        if self._began is None:
            raise ValueError("the filter has not been started yet: see() does that")
        return self._began

    def typical(self) -> Drone[Value]:
        """What the filter flies between two pictures."""
        return replace(self.drone, controller=self.race.sim.controller.cfg)

    def _keep_sent(self, latest: int) -> None:
        """Makes room for the actions of the last `latest` frames, as many as may not have shown in
        a picture yet, and a few more, as the filter can be wrong."""
        like = self.race.sim.position
        self.sent = like.new_zeros(len(like), latest + 5, 4)
        self.ahead = Ahead(self.filter, latest) if self.looks_ahead else None

    # What depends on the kind of track. A subclass can change these, and map().

    def _set_up(self) -> None:
        sim, own = self.race.sim, GATES if self.explorer else 0
        self.filter = self.filter_type(
            sim.n, sim.device, self.race.room, self.lens, READOUT_S, self.typical(), own_map=own
        )
        self._tell, self._through = _tell, _through
        if sim.position.is_cuda:
            self._tell, self._through = torch.compile(_tell), torch.compile(_through)

    def _take_in(self, found: Found, gates: Tracks, taken: Tensor) -> None:
        if self.look_first and not self.explorer:
            self._place(found, gates.corners().flatten(1, 2), taken)
        self.filter.correct(found, gates, taken)

    def _place(self, found: Found, marks: Tensor, taken: Tensor) -> None:
        """Puts a drone that hasn't left the floor yet where its first picture says it is."""
        f = self.filter
        stands = (f.position[:, 2] > -0.01) & (f.velocity.norm(dim=-1) < 0.1)
        self.placed = self.placed | ~stands
        new = ~self.placed & taken & ((found.sure > SURE).sum(-1) >= NEEDS)
        if new.any():
            place, attitude = find_place(found, marks, self.lens, f.position, f.attitude)
            known = f.delay
            f.reset(new, place, torch.zeros_like(place), attitude, f.model.charge.clone())
            f.delay = known
            self.placed = self.placed | new

    def gates_in(self, gates: Tracks) -> Tensor:
        """How many gates there are in a lap."""
        return gates.count

    def _seen(self, belief: Filter | Ahead, next_gate: Tensor, gates: Tracks) -> Tensor:
        """What the policy is told, by what is believed about the drones."""
        return self._tell(_Belief(belief, next_gate), gates, self.actions[:, : self.history])

    def _told(self, gates: Tracks) -> Tensor:
        if self.ahead is None:
            return self._seen(self.filter, self.next_gate, gates)

        def after(start: Tensor, end: Tensor, gate: Tensor) -> Tensor:
            return (gate + self._through(start, end, gates, gate)) % self.gates_in(gates)

        at, still = self.expected + self.filter.delay, self.wait + 1 - self.age
        self.ahead.fly(self.sent, at, still, self.next_gate, after)
        return self._seen(self.ahead, self.ahead.next_gate, gates)

    @torch.no_grad()
    def forget(self, mask: Tensor) -> None:
        """Call for drones that have been put back."""
        self.link.forget(mask)
        self.fresh = self.fresh | mask
        self.placed = self.placed & ~mask

    def _begin(self) -> None:
        sim, some, random = self.race.sim, self.fresh, self.eyes.random

        def wrong(size: float) -> Tensor:
            like = sim.position
            if self.explorer:  # wherever it stands is where its map begins
                return torch.zeros_like(like)
            return size * torch.randn(like.shape, generator=random, device=like.device)

        flying = (~sim.on_ground)[:, None]
        flat = torch.tensor([1.0, 1.0, 0.0], device=sim.device)
        turn = math.radians(3) * wrong(1.0) * torch.where(flying, 1.0, 1 - flat)
        self._began = (
            sim.position + wrong(0.05) * torch.where(flying, 1.0, flat),
            sim.velocity + wrong(0.05) * flying,
            quat.integrate(sim.attitude, turn, 1.0),
            sim.charge.clone(),
        )
        self.filter.reset(some, *self._began)
        if self.measured_to is not None:
            off = 2 * torch.rand(sim.n, generator=random, device=sim.device) - 1
            own = self.link.video_delay + 1 + self.link.stick_delay + self.measured_to * off
            self.filter.delay = torch.where(some, own - self.expected, self.filter.delay)
        self.sent = self.sent.masked_fill(some[:, None, None], 0.0)
        self.age = self.age.masked_fill(some, 0.0)
        self.next_gate = torch.where(some, self.race.next_gate, self.next_gate)
        self.passed = self.passed.masked_fill(some, 0)
        if self.explorer:
            w, _, _, z = sim.attitude.unbind(-1)
            self.explorer.begin(some, sim.position, 2 * torch.atan2(z, w))

    def map(self) -> Tracks:
        """Where it has been told the gates are, or has found them."""
        if self.explorer:
            return self.explorer.tracks(self.filter)
        mine, link = self.race.mine, self.link
        return Tracks(
            self.race.room,
            mine.middles + link.gate_off,
            mine.headings + link.gate_turned,
            mine.count,
        )

    @torch.no_grad()
    def see(self) -> Tensor:
        """What the policy is told now."""
        if self.fresh.any():
            self._begin()
        delay = self.link.video_delay + 1
        truth = self._truth = self.eyes.then(delay, self.fresh)
        self.fresh = torch.zeros_like(self.fresh)
        gates, f = self.map(), self.filter

        before = f.position.clone()
        f.predict(self.sent, self.expected, moving=self.age > self.wait)
        self.age = self.age + 1

        taken = (3 * (self.tick - delay)) % 5 < 3  # 60 pictures for 100 radio frames
        self.tick += 1
        self.found = None
        if taken.any():
            self.found = self.eyes.picture(truth, taken), taken
            self._take_in(self.found[0], gates, taken)
        self._count(before, gates)

        noise = torch.randn(self.race.sim.n, generator=self.eyes.random, device=before.device)
        f.read_voltage(self.race.sim.voltage + VOLTAGE_ERROR_V * noise)
        if self.on_truth:
            return self.link.see()
        return self._told(gates)

    def _count(self, before: Tensor, gates: Tracks) -> None:
        """Moves on to the next gate when it believes it has flown through this one."""
        through = self._through(before, self.filter.position, gates, self.next_gate)
        if self.explorer:
            through = through & self.explorer.done
        self.next_gate = (self.next_gate + through) % self.gates_in(gates)
        self.passed = self.passed + through

    @torch.no_grad()
    def send(self, action: Tensor) -> Tensor:
        """Takes the policy's action and returns the sticks that reach the drones now."""
        self.sent = torch.cat((action.clamp(-2.0, 2.0)[:, None], self.sent[:, :-1]), 1)
        return self.link.send(action)

    @property
    def actions(self) -> Tensor:
        """The last actions, newest first."""
        return self.link.actions


def lander_for(race: Race | CircuitRace, policy: Policy | None) -> Lander | Careful:
    """What flies when no policy does."""
    careful = policy is None or isinstance(race, CircuitRace)
    return (Careful if careful else Lander)(race.sim.n, race.sim.position)


class SeeingPilot:
    """Flies a race with a trained policy, by camera. With `laps`, it lands after that many.

    Without a policy it takes off, hovers for `hover_s`, flies the laps slowly and lands."""

    def __init__(
        self,
        race: Race,
        policy: Policy | None,
        conditions: Conditions = REAL,
        seed: int = 0,
        laps: int | None = None,
        hover_s: float = 0.0,
        sight_type: type[Sight] = Sight,
        **sight,
    ):
        self.laps, self.hover_s = laps, hover_s
        self.lander = lander_for(race, policy)
        self.policy = policy.to(race.sim.device, race.sim.dtype) if policy else None
        history, ahead = (policy.history, bool(policy.looks_ahead)) if policy else (1, False)
        self.sight = sight_type(race, history, conditions, seed, looks_ahead=ahead, **sight)

    def forget(self, mask: Tensor) -> None:
        """Call for drones that have been put back."""
        self.sight.forget(mask)
        self.lander.forget(mask)

    @property
    def late_s(self) -> float:
        """How much older what the filter believes is than the moment the sticks take effect."""
        return self.sight.expected * self.sight.filter.model.stick_dt

    @property
    def careful(self) -> Careful:
        """The pilot that flies a whole flight when there is no policy."""
        if not isinstance(self.lander, Careful):
            raise TypeError("this pilot has a policy and gates, so it only has a Lander")
        return self.lander

    @torch.no_grad()
    def warm_up(self) -> None:
        """Does now what a flight would else have to wait for in the middle: compiling the landing,
        or planning the careful pilot's line."""
        sight = self.sight
        if not isinstance(self.lander, Careful):
            self.lander.action(sight.filter, sight.map(), self.late_s)
        elif not sight.explorer:  # whose map isn't made yet
            self.lander.plan(sight.map(), sight.filter.lens)

    @torch.no_grad()
    def sticks(self) -> Tensor:
        sight, lander, late = self.sight, self.lander, self.late_s
        told = sight.see()
        if not self.policy:
            gates, careful = sight.map(), self.careful
            if (new := ~careful.down).any():
                careful.take_off(new, sight.filter, gates, self.laps or 0, self.hover_s)
            return sight.send(self._land())
        action = self.policy.act(told)
        if (explorer := sight.explorer) and not (was := explorer.done).all():
            slowly = explorer.action(sight.filter, late)
            sight.filter.keep(explorer.been())
            action = torch.where(was[:, None], action, slowly)
            new = explorer.done & ~was  # it is just past its first gate again
            sight.next_gate = torch.where(new, 1, sight.next_gate)
            sight.passed = torch.where(new, 1, sight.passed)
            sight.filter.finish_map(new)
        if self.laps is not None:
            gates = sight.map()
            count = sight.gates_in(gates)
            new = (sight.passed > self.laps * count) & ~lander.down
            if new.any():
                lander.begin(new, sight.filter, gates, (sight.next_gate - 1) % count)
            if lander.down.any():
                action = torch.where(lander.down[:, None], self._land(), action)
        return sight.send(action)

    def _land(self) -> Tensor:
        """What to send to the drones that no policy flies now."""
        sight = self.sight
        if isinstance(self.lander, Careful):
            return self.lander.action(sight.filter, sight.sent, sight.expected)
        return self.lander.action(sight.filter, sight.map(), self.late_s)
