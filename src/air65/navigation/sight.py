"""Flying by camera: pictures in, corners found, position worked out, sticks sent."""

import math
from abc import ABC, abstractmethod
from collections.abc import Generator
from dataclasses import dataclass, replace
from typing import override

import torch
from torch import Tensor

from air65.physics import quat
from air65.physics.params import AIR65, Drone, Value
from air65.pilots.policy import Body, Policy, Wants, look, policy_input, to_action
from air65.pilots.real import REAL, Conditions, GateLink, Link
from air65.tracks.circuit import Circuits
from air65.tracks.circuit_race import CircuitRace
from air65.tracks.course import Tracks
from air65.tracks.race import Race
from air65.vision.camera import Lens
from air65.vision.detector import SURE, Found

from .ahead import Ahead
from .careful import Careful
from .estimator import Filter
from .eyes import INVENTED, READOUT_S, Draw, Eyes, GateEyes, State, filmed
from .landing import Lander
from .mapping import GATES, Explorer
from .slopes import PLACE, SPEED
from .standing import AT_ONCE, PICTURES, SEEN, Place, lens_of, put_together, search

VOLTAGE_ERROR_V = 0.02  # typical error of the battery reading
FROZEN_S = (0.05, 0.25)  # how long video stands still: a flight without any for 0.3 s is stopped
# It then takes off once this many of the things it saw from there were where they should be, and
# this share of them all, less those that its detector usually makes up. Fewer are if it stands
# somewhere else, or looks another way.
ENOUGH, SHARE = 20, 0.7
GIVES_UP_S = 2.0  # and a flight ends if they haven't been by then
# A real flight that a policy flies is ended when for so long no picture agreed with where the drone
# believes it is: one in which this share of what it sees, and no fewer than two, fits.
UNSURE_S, FIT = 0.5, 0.35


@dataclass
class _Belief:
    """What look() needs of a race, but as the filter sees it."""

    sim: Body
    next_gate: Tensor


def _tell(belief: _Belief, gates: Tracks, actions: Tensor) -> Tensor:
    return policy_input(look(belief, gates), actions)


def _crosses(before: Tensor, after: Tensor, gates: Tracks, next_gate: Tensor) -> Tensor:
    """Whether a move from `before` to `after` goes through the next gate."""
    i = next_gate[:, None, None]
    middle = gates.middles.gather(1, i.expand(-1, 1, 3))[:, 0]
    ahead = gates.ahead.gather(1, i.expand(-1, 1, 2))[:, 0]
    was = ((before - middle)[:, :2] * ahead).sum(-1)
    off = after - middle
    now = (off[:, :2] * ahead).sum(-1)
    return (was < 0) & (now >= 0) & (off.norm(dim=-1) < 0.6)


class Sight[R: (Race, CircuitRace), M: (Tracks, Circuits)](ABC):
    """Stands where Link does, between the policy and the drones, but tells the policy only what can
    be worked out from pictures, the sticks sent, the battery's voltage, a map of the track and a
    rough idea of where it starts.

    A sight is made of two halves. One knows the kind of track, R, and its map, M: OfGates here,
    or OfJoints in joint_sight.py. The other knows where the pictures come from: Simulated here,
    or Live in flight/remote.py.
    """

    filter_type: type[Filter] = Filter
    invented: float  # how many things its detector typically makes up in each picture
    filter: Filter  # what it believes about the drones: _set_up() makes it

    def __init__(
        self,
        race: R,
        wants: Wants,  # what its policy is told: see wanted_by()
        lens: Lens,  # as the filter believes it is
        wait: float,  # every picture has arrived after this many frames, even the latest ones
        expected: float,  # the action in force at the moment of a picture was sent so many ago
        latest: int,  # and no action takes more frames than this to show in a picture
        *,
        find_gates: bool = False,  # no map: it has to make one on a slow first lap
        loop: bool = False,  # and before that, fly round the room rather than turn on the spot
        look_first: bool = False,  # work out from the first picture where it stands
        drone: Drone[Value] = AIR65,  # what the filter takes each one to be, but for its settings
    ) -> None:
        self.race, sim, self.drone = race, race.sim, drone
        self.wants, self.lens = wants, lens
        self.explorer = Explorer(sim.n, sim.position, loop) if find_gates else None
        self.look_first = look_first
        self.placed = torch.zeros(sim.n, dtype=torch.bool, device=sim.device)
        self.pictures = torch.zeros(sim.n, dtype=torch.long, device=sim.device)  # seen until then
        self.first: tuple[Tensor, Tensor] | None = None  # the last PICTURES of those
        # For which drones it is looking for a place in those, and which of them haven't been put
        # back since.
        self.searches: list[tuple[Tensor, Tensor, Generator[Place | None]]] = []
        self._set_up()
        self.wait, self.expected = wait, expected
        self._keep_sent(latest)
        self.age = torch.zeros(sim.n, device=sim.device)
        self.next_gate = race.next_gate.clone()
        self.passed = torch.zeros_like(self.next_gate)  # gates it believes it has flown through
        self.fresh = torch.ones(sim.n, dtype=torch.bool, device=sim.device)
        self._truth: State | None = None
        self._began: tuple[Tensor, Tensor, Tensor, Tensor] | None = None
        # For the flight log: what was found in the pictures that have just arrived, and for which
        # drones. And when that picture was taken, in seconds since the start, if anyone knows.
        self.found: tuple[Found, Tensor] | None = None
        self.taken_at: float | None = None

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

    @property
    def lap_gates(self) -> Tensor:
        """How many gates there are in a lap of its map."""
        return self.gates_in(self.map())

    def typical(self) -> Drone[Value]:
        """What the filter flies between two pictures."""
        return replace(self.drone, controller=self.race.sim.controller.cfg)

    def _keep_sent(self, latest: int) -> None:
        """Makes room for the actions of the last `latest` frames, as many as may not have shown in
        a picture yet, and a few more, as the filter can be wrong."""
        like = self.race.sim.position
        self.sent = like.new_zeros(len(like), latest + 5, 4)
        self.ahead = Ahead(self.filter, latest) if self.wants.looks_ahead else None

    # What depends on the kind of track.

    @abstractmethod
    def _set_up(self) -> None:
        """Makes the filter, and whatever else this kind of track needs."""

    @abstractmethod
    def map(self) -> M:
        """Where it has been told the track is, or has found it."""

    @abstractmethod
    def _take_in(self, found: Found, gates: M, taken: Tensor) -> None:
        """Corrects what the filter believes by the pictures of the drones in `taken`."""

    @abstractmethod
    def _through(self, before: Tensor, after: Tensor, gates: M, gate: Tensor) -> Tensor:
        """Whether a move from `before` to `after` goes through gate number `gate`."""

    @abstractmethod
    def gates_in(self, gates: M) -> Tensor:
        """How many gates there are in a lap."""

    @abstractmethod
    def _seen(self, belief: Filter | Ahead, next_gate: Tensor, gates: M) -> Tensor:
        """What the policy is told, by what is believed about the drones."""

    # What depends on where the pictures come from.

    @property
    @abstractmethod
    def actions(self) -> Tensor:
        """The last actions, newest first."""

    @abstractmethod
    def see(self) -> Tensor:
        """What the policy is told now."""

    @abstractmethod
    def _pass_on(self, action: Tensor) -> Tensor:
        """Sends the policy's action on its way, and returns the sticks that reach the drones
        now."""

    # And what is the same for all of them.

    def forget(self, mask: Tensor) -> None:
        """Call for drones that have been put back."""
        self.fresh = self.fresh | mask
        self.placed = self.placed & ~mask
        self.pictures = self.pictures * ~mask
        self.searches = [(rows, still & ~mask[rows], on) for rows, still, on in self.searches]

    def _place(self, found: Found, marks: Tensor, taken: Tensor) -> None:
        """Puts a drone that hasn't left the floor yet where its first pictures say it is, once
        there are enough of them. If they don't say so clearly, it waits for as many again."""
        self.placed = self.placed | ~self.filter.model.on_ground
        if self.first is None:
            many = self.filter.n, PICTURES, SEEN
            self.first = found.spot.new_zeros(*many, 2), found.sure.new_zeros(many)
        new = ~self.placed & taken
        if not new.any():
            return
        (spots, sure), rows = self.first, new.nonzero()[:, 0]
        slot = self.pictures[rows] % PICTURES
        count = min(found.sure.shape[1], SEEN)  # not the same in every picture of a real drone
        sure[rows, slot] = 0.0
        spots[rows, slot, :count] = found.spot[rows, :count].to(spots)
        sure[rows, slot, :count] = found.sure[rows, :count].to(sure)
        self.pictures = self.pictures + new
        rows = (new & (self.pictures % PICTURES == 0)).nonzero()[:, 0]
        for some in rows.split(AT_ONCE) if len(rows) else ():
            still = torch.ones_like(some, dtype=torch.bool)
            self.searches.append((some, still, self._search(some, marks)))

    def _search(self, rows: Tensor, marks: Tensor) -> Generator[Place | None]:
        """Looks for the place of these drones, a little in each frame."""
        if self.first is None:
            raise ValueError("there are no pictures to search yet")
        spots, sure = self.first
        both = put_together(spots[rows], sure[rows])
        # Where it was told that it stands. By now the filter may believe something else, because it
        # takes one joint for another as long as it isn't placed.
        told, _, facing, _ = self.began
        floor = told[rows] * told.new_tensor([1.0, 1.0, 0.0])
        lens, facing, marks = lens_of(self.lens, rows, len(told)), facing[rows], marks[rows]
        yield None
        for found in search(both, marks, lens, floor, facing):
            if not found:
                yield None
                continue
            place, attitude, clear = found
            yield place, attitude, clear & (both.sure > SURE).any(-1)

    def _search_on(self) -> None:
        """Does the next step of each search, and puts the drones there that one has ended for.
        Call it in each frame, whether or not a picture has come."""
        f, going = self.filter, []
        for rows, still, steps in self.searches:
            if not (found := next(steps)):
                going.append((rows, still, steps))
                continue
            there, way, clear = found
            place, attitude = f.position.clone(), f.attitude.clone()
            place[rows], attitude[rows] = there, way
            placed = torch.zeros_like(self.placed)
            placed[rows] = clear & still
            placed = placed & ~self.placed
            known = f.delay
            f.reset(placed, place, torch.zeros_like(place), attitude, f.model.charge.clone())
            f.delay = known
            self.placed = self.placed | placed
        self.searches = going

    def itself(self) -> Tensor:
        """What the filter has worked out about its drone (n, ITSELF): how much stronger than usual
        it is, how much later it obeys, how much more the air slows it, how unsure the filter is of
        its place and speed, and how little the pictures fit. Each is roughly between -1 and 1."""
        f = self.filter
        unsure = 10 * f.doubt_of(PLACE).clamp(max=0.5), 2 * f.doubt_of(SPEED).clamp(max=2.0)
        return torch.stack((5 * f.strength, 0.5 * f.delay, 3 * f.drag, *unsure, f.unfit), -1)

    def _told(self, gates: M) -> Tensor:
        race = self._race_told(gates)
        return torch.cat((race, self.itself()), -1) if self.wants.knows_itself else race

    def _race_told(self, gates: M) -> Tensor:
        """The race as it was at the last picture, or for a policy that looks ahead, as it will be
        when its action takes effect."""
        if self.ahead is None:
            return self._seen(self.filter, self.next_gate, gates)

        def after(start: Tensor, end: Tensor, gate: Tensor) -> Tensor:
            return (gate + self._through(start, end, gates, gate)) % self.gates_in(gates)

        at, still = self.expected + self.filter.delay, self.wait + 1 - self.age
        self.ahead.fly(self.sent, at, still, self.next_gate, after)
        return self._seen(self.ahead, self.ahead.next_gate, gates)

    def _count(self, before: Tensor, gates: M) -> None:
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
        return self._pass_on(action)


class OfGates(Sight[Race, Tracks], ABC):
    """The half of a sight that knows gates: it looks for their corners, and its map is a track,
    as it was told or as it finds it."""

    invented = INVENTED

    @abstractmethod
    def _off(self) -> tuple[Tensor, Tensor]:
        """How far out the map it was told is: the middle of each gate (n, g, 3) in metres, and its
        heading (n, g) in radians."""

    @override
    def _set_up(self) -> None:
        sim, own = self.race.sim, GATES if self.explorer else 0
        self.filter = self.filter_type(
            sim.n, sim.device, self.race.room, self.lens, READOUT_S, self.typical(), own_map=own
        )
        self._tell, self._cross = _tell, _crosses
        if sim.position.is_cuda:
            self._tell, self._cross = torch.compile(_tell), torch.compile(_crosses)

    @override
    def map(self) -> Tracks:
        """Where it has been told the gates are, or has found them."""
        if self.explorer:
            return self.explorer.tracks(self.filter)
        mine, (off, turned) = self.race.mine, self._off()
        return Tracks(self.race.room, mine.middles + off, mine.headings + turned, mine.count)

    @override
    def _take_in(self, found: Found, gates: Tracks, taken: Tensor) -> None:
        if self.look_first and not self.explorer:
            self._place(found, gates.corners().flatten(1, 2), taken)
        self.filter.correct(found, gates, taken)

    @override
    def _through(self, before: Tensor, after: Tensor, gates: Tracks, gate: Tensor) -> Tensor:
        return self._cross(before, after, gates, gate)

    @override
    def gates_in(self, gates: Tracks) -> Tensor:
        return gates.count

    @override
    def _seen(self, belief: Filter | Ahead, next_gate: Tensor, gates: Tracks) -> Tensor:
        actions = self.actions[:, : self.wants.history]
        return self._tell(_Belief(belief, next_gate), gates, actions)


type AnyLink = Link[Race] | Link[CircuitRace]
type AnyEyes = Eyes[Race] | Eyes[CircuitRace]


class Simulated[R: (Race, CircuitRace), M: (Tracks, Circuits), L: AnyLink, E: AnyEyes](
    Sight[R, M], ABC
):
    """The half of a sight that flies in the simulator. Its eyes, of kind E, take the pictures, and
    its link, of kind L, makes them old and the sticks late, as a real drone's are."""

    def __init__(
        self,
        race: R,
        wants: Wants,
        conditions: Conditions = REAL,
        seed: int = 0,
        draw: Draw = Draw.NONE,
        on_truth: bool = False,  # let the policy fly on the truth and the filter only watch
        find_gates: bool = False,
        loop: bool = False,
        look_first: bool = False,
        drone: Drone[Value] = AIR65,
    ) -> None:
        if on_truth and wants.knows_itself:
            raise ValueError("what is told of the truth says nothing about the drone itself")
        self.link = self._new_link(race, Wants(wants.history), conditions, seed)
        self.eyes = self._new_eyes(race, seed, draw, conditions)
        self.on_truth, self.conditions = on_truth, conditions
        self.tick = 0
        self.frozen = race.sim.position.new_zeros(race.sim.n)  # frames until its video goes on
        video, sticks = conditions.video_frames, conditions.stick_frames
        wait = video[1] / 2 + video[0] / 2 + 1
        super().__init__(
            race,
            wants,
            Lens(tilt_deg=conditions.camera_deg),
            wait,
            wait + sum(sticks) / 2,
            video[1] + 1 + sticks[1],
            find_gates=find_gates,
            loop=loop,
            look_first=look_first,
            drone=drone,
        )

    @abstractmethod
    def _new_link(self, race: R, wants: Wants, conditions: Conditions, seed: int) -> L:
        """The link for this kind of race. It is only asked for the last actions: this sight makes
        up for the delays itself, so the link keeps them."""

    @abstractmethod
    def _new_eyes(self, race: R, seed: int, draw: Draw, conditions: Conditions) -> E:
        """The eyes for this kind of race."""

    @property
    @override
    def actions(self) -> Tensor:
        return self.link.actions

    @override
    def _pass_on(self, action: Tensor) -> Tensor:
        return self.link.send(action)

    @override
    @torch.no_grad()
    def forget(self, mask: Tensor) -> None:
        self.link.forget(mask)
        super().forget(mask)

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
        if (measured_to := self.conditions.measured_to) is not None:
            off = 2 * torch.rand(sim.n, generator=random, device=sim.device) - 1
            own = self.link.video_delay + 1 + self.link.stick_delay + measured_to * off
            self.filter.delay = torch.where(some, own - self.expected, self.filter.delay)
        self.sent = self.sent.masked_fill(some[:, None, None], 0.0)
        self.age = self.age.masked_fill(some, 0.0)
        self.frozen = self.frozen.masked_fill(some, 0.0)
        self.next_gate = torch.where(some, self.race.next_gate, self.next_gate)
        self.passed = self.passed.masked_fill(some, 0)
        if self.explorer:
            w, _, _, z = sim.attitude.unbind(-1)
            self.explorer.begin(some, sim.position, 2 * torch.atan2(z, w))

    def freeze(self) -> Tensor:
        """Whose video stands still in this frame, so that nothing new is in it."""
        dt, (short, long) = self.race.sim.stick_dt, FROZEN_S
        chance = torch.rand(
            2, len(self.frozen), generator=self.eyes.random, device=self.frozen.device
        )
        begins = (self.frozen <= 0) & (chance[0] < self.conditions.freezes * dt)
        lasts = (short + (long - short) * chance[1]) / dt
        self.frozen = torch.where(begins, lasts, self.frozen - 1)
        return self.frozen > 0

    @override
    @torch.no_grad()
    def see(self) -> Tensor:
        if self.fresh.any():
            self._begin()
        delay = self.link.video_delay + 1
        truth = self._truth = self.eyes.then(delay, self.fresh)
        self.fresh = torch.zeros_like(self.fresh)
        gates, f = self.map(), self.filter

        before = f.position.clone()
        f.predict(self.sent, self.expected, moving=self.age > self.wait)
        self.age = self.age + 1

        taken = filmed(self.tick - delay)
        if self.conditions.freezes:
            taken = taken & ~self.freeze()
        self.tick += 1
        self.found = None
        if taken.any():
            self.found = self.eyes.picture(truth, taken), taken
            self._take_in(self.found[0], gates, taken)
        self._search_on()
        self._count(before, gates)

        noise = torch.randn(self.race.sim.n, generator=self.eyes.random, device=before.device)
        f.read_voltage(self.race.sim.voltage + VOLTAGE_ERROR_V * noise)
        if self.on_truth:
            return self.link.see()
        return self._told(gates)


class GateSight(Simulated[Race, Tracks, GateLink, GateEyes], OfGates):
    """Flies through gates by camera, in the simulator."""

    @override
    def _new_link(self, race: Race, wants: Wants, conditions: Conditions, seed: int) -> GateLink:
        return GateLink(race, wants, conditions, seed)

    @override
    def _new_eyes(self, race: Race, seed: int, draw: Draw, conditions: Conditions) -> GateEyes:
        return GateEyes(race, seed, draw, conditions)

    @override
    def _off(self) -> tuple[Tensor, Tensor]:
        return self.link.gate_off, self.link.gate_turned


type AnySight = Sight[Race, Tracks] | Sight[CircuitRace, Circuits]


def wanted_by(policy: Policy | None) -> Wants:
    """What a sight has to be made for if this policy is to fly on it. Without a policy the careful
    pilot flies, which asks for nothing."""
    return policy.wants if policy else Wants(1)


def lander_for(race: Race | CircuitRace, policy: Policy | None) -> Lander | Careful:
    """What flies when no policy does."""
    careful = policy is None or isinstance(race, CircuitRace)
    return (Careful if careful else Lander)(race.sim.n, race.sim.position)


class SeeingPilot[S: AnySight]:
    """Flies a race by camera, on a sight that was made for its policy: see wanted_by(). With
    `laps`, it lands after that many, and round pipes flies back to where it started for that. Set
    to 0 during a flight, that makes it land at once.

    Without a policy it takes off, hovers for `hover_s`, flies the laps slowly and lands."""

    def __init__(
        self, sight: S, policy: Policy | None, laps: int | None = None, hover_s: float = 0.0
    ) -> None:
        if sight.wants != (wanted := wanted_by(policy)):
            raise ValueError(
                f"the sight was made for {sight.wants}, and this policy wants {wanted}: "
                "see wanted_by()"
            )
        sim = sight.race.sim
        self.sight, self.laps, self.hover_s = sight, laps, hover_s
        self.lander = lander_for(sight.race, policy)
        self.policy = policy.to(sim.device, sim.dtype) if policy else None
        # Which drones stand on the floor until their pictures say where that is, how many things
        # those have shown, and how many of them were where they should be.
        self.looking = torch.full((sim.n,), self._looks_first, device=sim.device)
        self.shown, self.agreed = torch.zeros(2, sim.n, device=sim.device)

    @property
    def _looks_first(self) -> bool:
        return self.sight.look_first and not self.sight.explorer

    def forget(self, mask: Tensor) -> None:
        """Call for drones that have been put back."""
        self.sight.forget(mask)
        self.lander.forget(mask)
        self.looking = self.looking | (mask & self._looks_first)
        self.shown, self.agreed = self.shown * ~mask, self.agreed * ~mask

    def _look(self) -> None:
        """Lets drones go that have found out where they stand, once their next pictures agree."""
        sight = self.sight
        if not sight.found:
            return
        found, taken = sight.found
        taken = taken & sight.placed
        self.shown = self.shown + taken * ((found.sure > SURE).sum(-1) - sight.invented)
        self.agreed = self.agreed + taken * sight.filter.used
        agrees = (self.agreed >= ENOUGH) & (self.agreed >= SHARE * self.shown)
        self.looking = self.looking & ~agrees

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

    def _gates(self) -> Tracks:
        """The map, for a Lander: that only lands where there are gates."""
        course = self.sight.map()
        if not isinstance(course, Tracks):
            raise TypeError("a Lander lands among gates, and this pilot's map is of pipes")
        return course

    @torch.no_grad()
    def warm_up(self) -> None:
        """Does now what a flight would else have to wait for in the middle: compiling the landing,
        or planning the careful pilot's line."""
        sight = self.sight
        if not isinstance(self.lander, Careful):
            self.lander.action(sight.filter, self._gates(), self.late_s)
        elif not sight.explorer:  # whose map isn't made yet
            self.lander.plan(sight.map(), sight.filter.lens)

    @torch.no_grad()
    def sticks(self) -> Tensor:
        sight, lander, late = self.sight, self.lander, self.late_s
        placed = sight.placed.clone()
        told = sight.see()
        idle = to_action(torch.zeros_like(sight.sent[:, 0]))
        if self._looks_first:
            if self.policy and isinstance(lander, Careful):
                new = sight.placed & ~placed & self.looking
                if new.any():
                    lander.stands(new, sight.filter, sight.map())
            self._look()
            if self.looking.all():
                return sight.send(idle)
        if not self.policy:
            gates, careful = sight.map(), self.careful
            if (new := ~(careful.down | self.looking)).any():
                careful.take_off(new, sight.filter, gates, self.laps or 0, self.hover_s)
            return sight.send(torch.where(self.looking[:, None], idle, self._land()))
        action = torch.where(self.looking[:, None], idle, self.policy.act(told))
        if (explorer := sight.explorer) and not (was := explorer.done).all():
            slowly = explorer.action(sight.filter, late)
            sight.filter.keep(explorer.been())
            action = torch.where(was[:, None], action, slowly)
            new = explorer.done & ~was  # it is just past its first gate again
            sight.next_gate = torch.where(new, 1, sight.next_gate)
            sight.passed = torch.where(new, 1, sight.passed)
            sight.filter.finish_map(new)
        if self.laps is not None:
            count, course = sight.lap_gates, sight.map()
            more = sight.passed - self.laps * count
            new = (more > 0) & ~lander.down
            if new.any():
                if isinstance(lander, Careful) and isinstance(course, Circuits):
                    # The policy flies on to a place where slowing down goes well, if there is time.
                    near = course.slow_from if self.laps else None
                    if near is not None:
                        new = new & course.past(near, more, sight.filter.position)
                    lander.begin(new, sight.filter, course, near)
                elif isinstance(lander, Lander):
                    last = (sight.next_gate - 1) % count
                    lander.begin(new, sight.filter, self._gates(), last)
            if lander.down.any():
                action = torch.where(lander.down[:, None], self._land(), action)
        return sight.send(action)

    def _land(self) -> Tensor:
        """What to send to the drones that no policy flies now."""
        sight = self.sight
        if isinstance(self.lander, Careful):
            return self.lander.action(sight.filter, sight.sent, sight.expected)
        return self.lander.action(sight.filter, self._gates(), self.late_s)
