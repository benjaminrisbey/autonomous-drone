"""Flying by camera: pictures in, joints found, position worked out, sticks sent."""

from abc import ABC, abstractmethod
from collections.abc import Generator
from dataclasses import replace

import torch
from torch import Tensor

from air65.physics.params import AIR65, Drone, Value
from air65.pilots.circuit_link import circuit_look
from air65.pilots.policy import Policy, Wants, policy_input, to_action
from air65.pilots.real import REAL
from air65.tracks.circuit import Circuits
from air65.tracks.circuit_race import CircuitRace
from air65.vision.camera import Lens
from air65.vision.detector import SURE, Found

from .ahead import Ahead
from .careful import Careful
from .estimator import Filter
from .eyes import INVENTED, READOUT_S, State
from .slopes import PLACE, SPEED
from .standing import AT_ONCE, PICTURES, SEEN, Place, lens_of, put_together, search

JOINT_OFF_M = REAL.joint_off_m  # how far each joint is taken to be from where the plan has it
# It takes off once this many of the things it saw from there were where they should be, and
# this share of them all, less those that its detector usually makes up. Fewer are if it stands
# somewhere else, or looks another way.
ENOUGH, SHARE = 20, 0.7
GIVES_UP_S = 2.0  # and a flight ends if they haven't been by then
# A real flight that a policy flies is ended when for so long no picture agreed with where the drone
# believes it is: one in which this share of what it sees, and no fewer than two, fits.
UNSURE_S, FIT = 0.5, 0.35


class Sight(ABC):
    """Stands where a CircuitLink does, between the policy and the drones, but tells the policy only
    what can be worked out from the joints it sees, the sticks sent, the battery's voltage, a plan
    of the track and a rough idea of where it starts.

    A subclass knows where the pictures come from: JointSight in joint_sight.py is for simulated
    drones, and LiveSight in flight/remote.py for one that is known only from outside.
    """

    def __init__(
        self,
        race: CircuitRace,
        wants: Wants,  # what its policy is told: see wanted_by()
        lens: Lens,  # as the filter believes it is
        wait: float,  # every picture has arrived after this many frames, even the latest ones
        expected: float,  # the action in force at the moment of a picture was sent so many ago
        latest: int,  # and no action takes more frames than this to show in a picture
        *,
        look_first: bool = False,  # work out from the first picture where it stands
        drone: Drone[Value] = AIR65,  # what the filter takes each one to be, but for its settings
        joint_off_m: float = JOINT_OFF_M,  # the typical error in where the plan has each joint
    ) -> None:
        self.race, sim, self.drone = race, race.sim, drone
        self.wants, self.lens = wants, lens
        self.look_first = look_first
        self.placed = torch.zeros(sim.n, dtype=torch.bool, device=sim.device)
        self.pictures = torch.zeros(sim.n, dtype=torch.long, device=sim.device)  # seen until then
        self.first: tuple[Tensor, Tensor] | None = None  # the last PICTURES of those
        # For which drones it is looking for a place in those, and which of them haven't been put
        # back since.
        self.searches: list[tuple[Tensor, Tensor, Generator[Place | None]]] = []
        mine = race.mine
        self.filter = Filter(  # what it believes about the drones
            sim.n,
            sim.device,
            lens,
            READOUT_S,
            self.typical(),
            map_m=joint_off_m,
            points=mine.joints.shape[1],
        )
        self.joints = mine.joints.clone()  # where it is told they are
        self._look, self._cross = torch.compile(circuit_look), torch.compile(Circuits.through)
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
        """How many gates there are in a lap."""
        return self.map().gates

    def typical(self) -> Drone[Value]:
        """What the filter flies between two pictures."""
        return replace(self.drone, controller=self.race.sim.controller.cfg)

    def _keep_sent(self, latest: int) -> None:
        """Makes room for the actions of the last `latest` frames, as many as may not have shown in
        a picture yet, and a few more, as the filter can be wrong."""
        like = self.race.sim.position
        self.sent = like.new_zeros(len(like), latest + 5, 4)
        self.ahead = Ahead(self.filter, latest) if self.wants.looks_ahead else None

    def map(self) -> Circuits:
        """The plan of the track, as it was told."""
        return self.race.mine

    def standing(self) -> Circuits:
        """The circuit as it really stands, as well as the filter has worked that out by now."""
        return self.race.mine.standing(self.joints + self.filter.astray)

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

    def _take_in(self, found: Found, taken: Tensor, off_s: Tensor | None = None) -> None:
        """Corrects what the filter believes by the pictures of the drones in `taken`. See
        Filter.correct_by_points() for `off_s`."""
        if self.look_first:
            self._place(found, self.joints, taken)
        self.filter.correct_by_points(found, self.joints, taken, off_s)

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

    def _told(self) -> Tensor:
        race = self._race_told()
        return torch.cat((race, self.itself()), -1) if self.wants.knows_itself else race

    def _seen(self, belief: Filter | Ahead, next_gate: Tensor) -> Tensor:
        """What the policy is told of the race, by what is believed about the drones."""
        place, speed = belief.position, belief.velocity
        seen = self._look(self.standing(), belief, next_gate, place, speed)
        return policy_input(seen, self.actions[:, : self.wants.history])

    def _race_told(self) -> Tensor:
        """The race as it was at the last picture, or for a policy that looks ahead, as it will be
        when its action takes effect."""
        if self.ahead is None:
            return self._seen(self.filter, self.next_gate)
        standing, count = self.standing(), self.lap_gates

        def after(start: Tensor, end: Tensor, gate: Tensor) -> Tensor:
            return (gate + self._cross(standing, gate, start, end)[0]) % count

        at, still = self.expected + self.filter.delay, self.wait + 1 - self.age
        self.ahead.fly(self.sent, at, still, self.next_gate, after)
        return self._seen(self.ahead, self.ahead.next_gate)

    def _count(self, before: Tensor) -> None:
        """Moves on to the next gate when it believes it has flown through this one."""
        through = self._cross(self.standing(), self.next_gate, before, self.filter.position)[0]
        self.next_gate = (self.next_gate + through) % self.lap_gates
        self.passed = self.passed + through

    @torch.no_grad()
    def send(self, action: Tensor) -> Tensor:
        """Takes the policy's action and returns the sticks that reach the drones now."""
        self.sent = torch.cat((action.clamp(-2.0, 2.0)[:, None], self.sent[:, :-1]), 1)
        return self._pass_on(action)


def wanted_by(policy: Policy | None) -> Wants:
    """What a sight has to be made for if this policy is to fly on it. Without a policy the careful
    pilot flies, which asks for nothing."""
    return policy.wants if policy else Wants(1)


class SeeingPilot[S: Sight]:
    """Flies a race by camera, on a sight that was made for its policy: see wanted_by(). With
    `laps`, it flies back to where it started after that many, and lands. Set to 0 during a flight,
    that makes it land at once.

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
        self.careful = Careful(sim.n, sim.position)  # flies when no policy does
        self.policy = policy.to(sim.device, sim.dtype) if policy else None
        # Which drones stand on the floor until their pictures say where that is, how many things
        # those have shown, and how many of them were where they should be.
        self.looking = torch.full((sim.n,), sight.look_first, device=sim.device)
        self.shown, self.agreed = torch.zeros(2, sim.n, device=sim.device)

    def forget(self, mask: Tensor) -> None:
        """Call for drones that have been put back."""
        self.sight.forget(mask)
        self.careful.forget(mask)
        self.looking = self.looking | (mask & self.sight.look_first)
        self.shown, self.agreed = self.shown * ~mask, self.agreed * ~mask

    def _look(self) -> None:
        """Lets drones go that have found out where they stand, once their next pictures agree."""
        sight = self.sight
        if not sight.found:
            return
        found, taken = sight.found
        taken = taken & sight.placed
        self.shown = self.shown + taken * ((found.sure > SURE).sum(-1) - INVENTED)
        self.agreed = self.agreed + taken * sight.filter.used
        agrees = (self.agreed >= ENOUGH) & (self.agreed >= SHARE * self.shown)
        self.looking = self.looking & ~agrees

    @torch.no_grad()
    def warm_up(self) -> None:
        """Does now what a flight would else have to wait for in the middle: planning the careful
        pilot's line."""
        self.careful.plan(self.sight.map(), self.sight.filter.lens)

    @torch.no_grad()
    def sticks(self) -> Tensor:
        sight, careful = self.sight, self.careful
        placed = sight.placed.clone()
        told = sight.see()
        idle = to_action(torch.zeros_like(sight.sent[:, 0]))
        if sight.look_first:
            if self.policy:
                new = sight.placed & ~placed & self.looking
                if new.any():
                    careful.stands(new, sight.filter, sight.map())
            self._look()
            if self.looking.all():
                return sight.send(idle)
        if not self.policy:
            if (new := ~(careful.down | self.looking)).any():
                careful.take_off(new, sight.filter, sight.map(), self.laps or 0, self.hover_s)
            return sight.send(torch.where(self.looking[:, None], idle, self._land()))
        action = torch.where(self.looking[:, None], idle, self.policy.act(told))
        if self.laps is not None:
            course = sight.map()
            more = sight.passed - self.laps * sight.lap_gates
            # Told to land at once, it does so before the first gate too, but not on the floor.
            flown = more > 0 if self.laps else ~self.looking
            new = flown & ~careful.down
            if new.any():
                # The policy flies on to a place where slowing down goes well, if there is time.
                near = course.slow_from if self.laps else None
                if near is not None:
                    new = new & course.past(near, more, sight.filter.position)
                careful.begin(new, sight.filter, course, near)
            if careful.down.any():
                action = torch.where(careful.down[:, None], self._land(), action)
        return sight.send(action)

    def _land(self) -> Tensor:
        """What to send to the drones that no policy flies now."""
        sight = self.sight
        return self.careful.action(sight.filter, sight.sent, sight.expected)
