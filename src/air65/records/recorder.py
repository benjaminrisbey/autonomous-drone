"""Fills flight logs from a pilot that flies by camera.

What the pilot believed, saw and sent comes from the pilot alone, so that part is the same with a
real drone. outcome() and everything under "truth" need the simulator. With a real drone the caller
says how the flight ended, with end().
"""

import math
from collections.abc import Sequence
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

import torch
from torch import Tensor

from air65.hardware.receiver import Picture, Sighting
from air65.navigation.careful import Careful
from air65.navigation.eyes import READOUT_S
from air65.navigation.joint_sight import OfJoints
from air65.navigation.landing import gentle
from air65.navigation.sight import AnySight, GateSight, SeeingPilot, Simulated
from air65.pilots.policy import to_sticks
from air65.tracks.circuit import Circuits
from air65.tracks.race import Outcome, Race

from .flightlog import FILM_ENDING, FlightLog
from .footage import Footage

PHASES = ("look", "slow lap", "race", "landing", "motors off", "take-off", "hover", "flying back")
LOOK, SLOW, RACE, LANDING, OFF, TAKE_OFF, HOVER, BACK = range(len(PHASES))
# The same for each phase that Careful has.
CAREFUL = (RACE, TAKE_OFF, HOVER, SLOW, LANDING, LANDING, OFF)
FAINT = 0.1  # corners the detector is less sure of than this are left out
MOVED_M, TURNED_RAD = 0.01, 0.02  # the map is written again when a gate moves this much

# What each frame holds, and how many numbers.
BELIEF = {
    "position": 3,  # m, world
    "velocity": 3,  # m/s, world
    "attitude": 4,  # body to world
    "rate": 3,  # rad/s, body
    "strength": 1,  # log of how much stronger than a typical Air65
    "delay": 1,  # radio frames more than expected
    "doubt": 1,  # m, typical error of the position, by its own reckoning
    "charge": 1,  # of the filter's own battery, 0 to 1
    "volts": 1,  # as the drone reported it
    "next_gate": 1,
    "action": 4,  # what the policy said, before it became sticks
    "sticks": 4,  # roll, pitch, yaw, throttle
}
HOME = {"at": 2, "facing": 2}  # where it is to land
TRUTH = {"position": 3, "attitude": 4, "velocity": 3, "rate": 3}  # at the time of the belief
BEGAN = {"position": 3, "velocity": 3, "attitude": 4, "charge": 1}


def _named(numbers: list[float], names: dict[str, int]) -> dict[str, Any]:
    """Takes these from the front of `numbers`."""
    out = {}
    for name, size in names.items():
        taken = numbers[:size]
        del numbers[:size]
        out[name] = taken if size > 1 else taken[0]
    return out


@dataclass(frozen=True)
class _Copied:
    """One frame's numbers on their way from the GPU."""

    time: float
    numbers: Tensor  # (drones, all of them), to be read once `ready` has happened
    ready: torch.cuda.Event | None
    gates: int  # places on the map
    marks: int  # and how many numbers say what is known of them
    taken_at: float | None  # when the picture was taken, if the pilot knows
    homes: bool  # whether where each is to land is among them


class Recorder[S: AnySight]:
    """Make it before the flight, then in every radio frame call frame() after pilot.sticks() and
    outcome() after the race's step. Each drone in `which` gets a log of its own in `folder`."""

    def __init__(
        self,
        pilot: SeeingPilot[S],
        folder: Path,
        which: list[int],
        source: str = "simulated",
        film_hz: float | None = None,  # also keep the video, which has so many pictures a second
        **about: Any,
    ) -> None:
        self.pilot, self.which, self.source = pilot, which, source
        sight = pilot.sight
        if isinstance(sight, Simulated) and not isinstance(sight, GateSight):
            raise TypeError("of simulated flights, only those through gates are logged so far")
        # The sight of a simulated flight, which knows the truth beside what it believes.
        self.simulated: GateSight | None = sight if isinstance(sight, GateSight) else None
        self.row = torch.tensor(which, device=sight.race.sim.device)
        self.logs: dict[int, FlightLog] = {}  # those still being written
        self.paths: list[Path] = []
        # Each drone's map as it was last written: the places, and what it knows of them.
        self.maps: dict[int, tuple[list[list[float]], list[bool]]] = {}
        self.homes: dict[int, dict[str, Any]] = {}  # where each was last written to land
        self.video_delay: dict[int, float] = {}  # s, for each drone
        self.folder, self.about = folder, about
        self.film_hz, self.film = film_hz, None
        self.frames = 0
        self.copied: _Copied | None = None

    @property
    def time(self) -> float:
        """Seconds since the start, at the frame that comes next."""
        return self.frames * self.pilot.sight.race.sim.stick_dt

    def _begin(self) -> None:
        sight, row = self.pilot.sight, self.row
        race, f = sight.race, sight.filter
        began = torch.cat([x[row].view(len(row), -1) for x in sight.began], 1).tolist()
        joints = sight.joints[row].tolist() if isinstance(sight, OfJoints) else None
        if isinstance(course := sight.map(), Circuits):  # where it is to land again
            way = torch.stack((course.facing.cos(), course.facing.sin()), -1)[row].tolist()
            spots = course.start[row, :2].tolist()
            for drone, at, facing in zip(self.which, spots, way, strict=True):
                self.homes[drone] = {"at": at, "facing": facing}
        truths: list[dict[str, Any]] = [{} for _ in self.which]
        if self.simulated:
            truths = [{"truth": truth} for truth in self._truths(self.simulated)]
        for i, drone in enumerate(self.which):
            self.logs[drone] = log = FlightLog.new(
                self.folder,
                f"{self.source}_drone{drone}",
                filmed=self.film_hz is not None,
                source=self.source,
                drone=drone,
                **self.about,
                room=asdict(race.room),
                stick_dt=race.sim.stick_dt,
                laps=self.pilot.laps,
                filter={
                    "began": _named(began[i], BEGAN),
                    "wait": sight.wait,
                    "expected": sight.expected,
                    "sent": sight.sent.shape[1],
                    "readout_s": READOUT_S,
                    "own_map": f.own_map,
                    "map_m": f.map_m,
                    **({"joints": joints[i]} if joints else {}),
                },
                **({"home": self.homes[drone]} if drone in self.homes else {}),
                **truths[i],
            )
            self.paths.append(log.path)
            if self.film_hz:
                self.film = Footage(log.path.with_suffix(FILM_ENDING), log.filmed, self.film_hz)

    def show(self, pictures: Sequence[Picture | Sighting], began: float) -> None:
        """Those that have come in, for the video. `began` is when the flight did, on their clock.
        Call it after frame()."""
        for picture in pictures:
            if self.film and isinstance(picture, Picture) and picture.taken >= began:
                self.film.add(picture, picture.taken - began)

    def _truths(self, sight: GateSight) -> list[dict[str, Any]]:
        """What only the simulator knows about each drone in `which`."""
        row, mine, link = self.row, sight.race.mine, sight.link
        gates = torch.cat((mine.middles, mine.headings[..., None]), -1)[row].tolist()
        numbers = (x[row].tolist() for x in (mine.count, link.video_delay, link.stick_delay))
        truths = []
        for drone, where, count, seen, sticks in zip(self.which, gates, *numbers, strict=True):
            self.video_delay[drone] = (seen + 1) * sight.race.sim.stick_dt
            truths.append({"gates": where[:count], "video_delay": seen + 1, "stick_delay": sticks})
        return truths

    @torch.no_grad()
    def frame(self) -> None:
        """Writes down what the pilot has just seen, thought and sent. Waiting for the GPU would
        hold up the drone, so it only starts copying here and does the writing one frame later."""
        if not self.frames:
            self._begin()
        self._catch_up()
        if self.logs:
            self._copy()
        self.frames += 1

    def _copy(self) -> None:
        """Starts bringing everything there is to write about this frame over from the GPU."""
        sight, lander = self.pilot.sight, self.pilot.lander
        f = sight.filter
        phase = torch.full_like(sight.passed, RACE)
        if explorer := sight.explorer:
            looking = (explorer.count == 0) & (explorer.target < 0)
            phase = torch.where(explorer.done, RACE, torch.where(looking, LOOK, SLOW))
        if isinstance(lander, Careful):
            phase = torch.tensor(CAREFUL, device=phase.device)[lander.phase]
            done = sight.passed >= (self.pilot.laps or 0) * sight.lap_gates
            phase = torch.where((phase == SLOW) & lander.homing & done, BACK, phase)
        else:
            phase = torch.where(lander.down, LANDING, phase)
            phase = torch.where(lander.off, OFF, phase)
        phase = torch.where(self.pilot.looking, LOOK, phase)
        action = sight.sent[:, 0]
        doubt = f.doubt
        found, taken = sight.found or (None, torch.zeros_like(lander.down))

        parts = [phase, sight.passed, f.used, taken]
        parts += [f.position, f.velocity, f.attitude, f.rate, f.strength, f.delay, doubt]
        parts += [f.model.charge, f.voltage, sight.next_gate, action, to_sticks(action)]
        if self.simulated:
            parts += sight.truth
        home = lander.home if isinstance(lander, Careful) else None
        if home and self.homes:
            parts += [home.spot[:, :2], home.facing.cos(), home.facing.sin()]
        gates, sure = self._map()
        parts += [gates, sure]
        if found is not None:
            parts += [found.spot, found.middle, found.sure]
        # All at once: every trip to the GPU takes a while.
        numbers = torch.cat([p.reshape(sight.race.sim.n, -1).float() for p in parts], 1)[self.row]
        ready = None
        if numbers.is_cuda:
            numbers = numbers.to("cpu", non_blocking=True)
            ready = torch.cuda.Event()
            ready.record()
        self.copied = _Copied(
            self.time,
            numbers,
            ready,
            gates.shape[1],
            sure.shape[1],
            sight.taken_at,
            home is not None and bool(self.homes),
        )

    def _catch_up(self) -> None:
        """Writes about the last frame that was copied."""
        if not (copied := self.copied):
            return
        self.copied = None
        if copied.ready:
            copied.ready.synchronize()
        t, g, m = copied.time, copied.gates, copied.marks
        for drone, numbers in zip(self.which, copied.numbers.tolist(), strict=True):
            if not (log := self.logs.get(drone)):
                continue
            now, passed, used, has_picture = (int(v) for v in numbers[:4])
            del numbers[:4]
            belief = _named(numbers, BELIEF)
            truth = {"truth": _named(numbers, TRUTH)} if self.simulated else {}
            belief["next_gate"] = int(belief["next_gate"])
            home = _named(numbers, HOME) if copied.homes else None
            places = [numbers[4 * i : 4 * i + 4] for i in range(g)]
            marks = [bool(v) for v in numbers[4 * g : 4 * g + m]]
            del numbers[: 4 * g + m]
            if has_picture:
                n = len(numbers) // 5
                spot, middle, certain = numbers[: 2 * n], numbers[2 * n : 4 * n], numbers[4 * n :]
                corners = [
                    [*spot[2 * i : 2 * i + 2], *middle[2 * i : 2 * i + 2], certain[i]]
                    for i in range(n)
                    if certain[i] > FAINT
                ]
                when = {"taken": copied.taken_at}
                if self.simulated:
                    when = {"truth": {"taken": t - self.video_delay[drone]}}
                log.picture(t, corners, used, **when)
            log.frame(t, PHASES[now], passed, **belief, **truth)
            self._note_map(drone, log, t, places, marks)
            if home and math.dist(home["at"], self.homes[drone]["at"]) > MOVED_M:
                self.homes[drone] = home
                log.event(t, "home", **home)

    def _map(self) -> tuple[Tensor, Tensor]:
        """Its map (n, g, 4), and what it knows of it: with a map of its own, which gates are on
        it, which it is sure of, which it has flown through, and then whether that is all of them.
        With a map it was given, only which are used."""
        sight, f = self.pilot.sight, self.pilot.sight.filter
        if sight.explorer:
            gates = torch.cat((f.middles, f.headings[..., None]), -1)
            return gates, torch.cat((f.known, f.firm, f.needed, f.whole[:, None]), 1)
        told = sight.map()
        if isinstance(told, Circuits):
            heading = torch.atan2(told.front[..., 1], told.front[..., 0])
            slots = torch.arange(heading.shape[1], device=heading.device)
            gates = torch.cat((told.middle, heading[..., None]), -1)
            return gates, slots < told.gates[:, None]
        slots = torch.arange(told.middles.shape[1], device=told.count.device)
        used = slots < told.count[:, None]
        return torch.cat((told.middles, told.headings[..., None]), -1), used

    def _note_map(
        self, drone: int, log: FlightLog, t: float, places: list[list[float]], marks: list[bool]
    ) -> None:
        g = len(places)
        old = self.maps.get(drone)
        if (
            old
            and old[1] == marks
            and not any(
                math.dist(a[:3], b[:3]) > MOVED_M or abs(a[3] - b[3]) > TURNED_RAD
                for a, b, there in zip(places, old[0], marks, strict=False)
                if there
            )
        ):
            return
        self.maps[drone] = places, marks
        # By their slots, with nothing in the empty ones.
        gates = [p if there else None for p, there in zip(places, marks, strict=False)]
        if self.pilot.sight.explorer:
            log.map(t, gates, firm=marks[g : 2 * g], flown=marks[2 * g : 3 * g], whole=marks[-1])
        else:
            log.map(t, gates[: sum(marks)])

    @torch.no_grad()
    def outcome(self, out: Outcome, before: tuple[Tensor, Tensor, Tensor]) -> None:
        """Ends the logs of drones that crashed, landed or gave up. `before` is their true position,
        velocity and attitude just before the step."""
        if not self.simulated:
            raise TypeError(
                "only a simulated flight has an outcome: a real one is ended with end()"
            )
        over = out.done[self.row]
        if not self.logs or not over.any():
            return
        self._catch_up()
        soft = gentle(*before) & self.pilot.lander.down
        race, t = self.simulated.race, self.time
        for drone, ended in zip(self.which, over.tolist(), strict=True):
            if not ended or drone not in self.logs:
                continue
            log = self.logs.pop(drone)
            place, velocity = before[0][drone].tolist(), before[1][drone].tolist()
            facts = {"position": place, "speed": math.hypot(*velocity)}
            if not out.crashed[drone]:
                log.event(t, "gave up", **facts)
            elif soft[drone]:
                log.event(t, "landed", **facts)
            else:
                log.event(t, "crash", into=_hit(race, drone), **facts)
            log.close()

    def close(self) -> None:
        """Ends the logs of drones that are still flying."""
        self.end("end of recording")

    def end(self, what: str) -> None:
        """Ends the logs of drones that are still flying, and says why."""
        self._catch_up()
        trouble, self.film = self.film.close() if self.film else None, None
        for log in self.logs.values():
            if trouble:
                log.event(self.time, trouble)
            log.event(self.time, what)
            log.close()
        self.logs = {}


def _hit(race: Race, drone: int) -> str:
    """What this drone, which has crashed, flew into."""
    place = race.sim.position[drone].tolist()
    if place[2] >= -race.radius / 2:
        return "the floor"
    if any(abs(p) > w - race.radius for p, w in zip(place, race.walls.tolist(), strict=False)):
        return "a wall"
    return "the ceiling" if place[2] < race.radius - race.room.ceiling_m else "a gate"
