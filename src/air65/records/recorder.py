"""Fills flight logs from a pilot that flies by camera.

All it writes comes from the pilot alone: what it believed, saw and sent. So it is the same with a
real drone and with one that is simulated as if it were real. The caller says how the flight ended,
with end().
"""

import math
from collections.abc import Sequence
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

import torch
from torch import Tensor

from air65.hardware.receiver import Picture, Sighting
from air65.navigation.eyes import READOUT_S
from air65.navigation.sight import SeeingPilot, Sight
from air65.pilots.policy import to_sticks

from .flightlog import FILM_ENDING, FlightLog
from .footage import Footage
from .known import told_of_drone, told_of_lens

PHASES = ("look", "slow lap", "race", "landing", "motors off", "take-off", "hover", "flying back")
LOOK, SLOW, RACE, LANDING, OFF, TAKE_OFF, HOVER, BACK = range(len(PHASES))
# The same for each phase that Careful has.
CAREFUL = (RACE, TAKE_OFF, HOVER, SLOW, LANDING, LANDING, OFF)
FAINT = 0.1  # joints the detector is less sure of than this are left out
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
    taken_at: float | None  # when the picture was taken, if the pilot knows
    homes: bool  # whether where each is to land is among them
    late: float  # how much later than they were due the sticks left, s


class Recorder[S: Sight]:
    """Make it before the flight, then in every radio frame call frame() after pilot.sticks(). Each
    drone in `which` gets a log of its own in `folder`."""

    def __init__(
        self,
        pilot: SeeingPilot[S],
        folder: Path,
        which: list[int],
        source: str,
        film_hz: float | None = None,  # also keep the video, which has so many pictures a second
        **about: Any,
    ) -> None:
        self.pilot, self.which, self.source = pilot, which, source
        sight = pilot.sight
        self.row = torch.tensor(which, device=sight.race.sim.device)
        self.logs: dict[int, FlightLog] = {}  # those still being written
        self.paths: list[Path] = []
        # Each drone's map as it was last written: the places, and which of them are used.
        self.maps: dict[int, tuple[list[list[float]], list[bool]]] = {}
        self.homes: dict[int, dict[str, Any]] = {}  # where each was last written to land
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
        joints, course = sight.joints[row].tolist(), sight.map()
        way = torch.stack((course.facing.cos(), course.facing.sin()), -1)[row].tolist()
        for i, drone in enumerate(self.which):  # where it is to land again
            self.homes[drone] = {"at": course.start[row[i], :2].tolist(), "facing": way[i]}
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
                    "map_m": f.map_m,
                    "joints": joints[i],
                },
                home=self.homes[drone],
                lens=told_of_lens(sight.lens, drone),
                drone_is=told_of_drone(sight.typical(), drone),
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

    def said(self, **heard: Any) -> None:
        """What the drone has just said about itself."""
        for log in self.logs.values():
            log.said(self.time, **heard)

    @torch.no_grad()
    def frame(self, late: float = 0.0) -> None:
        """Writes down what the pilot has just seen, thought and sent, `late` seconds after that was
        due. Waiting for the GPU would hold up the drone, so it only starts copying here and does
        the writing one frame later."""
        if not self.frames:
            self._begin()
        self._catch_up()
        if self.logs:
            self._copy(late)
        self.frames += 1

    def _copy(self, late: float) -> None:
        """Starts bringing everything there is to write about this frame over from the GPU."""
        sight, careful = self.pilot.sight, self.pilot.careful
        f = sight.filter
        phase = torch.tensor(CAREFUL, device=careful.phase.device)[careful.phase]
        done = sight.passed >= (self.pilot.laps or 0) * sight.lap_gates
        phase = torch.where((phase == SLOW) & careful.homing & done, BACK, phase)
        phase = torch.where(self.pilot.looking, LOOK, phase)
        action = sight.sent[:, 0]
        doubt = f.doubt
        found, taken = sight.found or (None, torch.zeros_like(careful.down))

        parts = [phase, sight.passed, f.used, taken]
        parts += [f.position, f.velocity, f.attitude, f.rate, f.strength, f.delay, doubt]
        parts += [f.model.charge, f.voltage, sight.next_gate, action, to_sticks(action)]
        if home := careful.home:
            parts += [home.spot[:, :2], home.facing.cos(), home.facing.sin()]
        gates, used = self._map()
        parts += [gates, used]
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
            sight.taken_at,
            home is not None,
            late,
        )

    def _catch_up(self) -> None:
        """Writes about the last frame that was copied."""
        if not (copied := self.copied):
            return
        self.copied = None
        if copied.ready:
            copied.ready.synchronize()
        t, g = copied.time, copied.gates
        for drone, numbers in zip(self.which, copied.numbers.tolist(), strict=True):
            if not (log := self.logs.get(drone)):
                continue
            now, passed, used, has_picture = (int(v) for v in numbers[:4])
            del numbers[:4]
            belief = _named(numbers, BELIEF)
            belief["next_gate"] = int(belief["next_gate"])
            home = _named(numbers, HOME) if copied.homes else None
            places = [numbers[4 * i : 4 * i + 4] for i in range(g)]
            marks = [bool(v) for v in numbers[4 * g : 5 * g]]
            del numbers[: 5 * g]
            if has_picture:
                n = len(numbers) // 5
                spot, middle, certain = numbers[: 2 * n], numbers[2 * n : 4 * n], numbers[4 * n :]
                corners = [
                    [*spot[2 * i : 2 * i + 2], *middle[2 * i : 2 * i + 2], certain[i]]
                    for i in range(n)
                    if certain[i] > FAINT
                ]
                log.picture(t, corners, used, taken=copied.taken_at)
            log.frame(t, PHASES[now], passed, **belief, late=copied.late)
            self._note_map(drone, log, t, places, marks)
            if home and math.dist(home["at"], self.homes[drone]["at"]) > MOVED_M:
                self.homes[drone] = home
                log.event(t, "home", **home)

    def _map(self) -> tuple[Tensor, Tensor]:
        """The gates of its map (n, g, 4), and which of those places are used (n, g)."""
        told = self.pilot.sight.map()
        heading = torch.atan2(told.front[..., 1], told.front[..., 0])
        slots = torch.arange(heading.shape[1], device=heading.device)
        return torch.cat((told.middle, heading[..., None]), -1), slots < told.gates[:, None]

    def _note_map(
        self, drone: int, log: FlightLog, t: float, places: list[list[float]], marks: list[bool]
    ) -> None:
        old = self.maps.get(drone)
        if (
            old
            and old[1] == marks
            and not any(
                math.dist(a[:3], b[:3]) > MOVED_M or abs(a[3] - b[3]) > TURNED_RAD
                for a, b, there in zip(places, old[0], marks, strict=True)
                if there
            )
        ):
            return
        self.maps[drone] = places, marks
        log.map(t, places[: sum(marks)])

    def end(self, what: str) -> None:
        """Ends the logs of drones that are still flying, and says why."""
        self._catch_up()
        trouble, self.film = self.film.close() if self.film else None, None
        logs, self.logs, failed = self.logs, {}, None
        for log in logs.values():
            if trouble:
                log.event(self.time, trouble)
            log.event(self.time, what)
            try:
                log.close()
            except (OSError, TypeError, ValueError) as error:  # the others are closed all the same
                failed = failed or error
        if failed:
            raise failed
