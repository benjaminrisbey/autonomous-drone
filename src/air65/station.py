"""The ground station: one window to check, start, watch and stop a flight, real or simulated.

    uv run python -m air65.station                          a simulated drone
    uv run python -m air65.station --setup my-drone.toml    the real one

Then open http://localhost:8770. THE SECOND HAS NEVER BEEN TRIED ON A REAL DRONE. Take the propellers
off for the first runs.

One thread, the crew, owns the drone and the pilot. The page asks for the state several times a
second and sends orders, and neither ever waits for the other. remote.py does the flying and decides
when a flight has to end. This only shows it, and passes on Start, Land and Stop.
"""

import argparse
import contextlib
import json
import math
import queue
import shutil
import threading
import time
import traceback
from collections import deque
from collections.abc import Callable, Iterator
from dataclasses import asdict, dataclass, field, fields, replace
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from itertools import pairwise
from pathlib import Path
from typing import Any
from urllib.parse import unquote

import torch
from torch import Tensor

from . import circuit
from .betaflight import CENTRED, Sticks
from .camera import HEIGHT, WIDTH
from .circuit import Circuits
from .circuit_race import CircuitRace
from .course import FAR_BELOW_M, Tracks
from .detector import Detector, Found, corners_in
from .flightlog import Flight, read
from .joint_sight import JointEyes
from .params import AIR65
from .paths import SAVED
from .radio import Heard, Phase, Radio
from .receiver import Picture, Receiver
from .remote import SURE, Aircraft, Limits, RealAir65, RemotePilot, Setup, fly, put_down
from .seeing import Eyes
from .stand_in import SimulatedAir65, practice_track

PAGE = Path(__file__).with_name("station.html")
FONT = Path(__file__).with_name("fonts") / "Archivo.woff2"
PRACTICE = "practice"  # a random track of gates, for the simulated drone
GATE_PILOT, PIPE_PILOT = SAVED / "seeing.pt", SAVED / "pipes.pt"
GROUND_S = 0.1  # between two looks at a drone that stands on the floor
PAGE_GONE_S = 1.5  # a flight ends if the page hasn't asked for this long
THINGS_TO_SEE = 3  # joints or corners it has to find before it may start
FRESH_S = 1.0  # how old the drone's last word may be on the ground
TRAIL = 400  # places behind the drone on the map
SERIES = 600  # points in each curve of a flight that is looked at afterwards
EVENTS = 12
PAINT_S = 0.02  # the painter rests this long after each picture
OURS = "X-Ground-Station"  # on every order from our own page
LEFT_GROUND_M = 0.2
AROUND_M = 0.9  # of floor that the map shows round a circuit of pipes

# What the banner can say.
GETTING_READY, NOT_CONNECTED, NOT_READY, READY = (
    "getting ready",
    "not connected",
    "not ready",
    "ready",
)
TAKING_OFF, LOOKING, SLOW_LAP, RACING, LANDING = (
    "taking off",
    "looking round",
    "slow lap",
    "racing",
    "landing",
)
LANDED, FINISHED, STOPPED, LINK_LOST = "landed", "finished", "motors stopped", "link lost"
ON_GROUND = (NOT_READY, READY)
IN_FLIGHT = (TAKING_OFF, LOOKING, SLOW_LAP, RACING, LANDING)

# Why remote.fly says a flight is over, and what the banner makes of it.
ENDINGS = {
    "landed": (LANDED, "It landed by itself and switched its motors off."),
    "finished": (
        FINISHED,
        "It flew all its laps. There is no landing among pipes yet, so its motors were stopped.",
    ),
    "the radio has stopped": (
        LINK_LOST,
        "The radio has stopped, so the drone stops its own motors.",
    ),
    "the drone is silent": (LINK_LOST, "Nothing was heard from the drone for too long."),
}


@dataclass(frozen=True)
class Choice:
    """What the next flight should be."""

    track: str = PRACTICE  # or the name of a circuit of pipes
    number: int = 1  # which practice track, and which simulated drone
    laps: int = 3
    find_gates: bool = False  # map the gates on a slow lap first; only for gates
    draw: bool = False  # draw what the simulated drone sees, for the page; needs a graphics card
    start_volts: float = 4.0  # at rest, the least to start with
    limits: Limits = field(default_factory=Limits)

    @property
    def pipes(self) -> bool:
        return self.track != PRACTICE

    def changed(self, told: dict[str, Any]) -> "Choice":
        """With what the page asks for. Raises ValueError if that can't be flown."""
        limits = {
            f.name: float(told["limits"][f.name])
            for f in fields(Limits)
            if f.name in told.get("limits", {})
        }
        mine = {f.name for f in fields(Choice)} - {"limits"}
        new = replace(
            self,
            **{k: type(getattr(self, k))(v) for k, v in told.items() if k in mine},
            limits=replace(self.limits, **limits),
        )
        if new.pipes and new.track not in circuit.names():
            raise ValueError(f"there is no circuit called {new.track}")
        if new.pipes and new.find_gates:
            raise ValueError("only gates can be found on a slow lap, not pipes")
        if not 1 <= new.laps <= 50:
            raise ValueError("between 1 and 50 laps")
        if any(v <= 0 for v in asdict(new.limits).values()):
            raise ValueError("every limit has to be more than nothing")
        return new


class LapClock:
    """Lap times from the count of gates it has flown through. A lap runs from the first gate it
    passes to the same one again."""

    def __init__(self) -> None:
        self.at: list[float] = []  # when each gate was passed

    def note(self, passed: int, t: float) -> None:
        if passed < len(self.at):  # its map is finished, and it counts from the start again
            self.at = []
        self.at += [t] * (passed - len(self.at))

    def laps(self, gates: int) -> list[float]:
        starts = self.at[::gates] if gates else []
        return [b - a for a, b in pairwise(starts)]

    def into_lap(self, gates: int, t: float) -> float | None:
        """Seconds since the lap it is in began."""
        if not self.at or not gates:
            return None
        return round(t - self.at[(len(self.at) - 1) // gates * gates], 2)

    def this_lap(self, gates: int) -> list[float]:
        """Seconds from the start of the lap it is in to each gate after it."""
        if not self.at or not gates:
            return []
        first = (len(self.at) - 1) // gates * gates
        return [t - self.at[first] for t in self.at[first + 1 :]]

    def last_lap(self, gates: int) -> list[float]:
        """The same for the lap before, which is complete."""
        if not gates or len(self.at) <= gates:
            return []
        first = ((len(self.at) - 1) // gates - 1) * gates
        return [t - self.at[first] for t in self.at[first + 1 : first + gates + 1]]


def best_run(laps: list[float], run: int = 3) -> float | None:
    """The quickest `run` laps in a row."""
    sums = [sum(laps[i : i + run]) for i in range(len(laps) - run + 1)]
    return min(sums, default=None)


def tilt_of(attitude: list[float]) -> tuple[float, float, float]:
    """Roll, pitch and heading in degrees, from body to world as w, x, y, z."""
    w, x, y, z = attitude
    roll = math.atan2(2 * (w * x + y * z), 1 - 2 * (x * x + y * y))
    pitch = math.asin(max(-1.0, min(1.0, 2 * (w * y - z * x))))
    heading = math.atan2(2 * (w * z + x * y), 1 - 2 * (y * y + z * z))
    return math.degrees(roll), math.degrees(pitch), math.degrees(heading)


def _rounded(rows: Tensor, digits: int = 3) -> list:
    return [[round(v, digits) for v in row] for row in rows.tolist()]


def scene(course: Tracks | Circuits, choice: Choice) -> dict[str, Any]:
    """What stands in the room, for the page to draw."""
    if isinstance(course, Circuits):
        used = int(course.gates[0])
        real = course.pipes[0, :, :, 2].amax(-1) < FAR_BELOW_M / 2
        heading = torch.atan2(course.front[0, :used, 1], course.front[0, :used, 0])
        about = circuit.about(choice.track)
        low, high = course.low[0].tolist(), course.high[0].tolist()
        line = course.guide[0, :, :2]
        (north0, east0), (north1, east1) = line.amin(0).tolist(), line.amax(0).tolist()
        return {
            "title": about["title"],
            "records": about["records"],
            "pipes": [_rounded(pipe) for pipe in course.pipes[0][real]],
            "joints": _rounded(course.joints[0][course.joints[0, :, 2] < FAR_BELOW_M / 2]),
            "line": _rounded(course.guide[0, ::4]),
            "gates": _rounded(torch.cat((course.middle[0, :used], heading[:, None]), -1)),
            "walls": [low[0], high[0], low[1], high[1]],
            "view": [north0 - AROUND_M, north1 + AROUND_M, east0 - AROUND_M, east1 + AROUND_M],
            "ceiling_m": -low[2],
        }
    used, room = int(course.count[0]), course.room
    places = torch.cat((course.middles[0, :used], course.headings[0, :used, None]), -1)
    walls = [-room.length_m / 2, room.length_m / 2, -room.width_m / 2, room.width_m / 2]
    return {
        "title": f"Practice track {choice.number}",
        "records": {},
        "gates": [] if choice.find_gates else _rounded(places),
        "board_m": room.gate_board_m,
        "walls": walls,
        "view": walls,
        "ceiling_m": room.ceiling_m,
    }


def things_in(picture: Picture, detector: Detector) -> list[list[float]]:
    """Where the detector finds joints or corners in a picture, in pixels."""
    found = picture.seen
    if not isinstance(found, Found):
        device = next(detector.parameters()).device
        pixels = torch.from_numpy(found).to(device).permute(2, 0, 1)[None]
        found = corners_in(detector(pixels.float() / 255))
    return _rounded(found.spot[0][found.sure[0] > SURE], 1)


def summary(flight: Flight) -> dict[str, Any]:
    """A flight log in a few numbers."""
    frames, maps = flight.frames, flight.maps
    gates = len([g for g in maps[-1]["gates"] if g]) if maps else 0
    clock = LapClock()
    for frame in frames:
        clock.note(frame["passed"], frame["t"])
    laps = clock.laps(gates)
    ended = flight.events[-1]["what"] if flight.events else "cut short"
    return {
        "name": flight.path.name,
        "written": flight.start["written"],
        "source": flight.start.get("source", ""),
        "ended": ended,
        "good": ended in ("landed", "finished"),
        "laps": [round(lap, 2) for lap in laps],
        "best_three": best_run(laps),
        "seconds": frames[-1]["t"] if frames else 0.0,
        "gates": gates,
    }


def detail(flight: Flight) -> dict[str, Any]:
    """And all of it that the page draws."""
    frames = flight.frames
    some = frames[:: max(1, len(frames) // SERIES)]
    speed = [math.hypot(*f["velocity"]) for f in some]
    clock, rows = LapClock(), []
    gates = summary(flight)["gates"]
    for frame in frames:
        clock.note(frame["passed"], frame["t"])
    starts = clock.at[::gates] if gates else []
    for a, b in pairwise(starts):
        lap = [f for f in frames if a <= f["t"] < b]
        middle = sorted(math.hypot(*f["velocity"]) for f in lap)[len(lap) // 2]
        doubt = sorted(f["doubt"] for f in lap)[len(lap) // 2]
        rows.append(
            {"s": round(b - a, 2), "speed": round(middle, 1), "doubt_cm": round(100 * doubt)}
        )
    return {
        **summary(flight),
        "rows": rows,
        "lap_starts": [round(t, 2) for t in starts],
        "t": [round(f["t"], 2) for f in some],
        "speed": [round(v, 2) for v in speed],
        "doubt_cm": [round(100 * f["doubt"], 1) for f in some],
        "volts": [f["volts"] for f in some],
        "path": [[round(v, 2) for v in f["position"]] for f in some],
        "map": [g for g in flight.maps[-1]["gates"] if g] if flight.maps else [],
        "events": [
            {"t": round(e["t"], 2), "what": e["what"]}
            for e in flight.events
            if e["what"] not in ("gate", "phase")
        ][-EVENTS:],
    }


class Painter:
    """Draws what a simulated drone's camera sees, as often as the computer manages, for the page
    alone. The pilot goes by what the stand-in's finder says, so a slow drawing holds up nothing."""

    def __init__(self, aircraft: SimulatedAir65, seed: int, keep: Callable[[Picture], None]):
        self.aircraft, self.keep = aircraft, keep
        race = aircraft.race
        self.eyes = (JointEyes if isinstance(race, CircuitRace) else Eyes)(race, seed, True)
        self.over = threading.Event()
        self.thread = threading.Thread(target=self._paint, name="painter", daemon=True)

    def __enter__(self) -> "Painter":
        self.thread.start()
        return self

    def __exit__(self, *_: object) -> None:
        self.over.set()
        self.thread.join()

    @torch.no_grad()
    def _paint(self) -> None:
        aircraft, sim = self.aircraft, self.aircraft.race.sim
        while not self.over.is_set():
            state = tuple(x.clone() for x in (sim.position, sim.attitude, sim.velocity, sim.rate))
            self.eyes.picture(state, aircraft.everyone)
            pixels = (self.eyes.latest[0] * 255).round().byte().permute(1, 2, 0)
            self.keep(Picture(aircraft.now(), pixels.cpu().numpy()))
            self.over.wait(PAINT_S)


class Watched:
    """An aircraft whose pictures the page gets to see as well."""

    def __init__(self, aircraft: Aircraft, keep: Callable[[Picture], None]):
        self.aircraft, self.keep = aircraft, keep
        self.kind, self.late_s = aircraft.kind, aircraft.late_s
        self.now, self.wait_until, self.heard = aircraft.now, aircraft.wait_until, aircraft.heard
        self.start, self.send, self.stop = aircraft.start, aircraft.send, aircraft.stop
        self.arrived: deque[float] = deque(maxlen=120)

    def pictures(self) -> list[Picture]:
        new = self.aircraft.pictures()
        self.arrived.extend(picture.taken for picture in new)
        if new:
            self.keep(new[-1])
        return new

    def rate(self) -> int:
        """Pictures in the last second."""
        return len([t for t in self.arrived if t > self.now() - 1.0])


@dataclass
class Hardware:
    """What is connected for one flight."""

    aircraft: Watched
    pilot: RemotePilot


class Station:
    def __init__(
        self,
        choice: Choice,
        logs: Path,
        setup: Setup | None = None,  # of a real drone; without one, it flies a simulated drone
        device: str = "cpu",
        real_time: bool = True,  # a simulated drone could fly faster than the clock, with nobody watching
        needs_page: bool = True,  # end a flight when the page stops asking
    ):
        self.choice, self.logs, self.setup, self.device = choice, logs, setup, device
        self.real_time, self.needs_page = real_time, needs_page
        self.lock = threading.Lock()
        self.orders: queue.SimpleQueue[tuple[str, Any]] = queue.SimpleQueue()
        self.stop_now, self.land_now, self.closing = (threading.Event() for _ in range(3))
        self.asked_at = time.monotonic()  # when the page last asked
        self.view: dict[str, Any] = {"state": GETTING_READY, "why": "Loading the pilot."}
        self.scene: dict[str, Any] = {}
        self.picture: tuple[int, bytes] | None = None
        self.events: deque[dict[str, str]] = deque(maxlen=EVENTS)
        self.room_checked = False
        self.version = 0  # of the scene
        self._summaries: dict[tuple[str, float], dict] = {}
        self.crew = threading.Thread(target=self._work, name="crew", daemon=True)

    # What the page may do. None of these wait for the drone.

    def order(self, what: str, told: Any = None) -> None:
        if what == "stop":
            self.stop_now.set()
        elif what == "land":
            self.land_now.set()
        else:
            self.orders.put((what, told))

    def look(self) -> dict[str, Any]:
        self.asked_at = time.monotonic()
        with self.lock:
            return self.view | {
                "events": list(self.events),
                "scene": self.version,
                "picture": self.picture[0] if self.picture else 0,
            }

    def flights(self) -> list[dict[str, Any]]:
        """Every log in the folder, the newest first."""
        found = []
        for path in sorted(self.logs.glob("*.jsonl"), reverse=True):
            key = (path.name, path.stat().st_mtime)
            if key not in self._summaries:
                try:
                    self._summaries[key] = summary(read(path))
                except (ValueError, KeyError, OSError):  # not a log, or still being written
                    continue
            found.append(self._summaries[key])
        return found

    def flight(self, name: str) -> dict[str, Any]:
        return detail(read(self.logs / Path(name).name))

    # The crew.

    def start(self) -> None:
        self.crew.start()

    def close(self) -> None:
        self.closing.set()
        self.stop_now.set()
        self.crew.join(timeout=10)

    def note(self, what: str, kind: str = "plain") -> None:
        with self.lock:
            self.events.appendleft({"at": time.strftime("%H:%M:%S"), "what": what, "kind": kind})

    def show(self, **view: Any) -> None:
        with self.lock:
            self.view = view

    def _work(self) -> None:
        while not self.closing.is_set():
            try:
                self.show(state=GETTING_READY, why="Loading the pilot and connecting to the drone.")
                with self._connect() as hardware:
                    self.stop_now.clear()
                    self.land_now.clear()
                    order = self._on_the_ground(hardware)
                    if order == "start":
                        self._flight(hardware)
            except Exception as error:  # whatever went wrong, the page should say so and live on
                traceback.print_exc()
                self.note(str(error), "bad")
                self.show(state=NOT_CONNECTED, why=str(error), can=["clear"])
                order = self._wait_for("clear", "choose")
            if order == "choose":
                self.room_checked = False

    def _wait_for(self, *whats: str) -> str:
        """Takes orders until one of these comes, and says which."""
        while not self.closing.is_set():
            try:
                what, told = self.orders.get(timeout=0.2)
            except queue.Empty:
                continue
            if what == "choose":
                try:
                    self.choice = self.choice.changed(told)
                except (ValueError, KeyError, TypeError) as error:
                    self.note(f"Not changed: {error}", "bad")
                    continue
            if what in whats:
                return what
        return "close"

    @contextlib.contextmanager
    def _connect(self) -> Iterator[Hardware]:
        """Everything for one flight. Leaving the `with` lets go of it, with the motors off."""
        choice, setup = self.choice, self.setup
        if setup and not choice.pipes:
            raise ValueError(
                "A real drone needs a circuit of pipes: nothing says yet where real gates stand."
            )
        course = (
            circuit.load([choice.track])
            if choice.pipes
            else practice_track(choice.number, self.device)
        )
        race = put_down(course, self.device, setup.place if setup else None)
        policy = PIPE_PILOT if choice.pipes else GATE_PILOT
        with contextlib.ExitStack() as held:
            if setup:
                receiver = held.enter_context(Receiver(setup.source))
                radio = held.enter_context(Radio(setup.port, setup.baud))
                aircraft: Aircraft = RealAir65(receiver, radio)
            else:
                aircraft = SimulatedAir65(race, choice.number)
                if choice.draw:
                    held.enter_context(Painter(aircraft, choice.number, self._keep))
            lens = setup.lens if setup else None
            pilot = RemotePilot(race, policy, choice.laps, aircraft.late_s, lens, choice.find_gates)
            pilot.warm_up()
            if setup:
                radio.open()
            with self.lock:
                self.scene = scene(race.mine if choice.pipes else course, choice) | {
                    "pilot": policy.stem,
                    "real": bool(setup),
                    "choice": asdict(choice),
                    "circuits": [PRACTICE, *circuit.names()],
                    "limits": {f.name: f.default for f in fields(Limits)},
                    "camera": [WIDTH, HEIGHT],
                    "port": setup.port if setup else "",
                }
                self.picture = None
                self.version += 1
            try:
                yield Hardware(Watched(aircraft, self._keep), pilot)
            finally:
                aircraft.stop()

    def pace(self, aircraft: Watched, began: tuple[float, float]) -> None:
        """Keeps a simulated drone, whose clock only moves when asked, from running ahead of ours."""
        if self.real_time and aircraft.kind != "real":
            ahead = (aircraft.now() - began[0]) - (time.monotonic() - began[1])
            time.sleep(max(0.0, min(ahead, 1.0)))

    def _checks(
        self, choice: Choice, heard: Heard, now: float, rate: float, things: int
    ) -> list[dict]:
        def said(at: float) -> bool:
            return now - at < FRESH_S

        free_gb = shutil.disk_usage(self.logs).free / 1e9
        word = "joints" if choice.pipes else "gate corners"
        rows = [
            (
                "Radio",
                heard.phase is Phase.SAFE and said(heard.link_at),
                f"Link quality {heard.link:.0f} %",
                "No word from the radio",
            ),
            (
                "Video",
                rate > 20,
                f"{rate:.0f} pictures a second",
                f"Only {rate:.0f} pictures a second",
            ),
            (
                "Drone",
                said(heard.mode_at) and not heard.armed and not heard.failsafe,
                "Answers, and its motors are off",
                "Doesn't answer, or isn't ready to start",
            ),
            (
                "Battery",
                heard.volts >= choice.start_volts,
                f"{heard.volts:.1f} V",
                f"{heard.volts:.1f} V. Swap it: it needs {choice.start_volts:.1f} V to start",
            ),
            (
                "Track in view",
                things >= THINGS_TO_SEE,
                f"Sees up to {things} {word}",
                f"Sees up to {things} {word}, and needs {THINGS_TO_SEE}. Turn it to face the track",
            ),
            (
                "Room",
                self.room_checked,
                "You have checked that nobody is near the track",
                "Check that nobody is near the track, then press R",
            ),
            ("Flight log", free_gb > 1, f"{free_gb:.0f} GB free", f"Only {free_gb:.1f} GB free"),
        ]
        return [
            {"name": n, "ok": bool(ok), "says": good if ok else bad} for n, ok, good, bad in rows
        ]

    def _on_the_ground(self, hardware: Hardware) -> str:
        """Watches a drone that stands still until it is started, or something else is chosen."""
        aircraft, pilot = hardware.aircraft, hardware.pilot
        began = (aircraft.now(), time.monotonic())
        things: list[list[float]] = []
        # A finder that sees three things in one picture and two in the next has the track in view.
        lately: deque[int] = deque(maxlen=round(1.0 / GROUND_S))
        self.note("Connected: " + ("the real drone" if self.setup else "a simulated drone"), "good")
        was_ready = None
        while not self.closing.is_set():
            aircraft.wait_until(aircraft.now() + GROUND_S)
            self.pace(aircraft, began)
            now, heard = aircraft.now(), aircraft.heard()
            pictures = aircraft.pictures()
            if pictures:
                things = things_in(pictures[-1], pilot.sight.detector)
                lately.append(len(things))
            rate = aircraft.rate()
            checks = self._checks(self.choice, heard, now, rate, max(lately, default=0))
            ready = all(c["ok"] for c in checks)
            left = [c["name"].lower() for c in checks if not c["ok"]]
            if ready != was_ready and (ready or was_ready is not None):
                failed = "No longer ready: " + ", ".join(left)
                self.note("All checks passed" if ready else failed, "good" if ready else "bad")
            was_ready = ready
            laps = "one lap" if self.choice.laps == 1 else f"{self.choice.laps} laps"
            self.show(
                state=READY if ready else NOT_READY,
                why=f"Hold Space for one second. It takes off and flies {laps}."
                if ready
                else "Press R once nobody is near the track."
                if left == ["room"]
                else "Still to do: " + ", ".join(left) + ".",
                motors=False,
                can=["start", "choose"] if ready else ["choose"],
                checks=checks,
                volts=heard.volts,
                link=heard.link,
                video={
                    "rate": rate,
                    "things": things,
                    "used": 0,
                    "late_ms": round(1000 * aircraft.late_s),
                },
                flight=len(list(self.logs.glob("*.jsonl"))) + 1,
            )
            if self.stop_now.is_set():
                aircraft.stop()
                self.note("Stop pressed on the ground", "bad")
                self.show(
                    state=STOPPED,
                    why="You pressed Esc. The motors were off already. Press Enter to get ready again.",
                    motors=False,
                    can=["clear"],
                )
                return self._wait_for("clear", "choose")
            with contextlib.suppress(queue.Empty):
                what, told = self.orders.get_nowait()
                if what == "room":
                    self.room_checked = True
                    self.note("Room checked", "good")
                elif what == "start" and ready:
                    return "start"
                elif what == "choose":
                    try:
                        self.choice = self.choice.changed(told)
                    except (ValueError, KeyError, TypeError) as error:
                        self.note(f"Not changed: {error}", "bad")
                    else:
                        return "choose"
        return "close"

    def _keep(self, picture: Picture) -> None:
        """The newest picture, for the page, if there is anything to show of it."""
        if isinstance(picture.seen, Found):
            return
        pixels = picture.seen.tobytes()
        with self.lock:
            self.picture = (self.picture[0] + 1 if self.picture else 1, pixels)

    def _flight(self, hardware: Hardware) -> None:
        aircraft, choice = hardware.aircraft, self.choice
        self.room_checked = False
        self.note("Motors on", "live")
        with self.lock:
            before = dict(self.view)
        starting = {"state": TAKING_OFF, "why": "Starting the motors.", "motors": True}
        self.show(**before | starting | {"can": ["stop"], "checks": None})
        aircraft.send(CENTRED)
        telling = Telling(self, hardware)
        try:
            why = fly(
                aircraft,
                hardware.pilot,
                self.logs,
                choice.limits,
                telling.asked_to_stop,
                telling,
                policy=(PIPE_PILOT if choice.pipes else GATE_PILOT).name,
                track=choice.track,
            )
        except ConnectionError as error:  # it didn't start its motors
            why = str(error)
        state, says = ENDINGS.get(why, (STOPPED, f"Stopped by itself: {why}."))
        if why == "stopped by hand":
            says = telling.stopped_by
        with self.lock:
            last = dict(self.view)
        self.note(says, "good" if state in (LANDED, FINISHED) else "bad")
        says += " Press Enter for a new flight."
        ended = {"state": state, "why": says, "motors": False, "can": ["clear"], "ended": True}
        self.show(**last | ended)
        self._wait_for("clear", "choose")


class Telling:
    """One flight, as the page gets to see it. remote.fly calls this after every frame."""

    def __init__(self, station: Station, hardware: Hardware):
        self.station, self.aircraft, self.pilot = station, hardware.aircraft, hardware.pilot
        self.clock, self.trail = LapClock(), deque(maxlen=TRAIL)
        self.began: tuple[float, float] | None = None  # on the drone's clock, and on ours
        self.state, self.laps_told, self.frames = TAKING_OFF, 0, 0
        self.things: list[list[float]] = []
        self.stopped_by = ""
        self.number = len(list(station.logs.glob("*.jsonl"))) + 1

    def asked_to_stop(self) -> bool:
        station = self.station
        if station.stop_now.is_set():
            self.stopped_by = "You pressed Esc."
        elif station.needs_page and time.monotonic() - station.asked_at > PAGE_GONE_S:
            self.stopped_by = "This window stopped asking, so nobody could have stopped the drone."
        return bool(self.stopped_by)

    def __call__(self, now: float, heard: Heard, sticks: Sticks) -> None:
        station, pilot, clock = self.station, self.pilot, self.clock
        self.began = self.began or (now, time.monotonic())
        t = now - self.began[0]
        sight, lander = pilot.sight, pilot.lander
        f, explorer = sight.filter, sight.explorer
        doubt = f.cov.diagonal(dim1=1, dim2=2)[:, :3].sum(-1).clamp(min=0).sqrt()
        looking = slow = torch.zeros_like(lander.down)
        if explorer:
            looking = (explorer.count == 0) & (explorer.target < 0)
            slow = ~explorer.done & ~looking
        # One trip to the processor for everything, which matters on a graphics card.
        floats = torch.cat((f.position[0], f.velocity[0], f.attitude[0], doubt, f.model.charge))
        whole = torch.stack(
            [
                sight.passed,
                sight.next_gate,
                sight.lap_gates,
                f.used,
                lander.down,
                lander.off,
                looking,
                slow,
            ]
        )
        *most, error, charge = floats.tolist()
        place, speed, attitude = most[:3], most[3:6], most[6:]
        passed, next_gate, gates, used, down, off, looks, slowly = whole.reshape(-1).tolist()
        clock.note(passed, t)
        if station.land_now.is_set() and not pilot.pipes and pilot.laps:
            pilot.laps = 0  # which the pilot takes as: every lap is flown, so land
            station.note("Landing asked for", "live")

        state = RACING
        if self.state == TAKING_OFF and -place[2] < LEFT_GROUND_M and not passed:
            state = TAKING_OFF
        if looks or slowly:
            state = LOOKING if looks else SLOW_LAP
        if down:
            state = LANDING
        if state != self.state:
            station.note(state.capitalize(), "live")
        laps = clock.laps(gates)
        if len(laps) > self.laps_told and state in (RACING, LANDING):
            best = " The best so far." if laps[-1] == min(laps) and len(laps) > 1 else ""
            station.note(f"Lap {len(laps)} in {laps[-1]:.2f} s.{best}", "good" if best else "plain")
        self.state, self.laps_told, self.frames = state, len(laps), self.frames + 1
        if sight.found:
            found = sight.found[0]
            self.things = _rounded(found.spot[0][found.sure[0] > SURE], 1)

        if self.frames % 2:  # the page asks ten times a second, so every other frame is plenty
            self.trail.append([round(v, 2) for v in place])
            roll, pitch, heading = tilt_of(attitude)
            wanted = station.choice.laps
            whys = {
                TAKING_OFF: "Rising from the floor.",
                LOOKING: "Looking round the room for gates.",
                SLOW_LAP: "Finding the gates. It races when its map is finished.",
                RACING: f"Lap {min(len(laps) + 1, wanted)} of {wanted}. Gate {next_gate + 1} is next.",
                LANDING: "Braking, then sinking to the floor.",
            }
            view = {
                "state": state,
                "why": whys[state],
                "motors": not off,
                "can": ["stop"] if pilot.pipes or down else ["stop", "land"],
                "t": round(t, 2),
                "volts": heard.volts,
                "link": heard.link,
                "charge": round(charge, 3),
                "used_mah": round((1 - charge) * AIR65.battery.capacity_mah),
                "roll": round(roll, 1),
                "pitch": round(pitch, 1),
                "heading": round(heading, 1),
                "sticks": [round(v, 3) for v in sticks],
                "speed": round(math.hypot(*speed), 2),
                "height": round(-place[2], 2),
                "doubt_cm": round(100 * error, 1),
                "place": [round(v, 2) for v in place],
                "trail": list(self.trail),
                "passed": passed,
                "next_gate": next_gate,
                "gates": gates,
                "laps": [round(lap, 2) for lap in laps],
                "this_lap": clock.into_lap(gates, t),
                "splits": [round(s, 2) for s in clock.this_lap(gates)],
                "last_splits": [round(s, 2) for s in clock.last_lap(gates)],
                "best_three": best_run(laps),
                "video": {
                    "rate": self.aircraft.rate(),
                    "things": self.things,
                    "used": used,
                    "late_ms": round(1000 * self.aircraft.late_s),
                },
                "flight": self.number,
            }
            if explorer:
                known = torch.cat((f.middles[0], f.headings[0, :, None]), -1)
                view["own_map"] = {
                    "gates": _rounded(known[f.known[0]]),
                    "sure": f.firm[0][f.known[0]].tolist(),
                    "whole": bool(f.whole[0]),
                }
            station.show(**view)
        station.pace(self.aircraft, self.began)


def server(station: Station, port: int) -> ThreadingHTTPServer:
    """Answers the page, on this computer only. `serve_forever` starts it."""

    class Handler(BaseHTTPRequestHandler):
        def log_message(self, *args: object) -> None:
            pass

        def reply(self, kind: str, body: bytes, status: int = 200) -> None:
            self.send_response(status)
            self.send_header("Content-Type", kind)
            self.send_header("Content-Length", str(len(body)))
            self.send_header("Cache-Control", "no-store")
            self.end_headers()
            self.wfile.write(body)

        def tell(self, thing: object, status: int = 200) -> None:
            self.reply("application/json", json.dumps(thing, allow_nan=False).encode(), status)

        def do_GET(self) -> None:
            path, _, query = self.path.partition("?")
            if path == "/":
                self.reply("text/html; charset=utf-8", PAGE.read_bytes())
            elif path == "/font":
                self.reply("font/woff2", FONT.read_bytes())
            elif path == "/state":
                self.tell(_clean(station.look()))
            elif path == "/scene":
                with station.lock:
                    self.tell(_clean(station.scene | {"version": station.version}))
            elif path == "/picture":
                with station.lock:
                    picture = station.picture
                self.reply("application/octet-stream", picture[1] if picture else b"")
            elif path == "/flights":
                self.tell(_clean(station.flights()))
            elif path == "/flight":
                try:
                    self.tell(_clean(station.flight(unquote(query))))
                except (OSError, ValueError):
                    self.tell({"error": "no such flight"}, 404)
            else:
                self.reply("text/plain", b"not here", 404)

        def do_POST(self) -> None:
            what = self.path.lstrip("/")
            if what not in ("start", "stop", "land", "clear", "room", "choose"):
                self.reply("text/plain", b"not here", 404)
                return
            # A browser lets any web page post here, but only our own page can add this, so no
            # other page can start the motors. Anyone may stop them.
            if what != "stop" and self.headers.get(OURS) != "page":
                self.reply("text/plain", b"only the ground station's own page may ask that", 403)
                return
            body = self.rfile.read(int(self.headers.get("Content-Length") or 0))
            try:
                told = json.loads(body) if body else None
            except json.JSONDecodeError:
                self.reply("text/plain", b"not JSON", 400)
                return
            station.order(what, told)
            self.tell({"ok": True})

    return ThreadingHTTPServer(("127.0.0.1", port), Handler)


def _clean(thing: Any) -> Any:
    """Without the nans and infinities that a page can't read."""
    if isinstance(thing, float):
        return thing if math.isfinite(thing) else None
    if isinstance(thing, dict):
        return {k: _clean(v) for k, v in thing.items()}
    if isinstance(thing, (list, tuple, deque)):
        return [_clean(v) for v in thing]
    return thing


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("--setup", type=Path, help="fly the real drone that this file describes")
    parser.add_argument("--track", default=PRACTICE, choices=[PRACTICE, *circuit.names()])
    parser.add_argument("--laps", type=int, default=3)
    parser.add_argument(
        "--find-gates", action="store_true", help="map the gates on a slow lap first"
    )
    parser.add_argument(
        "--draw",
        action=argparse.BooleanOptionalAction,
        help="draw the simulated drone's video; without a word, only on a graphics card",
    )
    parser.add_argument("--logs", type=Path, default=Path("logs"), help="where flight logs go")
    parser.add_argument("--port", type=int, default=8770)
    parser.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    args = parser.parse_args()
    torch.set_num_threads(1)
    args.logs.mkdir(parents=True, exist_ok=True)
    draw = args.device.startswith("cuda") if args.draw is None else args.draw
    choice = Choice().changed(
        {"track": args.track, "laps": args.laps, "find_gates": args.find_gates, "draw": draw}
    )
    setup = Setup.read(args.setup) if args.setup else None
    station = Station(choice, args.logs, setup, args.device)
    station.start()
    with server(station, args.port) as answering:
        print(
            f"The ground station is at http://localhost:{args.port}  (Ctrl+C ends it)", flush=True
        )
        try:
            answering.serve_forever()
        except KeyboardInterrupt:
            pass
        finally:
            station.close()


if __name__ == "__main__":
    main()
