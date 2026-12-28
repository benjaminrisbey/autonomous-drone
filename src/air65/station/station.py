"""The ground station: the program behind Fly on the site, from plugging in to the log.

    air65 station                           # the drone that my-drone.toml describes
    air65 station --setup other.toml
    air65 station --simulate                # a stand-in, to try the page without any hardware
    air65 station --simulate --setup my-drone.toml   # a stand-in of that very drone and room

Its page is Fly on the site that `air65 dashboard` serves, http://localhost:8780/#tab=fly, opened on
the same computer. That page can also start this program. The two are apart so that nothing the
site does can hold up the pilot: the page asks here directly, and once it is open a flight needs
nothing of the dashboard any more.

It is remote.py with a page in front of it: the same pilot, the same limits, the same rehearsal
before a flight and the same flight logs. What it adds is the time on the ground. The video, the
radio and the setup file are each looked at ten times a second and opened again by themselves, so
the camera can be watched before there is a radio, and a cable can be plugged in while the page is
open. Each thing that keeps it from flying is named, with what to do about it. After a flight it
says why that ended and what the last seconds looked like, and everything it noticed is kept in
`station.log` beside the flight logs.

THE REAL FLIGHTS HAVE NEVER BEEN TRIED ON A REAL DRONE. Take the propellers off for the first runs.
"""

import argparse
import atexit
import contextlib
import importlib.util
import json
import math
import os
import platform
import queue
import re
import shutil
import sys
import threading
import time
import tomllib
import traceback
from collections import deque
from collections.abc import Callable, Sequence
from dataclasses import asdict, dataclass, field, fields, replace
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from itertools import pairwise
from pathlib import Path
from statistics import median
from typing import Any, override
from urllib.parse import unquote

import torch
from torch import Tensor

from air65.dashboard.flying import AFAR, AFAR_ORDERS, LOOKS, ORDERS, OURS, PORT, SITE
from air65.flight import preflight
from air65.flight.preflight import (
    FRESH_S,
    START_VOLTS,
    THINGS_TO_SEE,
    battery_trouble,
    drone_trouble,
)
from air65.flight.rehearsal import Plan, rehearse
from air65.flight.remote import (
    DT,
    ENOUGH_HZ,
    Aircraft,
    Limits,
    RealAir65,
    RemotePilot,
    fly,
    put_down,
)
from air65.flight.stand_in import SimulatedAir65
from air65.hardware.betaflight import CENTRED, Sticks
from air65.hardware.radio import Heard, Phase, Radio, never
from air65.hardware.receiver import Picture, Receiver, Sighting
from air65.hardware.settings import Settings
from air65.hardware.setup import Setup
from air65.leaving import leave_when_killed
from air65.navigation.careful import FLYING as CAREFULLY
from air65.navigation.sight import JOINT_OFF_M
from air65.paths import SAVED, write_whole
from air65.physics.params import Drone
from air65.pilots.options import tuned
from air65.records import fit
from air65.records.flightlog import Flight, logs_in, read
from air65.records.recorder import CAREFUL, PHASES
from air65.tracks import circuit, layouts
from air65.tracks.circuit import Circuits
from air65.tracks.circuit_race import CircuitRace
from air65.tracks.room import FAR_BELOW_M
from air65.trials.pipe_pilots import NEWEST, PipePilot
from air65.vision.camera import HEIGHT, WIDTH, Lens
from air65.vision.detector import SURE, Found, corners_in

from .aside import aside
from .journal import Journal

SETUP = Path("my-drone.toml")  # the setup file it looks for when none is named
JOURNAL = "station.log"  # in the log folder: everything the station noticed, flights or not
NEWEST_PILOT = SAVED.parent / NEWEST  # wherever the station is started from
HOVER, SLOW, RACE = "hover", "slow", "race"  # what a flight is to do
LEAST_VOLTS = 3.0, 4.4  # what a battery may be asked to have before a flight
GROUND_S = 0.1  # between two looks at a drone that stands on the floor
RETRY_S = 3.0  # between two tries to open the video or the radio
HOVER_S = 5.0  # a first flight hovers this long, to tell how late the drone obeys
# Of what the delay was unsure by before, as fit.py has it. A hover that leaves more says little.
SURE_ENOUGH = 0.7
PAGE_GONE_S = 1.5  # a flight ends if the page hasn't asked for this long
AFAR_GONE_S = 6.0  # or this long, if it is a stand-in's and the page is open on another device
# What was asked for so long ago isn't done any more: motors that start later surprise somebody.
START_GOOD_S = 1.0
WELL_S = 2.0  # how long something may be missing without the room having to be looked at again
ROOM_S = 120.0  # and how long that look lasts
NEEDS_GB = 1.0  # of disk, for the log and the film
HANGS_S = 0.5  # without a frame in flight, until the page is told that the pilot has stopped
JOURNAL_BYTES = 5_000_000  # after which it begins a new one, and keeps one old one
BODY_BYTES, PATIENCE_S = 10_000, 5.0  # the most an order may bring, and how long that may take
TRAIL = 400  # places behind the drone on the map
SERIES = 600  # points in each curve of a flight that is looked at afterwards
EVENTS = 40
LAST_S = 2.0  # of a flight are looked at closely when it is over
GAP_S = 0.1  # between two pictures is worth a word
LEFT_S = 900.0  # a stand-in that nobody looks at for so long ends, for the memory it holds
REFUSED_AFAR = "another device can only practise with a simulated drone"
HOSTS = ("localhost", "127.0.0.1", "[::1]")  # the names this computer may be asked by
AROUND_M = 0.9  # of floor that the map shows round a circuit of pipes

# What the banner can say.
GETTING_READY, NOT_READY, READY = "getting ready", "not ready", "ready"
TAKING_OFF, HOVERING, LOOKING, SLOW_LAP, RACING, FLYING_BACK, LANDING = (
    "taking off",
    "hovering",
    "looking round",
    "slow lap",
    "racing",
    "flying back",
    "landing",
)
LANDED, STOPPED, LINK_LOST, FAILED = "landed", "motors stopped", "link lost", "not started"
# The recorder's name for each part of a flight, and ours.
STATES = {
    "look": LOOKING,
    "slow lap": SLOW_LAP,
    "race": RACING,
    "flying back": FLYING_BACK,
    "landing": LANDING,
    "motors off": LANDING,
    "take-off": TAKING_OFF,
    "hover": HOVERING,
}

# Why a flight is over, as remote.fly and the radio say it: what the banner shows, what that means,
# and what to look at.
ENDINGS: dict[str, tuple[str, str, str]] = {
    "landed": (LANDED, "It landed by itself and switched its motors off.", ""),
    "stopped by hand": (STOPPED, "You stopped the motors.", ""),
    "the radio has stopped": (
        LINK_LOST,
        "The process that sends the sticks switched the motors off.",
        (
            "Either its serial port went away (the cable, or usbipd in WSL), or the pilot kept it "
            "waiting for more than a tenth of a second. The terminal that runs the station says "
            "which."
        ),
    ),
    "the drone has switched its motors off": (
        LINK_LOST,
        "The drone disarmed itself, or went into failsafe.",
        (
            "Betaflight does that when it loses the radio link or notices a crash. Look at the "
            "link quality below, and at how far the drone was from the radio module."
        ),
    ),
    "the drone is silent": (
        LINK_LOST,
        "The drone said nothing about itself for two seconds.",
        (
            "The link is lost or its telemetry has stopped. Look whether Telem Ratio is 1:16 or "
            "1:8 in the ExpressLRS menu, and at the battery: a drone that browns out is silent too."
        ),
    ),
    "the battery is empty": (
        STOPPED,
        "The battery stayed under its limit for a second and a half with the motors running.",
        "Swap it. A worn cell sags early under full throttle: the curve in Flights shows when.",
    ),
    "the computer is too slow": (
        STOPPED,
        "The sticks left later than the limit allows.",
        (
            "Something else took the processor or the graphics card for a moment. Close what else "
            "runs, and look at the slowest frame below."
        ),
    ),
    "no video": (
        STOPPED,
        "No picture came for longer than the limit allows.",
        (
            "Look at the receiver, its channel and its cable. If pictures were dropped (below), "
            "the computer was behind instead."
        ),
    ),
    "it can't see where it stands": (
        STOPPED,
        "Its motors ran, but it stayed on the floor: its pictures don't fit its start place.",
        (
            "Put it where the setup file says it starts, facing the track, with several joints in "
            "view. If it stands right, look at the camera's angle and the light."
        ),
    ),
    "lost: its pictures aren't what it expects": (
        STOPPED,
        "What it saw stopped agreeing with where it believed it was.",
        (
            "After a crash that is how it should end. Without one: is the track built as planned, "
            "the start place and the camera's angle in the setup file right to a degree, and is "
            "there light enough to find the joints? The video of the flight shows what it saw."
        ),
    ),
    "lost: it gets through no more gates": (
        STOPPED,
        "It got through no gate for two seconds while racing.",
        (
            "It hung in a pipe or flew beside the track. The map in Flights shows where it "
            "believed it was."
        ),
    ),
    "lost: it isn't where it steers": (
        STOPPED,
        "It stayed behind the place that it was steering for.",
        (
            "It hung in a pipe or could hardly fly: look at its propellers and its battery. The "
            "map in Flights shows where it was."
        ),
    ),
    "lost: it believes it is outside the room": (
        STOPPED,
        "By its own reckoning it left the room.",
        "Check the room's size and the start place in the setup file.",
    ),
    "lost: it believes it is above the ceiling or below the floor": (
        STOPPED,
        "By its own reckoning it went through the ceiling or the floor.",
        "Check the ceiling's height in the setup file, and how strong it takes the drone to be.",
    ),
    "out of time": (STOPPED, "It flew for as long as a flight may last.", ""),
    "crashed: it lies on the floor": (
        STOPPED,
        "It touched the floor on its way back, and switched its motors off.",
        "Its last gate may be low, or its place was wrong. The map in Flights shows where it was.",
    ),
    "crashed, by its tilt": (
        STOPPED,
        "The drone's own gyro said it was tilted very differently from what the pilot believed.",
        "It hit something or flipped over.",
    ),
    "lost: its position makes no sense": (
        STOPPED,
        "The pilot's reckoning broke down.",
        "That is a fault in the program, not in the drone. Keep the log.",
    ),
    "the drone didn't start its motors": (
        FAILED,
        "It was asked to arm, and said it stayed disarmed.",
        (
            "Betaflight lists why on its Setup tab, under arming disable flags. Usual ones: it "
            "doesn't stand level, the USB cable is in, or it lost the radio a moment ago."
        ),
    ),
    "the drone doesn't answer": (
        FAILED,
        "It was asked to arm, and said nothing about its mode afterwards.",
        "Its telemetry has stopped. Is it bound, switched on and near the radio module?",
    ),
    "the drone isn't in acro mode: look at its mode switch": (
        FAILED,
        "It armed in a mode the pilot can't fly, so the motors were stopped at once.",
        "A mode such as Angle is on a switch the computer sends. Read out its settings again.",
    ),
}


CUT_SHORT = "cut short"  # how a flight ended whose log just stops


def ending(why: str) -> tuple[str, str, str]:
    """The banner's word for the end of a flight, what happened, and what to look at."""
    if why == CUT_SHORT:
        return (STOPPED, "The log just stops: the program ended in the middle of the flight.", "")
    if why in ENDINGS:
        return ENDINGS[why]
    if why.startswith("the radio on"):
        return (FAILED, f"The motors were not started: {why}.", ENDINGS["the radio has stopped"][2])
    return (STOPPED, f"Stopped by itself: {why}.", "")


@dataclass(frozen=True)
class Choice:
    """What the next flight should be."""

    track: str = "track1"  # a circuit of pipes
    plan: str = HOVER
    laps: int = 1  # of a slow flight or a race
    policy: str = ""  # the name of the one that races; "" for the usual one for the track
    number: int = 1  # which simulated drone
    start_volts: float = START_VOLTS
    limits: Limits = field(default_factory=Limits)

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
        if new.plan not in (HOVER, SLOW, RACE):
            raise ValueError(f"a flight is a hover, slow laps or a race, not {new.plan}")
        if not 1 <= new.laps <= 50:
            raise ValueError("between 1 and 50 laps")
        if new.track not in layouts.names():
            raise ValueError(f"there is no circuit called {new.track}")
        if not all(0 < v < math.inf for v in asdict(new.limits).values()):
            raise ValueError("every limit has to be more than nothing")
        if not LEAST_VOLTS[0] <= new.start_volts <= LEAST_VOLTS[1]:
            low, high = LEAST_VOLTS
            raise ValueError(f"the battery to start with has {low} to {high} V")
        return new

    @property
    def flown_laps(self) -> int:
        return 0 if self.plan == HOVER else self.laps

    def says(self) -> str:
        laps = "one lap" if self.laps == 1 else f"{self.laps} laps"
        if self.plan == HOVER:
            return f"It takes off, hovers for {HOVER_S:.0f} seconds and lands."
        if self.plan == SLOW:
            return f"It takes off, flies {laps} slowly and lands."
        return f"It takes off, races {laps} and lands."


def policies(track: str) -> dict[str, Path]:
    """The pilots that can race round these pipes, by the names they are chosen by. The first is the
    usual one: a training's newest, if it practised here."""
    saved = "pipes.pt", "any-pipes.pt"
    known = {name: SAVED / name for name in saved if (SAVED / name).exists()}
    try:
        name = PipePilot.newest([track], NEWEST_PILOT).name
    except (OSError, ValueError):  # there is none, or not one for here
        return known
    return {name: NEWEST_PILOT / "pipes.pt"} | known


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


def _rounded(rows: Tensor, digits: int = 3) -> list[list[float]]:
    return [[round(v, digits) for v in row] for row in rows.tolist()]


def openings(course: Circuits) -> list[list[list[float]]]:
    """The four corners of each gate's opening, one after the other round it."""
    used = int(course.gates[0])
    middle, across, upright = (x[0, :used] for x in (course.middle, course.across, course.upright))
    sides = ((-1, -1), (1, -1), (1, 1), (-1, 1))
    corners = torch.stack([middle + a * across + u * upright for a, u in sides], 1)
    return [_rounded(gate) for gate in corners]


def scene(course: Circuits, title: str, records: dict[str, float]) -> dict[str, Any]:
    """What stands in the room, for the page to draw."""
    used = int(course.gates[0])
    real = course.pipes[0, :, :, 2].amax(-1) < FAR_BELOW_M / 2
    heading = torch.atan2(course.front[0, :used, 1], course.front[0, :used, 0])
    low, high = course.low[0].tolist(), course.high[0].tolist()
    line = course.guide[0, :, :2]
    (north0, east0), (north1, east1) = line.amin(0).tolist(), line.amax(0).tolist()
    return {
        "title": title,
        "records": records,
        "pipes": [_rounded(pipe) for pipe in course.pipes[0][real]],
        "joints": _rounded(course.joints[0][course.joints[0, :, 2] < FAR_BELOW_M / 2]),
        "line": _rounded(course.guide[0, ::4]),
        "gates": _rounded(torch.cat((course.middle[0, :used], heading[:, None]), -1)),
        "openings": openings(course),
        "start": [*course.start[0, :2].tolist(), math.degrees(float(course.facing[0]))],
        "walls": [low[0], high[0], low[1], high[1]],
        "view": [north0 - AROUND_M, north1 + AROUND_M, east0 - AROUND_M, east1 + AROUND_M],
        "ceiling_m": -low[2],
    }


@torch.no_grad()
def things_in(
    picture: Picture | Sighting, detector: Callable[[Tensor], Tensor], device: torch.device
) -> list[list[float]]:
    """Where the detector finds joints in a picture, in pixels."""
    if isinstance(picture, Sighting):
        found: Found = picture.found
    else:
        pixels = torch.from_numpy(picture.seen).to(device).permute(2, 0, 1)[None]
        found = corners_in(detector(pixels.float() / 255))
    return _rounded(found.spot[0][found.sure[0] > SURE].cpu(), 1)


def summary(flight: Flight) -> dict[str, Any]:
    """A flight log in a few numbers."""
    frames, maps = flight.frames, flight.maps
    gates = len([g for g in maps[-1]["gates"] if g]) if maps else 0
    clock = LapClock()
    for frame in frames:
        clock.note(frame["passed"], frame["t"])
    laps = clock.laps(gates)
    ended = flight.ended["what"] if flight.ended else CUT_SHORT
    return {
        "name": flight.path.name,
        "written": flight.start["written"],
        "source": flight.start.get("source", ""),
        "plan": flight.start.get("plan", ""),
        "ended": ended,
        "good": ended == "landed",
        "laps": [round(lap, 2) for lap in laps],
        "best_three": best_run(laps),
        "seconds": frames[-1]["t"] if frames else 0.0,
        "gates": gates,
        "film": flight.start.get("film", ""),
    }


def nearest(flight: Flight, limits: Limits) -> dict[str, float]:
    """How near a flight came to what would have stopped its motors: the most of each, or the least
    of what must not get too small, by the names that `Limits` has for them. What its log doesn't
    tell is not there."""
    frames = flight.frames
    if not frames:
        return {}
    end = frames[-1]["t"]
    near = {"video_s": flight.longest_wait, "flight_s": end}
    if late := [f["late"] for f in frames if f["phase"] != "look" and "late" in f]:
        near["slow_s"] = max(late)
    if volts := [f["volts"] for f in frames if math.isfinite(f["volts"])]:
        near["volts"] = min(volts)
    # Pictures that fit what it believes, as the guard counts them, and the longest wait for one.
    # On the floor, and until it has seen where it stands, it waits for none.
    looks = [e["t"] for e in flight.events if e["what"] == "phase" and e["to"] != "look"]
    begun = min(looks, default=0.0)
    flown = [p for p in flight.pictures if p["t"] >= begun]
    shares = [p["fitted"] / len(p["corners"]) for p in flown if p["corners"]]
    fits = [p["t"] for p in flown if p["fitted"] >= max(2, limits.fit * max(1, len(p["corners"])))]
    if fits:
        near["fit"] = median(shares)
        near["unsure_slowly_s" if _slow(flight) else "unsure_s"] = _longest([begun, *fits, end])
    raced = [f for f in frames if f["phase"] == "race"]
    if raced:
        through = [b["t"] for a, b in pairwise(raced) if b["passed"] != a["passed"]]
        near["stuck_s"] = _longest([raced[0]["t"], *through, raced[-1]["t"]])
    room = flight.start.get("setup", {}).get("room")
    if room:
        beyond = (
            max(abs(f["position"][i]) - room[i] / 2 for f in frames for i in (0, 1)),
            max(-f["position"][2] - room[2] for f in frames),
        )
        near["outside_m"] = max(0.0, *beyond)
    return {name: round(value, 3) for name, value in near.items() if math.isfinite(value)}


def _slow(flight: Flight) -> bool:
    return not any(f["phase"] == "race" for f in flight.frames)


def _longest(marks: list[float]) -> float:
    return max((b - a for a, b in pairwise(marks)), default=0.0)


def diagnosis(flight: Flight, limits: Limits | None = None) -> dict[str, Any]:
    """Why a flight ended and what its last seconds looked like, for the question: what now?"""
    limits = limits or Limits()
    frames, pictures, events = flight.frames, flight.pictures, flight.events
    why = flight.ended["what"] if flight.ended else CUT_SHORT
    _, happened, look_at = ending(why)
    end = frames[-1]["t"] if frames else 0.0
    last = [p for p in pictures if p["t"] > end - LAST_S]
    longest = flight.longest_wait
    seen = [len(p["corners"]) for p in last]
    fitted = [p["fitted"] for p in last]
    blind = len([n for n in fitted if n < 2])
    volts = [f["volts"] for f in frames if f["t"] > end - LAST_S and math.isfinite(f["volts"])]
    final = frames[-1] if frames else None
    findings: list[dict[str, Any]] = []

    def find(what: str, bad: bool) -> None:
        findings.append({"what": what, "bad": bad})

    if not frames:
        find("The log has no frames: the flight ended before the first sticks were sent.", True)
    else:
        rate = len(last) / min(LAST_S, max(end, DT))
        find(
            f"{rate:.0f} pictures a second at the end.",
            rate < ENOUGH_HZ,
        )
        find(
            f"Longest wait for a picture: {1000 * longest:.0f} ms.",
            longest > GAP_S,
        )
        if last:
            find(
                f"{median(seen):.0f} joints in view, {median(fitted):.0f} of them where its map "
                f"has them. {blind} of {len(last)} pictures had fewer than two that fitted.",
                blind > len(last) / 2,
            )
        if final:
            doubt, height = 100 * final["doubt"], -final["position"][2]
            find(
                f"At the end: {final['phase']}, {height:.2f} m up, "
                f"{math.hypot(*final['velocity']):.1f} m/s, sure of its place to {doubt:.0f} cm, "
                f"{final['passed']} gates passed.",
                doubt > 30,
            )
        if volts:
            find(
                f"Battery down to {min(volts):.2f} V at the end.",
                min(volts) < limits.volts + 0.15,
            )
    told = [
        {"t": round(e["t"], 2), "what": e["what"]}
        for e in events
        if e["what"] not in ("gate", "phase") and e["t"] > end - 3 * LAST_S
    ]
    return {
        "name": flight.path.name,
        "why": why,
        "happened": happened,
        "look_at": look_at,
        "seconds": round(end, 2),
        "findings": findings,
        "nearest": nearest(flight, limits),
        "events": told[-EVENTS:],
        "film": flight.start.get("film", ""),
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
        "diagnosis": diagnosis(flight),
    }


def _changed(path: Path | None) -> float:
    """When a file was last written, or 0 if there is none."""
    try:
        return path.stat().st_mtime if path else 0.0
    except OSError:
        return 0.0


def port_trouble(port: str) -> str:
    """Why the radio's serial port can't be opened, as far as that can be told without trying."""
    if importlib.util.find_spec("serial") is None:
        return "pyserial isn't installed. Run: uv sync --group real"
    if os.name != "posix":
        return ""
    if not Path(port).exists():
        wsl = "microsoft" in platform.release().lower()
        attach = " and attached to WSL (usbipd attach --wsl --busid ...)" if wsl else ""
        return f"There is no {port}. Is the radio module plugged in{attach}?"
    if not os.access(port, os.R_OK | os.W_OK):
        return f"You may not open {port}. Run: sudo usermod -aG dialout $USER, then log in again"
    return ""


def with_loop(text: str, loop_s: float) -> str:
    """A setup file's text with this `loop_s` in its [video] part, over one that is there or
    commented out."""
    line = f"loop_s = {loop_s:.4f}  # measured by the ground station from a hover"
    part = re.search(
        r"^[ \t]*\[video\][^\n]*\n(.*?)(?=^[ \t]*\[|\Z)", text, re.MULTILINE | re.DOTALL
    )
    if not part:
        raise ValueError("the setup file has no [video] part to put loop_s in")
    body = part[1]
    for there in (r"^[ \t]*loop_s[ \t]*=.*$", r"^[ \t]*#[ \t]*loop_s[ \t]*=.*$"):
        body, found = re.subn(there, line, body, count=1, flags=re.MULTILINE)
        if found:
            break
    else:
        body = f"{line}\n{body}"
    new = text[: part.start(1)] + body + text[part.end(1) :]
    wanted = tomllib.loads(text)
    wanted["video"]["loop_s"] = round(loop_s, 4)
    if tomllib.loads(new) != wanted:
        raise ValueError(f"put this into its [video] part by hand: {line}")
    return new


class Watched:
    """An aircraft that tells the station about every frame of its flight. remote.fly sends sticks
    once a frame, after the pilot has thought, so that is when the station looks."""

    def __init__(
        self,
        aircraft: Aircraft,
        each_frame: Callable[["Watched", Sticks], None],
        stopped: Callable[[], None],  # called as soon as the motors are off
    ) -> None:
        self.aircraft, self.each_frame, self.stopped = aircraft, each_frame, stopped
        self.arrived: deque[float] = deque(maxlen=240)
        self.newest: Picture | Sighting | None = None
        self.said = Heard()
        self.due = self.late = 0.0  # when this frame's sticks were due, and how late they left
        self.latest = 0.0  # the longest any left late

    @property
    def kind(self) -> str:
        return self.aircraft.kind

    @property
    def late_s(self) -> float:
        return self.aircraft.late_s

    @property
    def stamped_late_s(self) -> float:
        return self.aircraft.stamped_late_s

    @property
    def pictures_hz(self) -> float | None:
        return self.aircraft.pictures_hz

    def now(self) -> float:
        return self.aircraft.now()

    def wait_until(self, moment: float) -> None:
        self.due = moment
        self.aircraft.wait_until(moment)

    def pictures(self) -> Sequence[Picture | Sighting]:
        new = self.aircraft.pictures()
        self.arrived.extend(self.now() for _ in new)
        if new:
            self.newest = new[-1]
        return new

    def heard(self) -> Heard:
        self.said = self.aircraft.heard()
        return self.said

    def start(self, asked_to_stop: Callable[[], bool] = never) -> None:
        self.aircraft.start(asked_to_stop)

    def send(self, sticks: Sticks) -> None:
        self.aircraft.send(sticks)
        self.late = self.now() - self.due
        self.latest = max(self.latest, self.late)
        self.each_frame(self, sticks)

    def stop(self) -> None:
        self.aircraft.stop()
        self.stopped()

    def rate(self) -> int:
        """Pictures in the last second."""
        return len([t for t in self.arrived if t > self.now() - 1.0])


Key = tuple[object, ...]  # what a bench was made for


@dataclass
class Bench:
    """What stands ready for a flight: the track, the pilot, and for a stand-in the drone."""

    key: Key
    course: Circuits
    race: CircuitRace
    pilot: RemotePilot
    plan: Plan
    stand_in: SimulatedAir65 | None
    joint_off_m: float | None = None  # how exactly it is known where the pipes stand
    flown_by: str = ""  # the name of the policy that races, if one does


def _named_changed(setup: Setup | None) -> float:
    """When one of the files that the setup file names last changed."""
    if not setup:
        return _changed(None)
    return max(_changed(setup.settings), _changed(setup.measured.path if setup.measured else None))


@dataclass
class Row:
    """One thing a flight needs, on the list before take-off."""

    name: str
    ok: bool
    says: str
    fix: str = ""  # what to do about it
    waits: bool = False  # it is being worked on, and needs nothing from anyone


class Station:
    def __init__(
        self,
        choice: Choice,
        logs: Path,
        setup: Path | None = SETUP,  # of the drone, real or stood in for
        simulate: bool = False,
        look_on: str = "cpu",  # where the detector looks at pictures
        real_time: bool = True,  # a stand-in could fly faster than the clock, with nobody watching
        needs_page: bool = True,  # end a flight when the page stops asking
        stand_in: tuple[Drone[float], float]
        | None = None,  # the drone to stand in for, and its camera's angle, without a setup file
    ) -> None:
        self.choice, self.logs, self.setup_path, self.simulate = choice, logs, setup, simulate
        self.look_on, self.real_time, self.needs_page = look_on, real_time, needs_page
        self.usual_stand_in = stand_in or (tuned("air65"), float(Lens.tilt_deg))
        self.lock = threading.Lock()
        # What was asked for, with what, and when.
        self.orders: queue.SimpleQueue[tuple[str, Any, float]] = queue.SimpleQueue()
        self.stop_now, self.land_now, self.closing = (threading.Event() for _ in range(3))
        self.asked_at = time.monotonic()  # when the page that watches over a flight last asked
        self.seen_at = self.asked_at  # when anyone last looked
        self.watcher = ""  # the page that started the last flight; "" for any
        self.patience_s = PAGE_GONE_S  # with that page
        self.view: dict[str, Any] = {"state": GETTING_READY, "why": "Starting."}
        self.scene: dict[str, Any] = {}
        self.version = 0  # of the scene
        self.picture: tuple[int, bytes] | None = None
        self.events: deque[dict[str, str]] = deque(maxlen=EVENTS)
        self.room_at = -math.inf  # when somebody last said that nobody is near the track
        self.well_at = -math.inf  # when nothing but that was last missing
        self.frame_at: float | None = None  # when the flight's last frame was, if it is in the air
        self.last: dict[str, Any] | None = None  # the diagnosis of the last flight
        self.delay: dict[str, Any] | None = None  # how late the drone obeys, once measured
        self._summaries: dict[tuple[str, float], dict[str, Any]] = {}
        # What the crew holds. Only its own thread touches these.
        self.setup: Setup | None = None
        self.setup_trouble, self.setup_stamp = "", (0.0, 0.0)
        self.complaints: list[str] | None = None  # of the drone's settings; None if unread
        self.settings_trouble = ""
        self.receiver: Receiver | None = None
        self.video_trouble, self.video_tried = "", -math.inf
        self.radio: Radio | None = None
        self.radio_line: tuple[str, int] | None = None
        self.radio_trouble, self.radio_tried = "", -math.inf
        self.bench: Bench | None = None
        self.bench_trouble: tuple[Key, str] | None = None
        self.bench_again_at = 0.0  # when it is tried once more after such a trouble
        self.rehearsals: dict[Key, tuple[bool, str] | None] = {}  # None while one runs
        self.taken_before = 0, 0  # pictures that came, and were left out, before the flight
        self.arrived: deque[float] = deque(maxlen=240)
        self.things: list[list[float]] = []
        self.lately: deque[int] = deque(maxlen=round(1.0 / GROUND_S))
        self.was_ready: bool | None = None
        self.told: dict[str, str] = {}  # the last trouble that was noted of each kind
        self.journal = Journal(logs / JOURNAL, JOURNAL_BYTES, self.note_unkept)
        self.crew = threading.Thread(target=self._work, name="crew", daemon=True)

    # What the page may do. None of these wait for the drone.

    def order(self, what: str, told: Any = None, afar: bool = False) -> None:
        """`afar` is whether it comes from another device. A real drone takes no such order."""
        if afar and not (self.simulate and what in AFAR_ORDERS):
            raise PermissionError(REFUSED_AFAR)
        if what == "start":
            self.patience_s = AFAR_GONE_S if afar else PAGE_GONE_S
            self.asked_at = time.monotonic()
        if what == "start" and isinstance(told, dict):
            self.watcher = str(told.get("page", ""))
        if what == "stop":
            self.stop_now.set()
        elif what == "land":
            self.land_now.set()
        else:
            self.orders.put((what, told, time.monotonic()))

    def look(self, page: str | None = "") -> dict[str, Any]:
        """What the page shows. `page` is the name that the asking page has for itself. A flight
        goes on only while the page that started it asks: another window that was left open
        somewhere may have nobody in front of it. None is a look that doesn't count at all."""
        self.seen_at = time.monotonic()
        if page is not None and self.watcher in ("", page):
            self.asked_at = self.seen_at
        with self.lock:
            return self._view_now() | {
                "events": list(self.events)[:12],
                "scene": self.version,
                "picture": self.picture[0] if self.picture else 0,
                "last": self.last,
                "delay": self.delay,
            }

    def _view_now(self) -> dict[str, Any]:
        """The view, unless it is of a flight whose pilot has stopped working."""
        at = self.frame_at
        if self.simulate or at is None or time.monotonic() - at < HANGS_S:
            return self.view
        why = "The pilot has stopped answering. The radio stops the motors by itself then."
        return self.view | {"state": LINK_LOST, "why": why, "motors": False, "can": ["stop"]}

    def wait_until_left(self, after_s: float = LEFT_S) -> bool:
        """Waits until nobody has looked for so long. False if it is closed before."""
        while (left := self.seen_at + after_s - time.monotonic()) > 0:
            if self.closing.wait(left):
                return False
        return True

    def flights(self) -> list[dict[str, Any]]:
        """Every log in the folder, the newest first."""
        found = []
        for path in reversed(logs_in(self.logs)):
            try:
                key = (path.name, path.stat().st_mtime)
            except FileNotFoundError:  # it is just being filed
                continue
            if key not in self._summaries:
                try:
                    self._summaries[key] = summary(read(path))
                except (ValueError, KeyError, OSError):  # not a log, or still being written
                    continue
            found.append(self._summaries[key])
        return found

    def flight(self, name: str) -> dict[str, Any]:
        there = {path.name: path for path in logs_in(self.logs)}
        return detail(read(there.get(name, self.logs / Path(name).name)))

    def report(self) -> str:
        """Everything worth telling someone who wasn't there, as text."""
        with self.lock:
            view, events, last = dict(self.view), list(self.events), self.last
            scene_now, delay = dict(self.scene), self.delay
        lines = [
            f"Ground station report, {time.strftime('%Y-%m-%d %H:%M:%S')}",
            f"Drone: {'a stand-in' if self.simulate else 'real'}. Setup file: {self.setup_path}",
            f"State: {view.get('state')}. {view.get('why', '')}",
            f"Next flight: {scene_now.get('says', 'not chosen yet')}",
            "",
            "Before take-off:",
        ]
        for row in view.get("checks") or []:
            mark = "ok " if row["ok"] else "..." if row["waits"] else "NO "
            lines.append(f"  {mark} {row['name']}: {row['fix'] or row['says']}")
        lines += [f"  drone setting: {wrong}" for wrong in view.get("settings") or []]
        health = view.get("health") or {}
        if health:
            lines += ["", "Video and timing: " + json.dumps(_clean(health))]
        if last:
            lines += ["", f"Last flight ({last['name']}), {last['seconds']} s: {last['why']}"]
            lines += [f"  {last['happened']} {last['look_at']}".rstrip()]
            lines += [f"  {'! ' if f['bad'] else '  '}{f['what']}" for f in last["findings"]]
            lines += [f"  {e['t']:7.2f} s  {e['what']}" for e in last["events"]]
        if delay:
            lines += ["", "Delay measured: " + json.dumps(_clean(delay))]
        lines += ["", "What happened, newest first:"]
        lines += [f"  {e['at']}  {e['what']}" for e in events]
        return "\n".join(lines) + "\n"

    # The crew.

    def start(self) -> None:
        self.journal.start()
        self.crew.start()

    def close(self) -> None:
        self.closing.set()
        self.stop_now.set()
        self.crew.join(timeout=15)
        self.journal.stop()

    def note(self, what: str, kind: str = "plain") -> None:
        at = time.strftime("%H:%M:%S")
        with self.lock:
            self.events.appendleft({"at": at, "what": what, "kind": kind})
        self.journal.write(f"{time.strftime('%Y-%m-%d')} {at}  {what}")

    def note_unkept(self, trouble: str) -> None:
        """Only on the page: the journal is what can't be written."""
        with self.lock:
            what = f"What happens isn't being written down: {trouble}"
            self.events.appendleft({"at": time.strftime("%H:%M:%S"), "what": what, "kind": "bad"})

    def note_once(self, kind: str, what: str) -> None:
        """Notes a trouble when it begins or changes, and that it is over when it is."""
        if what != self.told.get(kind, ""):
            self.note(what or f"{kind}: all right again", "bad" if what else "good")
            self.told[kind] = what

    def show(self, **view: Any) -> None:
        with self.lock:
            self.view = view

    def _work(self) -> None:
        try:
            while not self.closing.is_set():
                try:
                    self.stop_now.clear()
                    self.land_now.clear()
                    if self._on_the_ground() == "start":
                        self._flight()
                except (OSError, RuntimeError, ValueError) as error:
                    # What a cable, a file or a flight can do wrong: the page says so and lives on.
                    traceback.print_exc()
                    self._let_go()
                    self.note(f"The station itself failed: {error}", "bad")
                    self.show(
                        state=NOT_READY,
                        why=f"The station itself failed: {error}. Press Enter to try again.",
                        motors=False,
                        can=["clear", "choose"],
                    )
                    self._wait_for("clear", "choose")
        except Exception as error:
            # A fault in the station's own code ends it: the page says so, and Python prints why.
            why = f"The station's own code failed: {error}. Start it again from the terminal."
            self.note(why, "bad")
            self.show(state=NOT_READY, why=why, motors=False, can=[])
            raise
        finally:
            self._let_go()

    def _let_go(self) -> None:
        """Closes the radio, which stops the motors, and the video."""
        if self.radio:
            self.radio.close()
        if self.receiver:
            self.receiver.close()
        self.radio = self.receiver = self.bench = None

    def _wait_for(self, *whats: str) -> str:
        """Takes orders until one of these comes, and says which."""
        while not self.closing.is_set():
            try:
                what, told, _ = self.orders.get(timeout=0.2)
            except queue.Empty:
                continue
            if what == "choose" and not self._choose(told):
                continue
            if what == "save-delay":
                self.save_delay()
            if what in whats:
                return what
        return "close"

    def _choose(self, told: Any) -> bool:
        before = self.choice
        try:
            self.choice = new = before.changed(told)
        except (ValueError, KeyError, TypeError, OverflowError) as error:
            self.note(f"Not changed: {error}", "bad")
            return False
        self.room_at = -math.inf
        # Whatever else is chosen anew needs another bench, which brings a scene of its own.
        if self.scene and new == replace(before, limits=new.limits, start_volts=new.start_volts):
            with self.lock:
                self.scene |= self._chosen()
                self.version += 1
        return True

    def _chosen(self) -> dict[str, Any]:
        """What the page shows of the choice that is in force."""
        return {"choice": asdict(self.choice), "says": self.choice.says()}

    # What it holds ready on the ground.

    def _read_setup(self) -> None:
        """Reads the setup file, and the drone's settings beside it, whenever either has changed."""
        path = self.setup_path
        if path is None:
            return
        try:
            stamp = (path.stat().st_mtime, 0.0)
        except OSError:
            self.setup, self.complaints = None, None
            self.setup_trouble = (
                f"There is no {path}. Copy real.example.toml to that name and fill it in."
            )
            self.setup_stamp = (0.0, 0.0)
            return
        stamp = (stamp[0], _named_changed(self.setup))
        if stamp == self.setup_stamp and (self.setup or self.setup_trouble):
            return
        try:
            self.setup = Setup.read(path)
            self.setup_trouble = ""
        except (OSError, ValueError, KeyError, TypeError) as error:
            self.setup, self.complaints = None, None
            said = f"it lacks {error}" if isinstance(error, KeyError) else str(error)
            self.setup_trouble = f"{path} can't be used: {said}"
            self.setup_stamp = (stamp[0], 0.0)
            return
        self.setup_stamp = (stamp[0], _named_changed(self.setup))
        self.complaints, self.settings_trouble = None, ""
        if not self.setup.settings:
            self.settings_trouble = (
                "The setup file doesn't say where the drone's settings are. Type diff all in "
                "Betaflight's command line, save what it prints, and name that file as settings."
            )
            return
        try:
            self.complaints = preflight.complaints(Settings.load(self.setup.settings))
        except (OSError, ValueError, KeyError) as error:
            self.settings_trouble = f"{self.setup.settings.name} can't be read: {error}"

    def _video(self, setup: Setup) -> None:
        """Keeps the video open, and opens it again when it has ended or the setup file changed."""
        receiver, now = self.receiver, time.monotonic()
        if receiver and (receiver.over or receiver.source != setup.source):
            if receiver.over:
                self.video_trouble = (
                    f"The video ended. ffmpeg says: {receiver.trouble or 'nothing'}"
                )
            receiver.close()
            self.receiver, self.video_tried = None, now
        if not self.receiver and now - self.video_tried >= RETRY_S:
            self.video_tried = now
            try:
                self.receiver = Receiver(setup.source)
            except OSError as error:
                self.video_trouble = str(error)

    def _radio(self, setup: Setup) -> None:
        """The same for the radio. One that has stopped, as after every flight, is no more use."""
        radio, now, line = self.radio, time.monotonic(), (setup.port, setup.baud)
        if radio:
            phase = radio.heard().phase
            if phase in (Phase.BROKEN, Phase.STOPPED) or line != self.radio_line:
                if phase is Phase.BROKEN:
                    self.radio_trouble = (
                        f"{radio.port} couldn't be opened or went away: {radio.trouble}."
                    )
                radio.close()
                self.radio, self.radio_tried = None, now
        if not self.radio and now - self.radio_tried >= RETRY_S:
            self.radio_tried = now
            self.radio_trouble = port_trouble(setup.port)
            if not self.radio_trouble:
                self.radio, self.radio_line = Radio(*line), line

    def _policy(self, known: dict[str, Path]) -> str:
        """The name of the pilot that races, one of those known for the track."""
        if self.choice.policy and self.choice.policy not in known:
            raise ValueError(f"{self.choice.policy} isn't a pilot for this track")
        if not known:
            raise ValueError("there is no saved pilot")
        return self.choice.policy or next(iter(known))

    def _stand(self) -> None:
        """Has the bench fit the setup file and the choice, which takes some seconds if not."""
        setup, choice = self.setup, self.choice
        key = (self.setup_stamp, choice.track, choice.plan, choice.flown_laps, choice.policy)
        key = (*key, choice.number)
        if self.bench and self.bench.key == (*key, _changed(self.bench.plan.policy)):
            return
        now = time.monotonic()
        if self.bench_trouble and self.bench_trouble[0] == key and now < self.bench_again_at:
            return
        self.bench = self.bench_trouble = None
        self.show(state=GETTING_READY, why="Loading the track and the pilot.", motors=False)
        try:
            about = layouts.about(choice.track)
            course, off_m = (
                setup.pipes(choice.track) if setup else (circuit.load([choice.track]), None)
            )
            known = policies(choice.track)
            flown_by = self._policy(known) if choice.plan == RACE else ""
            plan = Plan(
                known.get(flown_by), choice.flown_laps, HOVER_S if choice.plan == HOVER else 0.0
            )
            drone, lens = self.usual_stand_in[0], Lens(tilt_deg=self.usual_stand_in[1])
            if setup:
                drone, lens = setup.drone, setup.lens
            race = put_down(course, "cpu", setup.place if setup else None, drone)
            stand_in, late_s = None, setup.source.oldest_s if setup else 0.0
            sticks_late_s = setup.sticks_late_s if setup else None
            if self.simulate:
                stand_in = SimulatedAir65(
                    race, choice.number, drone=drone, camera_deg=float(lens.tilt_deg)
                )
                late_s = stand_in.late_s
            more = {} if sticks_late_s is None else {"sticks_late_s": sticks_late_s}
            pilot = RemotePilot(
                race,
                plan.policy,
                plan.laps,
                late_s,
                lens,
                plan.hover_s,
                look_on=self.look_on,
                joint_off_m=JOINT_OFF_M if off_m is None else off_m,
                **more,
            )
            pilot.warm_up()
            if stand_in:
                stand_in.warm_up()
            elif slow := pilot.too_slow():
                raise ValueError(slow)
        except (OSError, ValueError, KeyError, TypeError, RuntimeError) as error:
            if not isinstance(error, (OSError, ValueError)):
                traceback.print_exc()
            said = f"nothing is known about {error}" if isinstance(error, KeyError) else str(error)
            self.bench_trouble, self.bench_again_at = (key, said), time.monotonic() + RETRY_S
            return
        key = (*key, _changed(plan.policy))  # a training may write its pilot anew
        self.bench = Bench(key, course, race, pilot, plan, stand_in, off_m, flown_by)
        self.arrived.clear()
        self.lately.clear()
        with self.lock:
            self.scene = scene(race.mine, about["title"], about["records"]) | {
                "pilot": flown_by.removesuffix(".pt") or "careful",
                "real": not self.simulate,
                **self._chosen(),
                "tracks": layouts.names(),
                "policies": list(known),
                "limits": {f.name: f.default for f in fields(Limits)},
                "camera": [WIDTH, HEIGHT],
                "lens": {f.name: float(getattr(lens, f.name)) for f in fields(Lens)},
                "setup": self._about_setup(),
            }
            self.picture = None
            self.version += 1

    def _about_setup(self) -> dict[str, Any]:
        setup = self.setup
        if not setup:
            return {}
        return {
            "file": str(self.setup_path),
            "video": setup.source.input,
            "port": setup.port,
            "baud": setup.baud,
            "late_ms": round(1000 * setup.source.late_s),
            "loop_ms": None if setup.loop_s is None else round(1000 * setup.loop_s, 1),
            "camera_deg": float(setup.lens.tilt_deg),
            "place": list(setup.place) if setup.place else None,
            "room": [setup.room.length_m, setup.room.width_m, setup.room.ceiling_m],
        }

    def _rehearsal(self, bench: Bench, setup: Setup) -> Row:
        """Simulated drones with this drone's settings fly the plan first, as remote.py has it."""
        if self.complaints is None or self.complaints:
            return Row("Rehearsal", False, "Waits for the drone's settings", waits=True)
        key = bench.key
        if key not in self.rehearsals:
            self.rehearsals[key] = None
            threading.Thread(
                target=self._rehearse, args=(key, bench, setup), name="rehearsal", daemon=True
            ).start()
        if (result := self.rehearsals[key]) is None:
            says = f"{preflight.REHEARSALS} simulated drones like this one are flying it"
            return Row("Rehearsal", False, says, waits=True)
        ok, says = result
        fix = ""
        if not ok and setup.loop_s is None and self.choice.plan != HOVER:
            fix = "Nobody has measured how late it obeys yet: fly a hover first."
        elif not ok:
            fix = "The pilot can't fly a drone with these settings well enough."
        return Row("Rehearsal", ok, says, fix)

    def _rehearse(self, key: Key, bench: Bench, setup: Setup) -> None:
        try:
            sticks_late_s = None if setup.loop_s is None else setup.sticks_late_s
            conditions = preflight.like_it(
                setup.source.oldest_s,
                sticks_late_s,
                float(setup.lens.tilt_deg),
                bench.joint_off_m,
            )
            how = preflight.REHEARSALS, conditions, setup.place
            flown = aside(rehearse, bench.plan, bench.course, setup.drone, *how)
            found = (flown.landed >= preflight.ENOUGH * flown.drones, str(flown))
        except Exception as error:
            # The row says so, or it would wait for ever, and Python prints why in the terminal.
            failed = f"The rehearsal itself failed: {error}"
            self.rehearsals[key] = (False, failed)
            self.note(f"Rehearsal: {failed}", "bad")
            raise
        self.rehearsals[key] = found
        self.note(f"Rehearsal: {found[1]}", "good" if found[0] else "bad")

    def _rows(self, heard: Heard, now: float, rate: int) -> list[Row]:
        """Everything a flight needs, in the order it is best seen to."""
        choice, setup, bench = self.choice, self.setup, self.bench
        rows: list[Row] = []
        if self.setup_path:
            name = self.setup_path.name
            rows.append(Row("Setup file", setup is not None, f"{name} is read", self.setup_trouble))
        if setup:
            wrong = self.complaints
            if wrong is None:
                rows.append(Row("Drone settings", False, "Not read", self.settings_trouble))
            else:
                more = f" And {len(wrong) - 1} more." if len(wrong) > 1 else ""
                fix = f"{wrong[0][0].upper()}{wrong[0][1:]}.{more}" if wrong else ""
                rows.append(Row("Drone settings", not wrong, "They fit the pilot", fix))
        if bench is None:
            trouble = self.bench_trouble[1] if self.bench_trouble else ""
            if setup or self.simulate:
                rows.append(Row("Track and pilot", False, "Not loaded", trouble))
            return rows
        if setup and not self.simulate:
            receiver = self.receiver
            trouble = self.video_trouble
            if receiver and rate <= ENOUGH_HZ:
                heard_from = f" ffmpeg says: {receiver.trouble}" if receiver.trouble else ""
                trouble = (
                    f"Only {rate} pictures a second from {setup.source.input}. Is the receiver "
                    f"on the drone's channel, and video-sender running?{heard_from}"
                )
            says = f"{rate} pictures a second from {setup.source.input}"
            rows.append(Row("Video", bool(receiver) and rate > ENOUGH_HZ, says, trouble))
        most = max(self.lately, default=0)
        rows.append(
            Row(
                "Track in view",
                most >= THINGS_TO_SEE,
                f"Sees up to {most} joints",
                f"It sees {most} joints and needs {THINGS_TO_SEE}. Stand it at its start place, "
                "facing the track.",
            )
        )
        if setup and not self.simulate:
            radio = self.radio
            opening = bool(radio) and heard.phase is Phase.STARTING
            says = f"Sending on {setup.port}, motors off"
            rows.append(
                Row(
                    "Radio module",
                    heard.phase is Phase.SAFE,
                    f"Opening {setup.port}" if opening else says,
                    self.radio_trouble,
                    waits=opening,
                )
            )
        wrong = drone_trouble(heard, now)
        link = f", link quality {heard.link:.0f} %" if now - heard.link_at < FRESH_S else ""
        rows.append(Row("Drone", not wrong, f"Answers in acro mode, motors off{link}", wrong))
        low = battery_trouble(heard, now, choice.start_volts)
        rows.append(Row("Battery", not low, f"{heard.volts:.1f} V", low))
        if setup:
            rows.append(self._rehearsal(bench, setup))
        rows.append(
            Row(
                "Room",
                time.monotonic() - self.room_at < ROOM_S,
                "Nobody is near the track",
                "Nobody near the track?",
            )
        )
        free_gb = shutil.disk_usage(self.logs).free / 1e9
        few = f"Only {free_gb:.1f} GB of disk are free, and it wants {NEEDS_GB:.0f}."
        rows.append(Row("Flight log", free_gb > NEEDS_GB, f"{free_gb:.0f} GB free", few))
        return rows

    def _look_at(self, pictures: Sequence[Picture | Sighting], now: float) -> None:
        """Takes in the pictures that came while it stands, for the checks and the page."""
        self.arrived.extend(now for _ in pictures)
        if not pictures or not self.bench:
            return
        sight = self.bench.pilot.sight
        self.things = things_in(pictures[-1], sight.detector, sight.looks_on)
        self.lately.append(len(self.things))
        self.keep(pictures[-1])

    def _on_the_ground(self) -> str:
        """Watches a drone that stands still until it is started."""
        began: tuple[float, float] | None = None
        while not self.closing.is_set():
            self._read_setup()
            setup, heard, pictures = self.setup, Heard(), []
            real = setup if not self.simulate else None
            if self.setup_path is None or setup:
                self._stand()
            else:
                self.bench = None
            bench = self.bench
            if real:
                self._video(real)
                self._radio(real)
                self.note_once("Radio module", "" if self.radio else self.radio_trouble)
            now = time.monotonic()
            if bench and bench.stand_in:
                aircraft = bench.stand_in
                began = began or (aircraft.now(), now)
                aircraft.wait_until(aircraft.now() + GROUND_S)
                self.pace(aircraft.now() - began[0], began[1])
                now, heard, pictures = aircraft.now(), aircraft.heard(), aircraft.pictures()
            else:
                time.sleep(GROUND_S)
                now = time.monotonic()
                heard = self.radio.heard() if self.radio else Heard()
                pictures = self.receiver.new() if self.receiver else []
            self._look_at(pictures, now)
            rate = len([t for t in self.arrived if t > now - 1.0])
            if real and rate > ENOUGH_HZ:  # one that was only opened may show nothing yet
                self.note_once("Video", "")
            elif real and not self.receiver:
                self.note_once("Video", self.video_trouble)
            rows = self._rows(heard, now, rate)
            self._room_again([row.name for row in rows if not row.ok])
            ready = bool(bench) and all(row.ok for row in rows)
            left = [row for row in rows if not row.ok]
            if ready != self.was_ready and (ready or self.was_ready is not None):
                names = ", ".join(row.name.lower() for row in left)
                self.note(
                    "Everything is ready" if ready else f"No longer ready: {names}",
                    "good" if ready else "bad",
                )
            self.was_ready = ready
            first = next((row for row in left if not row.waits), left[0] if left else None)
            why = f"Hold Space for one second. {self.choice.says()}"
            if first:
                why = f"{first.name}: {first.fix or first.says}"
            late = bench.stand_in.late_s if bench and bench.stand_in else 0.0
            if real:
                late = real.source.oldest_s
            self.show(
                state=READY if ready else NOT_READY,
                why=why,
                motors=False,
                can=["start", "choose"] if ready else ["choose"],
                checks=[asdict(row) | {"fix": "" if row.ok else row.fix} for row in rows],
                settings=self.complaints or [],
                volts=heard.volts,
                link=heard.link,
                video={
                    "rate": rate,
                    "things": self.things,
                    "used": 0,
                    "late_ms": round(1000 * late),
                },
                health=self.health(None),
                flight=len(logs_in(self.logs)) + 1,
            )
            if self.stop_now.is_set():
                self._stopped_on_the_ground()
                return "clear"
            with contextlib.suppress(queue.Empty):
                what, told, asked_at = self.orders.get_nowait()
                if what == "room":
                    self._room_checked()
                elif what == "start" and ready:
                    if time.monotonic() - asked_at < START_GOOD_S:
                        return "start"
                    self.note("That start came too late: hold Space again", "bad")
                elif what == "choose":
                    self._choose(told)
                elif what == "save-delay":
                    self.save_delay()
        return "close"

    def _room_checked(self) -> None:
        """Takes somebody's word that nobody is near the track, if nothing else sends them there."""
        if time.monotonic() - self.well_at < WELL_S:
            self.room_at = time.monotonic()
            self.note("Room checked", "good")
        else:
            self.note("Look at the room last, when nothing else is missing", "bad")

    def _room_again(self, missing: list[str]) -> None:
        """Forgets that the room was looked at if something else has been missing for a while, such
        as a drone whose battery is being swapped: somebody may be with it."""
        if not set(missing) - {"Room"}:
            self.well_at = time.monotonic()
        elif time.monotonic() - self.well_at > WELL_S:
            self.room_at = -math.inf

    def _stopped_on_the_ground(self) -> None:
        """Esc always means motors off, for good: the radio is closed until Enter."""
        self.room_at = -math.inf
        if self.radio:
            self.radio.close()
            self.radio = None
        self.note("Stop pressed on the ground", "bad")
        self.show(
            state=STOPPED,
            why="You pressed Esc. The motors were off already. Press Enter to get ready again.",
            motors=False,
            can=["clear"],
        )
        self._wait_for("clear")
        self.radio_tried = -math.inf

    def health(self, aircraft: Watched | None) -> dict[str, Any]:
        """How the video and the timing are doing."""
        health: dict[str, Any] = {}
        if self.receiver:
            count, missed = self.taken_before if aircraft else (0, 0)
            health |= {
                "received": self.receiver.count - count,
                "dropped": self.receiver.missed - missed,
            }
        if aircraft and self.bench:
            newest = aircraft.newest
            health |= {
                "loop_ms": round(1000 * aircraft.late, 1),
                "worst_ms": round(1000 * aircraft.latest, 1),
                "too_late": self.bench.pilot.sight.too_late,
                "age_ms": round(1000 * (aircraft.now() - newest.taken)) if newest else None,
            }
        return health

    def pace(self, flown_s: float, began: float) -> None:
        """Keeps a stand-in, whose clock only moves when asked, from running ahead of ours."""
        if self.real_time:
            time.sleep(max(0.0, min(flown_s - (time.monotonic() - began), 1.0)))

    def keep(self, picture: Picture | Sighting) -> None:
        """The newest picture, for the page, if there is anything to show of it."""
        if isinstance(picture, Sighting):
            return
        pixels = picture.seen.tobytes()
        with self.lock:
            self.picture = (self.picture[0] + 1 if self.picture else 1, pixels)

    def _flight(self) -> None:
        bench, choice, setup = self.bench, self.choice, self.setup
        if not bench:
            return
        self.room_at, self.was_ready = -math.inf, None
        self.land_now.clear()  # L pressed on the ground is no order for the flight that follows
        if bench.stand_in:
            flown: Aircraft = bench.stand_in
        elif self.receiver and self.radio:
            flown = RealAir65(self.receiver, self.radio)
            self.receiver.new()  # those from the ground are no part of the flight
            self.taken_before = self.receiver.count, self.receiver.missed
        else:
            return
        telling = Telling(self, bench)
        aircraft = Watched(flown, telling, self._motors_off)
        self.note(f"Motors on: {choice.says()}", "live")
        with self.lock:
            before = dict(self.view)
        starting = {"state": TAKING_OFF, "why": "Starting the motors.", "motors": True}
        self.show(**before | starting | {"can": ["stop"], "checks": None})
        flown.send(CENTRED)
        about = {
            "policy": bench.flown_by or "none",
            "track": choice.track,
            "circuit": choice.track,
            "plan": choice.plan,
            "setup": self._about_setup(),
        }
        before = {path.name for path in logs_in(self.logs)}
        try:
            why = fly(
                aircraft,
                bench.pilot,
                self.logs,
                choice.limits,
                telling.asked_to_stop,
                **about,
            )
        except (ConnectionError, TimeoutError) as error:  # it didn't start its motors
            why = str(error)
        finally:
            # The radio has stopped for good, and a stand-in has flown away. The pilot starts anew.
            if self.radio:
                self.radio.close()
                self.radio, self.radio_tried = None, time.monotonic()
            bench.pilot.laps = bench.plan.laps
            bench.pilot.forget(bench.pilot.everyone)
            if bench.stand_in:
                self.bench = None
        state, happened, look_at = ending(why)
        if why == "stopped by hand":
            happened = telling.stopped_by or happened
        new = [path for path in logs_in(self.logs) if path.name not in before]
        last = None
        if new:
            try:
                last = diagnosis(read(new[-1]), choice.limits)
            except (OSError, ValueError, KeyError, TypeError) as error:
                traceback.print_exc()
                self.note(f"The log of that flight can't be read: {error}", "bad")
        last = last or {"name": "", "seconds": 0.0, "findings": [], "events": [], "film": ""}
        last |= {"why": why, "happened": happened, "look_at": look_at}
        last |= {"health": self.health(aircraft), "next": self._next(state, setup)}
        with self.lock:
            self.last, ended = last, dict(self.view)
        self.note(f"{happened} ({why})", "good" if state == LANDED else "bad")
        for found in last["findings"]:
            if found["bad"]:
                self.note(found["what"], "bad")
        # A stand-in's delay has no business in the setup file of the real one.
        if state == LANDED and choice.plan == HOVER and setup and new and not self.simulate:
            threading.Thread(
                target=self.measure_delay, args=(setup, new[-1]), name="delay", daemon=True
            ).start()
        says = f"{happened} Press Enter for the next flight."
        over = {"state": state, "why": says, "motors": False, "can": ["clear"], "ended": True}
        self.show(**ended | over)
        self._wait_for("clear")

    def _motors_off(self) -> None:
        """Says so at once: the log and the film may take seconds more."""
        self.frame_at = None
        why = "The motors are off. Finishing the log and the video."
        with self.lock:
            self.view = self.view | {"motors": False, "can": [], "why": why}

    def _next(self, state: str, setup: Setup | None) -> str:
        """What to do after a flight that ended like this."""
        plan = self.choice.plan
        if state != LANDED:
            return "Look at why it ended before the next flight."
        if plan == HOVER and setup and setup.loop_s is None and not self.simulate:
            return (
                "The hover is being used to measure how late the drone obeys. Save that to the "
                "setup file when it appears here, then fly a slow lap."
            )
        if plan == HOVER:
            return "A slow lap."
        if plan == SLOW:
            return "A race."
        return "More laps, or another pilot."

    def measure_delay(self, setup: Setup, log: Path) -> None:
        """Works out from a hover how late the drone obeys, which fit.py calls loop_s."""
        with self.lock:
            self.delay = {"state": "working", "from": log.name}
        try:
            answer = aside(delay_in, log, setup)
            loop_s = float(answer.guess.loop_s)
            unsure_ms = 1000 * fit.NUMBERS[-1].off * float(answer.unsure[-1])
            found = {
                "state": "done" if float(answer.unsure[-1]) <= SURE_ENOUGH else "vague",
                "from": log.name,
                "loop_s": round(loop_s, 4),
                "unsure_ms": round(unsure_ms, 1),
                "was_s": setup.loop_s,
            }
            self.note(f"It obeys {1000 * loop_s:.0f} ms late, to about {unsure_ms:.0f} ms", "good")
        except Exception as error:
            # The page says so, or it would go on working it out, and Python prints why.
            with self.lock:
                self.delay = {"state": "failed", "from": log.name, "why": str(error)}
            self.note(f"The delay couldn't be measured: {error}", "bad")
            raise
        with self.lock:
            self.delay = found

    def save_delay(self) -> None:
        with self.lock:
            delay = self.delay
        path = self.setup_path
        if not delay or delay["state"] != "done" or path is None or self.simulate:
            return
        try:
            text = path.read_text(encoding="utf-8")
            new, before = with_loop(text, delay["loop_s"]), path.with_name(f"{path.name}.before")
            if not before.exists():  # the one that its owner wrote stays
                write_whole(text, before)
            write_whole(new, path)
        except (OSError, ValueError) as error:
            self.note(f"Not saved: {error}", "bad")
            return
        self.note(f"loop_s = {delay['loop_s']} written to {path.name}", "good")
        with self.lock:
            self.delay = delay | {"state": "saved"}


def delay_in(log: Path, setup: Setup) -> fit.Answer:
    """How late the drone obeyed in this flight."""
    return fit.delay(setup, [read(log)], say=lambda _: None)


class Telling:
    """One flight, as the page gets to see it: called after every frame's sticks."""

    def __init__(self, station: Station, bench: Bench) -> None:
        self.station, self.bench, self.pilot = station, bench, bench.pilot
        self.clock, self.trail = LapClock(), deque(maxlen=TRAIL)
        self.began: tuple[float, float] | None = None  # on the drone's clock, and on ours
        self.state, self.laps_told, self.frames = TAKING_OFF, 0, 0
        self.passed = 0  # gates, in the laps that were asked for
        self.things: list[list[float]] = []
        self.stopped_by = ""
        self.landing_asked = False
        self.number = len(logs_in(station.logs)) + 1
        battery = bench.race.sim.battery
        self.capacity_mah = float(battery.capacity_mah) if battery else 0.0

    def asked_to_stop(self) -> bool:
        station = self.station
        if station.stop_now.is_set():
            self.stopped_by = "You pressed Esc."
        elif station.needs_page and time.monotonic() - station.asked_at > station.patience_s:
            self.stopped_by = "This page stopped asking, so nobody could have stopped the drone."
        return bool(self.stopped_by)

    def phase(self) -> str:
        """What the pilot is doing, by the recorder's names."""
        pilot = self.pilot
        if bool(pilot.looking[0]):
            return "look"
        careful = pilot.careful
        if pilot.policy and not bool(careful.down[0]):
            return "race"
        name = PHASES[CAREFUL[int(careful.phase[0])]]
        if name != "slow lap":
            return name
        flown = int(pilot.sight.passed[0]) >= (pilot.laps or 0) * int(pilot.sight.lap_gates[0])
        if bool(careful.homing[0]) and flown:
            return "flying back"
        return "landing" if pilot.policy or self.state in (FLYING_BACK, LANDING) else name

    def land(self) -> None:
        """Has the pilot land now, wherever it is in its flight, and not where it started."""
        pilot, careful = self.pilot, self.pilot.careful
        if pilot.policy is not None and not bool(careful.down[0]):
            pilot.laps = 0  # which the pilot takes as: every lap is flown, so land
            return
        flying = careful.phase == CAREFULLY
        if flying.any():
            sight = pilot.sight
            careful.begin(flying, sight.filter, sight.map())
        # One that still rises or hovers comes straight down again.
        careful.hover_s = torch.zeros_like(careful.hover_s)
        careful.on_line = careful.on_line & flying

    def __call__(self, aircraft: Watched, sticks: Sticks) -> None:
        station, pilot, clock = self.station, self.pilot, self.clock
        station.frame_at = time.monotonic()
        now, heard = aircraft.due, aircraft.said
        self.began = self.began or (now, time.monotonic())
        t = now - self.began[0]
        sight, off = pilot.sight, pilot.careful.off
        f = sight.filter
        floats = torch.cat((f.position[0], f.velocity[0], f.attitude[0], f.doubt, f.model.charge))
        whole = torch.stack([sight.passed, sight.next_gate, sight.lap_gates, f.used, off])
        *most, error, charge = floats.tolist()
        place, speed, attitude = most[:3], most[3:6], most[6:]
        passed, next_gate, gates, used, off = whole.reshape(-1).tolist()
        state = STATES[self.phase()]
        down = state == LANDING
        wanted = max(station.choice.flown_laps, 1)
        # After its laps a drone flies on through gates, to where it slows down and then back to
        # where it started. Those don't count, and neither does the time they take.
        if self.state not in (FLYING_BACK, LANDING):
            self.passed = min(passed, wanted * gates + 1)
        clock.note(self.passed, t)
        up = not down and not bool(pilot.looking[0])
        if station.land_now.is_set() and not self.landing_asked and up:
            self.landing_asked = True
            self.land()
            station.note("Landing asked for", "live")
        if state != self.state:
            station.note(state.capitalize(), "live")
        laps = clock.laps(gates)
        if len(laps) > self.laps_told:
            best = " The best so far." if laps[-1] == min(laps) and len(laps) > 1 else ""
            station.note(f"Lap {len(laps)} in {laps[-1]:.2f} s.{best}", "good" if best else "plain")
        self.state, self.laps_told, self.frames = state, len(laps), self.frames + 1
        if sight.found:
            found = sight.found[0]
            self.things = _rounded(found.spot[0][found.sure[0] > SURE], 1)
            if aircraft.newest:
                station.keep(aircraft.newest)

        if self.frames % 2:  # the page asks ten times a second, so every other frame is plenty
            self.trail.append([round(v, 2) for v in place])
            roll, pitch, heading = tilt_of(attitude)
            whys = {
                TAKING_OFF: "Rising from the floor.",
                HOVERING: "Hovering in place.",
                LOOKING: "Standing still, until its pictures say where it stands.",
                SLOW_LAP: f"Flying slowly. Gate {next_gate + 1} is next.",
                RACING: f"Lap {len(laps) + 1} of {wanted}, gate {next_gate + 1} next."
                if len(laps) < wanted
                else "Every lap is flown. On to where it can slow down well.",
                FLYING_BACK: "Every lap is flown. Flying slowly back to where it started.",
                LANDING: "Braking, then sinking to the floor.",
            }
            view = {
                "state": state,
                "why": whys[state],
                "motors": not off,
                "can": ["stop"] if down or self.landing_asked else ["stop", "land"],
                "t": round(t, 2),
                "volts": heard.volts,
                "link": heard.link,
                "said_tilt": round(math.degrees(heard.tilt), 1),
                "charge": round(charge, 3),
                "used_mah": round((1 - charge) * self.capacity_mah),
                "roll": round(roll, 1),
                "pitch": round(pitch, 1),
                "heading": round(heading, 1),
                "sticks": [round(v, 3) for v in sticks],
                "speed": round(math.hypot(*speed), 2),
                "height": round(-place[2], 2),
                "doubt_cm": round(100 * error, 1),
                "place": [round(v, 2) for v in place],
                "trail": list(self.trail),
                "passed": self.passed,
                "next_gate": next_gate,
                "gates": gates,
                "laps": [round(lap, 2) for lap in laps],
                "this_lap": clock.into_lap(gates, t),
                "splits": [round(s, 2) for s in clock.this_lap(gates)],
                "last_splits": [round(s, 2) for s in clock.last_lap(gates)],
                "best_three": best_run(laps),
                "video": {
                    "rate": aircraft.rate(),
                    "things": self.things,
                    "used": used,
                    "late_ms": round(1000 * aircraft.late_s),
                },
                "health": station.health(aircraft),
                "flight": self.number,
            }
            station.show(**view)
        if aircraft.kind != "real":
            station.pace(t, self.began[1])


def server(station: Station, port: int, site: int = SITE) -> ThreadingHTTPServer:
    """Answers the page, on this computer only. The page is served at the port `site`, by the
    dashboard. `serve_forever` starts it."""
    pages = frozenset(f"http://{host}:{site}" for host in HOSTS)

    class Handler(BaseHTTPRequestHandler):
        timeout = PATIENCE_S  # or a request that never ends would keep its thread for good

        @override
        def log_message(self, format: str, *args: object) -> None:
            pass

        def reply(self, kind: str, body: bytes, status: int = 200) -> None:
            self.send_response(status)
            self.send_header("Content-Type", kind)
            self.send_header("Content-Length", str(len(body)))
            self.send_header("Cache-Control", "no-store")
            self.let_read()
            self.end_headers()
            self.wfile.write(body)

        def let_read(self) -> None:
            """Has the browser let our page read this, which came from another port. It lets no
            other page."""
            self.send_header("Vary", "Origin")
            if (origin := self.headers.get("Origin")) in pages:
                self.send_header("Access-Control-Allow-Origin", origin)

        def tell(self, thing: object, status: int = 200) -> None:
            self.reply("application/json", json.dumps(thing, allow_nan=False).encode(), status)

        def ours(self) -> bool:
            """Whether this computer was asked by its own name, and by no other page than ours. A
            page from elsewhere can have a name of its own point here, and would then be let read
            what this one says."""
            host = self.headers.get("Host", "").rsplit(":", 1)[0]
            if host in HOSTS and self.headers.get("Origin", "") in {"", *pages}:
                return True
            self.reply("text/plain", b"the ground station only answers its own page", 403)
            return False

        def do_OPTIONS(self) -> None:
            """What a browser asks before it sends an order from our page to this port."""
            if not self.ours():
                return
            self.send_response(204)
            self.let_read()
            self.send_header("Access-Control-Allow-Methods", "GET, POST")
            self.send_header("Access-Control-Allow-Headers", OURS)
            self.send_header("Access-Control-Max-Age", "600")
            self.end_headers()

        def do_GET(self) -> None:
            if not self.ours():
                return
            path, _, query = self.path.partition("?")
            afar = AFAR in self.headers
            if afar and not station.simulate:  # it may look on, and doesn't count as watching
                query = ""
                if path.removeprefix("/") not in LOOKS:
                    self.reply("text/plain", REFUSED_AFAR.encode(), 403)
                    return
            if path == "/":
                self.send_response(302)
                self.send_header("Location", f"http://localhost:{site}/#tab=fly")
                self.send_header("Content-Length", "0")
                self.end_headers()
            elif path == "/state":  # only a page that names itself watches over a flight
                self.tell(_clean(station.look(unquote(query) or None)))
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
                except (OSError, ValueError, KeyError):
                    self.tell({"error": "no such flight"}, 404)
            elif path == "/report":
                self.reply("text/plain; charset=utf-8", station.report().encode())
            else:
                self.reply("text/plain", b"not here", 404)

        def do_POST(self) -> None:
            what = unquote(self.path.partition("?")[0].strip("/"))
            afar = AFAR in self.headers
            # Any page on this computer may stop the motors, whatever it calls the computer, and
            # whatever comes along with that.
            if what == "stop" and (station.simulate or not afar):
                station.order(what, None, afar)
                self.tell({"ok": True})
                return
            if not self.ours():
                return
            if what not in ORDERS:
                self.reply("text/plain", b"not here", 404)
                return
            if afar and not (station.simulate and what in AFAR_ORDERS):
                self.reply("text/plain", REFUSED_AFAR.encode(), 403)
                return
            # A browser lets any web page post here, but only our own page can add this, so no
            # other page can start the motors.
            if self.headers.get(OURS) != "page":
                self.reply("text/plain", b"only the ground station's own page may ask that", 403)
                return
            try:
                length = int(self.headers.get("Content-Length") or 0)
                if not 0 <= length <= BODY_BYTES:
                    raise ValueError("an order is short")
                body = self.rfile.read(length)
                told = json.loads(body) if body else {}
                if not isinstance(told, dict):
                    raise ValueError("an order is a JSON object")
            except ValueError as error:
                self.reply("text/plain", f"not an order: {error}".encode(), 400)
                return
            if what == "close":
                self.close_down()
                return
            station.order(what, told, afar)
            self.tell({"ok": True})

        def close_down(self) -> None:
            """Ends the program, unless the motors run."""
            with station.lock:
                flying = bool(station.view.get("motors"))
            if flying:
                self.tell({"error": "the motors are running"}, 409)
                return
            self.tell({"ok": True})
            threading.Thread(target=self.server.shutdown, daemon=True).start()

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
    parser = argparse.ArgumentParser(description=(__doc__ or "").split("\n")[0])
    parser.add_argument(
        "--setup", type=Path, help=f"the drone's setup file; {SETUP} if there is no word"
    )
    parser.add_argument(
        "--simulate", action="store_true", help="fly a stand-in, with no hardware at all"
    )
    parser.add_argument("--track", default="track1", choices=layouts.names())
    parser.add_argument("--plan", default=HOVER, choices=[HOVER, SLOW, RACE])
    parser.add_argument("--laps", type=int, default=1)
    parser.add_argument("--logs", type=Path, default=Path("logs"), help="where flight logs go")
    parser.add_argument("--port", type=int, default=PORT)
    parser.add_argument(
        "--site", type=int, default=SITE, metavar="PORT", help="the port that its page is served on"
    )
    parser.add_argument(
        "--tune", default="air65", help="the stand-in's flight controller, without a setup file"
    )
    parser.add_argument("--camera-deg", type=float, default=Lens.tilt_deg)
    args = parser.parse_args()
    if args.simulate:  # a stand-in is flown on the processor, and leaves the card to the trainings
        os.environ["CUDA_VISIBLE_DEVICES"] = ""
    torch.set_num_threads(1)  # with one drone, more only get in each other's way
    leave_when_killed()
    args.logs.mkdir(parents=True, exist_ok=True)
    setup = args.setup or (None if args.simulate else SETUP)
    choice = Choice().changed({"track": args.track, "plan": args.plan, "laps": args.laps})
    # Only pictures are worth a graphics card.
    card = "cuda" if torch.cuda.is_available() and not args.simulate else "cpu"
    stand_in = (tuned(args.tune), args.camera_deg)
    station = Station(choice, args.logs, setup, args.simulate, card, stand_in=stand_in)
    try:  # before anything of the drone's is opened, which another station may be flying
        page = server(station, args.port, args.site)
    except OSError as error:
        sys.exit(f"port {args.port}: {error.strerror}. Does another ground station run already?")
    with page as answering:
        atexit.register(station.close)
        station.start()
        print(
            f"The ground station runs. Its page is http://localhost:{args.site}/#tab=fly, where "
            "`air65 dashboard` runs too. Ctrl+C ends it.",
            flush=True,
        )
        if args.simulate:

            def end_when_left() -> None:
                if station.wait_until_left():
                    answering.shutdown()

            threading.Thread(target=end_when_left, name="left", daemon=True).start()
        try:
            answering.serve_forever()
        except KeyboardInterrupt:
            pass
        finally:
            station.close()


if __name__ == "__main__":
    main()
