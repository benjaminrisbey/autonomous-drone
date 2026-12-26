"""Flies one drone from the computer, real or simulated: its pictures in, sticks out.

    air65 remote policies/pipes.pt --simulate                 practise without a drone
    air65 remote runs/mine.pt --simulate --tune air65-ii-racing --camera-deg 35
    air65 remote --setup my-drone.toml --video-only           look at the real one's video
    air65 remote --setup my-drone.toml --log logs             take off, hover and land
    air65 fit logs/*_real_*.jsonl --setup my-drone.toml       how late it obeys, and more
    air65 remote --setup my-drone.toml --log logs --laps 1    a slow lap
    air65 remote policies/pipes.pt --setup my-drone.toml --log logs

They fly on Track 1, unless --circuit names another.

THE REAL FLIGHTS HAVE NEVER BEEN TRIED ON A REAL DRONE. Take the propellers off for the first runs.
Press Enter to stop the motors at any time.

An Aircraft is anything that gives pictures and takes sticks. RealAir65 has a video receiver and a
radio, and stand_in.py has a simulated one. Everything else here is the same for both.
"""

import argparse
import gc
import math
import statistics
import sys
import time
from collections import deque
from collections.abc import Callable, Generator, Sequence
from contextlib import contextmanager
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any, Protocol, override

import numpy as np
import torch
from torch import Tensor

from air65.hardware.betaflight import CENTRED, Sticks
from air65.hardware.pipes import Measured
from air65.hardware.radio import Heard, Phase, Radio, StoppedByHandError, enter_pressed, never
from air65.hardware.receiver import Picture, Receiver, Sighting
from air65.hardware.settings import Settings
from air65.hardware.setup import STICKS_LATE_S, Setup
from air65.leaving import leave_when_killed
from air65.navigation.careful import SLOW_MPS
from air65.navigation.sight import (
    FIT,
    GIVES_UP_S,
    JOINT_OFF_M,
    UNSURE_S,
    SeeingPilot,
    Sight,
    wanted_by,
)
from air65.navigation.slopes import SIZE
from air65.paths import DETECTOR
from air65.physics import quat
from air65.physics.params import AIR65, Drone, Value
from air65.physics.sim import STICK_HZ, Sim
from air65.pilots.options import add_tune, tuned
from air65.pilots.policy import Policy, Wants, to_sticks
from air65.records.recorder import Recorder
from air65.tracks.circuit import Circuits, load
from air65.tracks.circuit_race import CircuitRace
from air65.tracks.ground import Place, stand
from air65.tracks.layouts import names
from air65.version import version
from air65.vision.camera import HEIGHT, WIDTH, Lens
from air65.vision.detector import SURE, Detector, Found, corners_in

from . import preflight
from .rehearsal import HOVER_S, Plan
from .stand_in import SimulatedAir65

DT = 1 / STICK_HZ  # s between sticks
LONGEST_WAIT = 5  # frames: with older pictures than this the policies have never flown
TOO_OLD = 2.5  # frames: a picture that comes later than this after its turn is left out
WARM_UP = 30  # frames
SHAPE = (HEIGHT, WIDTH, 3)
ROOM = 0.8  # the most of a frame's time that a pilot may need for it, to fly a real drone
# A station warms up one pilot after the other, and drones with other settings need versions of
# their own of what is compiled. After eight, torch would leave the rest ten times slower.
VERSIONS = 100
ENOUGH_HZ = 20  # pictures a second, at the least
SETTLES_S = 0.5  # after a race, until it is where it steers
ROUNDED_MPS = 0.01  # a pace may come out this much above the one it was limited to
GO = "go"  # what has to be typed to start the motors
LANDED = "landed"  # why a flight is over that went as it should
FALLEN = "crashed: it lies on the floor"
JOINTS = ".joints.toml"  # what the file is called that says where they stand


class Aircraft(Protocol):
    """One drone, seen from the computer. All times are s on its own clock."""

    @property
    def kind(self) -> str:
        """For the flight log: real or stand-in."""
        ...

    @property
    def late_s(self) -> float:
        """From the camera until its oldest picture is here."""
        ...

    @property
    def stamped_late_s(self) -> float:
        """And what its pictures' `taken` takes a newest one's way to be."""
        ...

    @property
    def pictures_hz(self) -> float | None:
        """None if what it sees isn't pictures, but only what is in them."""
        ...

    def now(self) -> float: ...

    def wait_until(self, moment: float) -> None: ...

    def pictures(self) -> Sequence[Picture | Sighting]:
        """Those that have come in since the last call."""
        ...

    def heard(self) -> Heard:
        """What the drone last said about itself."""
        ...

    def start(self, asked_to_stop: Callable[[], bool] = never) -> None:
        """Starts the motors, or raises: StoppedByHandError if someone asks to stop meanwhile."""
        ...

    def send(self, sticks: Sticks) -> None: ...

    def stop(self) -> None:
        """Motors off."""
        ...


class RealAir65:
    kind = "real"

    def __init__(self, receiver: Receiver, radio: Radio) -> None:
        self.receiver, self.radio = receiver, radio
        self.late_s = receiver.source.oldest_s
        self.stamped_late_s = receiver.source.late_s
        self.pictures_hz = receiver.source.pictures_hz

    def now(self) -> float:
        return time.monotonic()

    def wait_until(self, moment: float) -> None:
        time.sleep(max(0.0, moment - time.monotonic()))

    def pictures(self) -> list[Picture]:
        return self.receiver.new()

    def heard(self) -> Heard:
        return self.radio.heard()

    def start(self, asked_to_stop: Callable[[], bool] = never) -> None:
        self.radio.start(asked_to_stop)

    def send(self, sticks: Sticks) -> None:
        self.radio.send(sticks)

    def stop(self) -> None:
        self.radio.stop()


class LiveSight(Sight):
    """Flies a drone it knows only from outside. Its pictures arrive by
    themselves, and so does the battery voltage the drone reports. `race` only says what the track
    is and where the drone was put down. The delays are real here, so it adds none.

    The filter always believes something about the same moment, `wait` frames ago, so each picture
    is kept until that moment has come. That makes an uneven delay an even one.
    """

    def __init__(
        self,
        race: CircuitRace,
        wants: Wants,
        look_on: torch.device | str,  # where the detector looks at the pictures
        lens: Lens,
        wait: int,  # frames until every picture is here
        sticks_late_s: float,  # how late the drone obeys, on top of that
        *,
        drone: Drone[Value] = AIR65,
        joint_off_m: float = JOINT_OFF_M,
    ) -> None:
        expected = max(0.0, wait + sticks_late_s / DT)
        super().__init__(
            race,
            wants,
            lens,
            wait,
            expected,
            math.ceil(expected) + 1,
            look_first=True,
            drone=drone,
            joint_off_m=joint_off_m,
        )
        self._actions = torch.zeros(1, wants.history, 4).to(race.sim.position)  # newest first
        detector = Detector.load(DETECTOR).to(look_on)
        self.looks_on = next(detector.parameters()).device
        # The detector as it is, or compiled, which is quicker on a graphics card.
        self.detector: Callable[[Tensor], Tensor] = detector
        if self.looks_on.type == "cuda":
            self.detector = torch.compile(detector)
        self.waiting: deque[Picture | Sighting] = deque()
        self.now, self.volts, self.start = 0.0, math.nan, 0.0
        self.latest: np.ndarray | None = None  # the last picture's pixels
        self.too_late = 0

    @property
    @override
    def actions(self) -> Tensor:
        return self._actions

    @override
    def _pass_on(self, action: Tensor) -> Tensor:
        self._actions = torch.cat((action.clamp(-2.0, 2.0)[:, None], self._actions[:, :-1]), 1)
        return to_sticks(self._actions[:, 0])

    def tell(self, now: float, pictures: Sequence[Picture | Sighting], volts: float) -> None:
        """What has come in. Call it before each see().

        A receiver that gets no video may repeat its last picture. Such a repeat is left out: it
        shows where the drone was, and not where it is."""
        self.now, self.volts = now, volts
        for picture in pictures:
            if isinstance(picture, Picture):
                if self.latest is not None and np.array_equal(picture.seen, self.latest):
                    continue
                self.latest = picture.seen
            self.waiting.append(picture)

    def _begin(self) -> None:
        sim, f = self.race.sim, self.filter
        charge = torch.ones_like(sim.charge)
        self._began = (sim.position, sim.velocity, sim.attitude, charge)
        f.reset(self.fresh, *self._began)
        self.sent = torch.zeros_like(self.sent)
        self.age = torch.zeros_like(self.age)
        self.next_gate = self.race.next_gate.clone()
        self.passed = torch.zeros_like(self.passed)
        self.waiting.clear()
        self.latest = None

    @override
    def forget(self, mask: Tensor) -> None:
        """Back to where it was put down."""
        self._actions = self._actions.masked_fill(mask[:, None, None], 0.0)
        super().forget(mask)

    @override
    @torch.no_grad()
    def see(self) -> Tensor:
        if self.fresh.any():
            self._begin()
            self.fresh = torch.zeros_like(self.fresh)
        f = self.filter
        before = f.position.clone()
        f.predict(self.sent, self.expected, moving=self.age > self.wait)
        self.age = self.age + 1

        self.found = self.taken_at = None
        moment = self.now - self.wait * DT
        while self.waiting and self.waiting[0].taken <= moment + DT / 2:
            picture = self.waiting.popleft()
            if picture.taken < moment - TOO_OLD * DT:
                self.too_late += 1
                continue
            all_of_it = torch.ones(1, dtype=torch.bool, device=before.device)
            self.found, self.taken_at = (self._find(picture), all_of_it), picture.taken - self.start
            off_s = torch.full_like(f.voltage, picture.taken - moment)
            self._take_in(self.found[0], all_of_it, off_s)
        self._search_on()
        self._count(before)
        if math.isfinite(self.volts):
            f.read_voltage(torch.full_like(f.voltage, self.volts))
        return self._told()

    def _find(self, picture: Picture | Sighting) -> Found:
        if isinstance(picture, Sighting):
            return picture.found
        pixels = torch.from_numpy(picture.seen).to(self.looks_on)
        found = corners_in(self.detector(pixels.permute(2, 0, 1)[None].float() / 255))
        return Found(*(getattr(found, f).to(self.age.device) for f in found.__dataclass_fields__))


def put_down(
    course: Circuits, device: str, place: Place | None = None, drone: Drone[Value] = AIR65
) -> CircuitRace:
    """The course with one drone standing on its floor, as stand() puts it."""
    return stand(course, Sim(drone, 1, device=device), place)


class RemotePilot(SeeingPilot[LiveSight]):
    """Flies one drone it knows only from its pictures: with a trained policy, or without one
    slowly, as SeeingPilot does."""

    def __init__(
        self,
        race: CircuitRace,
        policy: Path | None,
        laps: int,
        late_s: float,
        lens: Lens | None = None,
        hover_s: float = 0.0,
        look_on: str | None = None,  # the detector's device, if not the course's
        sticks_late_s: float = STICKS_LATE_S,  # more than the pictures are said to be
        joint_off_m: float = JOINT_OFF_M,  # how exactly the pipes were built
    ) -> None:
        sim, flies = race.sim, Policy.load(policy) if policy else None
        its = Drone(sim.quad, sim.controller.cfg, sim.battery)
        wait = max(3, math.ceil(late_s / DT - 1e-6))
        how = wanted_by(flies), look_on or sim.device, lens or Lens(), wait, sticks_late_s
        sight = LiveSight(race, *how, drone=its, joint_off_m=joint_off_m)
        super().__init__(sight, flies, laps, hover_s)
        self.frame_s = math.nan  # what it needs for one, once it has warmed up

    @property
    def everyone(self) -> Tensor:
        return torch.ones(1, dtype=torch.bool, device=self.sight.age.device)

    @override
    @torch.no_grad()
    def warm_up(self) -> None:
        """Flies a moment in its imagination, on dark pictures, so that everything is compiled, and
        sees how long it takes for a frame."""
        sight = self.sight
        torch.compiler.config.recompile_limit = VERSIONS
        if not sight.age.is_cuda and sight.filter.model.compile() and sight.ahead:
            sight.ahead.compile()
        super().warm_up()
        self.looking = torch.zeros_like(self.looking)  # or it would wait on the floor
        took: list[float] = []
        for frame in range(WARM_UP):
            began, now = time.perf_counter(), frame * DT
            # Each a little unlike the last one, or it would be left out as a repeat.
            picture = Picture(now - self.sight.wait * DT, np.full(SHAPE, frame % 4, np.uint8))
            self.tell(now, [picture] if frame % 2 else [], 4.0)
            self.sticks().tolist()  # as a flight waits for them
            took.append(time.perf_counter() - began)
        self.frame_s = statistics.fmean(sorted(took[WARM_UP // 2 :])[:-2])  # but for hiccups
        self.forget(self.everyone)

    def too_slow(self) -> str:
        """Why this computer can't fly a real drone, by its warm-up, or nothing. It would else find
        that out in the air."""
        if self.frame_s <= ROOM * DT:
            return ""
        return (
            f"This computer needs {1000 * self.frame_s:.0f} ms to work out what to send, and has "
            f"{1000 * DT:.0f} ms. Close what else runs. It takes a C++ compiler, and a graphics "
            "card to find the joints in real pictures."
        )

    def tell(self, now: float, pictures: Sequence[Picture | Sighting], volts: float) -> None:
        self.sight.tell(now, pictures, volts)


@dataclass(frozen=True)
class Limits:
    """When to switch the motors off. A 25 g drone does less harm if it falls than if it is lost."""

    video_s: float = 0.3  # without a picture
    # Without a picture that agrees with where it believes it is: one in which at least `fit` of the
    # joints it sees, and no fewer than two, are where they should be. After a crash the pilot
    # flies on in its imagination, and mostly this gives it away within 0.5 s. Of 160 simulated
    # flights among pipes, by pilots that knew the drone, it ended one that hadn't crashed.
    unsure_s: float = UNSURE_S
    # The same while no policy flies. Slowly, it takes longer to get past a place where there is
    # little to see: in 236 good simulated laps up to 0.82 s.
    unsure_slowly_s: float = 1.2
    fit: float = FIT
    look_s: float = GIVES_UP_S  # on the floor, without finding out where it stands
    # Without getting through a gate, while a policy flies. A drone that hangs still in a pipe
    # sees just what it expects there. Good flights took up to 0.6 s from gate to gate.
    stuck_s: float = 2.0
    # While no policy flies: this far from where it steers, for so long. A drone that hangs in a
    # pipe then also sees what it expects, and steers for a place further and further away. In 83
    # good simulated flights none was more than 0.28 m off for so long, and 24 drones that were held
    # still were noticed after 0.8 s typically and 1.7 s at worst.
    behind_m: float = 0.4
    behind_s: float = 0.3
    silent_s: float = 2.0  # without a word from the drone
    slow_s: float = 0.08  # behind with the sticks
    outside_m: float = 0.5  # beyond the walls, by its own belief
    tilt_deg: float = 50.0  # between what it believes and what the drone says
    volts: float = 3.0  # with the motors running
    volts_s: float = 1.5  # and for this long, because full throttle pulls it down for a moment
    flight_s: float = 120.0


@dataclass
class Guard:
    """Watches a flight and says when it has to end, and why."""

    limits: Limits
    began: float
    picture_at: float = field(init=False)
    known_at: float = field(init=False)
    passed: float = 0.0  # gates
    passed_at: float = field(init=False)
    off_at: float | None = None  # when it switched its motors off after landing
    tilts: deque[float] = field(default_factory=lambda: deque(maxlen=60))
    tilt_at: float = -math.inf
    odd_tilts: int = 0
    low_since: float = math.inf  # the battery
    fast_at: float = field(init=False)  # when it was last racing, or slowing down from that
    near_at: float = field(init=False)  # when it was last where it steers

    def __post_init__(self) -> None:
        self.picture_at = self.known_at = self.passed_at = self.began
        self.fast_at = self.near_at = self.began

    @torch.no_grad()
    def why_stop(self, now: float, late: float, pilot: RemotePilot, heard: Heard) -> str | None:
        """None as long as all is well."""
        limits, sight, careful = self.limits, pilot.sight, pilot.careful
        f, room = sight.filter, sight.race.room
        up = f.attitude.new_tensor([[0.0, 0.0, -1.0]])
        tilt = -quat.rotate(f.attitude, up)[:, 2]
        seen = (sight.found[0].sure > SURE).sum()[None] if sight.found else f.used
        numbers = torch.cat(
            (
                f.position[0],
                tilt,
                f.used.float(),
                seen.float(),
                careful.down.float(),
                careful.off.float(),
                careful.fallen.float(),
                (~careful.down).float(),
                sight.passed.float(),
                careful.pace,
                careful.behind,
            )
        ).tolist()
        north, east, down, cosine, used, seen, *more = numbers
        slowly, off, fallen, races, passed, pace, behind = more
        if sight.found:
            self.picture_at = now
            if used >= max(2, limits.fit * seen):
                self.known_at = now
        if pilot.looking.any():
            self.known_at = self.passed_at = now
            if now - self.began > limits.look_s:
                return "it can't see where it stands"
        if passed != self.passed or not races:
            self.passed, self.passed_at = passed, now
        if not all(math.isfinite(v) for v in (north, east, down, cosine)):
            return "lost: its position makes no sense"
        self.tilts.append(math.degrees(math.acos(max(-1.0, min(1.0, cosine)))))

        if fallen:
            return FALLEN
        if off:
            self.off_at = self.off_at or now
            return LANDED if now - self.off_at > 0.3 else None
        if heard.phase is not Phase.FLYING:
            return "the radio has stopped"
        if heard.failsafe or (heard.mode_at > self.began and not heard.armed):
            return "the drone has switched its motors off"
        # What the link is like comes from the module, and goes on when the drone says nothing.
        if now - max(heard.volts_at, heard.tilt_at, heard.mode_at, self.began) > limits.silent_s:
            return "the drone is silent"
        low = heard.volts < limits.volts
        self.low_since = min(self.low_since, heard.volts_at) if low else math.inf
        if low and heard.volts_at - self.low_since >= limits.volts_s:
            return "the battery is empty"
        # On the floor it may take its time: it works out where it stands and its way back there.
        if late > limits.slow_s and not pilot.looking.any():
            return "the computer is too slow"
        if now - self.picture_at > limits.video_s:
            return "no video"
        if now - self.known_at > (limits.unsure_slowly_s if slowly else limits.unsure_s):
            return "lost: its pictures aren't what it expects"
        if not slowly or pace > SLOW_MPS + ROUNDED_MPS or pilot.looking.any():
            self.fast_at = now
        if now - self.fast_at < SETTLES_S or behind < limits.behind_m:
            self.near_at = now
        if now - self.near_at > limits.behind_s:
            return "lost: it isn't where it steers"
        if now - self.passed_at > limits.stuck_s:
            return "lost: it gets through no more gates"
        walls = room.length_m / 2 + limits.outside_m, room.width_m / 2 + limits.outside_m
        if abs(north) > walls[0] or abs(east) > walls[1]:
            return "lost: it believes it is outside the room"
        if not -limits.outside_m < down + room.ceiling_m or down > limits.outside_m:
            return "lost: it believes it is above the ceiling or below the floor"
        if now - self.began > limits.flight_s:
            return "out of time"
        return self._tipped_over(heard)

    def _tipped_over(self, heard: Heard) -> str | None:
        """The drone's gyro knows when it has hit something, and the filter doesn't. Its word comes
        late, so it is compared with all that the filter believed for the last 0.6 s."""
        if heard.tilt_at > self.tilt_at and len(self.tilts) == self.tilts.maxlen:
            self.tilt_at = heard.tilt_at
            says = math.degrees(heard.tilt)
            most = self.limits.tilt_deg
            odd = not min(self.tilts) - most < says < max(self.tilts) + most
            self.odd_tilts = self.odd_tilts + 1 if odd else 0
        return "crashed, by its tilt" if self.odd_tilts >= 2 else None


@contextmanager
def tidied() -> Generator[None]:
    """Keeps Python from looking through its whole memory in the meantime.

    It does that whenever enough new objects have lasted. A warmed-up pilot has made half a million,
    which take 0.2 s to look through: more than `Limits.slow_s`, and than the radio waits for
    sticks. The warm-up also makes it due, so it came in the first frames of a flight. Here it is
    done at once, and all that is alive is then set aside. Until this is over Python only looks
    through what has been made since, which takes a millisecond.
    """
    gc.collect()
    gc.freeze()
    try:
        yield
    finally:
        gc.unfreeze()


@torch.no_grad()
def keep_joints(sight: Sight, circuit: str, path: Path) -> None:
    """Writes down where the joints of the pipes stand, as well as the filter knows by now."""
    f = sight.filter
    off_m = f.cov[0].diagonal()[SIZE:].mean().sqrt().item()
    Measured(circuit, (sight.joints + f.astray)[0].cpu(), off_m).save(path)


def news(heard: Heard, before: Heard) -> dict[str, Any]:
    """What the drone has said about itself since, for the log."""
    out: dict[str, Any] = {}
    if heard.volts_at > before.volts_at:
        out["volts"] = heard.volts
    if heard.link_at > before.link_at:
        out["link"] = heard.link
    if heard.tilt_at > before.tilt_at:
        out["tilt"] = heard.tilt
    if heard.mode_at > before.mode_at:
        out |= {"armed": heard.armed, "acro": heard.acro, "failsafe": heard.failsafe}
    return out


def fly(
    aircraft: Aircraft,
    pilot: RemotePilot,
    logs: Path | None = None,
    limits: Limits | None = None,
    asked_to_stop: Callable[[], bool] = never,
    *,
    circuit: str,  # which pipes these are
    **about: object,  # for the log
) -> str:
    """One flight, from the floor until it says why it is over. The motors are off after it, however
    it ends. If it lands, a file beside its log says where it found their joints."""
    if pilot.sight.wait > LONGEST_WAIT:
        print(
            f"The video is {aircraft.late_s * 1000:.0f} ms late. The policies learned with at most "
            f"{LONGEST_WAIT * DT * 1000:.0f} ms.",
            file=sys.stderr,
        )
    recorder, code, known = None, {}, Heard()  # and what is in the log of what the drone said
    if logs:
        logs.mkdir(parents=True, exist_ok=True)  # raises if it can't be, while nothing runs yet
        code = version()
    with tidied():  # before the motors start: from then on the sticks can't wait
        try:
            aircraft.start(asked_to_stop)
            aircraft.pictures()  # those from before the start are of no use
            began = pilot.sight.start = aircraft.now()
            guard, frame, why = Guard(limits or Limits(), began), 0, None
            if logs:
                source = aircraft.kind
                recorder = Recorder(
                    pilot,
                    logs,
                    [0],
                    source,
                    aircraft.pictures_hz,
                    circuit=circuit,
                    **about,
                    late_s=aircraft.stamped_late_s,
                    limits=asdict(guard.limits),
                    **code,
                )
            while not why:
                due = began + frame * DT
                aircraft.wait_until(due)
                heard = aircraft.heard()
                pictures = aircraft.pictures()
                pilot.tell(due, pictures, heard.volts)
                # What the warm-up hasn't compiled runs as it is: compiling takes seconds.
                with torch.compiler.set_stance("eager_on_recompile"):
                    sticks = tuple(pilot.sticks()[0].tolist())
                aircraft.send(sticks)
                late = aircraft.now() - due
                if recorder:
                    recorder.frame(late)
                    if new := news(heard, known):
                        recorder.said(**new)
                    known = heard
                    recorder.show(pictures, began)
                frame += 1
                why = guard.why_stop(due, aircraft.now() - due, pilot, heard)
                if asked_to_stop():
                    why = "stopped by hand"
        except StoppedByHandError:
            why = "stopped by hand"
        finally:
            aircraft.stop()
            if recorder and sys.exc_info()[0]:
                recorder.end("the program failed")
    if recorder:
        try:
            recorder.end(why)
        except (OSError, TypeError, ValueError) as error:  # how it ended matters more
            print(f"The flight's log isn't whole: {error}", file=sys.stderr)
            return why
        if why == LANDED:
            kept = recorder.paths[0].with_suffix(JOINTS)
            keep_joints(pilot.sight, circuit, kept)
            print(f"Where it found the joints is in {kept}.")
    return why


@dataclass(frozen=True)
class Seen:
    """What came of looking at the video without flying."""

    rate: float  # pictures a second
    things: float  # found in each, on average
    most: int  # and at the most
    trouble: str  # what ffmpeg says

    @override
    def __str__(self) -> str:
        if not self.rate:
            return f"No video. {self.trouble}"
        return f"{self.rate:.1f} pictures a second, and {self.things:.1f} things found in each."


def watch(
    receiver: Receiver,
    detector: Callable[[Tensor], Tensor],
    device: torch.device | str,  # where that looks at its pictures
    seconds: float = 5.0,
) -> Seen:
    """Looks at the video without flying: how often pictures come, and what is found in them."""
    counts, times, end = [], [], time.monotonic() + seconds
    while time.monotonic() < end and not receiver.over:
        for picture in receiver.new():
            pixels = torch.from_numpy(picture.seen).to(device).permute(2, 0, 1)[None]
            found = corners_in(detector(pixels.float() / 255))
            counts.append(int((found.sure > SURE).sum()))
            times.append(picture.taken)
        time.sleep(0.002)
    if len(times) < 2:
        return Seen(0.0, 0.0, 0, receiver.trouble)
    rate = (len(times) - 1) / (times[-1] - times[0])
    return Seen(rate, sum(counts) / len(counts), max(counts), receiver.trouble)


def unready(heard: Heard, now: float) -> str:
    """What the drone says that keeps its motors off, or nothing."""
    return preflight.drone_trouble(heard, now) or preflight.battery_trouble(heard, now)


def keep_off(trouble: str) -> None:
    """Ends the program before the motors start, if there is any."""
    if trouble:
        sys.exit(f"The motors stay off. {trouble}")


def check_fit(setup: Setup, plan: Plan, course: Circuits, joint_off_m: float | None = None) -> None:
    """Ends the program if this pilot can't fly a drone that is set like that."""
    if not setup.settings:
        sys.exit("Say in the setup file where the drone's settings are. See real.example.toml.")
    settings = Settings.load(setup.settings)
    wrong = preflight.complaints(settings)
    sticks_late_s = None if setup.loop_s is None else setup.sticks_late_s
    delays = setup.source.oldest_s, sticks_late_s
    like = preflight.like_it(*delays, float(setup.lens.tilt_deg), joint_off_m)
    how = like, setup.place
    if not wrong and (failed := preflight.rehearsed(setup.drone, plan, course, *how)):
        wrong = [failed]
    if wrong:
        sys.exit("The pilot can't fly this drone yet:\n" + "\n".join(f"- {w}" for w in wrong))


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument(
        "policy", type=Path, nargs="?", help="without one it takes off, hovers, flies slowly, lands"
    )
    parser.add_argument("--circuit", choices=names(), default="track1", help="the pipes")
    parser.add_argument("--laps", type=int, help="3 with a policy, or else 0")
    parser.add_argument("--hover", type=float, default=HOVER_S, metavar="SECONDS")
    parser.add_argument("--log", type=Path, metavar="FOLDER", help="keep a log and the video there")
    parser.add_argument("--device", help="cpu or cuda. For one drone the processor is much quicker")
    parser.add_argument("--set", type=int, default=0, help="another simulated drone")
    add_tune(parser, "air65")
    parser.add_argument(
        "--camera-deg", type=float, default=Lens.tilt_deg, help="how far up its camera looks"
    )
    which = parser.add_mutually_exclusive_group(required=True)
    which.add_argument("--simulate", action="store_true", help="fly a simulated drone")
    which.add_argument("--setup", type=Path, help="fly the real one that this file describes")
    parser.add_argument("--draw", action="store_true", help="draw the simulated drone's pictures")
    parser.add_argument("--video-only", action="store_true", help="look at the video, don't fly")
    args = parser.parse_args()
    leave_when_killed()
    laps = (3 if args.policy else 0) if args.laps is None else args.laps
    if args.policy and laps < 1:
        parser.error("a policy flies at least one lap")
    plan = Plan(args.policy, laps, args.hover)
    policy_name = args.policy.name if args.policy else "none"
    # Only pictures are worth a graphics card.
    card = "cuda" if torch.cuda.is_available() else "cpu"
    args.device = args.device or (card if args.draw else "cpu")

    if args.simulate:
        torch.set_num_threads(1)  # with one drone, more only get in each other's way
        drone, lens = tuned(args.tune), Lens(tilt_deg=args.camera_deg)
        race = put_down(load([args.circuit]), args.device, drone=drone)
        aircraft = SimulatedAir65(
            race, args.set, args.draw, drone=drone, camera_deg=args.camera_deg
        )
        pilot = RemotePilot(race, plan.policy, laps, aircraft.late_s, lens, plan.hover_s)
        pilot.warm_up()
        aircraft.warm_up()
        print(fly(aircraft, pilot, args.log, policy=policy_name, circuit=args.circuit))
        print(aircraft.truth())
        return

    try:
        setup = Setup.read(args.setup)
        course, off_m = setup.pipes(args.circuit)
    except (OSError, ValueError) as error:
        sys.exit(str(error))
    if not args.video_only:
        check_fit(setup, plan, course, off_m)
    torch.set_num_threads(1)
    race = put_down(course, args.device, setup.place, setup.drone)
    with Receiver(setup.source) as receiver:
        if args.video_only:
            print(watch(receiver, Detector.load(DETECTOR).to(card), card))
            return
        with Radio(setup.port, setup.baud) as radio:
            aircraft = RealAir65(receiver, radio)
            how = aircraft.late_s, setup.lens, plan.hover_s
            pilot = RemotePilot(
                race,
                plan.policy,
                laps,
                *how,
                look_on=card,
                sticks_late_s=setup.sticks_late_s,
                joint_off_m=JOINT_OFF_M if off_m is None else off_m,
            )
            pilot.warm_up()
            keep_off(pilot.too_slow())
            radio.open()
            video = watch(receiver, pilot.sight.detector, pilot.sight.looks_on)
            print(f"Battery: {radio.heard().volts:.1f} V. {video}")
            if video.rate <= ENOUGH_HZ:
                keep_off("That is too little video to fly by.")
            if video.most < preflight.THINGS_TO_SEE:
                keep_off("It doesn't see the track. Stand it at its start place, facing the track.")
            keep_off(unready(radio.heard(), time.monotonic()))
            # A word, as an Enter may have been typed while all this went on.
            while input(f"Keep clear. Type {GO} and Enter to start the motors. ").strip() != GO:
                pass
            keep_off(unready(radio.heard(), time.monotonic()))  # it may have waited for long
            print("Enter stops them.")
            radio.send(CENTRED)
            stop = enter_pressed()
            why = fly(
                aircraft,
                pilot,
                args.log,
                asked_to_stop=stop,
                policy=policy_name,
                circuit=args.circuit,
            )
            print(why)


if __name__ == "__main__":
    main()
