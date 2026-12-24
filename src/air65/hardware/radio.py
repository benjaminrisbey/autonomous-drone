"""Sends the pilot's sticks to the drone through an ExpressLRS radio module on a serial port.

A process of its own does the sending. An ExpressLRS module repeats the last sticks for a whole
second after its computer goes quiet, which is long enough for a racing drone to cross a room. So if
the pilot crashes, hangs or is killed, this process notices within STALE_S and switches the motors
off. Once off, they stay off: only a new Radio can start them again.

Nothing here needs torch, so that the process starts quickly and has little that can go wrong.
"""

import atexit
import contextlib
import math
import multiprocessing
import os
import signal
import struct
import sys
import threading
import time
from collections.abc import Callable
from ctypes import c_double
from dataclasses import dataclass, replace
from enum import IntEnum
from multiprocessing.sharedctypes import SynchronizedArray
from typing import TYPE_CHECKING, Self

from . import betaflight, crsf
from .betaflight import CENTRED, Sticks

if TYPE_CHECKING:
    import serial  # at run time it is imported where a real port is opened, and only there

type Shared = SynchronizedArray[float]  # numbers that the pilot and the sending process both see

STALE_S = 0.1  # sticks older than this mean that the pilot is gone
SAFE_S = 0.5  # how long the arm switch is shown off before it goes on
ARMING_S = 0.5  # how long it is on before the throttle may move
GOODBYE_S = 1.0  # how long it goes on saying "motors off" before it hangs up
START_S = 10.0  # the most that starting the process may take
CONFIRM_S = 3.0  # and the drone's word that its motors are on
LOCK_S = 0.002
GIVE_UP_S = 2.5  # the most it goes on trying to say so through a port that is stuck

# Linux's struct termios2 and what goes with it, from asm-generic/termbits.h.
_TERMIOS2 = struct.Struct("4I20B2I")
_TCGETS2, _TCSETS2 = 0x802C542A, 0x402C542B
_CBAUD, _BOTHER = 0o010017, 0o010000


class Phase(IntEnum):
    STARTING = 0  # the process isn't there yet
    SAFE = 1  # motors off, may be started
    ARMING = 2  # motors on, sticks not passed on yet
    FLYING = 3
    STOPPED = 4  # motors off, for good
    BROKEN = 5  # the serial port has gone


class StoppedByHandError(Exception):
    """Someone asked for the motors to stop while they were being started."""


def never() -> bool:
    return False


def enter_pressed() -> Callable[[], bool]:
    """Listens for Enter from now on. What it returns says whether it has been pressed yet."""
    pressed = threading.Event()

    def listen() -> None:
        sys.stdin.readline()
        pressed.set()

    threading.Thread(target=listen, name="keyboard", daemon=True).start()
    return pressed.is_set


@dataclass(frozen=True)
class Order:
    """What the pilot wants, and when it said so."""

    time: float = -math.inf
    fly: bool = False
    stop: bool = False
    sticks: Sticks = CENTRED


class Transmitter:
    """Decides what to send at each moment. It has no clock or port of its own, so that it can be
    tested without either."""

    def __init__(self, now: float) -> None:
        self.phase, self.since = Phase.SAFE, now

    def _go(self, phase: Phase, now: float) -> None:
        self.phase, self.since = phase, now

    def channels(self, now: float, order: Order) -> list[int]:
        gone = now - order.time > STALE_S
        if self.phase is not Phase.STOPPED:
            on = self.phase in (Phase.ARMING, Phase.FLYING)
            senseless = gone or not order.fly or not betaflight.fit_to_send(order.sticks)
            if order.stop or (on and senseless):
                self._go(Phase.STOPPED, now)
        waited = now - self.since
        if self.phase is Phase.SAFE and order.fly and not gone and waited >= SAFE_S:
            self._go(Phase.ARMING, now)
        elif self.phase is Phase.ARMING and waited >= ARMING_S:
            self._go(Phase.FLYING, now)
        flying = self.phase is Phase.FLYING
        armed = flying or self.phase is Phase.ARMING
        return betaflight.channels(order.sticks if flying else CENTRED, armed)


@dataclass(frozen=True)
class Heard:
    """What the drone last said, and when. Times are -inf until it has said anything."""

    phase: Phase = Phase.STARTING
    volts: float = math.nan
    volts_at: float = -math.inf
    link: float = math.nan  # percent
    link_at: float = -math.inf
    tilt: float = math.nan  # rad
    tilt_at: float = -math.inf
    armed: bool = False
    acro: bool = False
    failsafe: bool = False
    mode_at: float = -math.inf


_HEARD = tuple(Heard.__dataclass_fields__)
ACRO_MODES = ("AIR", "ACRO")


def hear(heard: Heard, said: crsf.Telemetry | None, now: float) -> Heard:
    """What is known of the drone once it has said this."""
    match said:
        case crsf.Battery(volts):
            return replace(heard, volts=volts, volts_at=now)
        case crsf.Link(quality):
            return replace(heard, link=quality, link_at=now)
        case crsf.Attitude(tilt):
            return replace(heard, tilt=tilt, tilt_at=now)
        case crsf.FlightMode(name, armed):
            acro, failsafe = name in ACRO_MODES, name == "!FS!"
            return replace(heard, armed=armed, acro=acro, failsafe=failsafe, mode_at=now)
    return heard


def _write(shared: Shared, values: list[float]) -> None:
    """Leaves it for next time if the other side has the lock, or died with it."""
    if shared.get_lock().acquire(timeout=LOCK_S):
        try:
            shared.get_obj()[:] = values
        finally:
            shared.get_lock().release()


def _read(shared: Shared) -> list[float] | None:
    if not shared.get_lock().acquire(timeout=LOCK_S):
        return None
    try:
        return shared.get_obj()[:]
    finally:
        shared.get_lock().release()


def _open(name: str, baud: int) -> "serial.Serial":
    """The serial port. pyserial 3.5 can't set unusual speeds, such as CRSF's own, on a Linux with
    glibc 2.42 or later, so there it is done by hand."""
    import serial  # only needed with a real port

    # The port is ours alone: a second program would say "motors off" in between.
    settings = {"timeout": 0, "write_timeout": 0.05, "exclusive": True}
    if sys.platform != "linux" or baud in serial.Serial.BAUDRATES:
        return serial.Serial(name, baud, **settings)
    import fcntl

    port = serial.Serial(name, 115200, **settings)
    old = fcntl.ioctl(port.fileno(), _TCGETS2, bytes(_TERMIOS2.size))
    *flags, control, local = _TERMIOS2.unpack(old)[:4]
    rest = _TERMIOS2.unpack(old)[4:-2]
    control = control & ~(_CBAUD | _CBAUD << 16) | _BOTHER
    fcntl.ioctl(port.fileno(), _TCSETS2, _TERMIOS2.pack(*flags, control, local, *rest, baud, baud))
    return port


def _run(port_name: str, baud: int, rate_hz: float, orders: Shared, answers: Shared) -> None:
    """The sending process."""
    import serial

    # What is typed in the terminal is for the pilot: Ctrl-Z would halt this process as well, with
    # the motors on. Being asked to go means: first the motors.
    if hasattr(os, "setsid"):
        os.setsid()
    leave: list[int] = []
    signal.signal(signal.SIGINT, signal.SIG_IGN)
    for name in ("SIGTERM", "SIGHUP", "SIGQUIT", "SIGBREAK"):
        if number := getattr(signal, name, None):
            signal.signal(number, lambda got, _: leave.append(got))
    heard, reader, order = Heard(), crsf.Reader(), Order()
    pilot = multiprocessing.parent_process()
    if pilot is None:
        raise RuntimeError("the sending process has no pilot to watch: start it with Radio")
    try:
        with _open(port_name, baud) as port:
            sender = Transmitter(time.monotonic())
            due, stuck_at = time.monotonic(), -math.inf
            while True:
                if (numbers := _read(orders)) is not None:
                    order = _order(numbers)
                now = time.monotonic()
                if leave or not pilot.is_alive() or stuck_at > 0:
                    order = Order(stop=True)
                frame = crsf.channels_frame(sender.channels(now, order))
                try:
                    port.write(frame)
                except serial.SerialTimeoutException:
                    # Nothing has left the port for so long that it is full. Stop for good, but
                    # don't leave: the module may still be repeating the last sticks. Those that
                    # wait in the port are old, so they go, and "motors off" takes their place.
                    stuck_at = now
                    with contextlib.suppress(Exception):  # termios has an error of its own
                        port.reset_output_buffer()
                for kind, payload in reader.feed(port.read(port.in_waiting)):
                    heard = hear(heard, crsf.telemetry(kind, payload), now)
                heard = replace(heard, phase=sender.phase)
                _write(answers, _numbers(heard))
                stopped_s = now - sender.since if sender.phase is Phase.STOPPED else 0.0
                if stopped_s > GIVE_UP_S or min(stopped_s, now - stuck_at) > GOODBYE_S:
                    return
                due = max(due + 1 / rate_hz, now)  # after a hold-up, don't rush to catch up
                time.sleep(max(0.0, due - time.monotonic()))
    except (serial.SerialException, OSError):
        _write(answers, _numbers(replace(heard, phase=Phase.BROKEN)))
        raise


def _numbers(heard: Heard) -> list[float]:
    return [float(getattr(heard, name)) for name in _HEARD]


def _heard(numbers: list[float]) -> Heard:
    """_numbers() backwards."""
    phase, volts, volts_at, link, link_at, tilt, tilt_at, armed, acro, failsafe, mode_at = numbers
    flags = bool(armed), bool(acro), bool(failsafe)
    return Heard(Phase(int(phase)), volts, volts_at, link, link_at, tilt, tilt_at, *flags, mode_at)


def _asked(order: Order) -> list[float]:
    return [order.time, float(order.fly), float(order.stop), *order.sticks]


def _order(numbers: list[float]) -> Order:
    """_asked() backwards."""
    at, fly, stop, roll, pitch, yaw, throttle = numbers
    return Order(at, bool(fly), bool(stop), (roll, pitch, yaw, throttle))


class Radio:
    """Use it in a `with`. Call start() to start the motors, then send() at least every STALE_S."""

    def __init__(self, port: str, baud: int, rate_hz: float = 250.0) -> None:
        # Not a fork, which would take the pilot's GPU and threads along.
        context = multiprocessing.get_context("spawn")
        self._orders = context.Array(c_double, _asked(Order()))
        self._answers = context.Array(c_double, _numbers(Heard()))
        self._fly = self._stop = False
        self._last = Heard()
        self._process = context.Process(
            target=_run,
            args=(port, baud, rate_hz, self._orders, self._answers),
            name="radio",
            daemon=True,
        )
        self._process.start()
        self.port = port
        atexit.register(self.close)  # a program that ends would take the process along

    def __enter__(self) -> Self:
        return self

    def __exit__(self, *_: object) -> None:
        self.close()

    def heard(self) -> Heard:
        numbers = _read(self._answers)
        if numbers is not None:
            self._last = _heard(numbers)
        if not self._process.is_alive() and self._last.phase is not Phase.STOPPED:
            return replace(self._last, phase=Phase.BROKEN)
        return self._last

    def send(self, sticks: Sticks = CENTRED) -> None:
        _write(self._orders, _asked(Order(time.monotonic(), self._fly, self._stop, sticks)))

    def wait_for(
        self, phase: Phase, seconds: float, asked_to_stop: Callable[[], bool] = never
    ) -> None:
        end = time.monotonic() + seconds
        while (now := self.heard().phase) is not phase:
            if now in (Phase.BROKEN, Phase.STOPPED):
                raise ConnectionError(f"the radio on {self.port} has stopped working")
            if time.monotonic() > end:
                raise TimeoutError(f"the radio on {self.port} is still {now.name.lower()}")
            if asked_to_stop():
                raise StoppedByHandError
            self.send()
            time.sleep(0.01)

    def open(self) -> None:
        """Waits until it is sending, with the motors off."""
        self.wait_for(Phase.SAFE, START_S)

    def start(self, asked_to_stop: Callable[[], bool] = never) -> None:
        """Starts the motors, at idle. Raises, with the motors off, if the drone says it didn't or
        someone asks to stop."""
        self._fly = True
        try:
            self.wait_for(Phase.FLYING, SAFE_S + ARMING_S + 1.0, asked_to_stop)
            began = time.monotonic()
            while not ((h := self.heard()).mode_at > began and h.armed):
                if time.monotonic() - began > CONFIRM_S:
                    raise ConnectionError(
                        "the drone didn't start its motors"
                        if h.mode_at > began
                        else "the drone doesn't answer"
                    )
                if asked_to_stop():
                    raise StoppedByHandError
                self.send()
                time.sleep(0.01)
            if not h.acro:
                raise ConnectionError("the drone isn't in acro mode: look at its mode switch")
        except BaseException:
            self.stop()
            raise

    def stop(self) -> None:
        """Motors off, at once and for good."""
        self._stop, self._fly = True, False
        # This one has to get through.
        while self._process.is_alive() and not self._heard_stop():
            self.send()
            time.sleep(0.002)

    def _heard_stop(self) -> bool:
        numbers = _read(self._orders)
        return numbers is not None and _order(numbers).stop

    def close(self) -> None:
        atexit.unregister(self.close)
        self.stop()
        self._process.join(GOODBYE_S + 2.0)
        if self._process.is_alive():
            self._process.kill()
