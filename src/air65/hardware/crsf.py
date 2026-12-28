"""CRSF, the language that ExpressLRS radio modules speak over a serial port. Nothing here needs
torch.

Stick commands go out as sixteen channels, and the drone's telemetry comes back. Written from TBS's
specification (github.com/tbs-fpv/tbs-crsf-spec) and checked against ExpressLRS's and Betaflight's
own sources.
"""

import math
import struct
from collections.abc import Iterator, Sequence
from dataclasses import dataclass

SYNC = 0xC8
TO_MODULE = 0xEE  # what a handset puts in place of SYNC
STARTS = (SYNC, TO_MODULE, 0xEA)  # what a frame may begin with
MOST_BYTES = 64

BATTERY, LINK, CHANNELS, ATTITUDE, FLIGHT_MODE = 0x08, 0x14, 0x16, 0x1E, 0x21
# What a handset's menu asks the module, and what it answers.
PING, DEVICE, PARAMETER, READ, WRITE = 0x28, 0x29, 0x2B, 0x2C, 0x2D
HANDSET, RECEIVER = 0xEA, 0xEC  # and who else can be asked, besides TO_MODULE
CHANNEL_COUNT, CHANNEL_BITS = 16, 11
LOWEST, MIDDLE, HIGHEST = 172, 992, 1811  # 988, 1500 and 2012 microseconds
STEP_US = 1024 / (HIGHEST - LOWEST)


def _crc_table() -> tuple[int, ...]:
    table = []
    for byte in range(256):
        value = byte
        for _ in range(8):
            value = (value << 1) ^ (0xD5 if value & 0x80 else 0)
        table.append(value & 0xFF)
    return tuple(table)


_CRC = _crc_table()


def crc8(data: bytes) -> int:
    crc = 0
    for byte in data:
        crc = _CRC[crc ^ byte]
    return crc


def frame(kind: int, payload: bytes, start: int = SYNC) -> bytes:
    body = bytes((kind,)) + payload
    return bytes((start, len(body) + 1)) + body + bytes((crc8(body),))


def channel(us: float) -> int:
    """The channel value for a servo pulse of so many microseconds, as Betaflight counts it."""
    return max(LOWEST, min(HIGHEST, round(MIDDLE + (us - 1500.0) / STEP_US)))


def microseconds(value: int) -> float:
    """channel() backwards."""
    return 1500.0 + (value - MIDDLE) * STEP_US


def channels_frame(values: Sequence[int]) -> bytes:
    """The frame that tells the module where all the sticks and switches are."""
    if len(values) != CHANNEL_COUNT:
        raise ValueError(f"CRSF has {CHANNEL_COUNT} channels, not {len(values)}")
    bits = 0
    for i, value in enumerate(values):
        if not 0 <= value < 1 << CHANNEL_BITS:
            raise ValueError(f"channel {i + 1} can't be {value}")
        bits |= value << (CHANNEL_BITS * i)
    return frame(CHANNELS, bits.to_bytes(CHANNEL_COUNT * CHANNEL_BITS // 8, "little"), TO_MODULE)


def channels_in(payload: bytes) -> list[int]:
    bits = int.from_bytes(payload[:22], "little")
    mask = (1 << CHANNEL_BITS) - 1
    return [bits >> (CHANNEL_BITS * i) & mask for i in range(CHANNEL_COUNT)]


class Reader:
    """Finds the frames in what a serial port delivers, in whatever pieces it comes."""

    def __init__(self) -> None:
        self._waiting = bytearray()
        self.damaged = 0  # frames that failed their checksum

    def feed(self, data: bytes) -> Iterator[tuple[int, bytes]]:
        """The type and payload of each whole frame there is by now."""
        waiting = self._waiting
        waiting += data
        while len(waiting) >= 2:
            size = waiting[1] + 2
            if waiting[0] not in STARTS or not 4 <= size <= MOST_BYTES:
                del waiting[0]
                continue
            if len(waiting) < size:
                return
            body, check = bytes(waiting[2 : size - 1]), waiting[size - 1]
            if crc8(body) != check:
                self.damaged += 1
                del waiting[0]  # the true start may be inside what looked like a frame
                continue
            del waiting[:size]
            yield body[0], body[1:]


FAILSAFE = "!FS!"  # the flight mode of a drone that gets no sticks


@dataclass(frozen=True)
class Battery:
    volts: float  # in steps of 0.1


@dataclass(frozen=True)
class Link:
    quality: int  # percent of the sticks' packets that reach the drone
    strength_dbm: int  # at the drone's better antenna


@dataclass(frozen=True)
class Attitude:
    tilt: float  # rad from level, by the flight controller's own reckoning


@dataclass(frozen=True)
class FlightMode:
    name: str  # as Betaflight has it: AIR, ACRO, STAB or ANGL, !FS!
    armed: bool
    refuses: bool = False  # to start its motors. Only newer versions than 4.5 say so


Telemetry = Battery | Link | Attitude | FlightMode


def telemetry(kind: int, payload: bytes) -> Telemetry | None:
    """What a frame says, or None if it is of no use here."""
    if kind == BATTERY and len(payload) >= 2:
        return Battery(struct.unpack(">H", payload[:2])[0] / 10)
    if kind == LINK and len(payload) >= 10:
        # Two antennas, as dBm without their minus sign. 0 is an antenna that isn't there.
        heard = [strength for strength in payload[:2] if strength]
        return Link(payload[2], -min(heard, default=0))
    if kind == ATTITUDE and len(payload) >= 6:
        pitch, roll, _yaw = (v / 10000 for v in struct.unpack(">hhh", payload[:6]))
        return Attitude(math.acos(max(-1.0, min(1.0, math.cos(pitch) * math.cos(roll)))))
    if kind == FLIGHT_MODE:
        name = payload.split(b"\0")[0].decode("ascii", "replace")
        # With its motors off, 4.5 puts * behind the mode. 2026.6 puts * if it is ready to start
        # them, ! if it refuses to, and ? if only its GPS rescue isn't ready.
        if name == FAILSAFE or not name.endswith(("*", "!", "?")):
            return FlightMode(name, True)
        return FlightMode(name[:-1], False, name.endswith("!"))
    return None
