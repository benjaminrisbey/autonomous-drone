"""Reads the blackbox files of Betaflight: what the drone's own flight controller wrote down.

It knows what our flight logs can't: how fast the drone really turned, what each motor was told and
how fast it ran, hundreds of times a second. It knows nothing of where the drone was.

A file holds a flight for each time the drone was armed. Each begins with lines of text that say
which numbers follow and how they are packed. Then come frames: an I frame stands by itself, and a P
frame only says what changed since the ones before it. Written after Betaflight's own writer
(src/main/blackbox) and checked against how its viewer reads.
"""

import math
import re
from collections.abc import Callable, Mapping
from dataclasses import dataclass, field
from functools import cached_property
from pathlib import Path
from typing import override

import numpy as np

ENDINGS = (".bbl", ".bfl")
FIRST_LINE = b"H Product:Blackbox flight data recorder by Nicholas Sherlock\n"
KINDS = b"IPGHSE"  # the letters that a frame can begin with
END = b"End of log\0"
LONGEST_FRAME = 256  # bytes: a longer one is damaged
LONGEST_JUMP_US = 10_000_000  # between two frames, unless the file says that it paused
WHOLE = 1 << 32
DSHOT_FROM, PWM_FULL = 48, 2000
FULL_CELL_V = 4.45  # no cell has more, not even one for high voltage

# How a number is packed, by the numbers that the file's own lines give for it...
SIGNED_VB, UNSIGNED_VB, NEG_14BIT, TAG8_8SVB = 0, 1, 3, 6
TAG2_3S32, TAG8_4S16, NOTHING, TAG2_3SVARIABLE = 7, 8, 9, 10
# ... and what is added to it.
ZERO, PREVIOUS, STRAIGHT_LINE, AVERAGE_2, MINTHROTTLE = 0, 1, 2, 3, 4
MOTOR_0, INCREASE, F1500, VBATREF, MINMOTOR = 5, 6, 8, 9, 11
SYNC_BEEP, ADJUSTMENT, RESUME, DISARM, FLIGHT_MODE, LOG_END = 0, 13, 14, 15, 30, 255
WHY_DISARMED = (
    "arming was not allowed",
    "failsafe",
    "the throttle was down for long",
    "the sticks",
    "the switch",
    "crash protection",
    "runaway take-off prevention",
    "GPS rescue",
    "a serial command",
    "landed",
    "the end of a flip after a crash",
    "the launch was given up",
)


class DamagedError(ValueError):
    """These bytes are no frame."""


def _signed(value: int, bits: int) -> int:
    value &= (1 << bits) - 1
    return value - (1 << bits) if value >> (bits - 1) else value


class Packed:
    """The bytes of a flight, read as the numbers that are packed in them."""

    def __init__(self, data: bytes) -> None:
        self.data, self.at = data, 0

    def byte(self) -> int:
        if self.at >= len(self.data):
            raise DamagedError("it ends within a frame")
        self.at += 1
        return self.data[self.at - 1]

    def unsigned(self) -> int:
        value = 0
        for shift in range(0, 35, 7):
            byte = self.byte()
            value |= (byte & 0x7F) << shift
            if byte < 0x80:
                return value % WHOLE
        raise DamagedError("a number is too long")

    def signed(self) -> int:
        value = self.unsigned()
        return (value >> 1) ^ -(value & 1)

    def little(self, count: int) -> int:
        return _signed(sum(self.byte() << (8 * i) for i in range(count)), 8 * count)

    def three(self, *, uneven: bool) -> list[int]:
        """Three numbers in one to thirteen bytes. The first two bits say how they are packed."""
        lead = self.byte()
        way = lead >> 6
        if way == 0:
            return [_signed(lead >> shift, 2) for shift in (4, 2, 0)]
        if way == 3:
            return [self.little((lead >> shift & 3) + 1) for shift in (0, 2, 4)]
        if uneven:  # 5, 5 and 4 bits, or 8, 7 and 7
            if way == 1:
                bits = (lead & 0x3F) << 8 | self.byte()
                return [_signed(bits >> 9, 5), _signed(bits >> 4, 5), _signed(bits, 4)]
            bits = (lead & 0x3F) << 16 | self.byte() << 8 | self.byte()
            return [_signed(bits >> 14, 8), _signed(bits >> 7, 7), _signed(bits, 7)]
        if way == 1:
            second = self.byte()
            return [_signed(lead, 4), _signed(second >> 4, 4), _signed(second, 4)]
        return [_signed(lead, 6), _signed(self.byte(), 6), _signed(self.byte(), 6)]

    def four(self) -> list[int]:
        """Four numbers of 0, 4, 8 or 16 bits, packed without gaps."""
        sizes, spare, half, out = self.byte(), 0, False, []
        for _ in range(4):
            bits = (0, 4, 8, 16)[sizes & 3]
            sizes >>= 2
            value = 0
            for _ in range(bits // 4):
                if half:
                    value = value << 4 | spare & 0xF
                else:
                    spare = self.byte()
                    value = value << 4 | spare >> 4
                half = not half
            out.append(_signed(value, bits) if bits else 0)
        return out

    def group(self, count: int) -> list[int]:
        """Up to eight numbers, with a byte ahead that says which of them aren't 0."""
        if count == 1:
            return [self.signed()]
        which = self.byte()
        return [self.signed() if which >> i & 1 else 0 for i in range(count)]


Step = tuple[Callable[[Packed], list[int]], int]
READERS: Mapping[int, Step] = {
    SIGNED_VB: (lambda b: [b.signed()], 1),
    UNSIGNED_VB: (lambda b: [b.unsigned()], 1),
    NEG_14BIT: (lambda b: [-_signed(b.unsigned(), 14)], 1),
    TAG2_3S32: (lambda b: b.three(uneven=False), 3),
    TAG2_3SVARIABLE: (lambda b: b.three(uneven=True), 3),
    TAG8_4S16: (lambda b: b.four(), 4),
    NOTHING: (lambda _: [0], 1),
}


@dataclass(frozen=True)
class _Kind:
    """How one kind of frame is packed."""

    steps: list[Step]
    adds: list[int]

    @classmethod
    def of(cls, packed: list[int], adds: list[int]) -> "_Kind":
        steps: list[Step] = []
        i = 0
        while i < len(packed):
            if adds[i] == INCREASE:
                step: Step = (lambda _: [0], 1)
            elif packed[i] == TAG8_8SVB:
                count = 1
                while count < 8 and packed[i + count : i + count + 1] == [TAG8_8SVB]:
                    count += 1
                step = (lambda b, count=count: b.group(count), count)
            elif packed[i] in READERS:
                step = READERS[packed[i]]
            else:
                raise ValueError(f"numbers packed in way {packed[i]}, which isn't known here")
            steps.append(step)
            i += step[1]
        if i != len(packed) or len(adds) != len(packed):
            raise ValueError("the lines at its start don't fit together")
        return cls(steps, adds)

    def read(self, data: Packed) -> list[int]:
        out: list[int] = []
        for step, _ in self.steps:
            out += step(data)
        return out


@dataclass(frozen=True)
class Blackbox:
    """One flight of a file."""

    path: Path
    number: int  # of the flight in the file, from 1
    told: Mapping[str, str]  # the lines at its start
    packed: bytes = field(repr=False)  # its frames

    @override
    def __str__(self) -> str:
        return f"{self.path.name}, flight {self.number}"

    def numbers(self, name: str, usual: str) -> list[int]:
        return [int(v, 0) for v in self.told.get(name, usual).split(",")]

    @cached_property
    def _read(self) -> tuple[dict[str, np.ndarray], list[tuple[float, str]], int]:
        return _frames(self)

    @property
    def columns(self) -> dict[str, np.ndarray]:
        """Every number of the main frames, as the file has it. `time` is in microseconds."""
        return self._read[0]

    @property
    def events(self) -> list[tuple[float, str]]:
        """What happened, and when, in s from the first frame."""
        return self._read[1]

    @property
    def damaged(self) -> int:
        """How many frames could not be read. Some are lost whenever the drone's memory is slow."""
        return self._read[2]

    @cached_property
    def times(self) -> np.ndarray:
        """In s from the first frame."""
        time = self.columns["time"]
        return (time - time[0]) / 1e6

    def _some(self, name: str, count: int) -> np.ndarray | None:
        names = [f"{name}[{i}]" for i in range(count)]
        if any(n not in self.columns for n in names):
            return None
        return np.stack([self.columns[n] for n in names], -1).astype(float)

    @property
    def _finer(self) -> float:
        """Newer versions can write rates ten times as fine."""
        return 10.0 if self.told.get("blackbox_high_resolution") == "1" else 1.0

    def _rates(self, name: str, count: int = 3) -> np.ndarray | None:
        """Betaflight's pitch is positive nose down and its yaw to the left. Here neither is."""
        rows = self._some(name, count)
        return None if rows is None else rows[:, :3] / self._finer * (1.0, -1.0, -1.0)

    @property
    def rates(self) -> np.ndarray:
        """How fast it turned, in degrees a second: roll right, pitch up and yaw right are +."""
        rows = self._rates("gyroADC")
        if rows is None:
            raise ValueError(f"{self} has no gyro in it")
        return rows

    @property
    def asked(self) -> np.ndarray:
        """How fast it was asked to turn, in the same way."""
        rows = self._rates("setpoint")
        if rows is None:
            raise ValueError(f"{self} doesn't say how fast the drone was asked to turn")
        return rows

    @property
    def throttle(self) -> np.ndarray:
        """0 to 1: what the motors were given of it, or in older files where the stick was."""
        if (given := self.columns.get("setpoint[3]")) is not None:
            return np.clip(given / 1000.0, 0.0, 1.0)
        if (stick := self.columns.get("rcCommand[3]")) is not None:
            return np.clip((stick - 1000.0) / 1000.0, 0.0, 1.0)
        raise ValueError(f"{self} has no throttle in it")

    @property
    def motors(self) -> np.ndarray | None:
        """What each motor was told, 0 to 1, in the simulator's order, which is Betaflight's."""
        rows = self._some("motor", 4)
        # The least of motorOutput is idle, which isn't 0: DShot's numbers for a speed begin at 48.
        high = self.numbers("motorOutput", "158,2047")[1]
        low = DSHOT_FROM if high > PWM_FULL else high / 2
        return None if rows is None else np.clip((rows - low) / (high - low), 0.0, 1.0)

    @property
    def rpm(self) -> np.ndarray | None:
        """How fast each motor ran, if the drone measured that."""
        rows = self._some("eRPM", 4)
        return None if rows is None else rows * 100.0 / (self.numbers("motor_poles", "14")[0] / 2)

    @property
    def volts(self) -> np.ndarray | None:
        rows = self.columns.get("vbatLatest")
        return None if rows is None else rows / 100.0

    @property
    def cells(self) -> int:
        """How many the battery has in a row, by its voltage."""
        volts = self.volts
        most = 0.0 if volts is None else float(np.percentile(volts, 95))
        return max(1, math.ceil(most / FULL_CELL_V))

    @property
    def amps(self) -> np.ndarray | None:
        rows = self.columns.get("amperageLatest")
        return None if rows is None else rows / 100.0

    @property
    def attitude(self) -> np.ndarray | None:
        """What the flight controller took its attitude to be: body to world, as in quat.py, with
        any heading as north. Older versions don't write it."""
        rows = self._some("imuQuaternion", 3)
        if rows is None:
            return None
        x, y, z = (rows / 0x7FFF).T
        w = np.sqrt(np.clip(1.0 - x * x - y * y - z * z, 0.0, 1.0))
        turned = np.stack((w, x, -y, -z), -1)
        return turned / np.linalg.norm(turned, axis=1, keepdims=True)


def _halved(total: int) -> int:
    return total // 2 if total >= 0 else -(-total // 2)  # to 0, as C does it


def _event(data: Packed) -> tuple[str | None, int | None]:
    """What happened, if it is worth telling, and the time it goes on at, if it paused."""
    kind = data.byte()
    if kind == SYNC_BEEP:
        data.unsigned()
    elif kind == FLIGHT_MODE:
        data.unsigned()
        data.unsigned()
    elif kind == DISARM:
        why = data.unsigned()
        return f"motors off: {WHY_DISARMED[why] if why < len(WHY_DISARMED) else why}", None
    elif kind == ADJUSTMENT:
        if data.byte() & 0x80:
            data.little(4)
        else:
            data.signed()
    elif kind == RESUME:
        data.unsigned()
        return None, data.unsigned()
    elif kind == LOG_END and data.data[data.at : data.at + len(END)] == END:
        data.at = len(data.data)
        return "end", None
    else:
        raise DamagedError("no such event")
    return None, None


def _frames(log: Blackbox) -> tuple[dict[str, np.ndarray], list[tuple[float, str]], int]:
    def listed(name: str) -> list[int]:
        return [int(v) for v in log.told.get(f"Field {name}", "").split(",") if v]

    names = log.told["Field I name"].split(",")
    kinds = {
        letter: _Kind.of(listed(f"{letter} encoding"), listed(f"{letter} predictor"))
        for letter in "IPGHS"
        if f"Field {letter} encoding" in log.told
    }
    if "time" not in names or not {"I", "P"} <= kinds.keys():
        raise ValueError(f"{log} doesn't say how it is packed")
    clock = names.index("time")
    motor = names.index("motor[0]") if "motor[0]" in names else 0
    fixed = {
        ZERO: 0,
        MINTHROTTLE: log.numbers("minthrottle", "1000")[0],
        F1500: 1500,
        VBATREF: log.numbers("vbatref", "0")[0],
        MINMOTOR: log.numbers("motorOutput", "0")[0],
    }
    data, rows, events, damaged = Packed(log.packed), [], [], 0
    before: list[int] = []
    earlier: list[int] = []
    lasting: int | None = None  # the time of the last good frame
    synced = False
    while data.at < len(data.data):
        start = data.at
        letter = chr(data.byte())
        row: list[int] = []
        told = resumed = None
        good = letter == "E" or letter in kinds
        if good:
            try:
                if letter == "E":
                    told, resumed = _event(data)
                else:
                    row = kinds[letter].read(data)
            except DamagedError:
                good = False
            whole = data.at == len(data.data) or data.data[data.at] in KINDS
            good = good and whole and data.at - start <= LONGEST_FRAME
        if not good:
            damaged += letter in "IP"
            synced, data.at = False, start + 1
            continue
        if resumed is not None:
            lasting = resumed
        if told and rows:
            events.append(((rows[-1][clock] - rows[0][clock]) / 1e6, told))
        if letter not in "IP" or (letter == "P" and not synced):
            continue
        for i, add in enumerate(kinds[letter].adds):
            if add == PREVIOUS:
                row[i] += before[i]
            elif add == AVERAGE_2:
                row[i] += _halved(before[i] + earlier[i])
            elif add == STRAIGHT_LINE:
                row[i] += 2 * before[i] - earlier[i]
            elif add == MOTOR_0:
                row[i] += row[motor]
            elif add == INCREASE:
                row[i] = before[i] + 1
            elif add in fixed:
                # A motor below its least is written as a huge number.
                row[i] = (_signed(row[i], 32) if add == MINMOTOR else row[i]) + fixed[add]
            else:
                raise ValueError(f"{log} adds in way {add}, which isn't known here")
        if lasting is not None and not 0 <= row[clock] - lasting < LONGEST_JUMP_US:
            damaged, synced = damaged + 1, False
            continue
        before, earlier = row, row if letter == "I" else before
        synced, lasting = True, row[clock]
        rows.append(row)
    if not rows:
        raise ValueError(f"{log} has no flight in it")
    table = np.array(rows, dtype=np.int64)
    return {name: table[:, i] for i, name in enumerate(names)}, events, damaged


def read(path: Path) -> list[Blackbox]:
    """The flights in a file. Their frames are only read once somebody asks for them."""
    whole, out = path.read_bytes(), []
    starts = [match.start() for match in re.finditer(re.escape(FIRST_LINE), whole)]
    for number, (start, end) in enumerate(
        zip(starts, [*starts[1:], len(whole)], strict=False), start=1
    ):
        told, at = {}, start
        while whole[at : at + 2] == b"H " and (stop := whole.find(b"\n", at, end)) > 0:
            name, _, value = whole[at + 2 : stop].decode("ascii", "replace").partition(":")
            told[name.strip()] = value.strip()
            at = stop + 1
        out.append(Blackbox(path, number, told, whole[at:end]))
    return out
