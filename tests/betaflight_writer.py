"""Packs flights as Betaflight's own writer does (blackbox.c, blackbox_encoding.c), for tests."""

from collections.abc import Sequence

import numpy as np

from air65.records import blackbox

FIELDS = [  # name, and for I and P frames what is added and how it is packed
    ("loopIteration", 0, 1, 6, 9),
    ("time", 0, 1, 2, 0),
    *((f"axisI[{i}]", 0, 0, 1, 7) for i in range(3)),
    *((f"rcCommand[{i}]", 0, 0, 1, 8) for i in range(4)),
    *((f"setpoint[{i}]", 0, 0, 1, 8) for i in range(4)),
    ("vbatLatest", 9, 3, 1, 6),
    ("amperageLatest", 0, 0, 1, 6),
    ("rssi", 0, 1, 1, 6),
    *((f"gyroADC[{i}]", 0, 0, 3, 0) for i in range(3)),
    *((f"imuQuaternion[{i}]", 0, 0, 3, 0) for i in range(3)),
    ("motor[0]", 11, 1, 3, 0),
    *((f"motor[{i}]", 5, 0, 3, 0) for i in range(1, 4)),
    *((f"eRPM[{i}]", 0, 1, 1, 0) for i in range(4)),
]
NAMES = [name for name, *_ in FIELDS]
VBATREF, LEAST = 420, 158


def unsigned(value: int) -> bytes:
    value %= 1 << 32
    out = bytearray()
    while value > 127:
        out.append(value & 0x7F | 0x80)
        value >>= 7
    return bytes([*out, value])


def signed(value: int) -> bytes:
    return unsigned(value << 1 ^ value >> 31)


def sizes(values: Sequence[int], most: Sequence[int]) -> int:
    return next(i for i, m in enumerate((*most, 0)) if not m or all(-m <= v < m for v in values))


def three(values: Sequence[int]) -> bytes:
    way, (a, b, c) = sizes(values, (2, 8, 32)), values
    if way == 0:
        return bytes([(a & 3) << 4 | (b & 3) << 2 | c & 3])
    if way == 1:
        return bytes([0x40 | a & 15, (b & 15) << 4 | c & 15])
    if way == 2:
        return bytes([0x80 | a & 63, b & 63, c & 63])
    counts = [sizes([v], (1 << 7, 1 << 15, 1 << 23)) for v in values]
    lead = 0xC0 | counts[0] | counts[1] << 2 | counts[2] << 4
    packed = (
        (v % (1 << 32)).to_bytes(4, "little")[: n + 1] for v, n in zip(values, counts, strict=True)
    )
    return bytes([lead]) + b"".join(packed)


def uneven(values: Sequence[int]) -> bytes:
    a, b, c = values
    if all(-2 <= v < 2 for v in values):
        return three(values)
    if -16 <= a < 16 and -16 <= b < 16 and -8 <= c < 8:
        return bytes([0x40 | (a & 31) << 1 | (b & 31) >> 4, (b & 15) << 4 | c & 15])
    if -128 <= a < 128 and -64 <= b < 64 and -64 <= c < 64:
        return bytes([0x80 | (a & 255) >> 2, (a & 3) << 6 | (b & 127) >> 1, (b & 1) << 7 | c & 127])
    return three(values)


def four(values: Sequence[int]) -> bytes:
    lead, nibbles = 0, []
    for i, v in enumerate(values):
        way = 0 if v == 0 else 1 + sizes([v], (8, 128))
        lead |= way << (2 * i)
        count = (0, 1, 2, 4)[way]
        nibbles += [v >> (4 * k) & 15 for k in reversed(range(count))]
    nibbles += [0] * (len(nibbles) % 2)
    return bytes([lead, *(a << 4 | b for a, b in zip(nibbles[::2], nibbles[1::2], strict=True))])


def group(values: Sequence[int]) -> bytes:
    lead = sum(1 << i for i, v in enumerate(values) if v)
    return bytes([lead]) + b"".join(signed(v) for v in values if v)


def intra(row: Sequence[int]) -> bytes:
    out = b"I"
    first = row[NAMES.index("motor[0]")]
    for value, (_, add, way, *_) in zip(row, FIELDS, strict=True):
        if way == 3:
            out += unsigned((VBATREF - value) & 0x3FFF)
        else:
            out += (unsigned if way == 1 else signed)(value - {0: 0, 5: first, 11: LEAST}[add])
    return out


def inter(row: Sequence[int], last: Sequence[int], older: Sequence[int]) -> bytes:
    out, i = b"P", 0
    change = {
        1: lambda i: row[i] - last[i],
        2: lambda i: row[i] - 2 * last[i] + older[i],
        3: lambda i: row[i] - int((last[i] + older[i]) / 2),
        6: lambda _: 0,
    }
    moved = [change[add](i) for i, (*_, add, _) in enumerate(FIELDS)]
    while i < len(FIELDS):
        way = FIELDS[i][4]
        count = {7: 3, 8: 4, 6: 3}.get(way, 1)
        packer = {0: lambda v: signed(v[0]), 6: group, 7: three, 8: four, 9: lambda _: b""}[way]
        out += packer(moved[i : i + count])
        i += count
    return out


def headers(**told: str) -> bytes:
    def line(name: str, values: Sequence[object]) -> str:
        return f"H Field {name}:{','.join(map(str, values))}\n"

    text = line("I name", NAMES)
    for k, what in enumerate(("I predictor", "I encoding", "P predictor", "P encoding"), start=1):
        text += line(what, [f[k] for f in FIELDS])
    text += "H Field S name:flightModeFlags,stateFlags\nH Field S predictor:0,0\n"
    text += "H Field S encoding:1,1\n"
    text += f"H vbatref:{VBATREF}\nH motorOutput:{LEAST},2047\nH motor_poles:12\n"
    text += "".join(f"H {name}:{value}\n" for name, value in told.items())
    return blackbox.FIRST_LINE + b"H Data version:2\n" + text.encode()


def packed(rows: np.ndarray, every: int = 32) -> list[bytes]:
    whole = rows.tolist()
    out = []
    for i, row in enumerate(whole):
        k = i % every
        out.append(intra(row) if k == 0 else inter(row, whole[i - 1], whole[max(i - 2, i - k)]))
    return out


SLOW = b"S" + unsigned(3) + unsigned(1)
OFF = b"E" + bytes([blackbox.DISARM]) + unsigned(4)
OVER = b"E\xff" + blackbox.END
