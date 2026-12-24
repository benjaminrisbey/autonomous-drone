"""What stands round the picture in the playback window: laps, sticks, battery, the track from above
and what the network gets, all as it was at one moment of a flight."""

import math
import time
from collections.abc import Callable
from typing import Any

import numpy as np
import pyray as rl

from air65.trials.best_run import FOUND, MISSED, MISTAKEN
from air65.vision.camera import HEIGHT, WIDTH

from . import sheet
from .above import Above, beside
from .again import Again
from .shaders import pointer
from .sheet import (
    BLACK,
    FAINT,
    GREEN,
    GREY,
    INK,
    LINE,
    MAGENTA,
    OFF,
    PANEL,
    QUIET,
    RED,
    WHITE,
    YELLOW,
    Sheet,
    dashes,
    of_speed,
)
from .smooth import Colour
from .take import AXES, KINDS, Laps, Picture, Take, tilt

type Area = tuple[float, float, float, float]  # left, top, width, height

TOP, EDGE, GAP = 64, 16, 12  # of the page
LEFT, RIGHT, PLAY = 368, 344, 76  # how wide the outer columns are, and how high the strip below
BANNER, TILT, BELOW, SKY = 166, 306, 312, 792
SLOW_MPS, FAST_MPS = 3.0, 8.5  # the two ends of the colours of the trail
TRAIL_S = 2.9
FULL_AIR_CM = 60.0  # of the bar
CURVES_S = 1.5  # shown before and after now
NONE, MINUS = "\u2013", "\u2212"  # a dash where there is no number
RGB = rl.PixelFormat.PIXELFORMAT_UNCOMPRESSED_R8G8B8
GOOD, FAIR, BAD, PLAIN = (GREEN, WHITE), (YELLOW, BLACK), (RED, WHITE), (OFF, INK)
NOT_KEPT = "Its pictures were not kept.", "Choose a room to have them drawn"
FAILED = "They can't be drawn in this room.", "The graphics card may be full"
PHASES = {
    "look": "Looking",
    "slow lap": "Slow lap",
    "race": "Racing",
    "landing": "Landing",
    "motors off": "Motors off",
    "take-off": "Take-off",
    "hover": "Hovering",
}
MOTORS = (("Front left", 3), ("Front right", 1), ("Rear left", 2), ("Rear right", 0))
ROTORS = ((0.085, 0.085), (0.085, -0.085), (-0.085, -0.085), (-0.085, 0.085))  # m, the front first


def seconds(value: float | None) -> str:
    return NONE if value is None else f"{value:.2f}"


def signed(value: float) -> str:
    return f"{MINUS if value < -0.5 else ''}{abs(value):.0f}"


def graded(value: float, good: float, fair: float) -> tuple[Colour, Colour]:
    """Green, yellow or red. More is better if `good` is more than `fair`."""
    if good < fair:
        value, good, fair = -value, -good, -fair
    return GOOD if value > good else FAIR if value > fair else BAD


class Board:
    """The board of one flight."""

    def __init__(self, ui: Sheet, take: Take) -> None:
        self.ui, self.take = ui, take
        self.above: Above | None = None
        self.names: list[tuple[list[int], str, float]] = []  # of gates, with how wide each is
        self.middles = np.zeros((0, 3))  # of those gates
        self.pictures = np.load(take.seen, mmap_mode="r") if take.seen else None
        self.again: Again | None = None  # draws them in another room instead
        self.on_card: np.ndarray | None = None  # the picture that the graphics card has
        self.texture = None
        if take.track:
            number = rl.rl_load_texture(rl.ffi.NULL, WIDTH, HEIGHT, RGB, 1)
            self.texture = rl.Texture(number, WIDTH, HEIGHT, 1, RGB)
            rl.set_texture_filter(self.texture, rl.TextureFilter.TEXTURE_FILTER_BILINEAR)
        every = max(len(take.speed) // 700, 1)
        self.speeds = np.column_stack((np.arange(0, len(take.speed), every), take.speed[::every]))

    def close(self) -> None:
        if self.texture:
            rl.rl_unload_texture(self.texture.id)

    def _seen(self, t: float) -> tuple[Picture | None, np.ndarray | None]:
        """What the network got last, and its pixels if they are known."""
        if self.again:
            return self.again.at(t) or (None, None)
        picture = self.take.picture(t)
        if not picture or self.pictures is None:
            return picture, None
        return picture, self.pictures[picture.number]

    # Where things are. What a bigger window has more of goes to the picture in the middle.

    @staticmethod
    def stage(ui: Sheet) -> Area:
        left, top = EDGE + LEFT + GAP, TOP + GAP
        return (
            left,
            top,
            ui.width - left - GAP - RIGHT - EDGE,
            ui.height - top - 2 * GAP - BELOW - PLAY - EDGE,
        )

    @staticmethod
    def film(ui: Sheet) -> Area:
        """Where one can jump in the flight."""
        left = EDGE + 500
        return left, ui.height - EDGE - PLAY + 10, ui.width - left - EDGE - 17, PLAY - 20

    def sky(self) -> Area:
        """Where the track is seen from above."""
        below = self.ui.height - EDGE - PLAY - GAP - BELOW
        return EDGE + 1, below + 38, SKY - 2, BELOW - 38 - (64 if self.take.track else 8)

    @staticmethod
    def in_sky(x: float, y: float) -> tuple[float, float]:
        """As `above` has it, from the corner of the sky."""
        return x - 23, y - 7

    def draw(self, t: float) -> None:
        ui, take, row = self.ui, self.take, self.take.row(t)
        left, top, wide, high = self.stage(ui)
        right, below = left + wide + GAP, top + high + GAP
        laps = take.standing(t)
        self._banner(EDGE, top, t, row, laps)
        self._tilt(right, top, row)
        rest = EDGE, top + BANNER + GAP, LEFT, high - BANNER - GAP
        power = right, top + TILT + GAP, RIGHT, high - TILT - GAP
        gets = EDGE + SKY + GAP, below, ui.width - 2 * EDGE - SKY - GAP, BELOW
        self._sky((EDGE, below, SKY, BELOW), t, row, laps)
        if take.track:
            self._laps(rest, laps)
            self._pipes(power, row)
            self._gets(gets, t, row, laps)
        else:
            self._against(rest)
            self._battery(power, row)
            self._turning(gets, t, row)

    # The strip on top.

    def head(self, x: float, t: float) -> None:
        """From x on: what the flight is, and how it stands."""
        ui, take, more = self.ui, self.take, self.take.more
        if take.kind == "blackbox":
            told = [
                ("Blackbox file", take.title),
                ("Flight in it", str(more["number"])),
                ("Flight controller", more["firmware"]),
            ]
        else:
            simulated = take.kind == "run"
            told = [("Track", take.title)]
            told.append(("Pilot", more["pilot"] + (", by camera" if simulated else "")))
            if simulated:
                told.append(("Why this run", f"Fastest clean run of {more['drones']:,}"))
            else:
                when = time.strftime("%d %b, %H:%M", time.localtime(more["written"]))
                told.append(("Flight log", when.lstrip("0")))
            best = more.get("best_s")
            told.append(("Best three laps in a row", f"{best:.2f} s" if best else NONE))
        chips = self._chips(t)
        room = ui.width - 122 - 106 * len(chips)
        ui.fill(x, 0, 1, TOP - 2, LINE)
        for name, value in told:
            wide = max(ui.wide(name, 13), ui.wide(value, 16, "Bold")) + 30
            if x + wide > room:
                break
            ui.say(name, x + 15, 12, 13, QUIET)
            ui.say(value, x + 15, 28, 16, weight="Bold")
            x += wide
            ui.fill(x, 0, 1, TOP - 2, LINE)
        for i, (name, value, (back, ink)) in enumerate(chips):
            left = room + 106 * i
            ui.fill(left, 9, 102, 44, back)
            ui.say(name, left + 10, 13, 13, ink)
            ui.say(value, left + 10, 29, 15, ink, 0.0, "Bold", True)
        source = more.get("source", KINDS[take.kind])
        ui.fill(ui.width - 112, 0, 112, TOP - 2, OFF)
        ui.say(source, ui.width - 56, 22, 14, INK, 0.5, "Bold")

    def _chips(self, t: float) -> list[tuple[str, str, tuple[Colour, Colour]]]:
        take, row = self.take, self.take.row(t)
        rows, out = take.rows, []
        volts = rows["volts"][row] if "volts" in rows else None
        if volts is not None:
            a_cell = graded(volts / take.cells, 3.3, 3.0)
            battery = [("Battery", f"{volts:.2f} V", a_cell)]
        else:
            battery = []
        if not take.track:
            if "amps" in rows:
                battery.append(("Current", f"{rows['amps'][row]:.1f} A", PLAIN))
            return [*battery, ("Throttle", f"{100 * rows['sticks'][row][3]:.0f} %", PLAIN)]
        picture, _ = self._seen(t)
        found = picture.count(FOUND) if picture else 0
        joints = f"{found} joint{'' if found == 1 else 's'}"
        out.append(("Joint finder", joints, graded(found, 2.5, 0.5)))
        off = take.astray(row)
        if off is not None:
            far = 100 * float(np.linalg.norm(off))
            out.append(("Position", f"{far:.1f} cm off", graded(far, 10, 20)))
        elif "doubt" in rows:
            far = 100 * rows["doubt"][row]
            out.append(("Unsure by", f"{far:.1f} cm", graded(far, 10, 20)))
        crashed = bool(take.more.get("crashed"))
        return [*out, *battery, ("Crashes", str(int(crashed)), BAD if crashed else GOOD)]

    # On the left.

    def _banner(self, x: float, y: float, t: float, row: int, laps: Laps) -> None:
        ui = self.ui
        state, tag, below, (back, ink) = self._state(t, row, laps)
        ui.fill(x, y, LEFT, BANNER, back)
        size = min(60.0, 60 * (LEFT - 40) / ui.wide(state.upper(), 60, "Black"))
        ui.say(state.upper(), x + 20, y + 6 + (60 - size) * 0.6, size, ink, 0.0, "Black")
        ui.frame(x + 20, y + 82, ui.wide(tag, 14, "Bold", True) + 24, 28, ink, 2)
        ui.say(tag, x + 32, y + 87, 14, ink, 0.0, "Bold", True)
        ui.say(below, x + 20, y + 126, 17, ink, 0.0, "Bold")

    def _state(self, t: float, row: int, laps: Laps) -> tuple[str, str, str, tuple[Colour, Colour]]:
        """What it is doing: in a word, which lap, a sentence, and the colours of that."""
        take, more = self.take, self.take.more
        ended = t >= take.seconds - 0.05
        said = next((words for at, words in reversed(take.events) if at <= t + 1e-9), None)
        if take.kind == "blackbox":
            begin, end = more["air"]
            flying, tag = begin <= t <= end, f"Flight {more['number']} of the file"
            state = "Ended" if ended else "Flying" if flying else "On ground"
            turning = np.linalg.norm(take.rows["rate"][row])
            words = (
                f"{said[0].upper()}{said[1:]}." if said else f"Turning at {turning:.0f}° a second."
            )
            return state, tag, words, GOOD if ended else FAIR if flying else PLAIN
        following = f"Gate {int(take.rows['gate'][row]) + 1} is next."
        many = len(take.laps)
        if take.kind == "run":
            if laps.over:
                return "Finished", f"{many} clean laps", "No pipe was touched.", GOOD
            tag = f"Lap {laps.lap} of {many}" if laps.lap else "Before lap 1"
            return (
                ("Racing", tag, following, FAIR)
                if laps.lap
                else ("Starting", tag, following, PLAIN)
            )
        tag = f"Lap {laps.lap}" if laps.lap else "Before lap 1"
        if ended:
            crashed = more["crashed"]
            words = f"It ended with: {more['ended']}."
            return "Crashed" if crashed else "Ended", tag, words, BAD if crashed else GOOD
        phase = more["phase"][row] if more["phase"] else "race"
        look = FAIR if phase in ("race", "slow lap") else PLAIN
        return PHASES.get(phase, phase.capitalize()), tag, following, look

    def _laps(self, area: Area, laps: Laps) -> None:
        ui, (x, y, wide, high) = self.ui, area
        ui.panel(*area, "Laps", "seconds")
        this = (
            "Last lap flown"
            if laps.over
            else f"This lap, lap {laps.lap}"
            if laps.lap
            else "This lap"
        )
        left, half = x + 17, (wide - 40) / 2
        for i, (name, value, back, ink) in enumerate(
            (
                (this, laps.now, YELLOW, BLACK),
                ("Last lap", laps.last, None, INK),
                ("Best lap", laps.best, None, INK),
                ("Best three in a row", laps.three, OFF, INK),
            )
        ):
            at, top = left + (half + 6) * (i % 2), y + 45 + 82 * (i // 2)
            if back:
                ui.fill(at, top, half, 76, back)
            else:
                ui.frame(at, top, half, 76, LINE)
            ui.say(name, at + 13, top + 10, 13, ink)
            ui.say(seconds(value), at + 13, top + 24, 34, ink, 0.0, "Black", True)
        records = (
            sorted(self.take.track["records"].items(), key=lambda r: r[1])[:2]
            if (self.take.track)
            else []
        )
        foot = y + high - 14 - 28 * len(records)
        for i, (name, value) in enumerate(records):
            ui.pair(f"{name}, three laps", f"{value:.2f}", left, foot + 28 * i, wide - 34, 28)
        self._bars(left, foot - 8, wide - 34, min(foot - 8 - (y + 219), 180), laps)

    def _bars(self, x: float, foot: float, wide: float, high: float, laps: Laps) -> None:
        """How long each lap took."""
        ui, all_ = self.ui, self.take.laps
        if not all_:
            ui.say("No whole lap was flown.", x, foot - 50, 14, QUIET)
            return
        most = 14  # fit side by side
        first = min(max(laps.lap - most // 2, 0), max(len(all_) - most, 0))
        shown = all_[first : first + most]
        each, least = wide / len(shown), min(all_)
        spread, tall = max(max(all_) - least, 0.05), high - 24
        for i, took in enumerate(shown):
            number = first + i + 1
            part = tall * (0.24 + 0.72 * (took - least) / spread)
            colour = YELLOW if number == laps.lap else INK if number < laps.lap else OFF
            ui.fill(x + i * each + 3, foot - 20 - part, each - 6, part, colour)
            ui.say(str(number), x + (i + 0.5) * each, foot - 17, 13, QUIET, 0.5)

    def _against(self, area: Area) -> None:
        """How far apart the drone and the simulator are."""
        ui, take, (x, y, wide, high) = self.ui, self.take, area
        ui.panel(*area, "Drone against simulator", "typical difference")
        rows = []
        for name, apart in zip(AXES, take.apart, strict=False):
            late = apart["later_ms"]
            when = (
                ""
                if late is None
                else ", in step"
                if abs(late) < 3
                else (f", {abs(late):.0f} ms {'later' if late > 0 else 'sooner'}")
            )
            rows.append((name, f"{apart['dps']:.0f}°/s{when}"))
        if not rows:
            rows.append(("It did not take off", NONE))
        for i, (name, value) in enumerate(rows):
            ui.pair(name, value, x + 17, y + 48 + 40 * i, wide - 34, 40)
        words = (
            "The simulator flies the same sticks with",
            "the drone's own settings, and starts from",
            "the drone's place every half a second.",
        )
        for i, line in enumerate(words):
            ui.say(line, x + 17, y + high - 82 + 20 * i, 14, QUIET)

    # On the right.

    def _tilt(self, x: float, y: float, row: int) -> None:
        ui, take = self.ui, self.take
        roll, pitch = tilt(take.flyers[0].attitude[row])
        said = f"{signed(roll)}° roll, {signed(pitch)}° pitch"
        ui.panel(x, y, RIGHT, TILT, "Tilt and sticks", said)
        left, right = x + 17, x + RIGHT - 17
        ui.horizon((left + 52, y + 99), 51, roll, pitch)
        rolls, pitches, yaws, throttle = take.rows["sticks"][row]
        first = right - 2 * 84 - 19
        for at, across, up, name in (
            (first, yaws, 2 * throttle - 1, "Yaw, throttle"),
            (right - 84, rolls, pitches, "Roll, pitch"),
        ):
            ui.stick(at, y + 47, 84, across, up)
            ui.say(name, at + 42, y + 138, 13, QUIET, 0.5)
        more = ", worked out" if take.kind == "blackbox" else ""
        speed, height = take.speed[row], max(-take.flyers[0].place[row, 2], 0.0)
        ui.say(f"Speed{more}", left, y + 175, 13, QUIET)
        ui.say(f"Height{more}", right, y + 175, 13, QUIET, 1.0)
        ui.big(f"{speed:.1f}", "m/s", left, y + 183)
        ui.big(f"{height:.2f}" if height < 100 else f"{height:.0f}", "m", right, y + 183, align=1.0)
        ui.meter(left, y + 254, RIGHT - 34, speed / take.fastest)
        ui.say(f"Full bar: {take.fastest:.1f} m/s, its fastest", left, y + 274, 13, QUIET)

    def _pipes(self, area: Area, row: int) -> None:
        ui, rows, (x, y, wide, high) = self.ui, self.take.rows, area
        ui.panel(*area, "Pipes and battery", f"{100 * rows['charge'][row]:.0f} % left")
        left, room = x + 17, wide - 34
        air = 100 * max(rows["air"][row], 0.0)
        ui.say("Air to the nearest pipe", left, y + 44, 13, QUIET)
        ui.big(f"{air:.0f}", "cm", left, y + 53)
        ui.meter(left, y + 122, room, air / FULL_AIR_CM)
        least = 100 * self.take.closest
        ui.fill(left + room * min(least / FULL_AIR_CM, 0.99), y + 118, 3, 22, RED)
        ui.say(f"Red mark: {least:.0f} cm, its closest in this run", left, y + 142, 13, QUIET)
        foot = y + high - 14 - 56
        ui.pair("Battery", f"{rows['volts'][row]:.2f} V", left, foot, room, 28)
        ui.pair("Throttle", f"{100 * rows['sticks'][row][3]:.0f} %", left, foot + 28, room, 28)

    def _battery(self, area: Area, row: int) -> None:
        """For a blackbox flight, which doesn't know of pipes."""
        ui, take, (x, y, wide, high) = self.ui, self.take, area
        rows, more = take.rows, take.more
        ui.panel(*area, "Battery and file")
        left, room = x + 17, wide - 34
        ui.say("Battery", left, y + 44, 13, QUIET)
        ui.big(f"{rows['volts'][row]:.2f}" if "volts" in rows else NONE, "V", left, y + 53)
        many = more["frames"] + more["damaged"]
        told = [
            ("Written", f"{more['frames'] / max(take.seconds, 0.01):,.0f} times a second"),
            ("Damaged", f"{more['damaged']} of {many}" if more["damaged"] else "none"),
            ("Tilt", "written by the drone" if more["own_attitude"] else "from its turning"),
        ]
        if take.weight:
            told.insert(0, ("Weight", f"{100 * take.weight:.0f} % of the simulator's"))
        foot = y + high - 14 - 28 * len(told)
        for i, (name, value) in enumerate(told):
            ui.pair(name, value, left, foot + 28 * i, room, 28)

    # Below on the left: the track from above.

    def _placed(self, wide: float, high: float) -> Above:
        """Worked out once, as neither the track nor the room for it changes."""
        if self.above is None:
            take, track = self.take, self.take.track
            pipes = np.array(track["pipes"]).reshape(-1, 3) if track else np.zeros((0, 3))
            flown = np.concatenate([flyer.place[::5] for flyer in take.flyers])
            self.above = Above(flown, pipes, wide - 14, high - 14)
            gates: dict[tuple[float, ...], list[int]] = {}
            for i, middle in enumerate(track["middle"] if track else []):
                gates.setdefault(tuple(round(v, 2) for v in middle), []).append(i)
            if gates:
                self.middles = np.array(list(gates))
                names = [", ".join(str(i + 1) for i in who) for who in gates.values()]
                sizes = [self.ui.wide(name, 15, "Bold") + 12 for name in names]
                self.names = list(zip(gates.values(), names, sizes, strict=True))
        return self.above

    def _sky(self, area: Area, t: float, row: int, laps: Laps) -> None:
        ui, take, (x, y, wide, high) = self.ui, self.take, area
        track = take.track
        said = f"{len(track['middle'])} gates" if track else "worked out from its tilt and motors"
        ui.panel(*area, "Bird's-eye view", said)
        left, top, room = x + 17, y + 38, wide - 34
        tall = high - 38 - (70 if track else 14)
        above = self._placed(room - 170, tall)
        shift = np.array([left + 7, top + 7])

        def at(places: Any) -> np.ndarray:
            return above.at(np.asarray(places, dtype=float).reshape(-1, 3)) + shift

        ui.inside(x + 1, top, wide - 2, tall + 6)
        self._floor(at)
        gate = int(take.rows["gate"][row]) if track else -1
        if track:
            edge = at(take.outline(gate, 1))
            ui.shape(edge[:-1], (*YELLOW[:3], 45))
            ui.lines(at(track["pipes"]).reshape(-1, 4), 4, INK)
            ui.curve(edge, 3, YELLOW)
            for spot in at(track["joints"]):
                ui.dot(tuple(spot), 5, MAGENTA)
        self._trail(at, row)
        spots = [(float(a), float(b)) for a, b in at(self.middles)]
        there = [  # a name whose gate was moved out of the view would stay at its edge
            i for i, (a, b) in enumerate(spots) if left < a < left + room and top < b < top + tall
        ]
        places = beside([spots[i] for i in there], [self.names[i][2] for i in there], top + 12)
        for i, (a, b) in zip(there, places, strict=True):
            who, name, size = self.names[i]
            chosen = gate in who
            ui.fill(a - size / 2, b - 11, size, 22, YELLOW if chosen else (*PANEL[:3], 210))
            ui.say(name, a, b - 10, 15, BLACK if chosen else INK, 0.5, "Bold")
        for i in range(len(take.flyers) - 1, -1, -1):
            self._drone(at, *take.flyers[i].at(t / take.dt), YELLOW if i else INK)
        ui.everywhere()
        self._ramp(left + room - 150, top + tall - 34)
        if track:
            self._gates((left, y + high - 14 - 52, room, 52), take.passed(t), gate, laps)

    def _floor(self, at: Callable[[Any], np.ndarray]) -> None:
        """Lines on the ground, as far apart as the pipes of a track are long, or a metre."""
        take = self.take
        if take.track:
            step, low, top = 0.6096, np.array([-5, -4]), np.array([5, 4])
        else:
            places = np.concatenate([flyer.place[:, :2] for flyer in take.flyers])
            step = max(math.ceil(float(np.ptp(places, axis=0).max()) / 12), 1)
            low, top = (
                f(edge / step).astype(int)
                for f, edge in ((np.floor, places.min(0)), (np.ceil, places.max(0)))
            )
        ends = [(n, e, 0) for n in range(low[0], top[0] + 1) for e in (low[1], top[1])]
        ends += [(n, e, 0) for e in range(low[1], top[1] + 1) for n in (low[0], top[0])]
        self.ui.lines(at(step * np.array(ends, dtype=float)).reshape(-1, 4), 1, FAINT)

    def _trail(self, at: Callable[[Any], np.ndarray], row: int) -> None:
        ui, take = self.ui, self.take
        if not take.track:  # nothing else shows where it will go
            for flyer, colour in zip(take.flyers[::-1], ((*YELLOW[:3], 90), GREY), strict=False):
                ui.curve(at(flyer.place[:: len(flyer.place) // 900 + 1]), 1.5, colour)
        first = max(row - round(TRAIL_S / take.dt), 0)
        fast = FAST_MPS if take.track else take.fastest
        slow = SLOW_MPS if take.track else 0.0
        spots = at(take.flyers[0].place[first : row + 1])
        for k in range(0, len(spots) - 1, 12):  # a piece of one colour
            share = (take.speed[first + k] - slow) / (fast - slow)
            ui.curve(spots[k : k + 13], 4, of_speed(share))

    def _drone(
        self, at: Callable[[Any], np.ndarray], here: np.ndarray, q: np.ndarray, body: Colour
    ) -> None:
        """Larger than it is, and where on the floor it is above."""
        ui = self.ui
        size = 1.0 if self.take.track else max(np.ptp(self.take.flyers[0].place) / 6, 1.0)
        shadow = here * (1, 1, 0)
        spots = at([here, shadow])
        ui.lines(dashes(spots, 2, 4), 1, body)
        round_ = np.linspace(0, 2 * math.pi, 20, endpoint=False)
        ui.shape(
            spots[1] + np.column_stack((9 * np.cos(round_), 4 * np.sin(round_))), (*INK[:3], 76)
        )
        w, v = q[0], q[1:]

        def part(ahead: Any, side: Any) -> np.ndarray:
            p = size * np.column_stack((ahead, side, np.zeros(np.shape(ahead))))
            turned = 2 * np.cross(v, p)
            return at(here + p + w * turned + np.cross(v, turned))

        hubs = np.array(ROTORS)
        ui.lines(part(*hubs[[0, 2, 1, 3]].T).reshape(-1, 4), 3, body)
        for i, (ahead, side) in enumerate(ROTORS):
            edge = part(ahead + 0.048 * np.cos(round_), side + 0.048 * np.sin(round_))
            ui.shape(edge, (*PANEL[:3], 150))
            ui.curve(np.concatenate((edge, edge[:1])), 2.4, YELLOW if i < 2 else body)

    def _ramp(self, x: float, y: float) -> None:
        ui, take = self.ui, self.take
        for i in range(50):
            ui.fill(x + 3 * i, y, 3, 8, of_speed((i + 0.5) / 50))
        slow, fast = (SLOW_MPS, FAST_MPS) if take.track else (0.0, take.fastest)
        for words, align in ((f"{slow:.0f}", 0.0), ("speed, m/s", 0.5), (f"{fast:.1f}", 1.0)):
            ui.say(words, x + 150 * align, y + 11, 13, QUIET, align)

    def _gates(self, area: Area, passed: list[float | None], gate: int, laps: Laps) -> None:
        """When each was flown through in this lap, and which is next."""
        ui, (x, y, wide, _) = self.ui, area
        each = (wide + 4) / max(len(passed), 1)
        for i, at in enumerate(passed):
            look, words = PLAIN, NONE
            if i == gate and not laps.over:
                look, words = FAIR, "next"
            elif i == 0 and laps.lap:
                look, words = GOOD, "finish" if laps.over else "start"
            elif at is not None:
                look, words = GOOD, f"{at:.2f}"
            ui.tile(x + each * i, y, each - 4, look, str(i + 1), words)

    # Below on the right: what the network gets, or how the simulator compares.

    def _gets(self, area: Area, t: float, row: int, laps: Laps) -> None:
        ui, take, (x, y, wide, _) = self.ui, self.take, area
        picture, pixels = self._seen(t)
        rows, logged = take.rows, take.kind == "log" and not self.again
        age = f"its picture is {1000 * picture.age_s:.0f} ms old" if picture else "no picture yet"
        if self.again:
            age = "drawn again in the room you chose. The flight stays as it was"
        ui.panel(*area, "What the network gets", age)
        found = picture.count(FOUND) if picture else 0
        there = found + (picture.count(MISSED) if picture else 0)
        # Which joints there were to find, only a simulator knows.
        joints = str(found) if logged else f"{found} of {there}"
        self._picture((x + 17, y + 43, 344, 258), picture, pixels, f"{joints} joints found")

        middle, top = x + 17 + 344 + 20, y + 43
        self._belief(middle, top, row)

        left = middle + 172 + 20
        room = x + wide - 17 - left
        ui.say("Next gates", left, top, 13, QUIET)
        gates, gate = len(take.track["middle"]) if take.track else 1, int(rows["gate"][row])
        each = (room + 4) / 3
        for k, words in enumerate(("next", "then", "then")):
            look = FAIR if not k and not laps.over else PLAIN
            ui.tile(left + each * k, top + 20, each - 4, look, str((gate + k) % gates + 1), words)
        mistaken = picture.count(MISTAKEN) if picture else 0
        told = [("Joints recognised", joints)]
        if logged:
            told.append(("Of them, fit the track", str(picture.fitted or 0) if picture else "0"))
        else:
            told.append(("Mistaken for a joint", str(mistaken)))
        frame_ms = 1000 * take.dt
        told.append(("Picture arrives after", f"{rows['video_frames'][row] * frame_ms:.0f} ms"))
        if "stick_frames" in rows:
            told.append(("Sticks arrive after", f"{rows['stick_frames'][row] * frame_ms:.0f} ms"))
        for i, (name, value) in enumerate(told):
            ui.pair(name, value, left, top + 84 + 28 * i, room, 28)
        key = "Yellow: found." + ("" if logged else " Dashed: missed. Red cross: mistaken.")
        ui.say(key, left, top + 92 + 28 * len(told), 13, QUIET)

    def _picture(
        self, area: Area, picture: Picture | None, pixels: np.ndarray | None, words: str
    ) -> None:
        ui, (x, y, wide, high) = self.ui, area
        ui.fill(*area, (0, 0, 0, 255))
        if pixels is not None and self.texture:
            pixels = np.ascontiguousarray(pixels)
            if self.on_card is None or pixels.ctypes.data != self.on_card.ctypes.data:
                number = self.texture.id
                rl.rl_update_texture(number, 0, 0, WIDTH, HEIGHT, RGB, pointer(pixels))
                self.on_card = pixels  # kept, so that no other can have its place in memory
            ui.picture(self.texture, *area)
        elif self.again:
            said = ("Being drawn in this room", "") if not self.again.failed else FAILED
            for i, line in enumerate(said):
                ui.say(line, x + wide / 2, y + 100 + 20 * i, 14, QUIET, 0.5)
        elif self.pictures is None:
            for i, line in enumerate(NOT_KEPT):
                ui.say(line, x + wide / 2, y + 100 + 20 * i, 14, QUIET, 0.5)
        ui.inside(*area)
        size = 8.0
        for across, down, kind in picture.marks if picture else ():
            a, b = x + across * wide / WIDTH, y + down * high / HEIGHT
            if kind == FOUND:
                ui.frame(a - size, b - size, 2 * size, 2 * size, YELLOW, 3)
            elif kind == MISSED:
                box = np.array([(-1, -1), (1, -1), (1, 1), (-1, 1), (-1, -1)]) * size + (a, b)
                ui.lines(dashes(box, 4, 4), 3, WHITE)
            else:
                cross = np.array([(-1, -1, 1, 1), (-1, 1, 1, -1)]) * 7.0 + (a, b, a, b)
                ui.lines(cross, 4, RED)
        ui.everywhere()
        ui.tag(words, x + wide, y + high - 30, 1.0)

    def _belief(self, x: float, y: float, row: int) -> None:
        """Where it thinks it is, north up. What is further off than 5.6 cm stays at the edge."""
        ui, take, size, a_cm = self.ui, self.take, 172, 86 / 6
        ui.say("Where it thinks it is", x, y, 13, QUIET)
        ui.fill(x, y + 20, size, size, sheet.GROUND)
        middle = np.array([x + size / 2, y + 20 + size / 2])
        spot = float(middle[0]), float(middle[1])
        for far in (2, 5):
            ui.ring(spot, far * a_cm - 0.5, far * a_cm + 0.5, LINE)
        ui.say("5 cm", spot[0] + 4, y + 34, 13, QUIET)
        if "was" in take.rows:
            first = max(row - 25, 0)
            off = 100 * (take.rows["believed"] - take.rows["was"])[first : row + 1]
            flat = np.hypot(off[:, 0], off[:, 1])
            shrink = np.minimum(5.6 / np.maximum(flat, 1e-6), 1.0)[:, None] * a_cm
            spots = middle + np.column_stack((off[:, 1], -off[:, 0])) * shrink
            ui.curve(spots, 3, YELLOW)
            ui.fill(spot[0] - 7, spot[1] - 1.5, 14, 3, INK)
            ui.fill(spot[0] - 1.5, spot[1] - 7, 3, 14, INK)
            here, number = spots[-1], float(np.linalg.norm(off[-1]))
            words, unit = "Cross: where it really is", "cm off"
        else:
            number = 100 * float(take.rows["doubt"][row]) if "doubt" in take.rows else 0.0
            ui.dot(spot, max(round(min(number * a_cm, 84)), 1), (*YELLOW[:3], 64))
            here, words, unit = middle, "Its own estimate, no cross", "cm unsure"
        place = float(here[0]), float(here[1])
        ui.dot(place, 8, INK)
        ui.dot(place, 6, YELLOW)
        ui.say(words, x, y + 198, 13, QUIET)
        ui.big(f"{number:.1f}", unit, x, y + 209, 34)

    def _turning(self, area: Area, t: float, row: int) -> None:
        """How fast the drone turns, and the simulated one with the same sticks, and the motors."""
        ui, take, (x, y, wide, high) = self.ui, self.take, area
        ui.panel(*area, "Turning and motors", "degrees a second, and what each motor is told")
        left, room = x + 17, 0.58 * wide
        at = left
        for words, colour in (("Drone", INK), ("Simulator, same sticks", YELLOW)):
            ui.fill(at, y + 53, 20, 3, colour)
            at += 27 + ui.say(words, at + 27, y + 45, 13, QUIET) + 20
        near, now = round(CURVES_S / take.dt), t / take.dt
        begin, end = max(row - near, 0), min(row + near + 1, len(take.speed))
        plot, far = left + 62, room - 62
        across = plot + far * ((np.arange(begin, end) - now) / near + 1) / 2
        ui.inside(plot, y + 66, far, high - 80)
        for axis in range(len(AXES)):
            middle, tall = y + 106 + 78 * axis, 34
            curves = [take.rows[name][:, axis] for name in ("sim_rate", "rate")]
            most = max(*(float(np.abs(values).max()) for values in curves), 100.0)
            ui.fill(plot, middle, far, 1, LINE)
            for values, colour, thick in zip(curves, (YELLOW, INK), (3.5, 1.8), strict=True):
                if end - begin > 1:
                    spots = np.column_stack((across, middle - tall * values[begin:end] / most))
                    ui.curve(spots, thick, colour)
        ui.fill(plot + far / 2, y + 68, 2, high - 84, RED)
        ui.everywhere()
        for axis, name in enumerate(AXES):
            most = max(float(np.abs(take.rows[k][:, axis]).max()) for k in ("sim_rate", "rate"))
            ui.say(name, left, y + 90 + 78 * axis, 15, weight="Bold")
            ui.say(f"±{max(most, 100):.0f}", left, y + 109 + 78 * axis, 13, QUIET)
        if "motors" not in take.rows:
            return
        at = left + room + 26
        bar = x + wide - 17 - at - 44
        for k, (name, motor) in enumerate(MOTORS):
            top = y + 44 + 64 * k
            ui.say(name, at, top, 14, weight="Bold")
            for j, (kind, colour) in enumerate((("motors", INK), ("sim_motors", YELLOW))):
                share = float(take.rows[kind][row, motor])
                ui.fill(at, top + 22 + 14 * j, bar, 10, OFF)
                ui.fill(at, top + 22 + 14 * j, bar * min(max(share, 0.0), 1.0), 10, colour)
            real = float(take.rows["motors"][row, motor])
            ui.say(f"{100 * real:.0f} %", x + wide - 17, top + 24, 15, INK, 1.0, "Bold", True)

    # The strip below: the speed, the laps, and yellow under the best three.

    def line(self, t: float) -> None:
        ui, take = self.ui, self.take
        x, y, wide, high = self.film(ui)
        length = max(take.seconds, 1e-6)
        ui.fill(x, y, wide, high, sheet.GROUND)
        now = take.standing(t)
        for i, at in enumerate(take.crossings):
            left = x + wide * at / length
            ui.fill(left, y, 1, high, LINE)
            if i < len(take.laps):
                chosen = i + 1 == now.lap
                weight = "Bold" if chosen else "Medium"
                words = f"Lap {i + 1}" if len(take.laps) < 15 else str(i + 1)
                ui.say(words, left + 6, y + 1, 13, INK if chosen else QUIET, 0.0, weight)
        for at, _ in take.events:
            ui.fill(x + wide * at / length - 1, y, 2, high, YELLOW)
        if best := take.more.get("best_laps"):
            begin, end = take.crossings[best[0] - 1], take.crossings[best[1]]
            ui.fill(
                x + wide * begin / length, y + high - 4, wide * (end - begin) / length, 4, YELLOW
            )

        def over(speed: Any) -> Any:
            return y + high - 6 - np.minimum(speed / take.fastest, 1.0) * (high - 24)

        rows, speeds = self.speeds.T
        spots = np.column_stack((x + wide * rows * take.dt / length, over(speeds)))
        row = take.row(t)
        here = np.array([[x + wide * t / length, over(take.speed[row])]])
        split = int(np.searchsorted(rows, row))
        for part, colour, thick in (
            (np.concatenate((here, spots[split:])), GREY, 2),
            (np.concatenate((spots[:split], here)), INK, 3),
        ):
            if len(part) > 1:
                ui.curve(part, thick, colour)
        spot = float(here[0, 0]), float(here[0, 1])
        ui.fill(spot[0] - 1, y, 2, high, INK)
        ui.dot(spot, 8, INK)
        ui.dot(spot, 6, YELLOW)
        ui.say(
            f"{t:.2f}",
            x - 14 - ui.wide(f" of {take.seconds:.1f} s", 15),
            y + 18,
            15,
            INK,
            1.0,
            "Bold",
            True,
        )
        ui.say(f" of {take.seconds:.1f} s", x - 14, y + 18, 15, QUIET, 1.0)
