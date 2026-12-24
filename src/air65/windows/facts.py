"""What live.py tells beyond the numbers of insight.py, for as long as somebody wants to know: on
the left what the followed drone's camera sees, how its last seconds went or why drones crash, and
below how much there is to spare at each gate, or how a crash came about.

Each function draws one part. Those on the left take the height they begin at and return the one
they end at, so that any of them can be left out.
"""

import math
from collections.abc import Sequence
from dataclasses import dataclass

import numpy as np
import pyray as rl

from air65.vision.camera import HEIGHT, WIDTH

from .aboard import Shot
from .causes import CAUSES, Crash
from .crowd import AIR, FASTEST_MPS, OFF, RaceMoment
from .film import Film
from .insight import MARGIN, NAMES, percent
from .margins import Margins
from .panels import BAD, FAINT, GOOD, INK, LINE, QUIET, RAISED, Colour, Panels
from .tally import DUE, PASSED, Tally

BELIEF = (108, 236, 186, 255)  # what a drone sees and believes, as swarm.ASTRAY on the track
TOP, WIDE = 180, 280  # where the left column begins, and how wide it is
VIDEO_HIGH = WIDE * HEIGHT / WIDTH
CURVE, NEXT_CURVE = 34, 56  # how high a curve is, and how far down the next one begins
LATELY_S = 3.0  # of a drone's flight are shown while it is followed
ENOUGH_CRASHES = 20  # before the shares of the reasons are told
ROW = 33  # from one row of gates to the next
FIRST_ROW = 178  # where the first one stands, up from the bottom
BLIND = (108, 236, 186, 46)
DASH = 12.0  # of a dashed line, with the gap after it


def paragraph(
    ui: Panels, text: str, x: float, y: float, size: float, wide: float, colour: Colour
) -> float:
    """Writes in as many lines as it takes. Returns where the next one would stand."""
    line = ""
    for word in text.split():
        longer = f"{line} {word}".strip()
        if line and rl.measure_text_ex(ui.thin, longer, size, 0).x > wide:
            ui.words(line, x, y, size, colour)
            line, y = word, y + 1.3 * size
        else:
            line = longer
    ui.words(line, x, y, size, colour)
    return y + 1.3 * size


def key(ui: Panels, name: str, right: float, y: float) -> bool:
    """The key that switches something off, at the right end of its title. Whether it was
    clicked."""
    wide = ui.text_width(name, 14) + 12
    box = (right - wide, y - 16, wide, 20)
    rl.draw_rectangle_rounded(box, 0.25, 6, LINE if ui.over(*box) else RAISED)
    ui.text(name, right - wide / 2, y - 13, 14, FAINT, 0.5)
    return ui.clicked(*box)


# On the left, from the top down.


def video(
    ui: Panels, y: float, drone: int, shot: Shot | None, screen: rl.Texture, full: bool
) -> tuple[float, bool]:
    """What this drone's camera sees, with a ring round each joint that it recognised. `screen` has
    the picture, unless the graphics card is too full for one. Returns also whether its key was
    clicked."""
    ui.words(f"The camera of drone {drone + 1}", MARGIN, y + 16, 20, INK)
    clicked, y = key(ui, "V", MARGIN + WIDE, y + 16), y + 28
    ui.fill(MARGIN, y, WIDE, VIDEO_HIGH, RAISED)
    below = y + VIDEO_HIGH + 20
    if shot is None:
        words = "The graphics card is full" if full else "Drawing its picture"
        ui.words(words, MARGIN + WIDE / 2, y + VIDEO_HIGH / 2, 18, FAINT, 0.5)
        return below + 24, clicked
    source = (0, 0, screen.width, screen.height)
    rl.draw_texture_pro(screen, source, (MARGIN, y, WIDE, VIDEO_HIGH), (0, 0), 0.0, rl.WHITE)
    words = "not used: this drone is told its place"
    if shot.recognised is not None:
        spots = shot.picture.spots[shot.recognised[shot.recognised < len(shot.picture.spots)]]
        inside = ((spots > 0) & (spots < (WIDTH, HEIGHT))).all(-1)
        for across, down in (spots[inside] * WIDE / WIDTH).tolist():
            at = MARGIN + across, y + down
            rl.draw_ring(at, 7.5, 11, 0, 360, 32, (0, 0, 0, 120))
            rl.draw_ring(at, 8.2, 10.2, 0, 360, 32, BELIEF)
        found, there = len(shot.recognised), int(shot.picture.in_view.sum())
        joints = max(there, found)
        words = f"recognises {found} of {joints} joint{'s' * (joints > 1)} in view"
        words = words if joints else "no joint in view"
    ui.words(words, MARGIN, below, 17, QUIET)
    return below + 24, clicked


def reasons(ui: Panels, y: float, counts: np.ndarray, gate: int | None) -> tuple[float, bool]:
    """Why they crash, the most frequent reason first. Returns also whether its key was clicked."""
    title = "Why they crash" if gate is None else f"Crashes before gate {gate + 1}"
    ui.words(title, MARGIN, y + 16, 20, INK)
    clicked, y = key(ui, "I", MARGIN + WIDE, y + 16), y + 46
    total = int(counts.sum())
    if total < (ENOUGH_CRASHES if gate is None else 1):
        ui.words("Too few crashes to say yet", MARGIN, y, 18, FAINT)
        return y + 10, clicked
    for i in np.argsort(-counts, kind="stable"):
        ui.words(CAUSES[i], MARGIN, y, 18, QUIET)
        ui.words(percent(counts[i] / total), MARGIN + WIDE, y, 18, INK, 1.0)
        ui.fill(MARGIN, y + 8, WIDE, 4, LINE)
        ui.fill(MARGIN, y + 8, WIDE * counts[i] / total, 4, BAD)
        y += 40
    return y - 20, clicked


@dataclass(frozen=True)
class Curve:
    """Something about a drone, up to now."""

    name: str
    values: np.ndarray  # evenly spaced in time
    most: float  # that is shown
    now: str
    colour: Colour


def lately(
    film: Film[RaceMoment], drone: int, moment_s: float
) -> tuple[list[Curve], list[tuple[float, int]]]:
    """How this drone's last LATELY_S went, and which gates it flew through: by when that was, as a
    share of the time."""
    now = math.floor(film.at)
    moments = [film[i] for i in range(max(now - round(LATELY_S / moment_s), film.first), now + 1)]
    # Both are in one number, as in Moment.poses.
    speed, number = np.modf([moment.poses[drone, 0, 3] for moment in moments])
    flight, speed = number == number[-1], speed * FASTEST_MPS
    state = np.array([moment.state[drone] for moment in moments])
    race = np.array([moment.race[drone] for moment in moments])
    air, off = 100 * state[:, AIR].clip(0.0), 100 * np.linalg.norm(state[:, OFF], axis=-1)
    passed = np.nonzero((np.diff(race[:, PASSED]) > 0) & flight[1:])[0]
    shown = (
        ("Speed", speed, 8.0, f"{speed[-1]:.1f} m/s", GOOD),
        ("Nearest pipe", air, 40.0, f"{air[-1]:.0f} cm", INK),
        ("Wrong about its place", off, 15.0, f"{off[-1]:.0f} cm", BELIEF),
    )
    return [
        Curve(name, np.where(flight, values, math.nan), most, words, colour)
        for name, values, most, words, colour in shown
    ], [((i + 1) / (len(moments) - 1), int(race[i, DUE])) for i in passed.tolist()]


def curves(
    ui: Panels, y: float, lines: Sequence[Curve], gates: Sequence[tuple[float, int]]
) -> tuple[float, bool]:
    """What lately() returns. Returns also whether the key was clicked."""
    ui.words(f"Its last {LATELY_S:.0f} seconds", MARGIN, y + 16, 20, INK)
    clicked, y = key(ui, "I", MARGIN + WIDE, y + 16), y + 46
    bottom = y + NEXT_CURVE * (len(lines) - 1) + 8 + CURVE
    for share, gate in gates:
        ui.words(str(gate + 1), MARGIN + share * WIDE, bottom + 17, 14, FAINT, 0.5)
    for line in lines:
        for share, _ in gates:
            ui.fill(MARGIN + share * WIDE, y + 8, 1, CURVE, LINE)
        ui.words(line.name, MARGIN, y, 17, QUIET)
        ui.words(line.now, MARGIN + WIDE, y, 17, INK, 1.0)
        plot(ui, line.values / line.most, (MARGIN, y + 8, WIDE, CURVE), line.colour)
        y += NEXT_CURVE
    return bottom + 26, clicked


def plot(
    ui: Panels, shares: np.ndarray, box: tuple[float, float, float, float], colour: Colour
) -> None:
    """A curve of shares of the height of a box, filled below. Its beginning may be unknown."""
    left, top, wide, high = box
    ui.fill(left, top + high, wide, 1, LINE)
    x = left + wide * np.arange(len(shares)) / max(len(shares) - 1, 1)
    known = ~np.isnan(shares)
    x, y = x[known], top + high * (1 - shares[known].clip(0.0, 1.0))
    if len(x) < 2:
        return
    line = np.column_stack((x, y)).astype(np.float32)
    below = np.column_stack((x, np.full(len(x), top + high))).astype(np.float32)
    strip = np.stack((line, below), 1).reshape(-1, 2)
    points = rl.ffi.cast("Vector2 *", strip.ctypes.data)
    rl.draw_triangle_strip(points, len(strip), (*colour[:3], 58))
    points = rl.ffi.cast("Vector2 *", line.ctypes.data)
    rl.draw_spline_linear(points, len(line), 1.8, colour)


def story(ui: Panels, y: float, crash: Crash) -> tuple[float, bool]:
    """Why this drone crashed. Returns also whether the key was clicked."""
    ui.words(CAUSES[crash.why], MARGIN - 1, y + 24, 30, BAD)
    clicked = key(ui, "I", MARGIN + WIDE, y + 21)
    y = paragraph(ui, crash.story, MARGIN, y + 54, 18, WIDE, QUIET) + 10
    for value, about in (
        (f"{100 * crash.off[-1]:.0f} cm", "from where it thought it was"),
        (f"{crash.hit_mps:.1f} m/s", "when it hit"),
    ):
        wide = ui.words(value, MARGIN, y + 8, 24, INK)
        ui.words(about, MARGIN + wide + 9, y + 8, 17, FAINT)
        y += 32
    return y, clicked


# Below.


def gates(ui: Panels, tally: Tally, margins: Margins, chosen: int | None) -> int | None:
    """What insight.gates() shows, and how much there is to spare: a row for each, and a column for
    each gate. Returns which was clicked."""
    late = tally.lost_s.clip(0.0)
    close, off = 100 * margins.closest.at(0.5), 100 * margins.off.at(0.5)
    shares = tally.crashed / max(tally.crashed.sum(), 1)
    rows = (
        ("Share of the crashes", shares, 0.01, BAD, [percent(share) for share in shares]),
        ("Seconds lost to the fastest", late, 0.02, GOOD, [f"{v:.2f}" for v in late]),
        ("Closest to a pipe, cm", close, 1.0, INK, [f"{v:.0f}" for v in close]),
        ("Wrong about their place, cm", off, 1.0, BELIEF, [f"{v:.1f}" for v in off]),
    )
    first, wide = MARGIN + NAMES + 20, ui.width - 2 * MARGIN - NAMES - 20
    top, step = ui.height - FIRST_ROW, wide / tally.gates
    bar, clicked = min(0.32 * step, 26), None
    for gate in range(tally.gates):
        left = first + gate * step
        box = (left + 2, top - 28, step - 4, 3 * ROW + 56)
        if gate == chosen or ui.over(*box):
            rl.draw_rectangle_rounded(box, 0.08, 6, (30, 30, 33, 255))
        if ui.clicked(*box):
            clicked = gate
        for i, (_, values, least, colour, words) in enumerate(rows):
            base = top + i * ROW
            if math.isnan(values[gate]):  # nobody knows yet
                continue
            tall = 23 * values[gate] / max(float(np.nanmax(values)), least)
            ui.fill(left + 0.16 * step, base - tall, bar, tall, colour)
            ui.words(words[gate], left + 0.16 * step + bar + 6, base - 1, 15, QUIET)
        name = f"Gate {gate + 1}" if step > 60 else str(gate + 1)
        ink = INK if gate == chosen else QUIET
        ui.words(name, left + step / 2, top + 3 * ROW + 20, 16, ink, 0.5)
    for i, (name, _, _, colour, _) in enumerate(rows):
        ui.words(name, MARGIN, top + i * ROW - 1, 16, colour)
        ui.fill(first, top + i * ROW, wide, 1, LINE)
    return clicked


def timeline(ui: Panels, crash: Crash, at: float, end: float) -> None:
    """How a crash came about, up to the moment `at`, which goes on until `end`: what the drone had
    to steer by, and how far off its place it was."""
    first, wide = MARGIN + NAMES + 20, ui.width - 2 * MARGIN - NAMES - 20
    top, low, high = ui.height - 206, ui.height - 74, 48
    each = wide / (end - crash.begins)

    def across(moment: float) -> float:
        return first + each * (moment - crash.begins)

    crashed, base = across(crash.number), top + high
    if np.isnan(crash.used).any():
        ui.words("It is told where it is", first, base - 16, 18, FAINT)
    else:
        if crash.blind:
            begin, until = (across(crash.begins + place) for place in crash.blind)
            blind_s = (crash.blind[1] - crash.blind[0]) * crash.moment_s
            ui.fill(begin, top, until - begin, high, BLIND)
            words = f"no joint for {blind_s:.1f} s"
            ui.words(words, (begin + until) / 2, top + high / 2 + 6, 17, BELIEF, 0.5)
        most = max(float(crash.used.max()), 4.0)
        for i, used in enumerate(crash.used[:-1]):
            tall = high * used / most
            ui.fill(across(crash.begins + i) + 1, base - tall, each - 2, tall, BELIEF)
    ui.fill(first, base, wide, 1, LINE)
    ui.words("Joints it steers by", MARGIN, base - 2, 18, BELIEF)

    most = max(100 * float(crash.off.max()), 10.0)
    box = (first, low - high, crashed - first, high)
    plot(ui, 100 * crash.off / most, box, BELIEF)
    ui.words("Wrong about its place", MARGIN, low - 2, 18, BELIEF)
    ui.words(f"{100 * crash.off[-1]:.0f} cm", crashed + 8, low - 2, 18, INK)
    ui.words(f"hits {crash.hit}", crashed + 8, top + 14, 18, BAD)
    ui.fill(crashed - 0.75, top, 1.5, low - top, BAD)
    ui.fill(first, low, wide, 1, LINE)
    for tenths in range(-20, 0, 5):
        if (x := across(crash.number + tenths / 10 / crash.moment_s)) >= first:
            ui.words(f"{-tenths / 10:g} s before", x, low + 19, 15, FAINT, 0.0)
    ui.fill(across(min(at, end)) - 0.75, top - 6, 1.5, low - top + 6, INK)


# On the track.


def marks(ui: Panels, x: float, y: float, close_m: float, astray_m: float) -> bool:
    """What the marks along the routes mean. Returns whether their key was clicked."""
    clicked = key(ui, "K", x + 22, y)
    x += 32
    x += ui.words(f"closer than {100 * close_m:.0f} cm to a pipe", x, y, 17, INK) + 22
    ui.words(f"more than {100 * astray_m:.0f} cm wrong about its place", x, y, 17, BELIEF)
    return clicked


def ringed(ui: Panels, spot: tuple[float, float], words: str, colour: Colour, aside: float) -> None:
    """Words beside a place, with a line to it. `aside` is how far down they stand."""
    end = spot[0] - 70, spot[1] + aside
    rl.draw_line_ex(spot, end, 1.2, colour)
    ui.note(words, end[0] - 4, end[1] + 6, 18, colour, 1.0)


def dashes(begin: tuple[float, float], end: tuple[float, float], colour: Colour) -> None:
    """A dashed line on the picture."""
    begins, way = np.array(begin), np.subtract(end, begin)
    step = DASH / max(float(np.linalg.norm(way)), DASH)
    for share in np.arange(0.0, 1.0, step).tolist():
        a, b = begins + share * way, begins + min(share + 0.6 * step, 1.0) * way
        rl.draw_line_ex(tuple(a.tolist()), tuple(b.tolist()), 1.6, colour)
