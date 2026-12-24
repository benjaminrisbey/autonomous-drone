"""The numbers around the picture in the window of live.py: who gets round and how fast, which gates
cost crashes and time, and the film that can be wound back.

Each function draws one part. Where something can be clicked, it returns what was.
"""

import math
from collections.abc import Callable

import numpy as np
import pyray as rl

from air65.tracks.circuit_race import LAPS_TIMED

from .panels import BAD, CHOSEN, FAINT, GOOD, HALL, INK, LINE, QUIET, Panels
from .tally import Tally

FASTEST = (112, 200, 255, 255)  # the quickest drone
AXIS = (92, 92, 96, 255)
MARGIN = 80
COLUMN = 380  # how wide the numbers on the right are
NAMES = 190  # how wide the names on the left of the rows below are
BARS = 36
ROWS = 176  # where the rows of gates begin, up from the bottom
FILM = 38  # and the film
SOFT = 70  # how wide the edges of the picture are


def percent(share: float) -> str:
    """Never 0 or 100 unless it is all or nothing."""
    whole = 100 * share
    if 0 < whole < 1 or 99 < whole < 100:
        return f"{whole:.1f} %"
    return f"{whole:.0f} %"


def stage_area(ui: Panels, left: float = 0.0) -> tuple[float, float, float, float]:
    """Where the track is drawn, between the numbers: left, top, width, height."""
    return left, 80, ui.width - MARGIN - COLUMN - 20 - left, ui.height - ROWS - 130


def edges(ui: Panels, area: tuple[float, float, float, float]) -> None:
    """Darkens the picture outside this area, so that the numbers there can be read."""
    left, top, wide, high = area
    none, right, below = (0, 0, 0, 0), round(left + wide), round(top + high)
    if left:
        ui.fill(0, 0, round(left), ui.height, HALL)
        rl.draw_rectangle_gradient_h(round(left), 0, SOFT, round(ui.height), HALL, none)
    ui.fill(right, 0, ui.width - right, ui.height, HALL)
    ui.fill(0, below, ui.width, ui.height - below, HALL)
    rl.draw_rectangle_gradient_h(right - SOFT, 0, SOFT, round(ui.height), none, HALL)
    rl.draw_rectangle_gradient_v(0, below - SOFT, round(ui.width), SOFT, none, HALL)
    rl.draw_rectangle_gradient_v(0, 0, round(ui.width), round(top) + SOFT, HALL, none)


def finish(ui: Panels, tally: Tally) -> None:
    """How many get through a whole run."""
    left, share = ui.width - MARGIN - COLUMN, tally.finish
    if share is None:
        ui.words("not yet known", left, 186, 40, QUIET)
        ui.words(f"how many finish {LAPS_TIMED} laps", left, 214, 20, FAINT)
        return
    # Below that the last gates may not have been tried often enough to say more.
    words, size = (percent(share), 80) if share >= 0.01 else ("under 1 %", 60)
    wide = ui.words(words, left - 3, 186, size, INK)
    ui.words(f"finish {LAPS_TIMED} laps", left + wide + 14, 186, 26, QUIET)


def times(ui: Panels, tally: Tally, records: dict[str, float], early: bool) -> None:
    """How long the runs took, and the records among them."""
    left, right, base = ui.width - MARGIN - COLUMN, ui.width - MARGIN, 424
    ui.words(f"Seconds for {LAPS_TIMED} laps", left, 250, 20, QUIET)
    ui.fill(left, base, COLUMN, 1.5, AXIS)
    if not tally.runs:
        ui.words("Nobody has finished yet", left, base - 60, 20, FAINT)
        return
    low, high = _span(tally, records)
    counts = tally.run_times(low, high, BARS)
    step, most = COLUMN / BARS, max(counts.max(), 1)
    best = min(records.values(), default=0.0)
    for i, count in enumerate(counts):
        tall, until = 104 * count / most, low + (i + 1) * (high - low) / BARS
        colour = GOOD if until <= best or not records else (*GOOD[:3], 130)
        ui.bar(left + i * step + 1, base, step - 2, tall, colour)

    def at(time_s: float) -> float:
        return left + COLUMN * (time_s - low) / (high - low)

    each = max(math.ceil((high - low) / 6), 1)
    for second in range(math.ceil(low), math.floor(high) + 1, each):
        ui.words(str(second), at(second), base + 21, 18, FAINT, 0.5)
    y = 262
    for who, time_s in sorted(records.items(), key=lambda record: record[1]):
        ui.fill(at(time_s), y, 1.2, base - y, INK)
        ui.words(f"{who} {time_s:.2f}", at(time_s) + 6, y + 14, 18, INK)
        y += 22
    y = base + 50
    for who, time_s in sorted(records.items(), key=lambda record: record[1]):
        ui.words(who, left, y, 18, FAINT)
        so_far = " so far" if early else ""
        beaten = f"beaten by {percent(tally.quicker_than(time_s))} of runs{so_far}"
        ui.words(beaten, right, y, 18, QUIET, 1.0)
        y += 24


def _span(tally: Tally, records: dict[str, float]) -> tuple[float, float]:
    """The times to show, in whole and half seconds so that they rarely change."""
    slowest = max([tally.quickest_s + 2.0, 1.3 * tally.typical_s, *records.values()])
    quickest = min([tally.quickest_s, *records.values()])
    return math.floor(2 * quickest - 0.4) / 2, math.ceil(slowest)


def rows(
    ui: Panels, y: float, lines: list[tuple[str, str, tuple[int, int, int, int]]], head: str = ""
) -> None:
    """Names and values under each other in the right column."""
    left, right = ui.width - MARGIN - COLUMN, ui.width - MARGIN
    ui.fill(left, y - 34, COLUMN, 1, LINE)
    if head:
        ui.words(head, left, y, 26, INK)
        y += 30
    for name, value, colour in lines:
        ui.words(name, left, y, 20, colour if colour != INK else FAINT)
        ui.words(value, right, y, 20, colour, 1.0)
        y += 27


def gates(ui: Panels, tally: Tally, chosen: int | None) -> int | None:
    """Two rows of bars, a column for each gate."""
    crashes, lost = ui.height - ROWS + 28, ui.height - ROWS + 84
    ui.words("Share of the crashes", MARGIN, crashes - 2, 18, BAD)
    ui.words("Seconds lost to", MARGIN, lost - 20, 18, GOOD)
    ui.words("the fastest drone", MARGIN, lost - 1, 18, GOOD)
    first, wide = MARGIN + NAMES, ui.width - 2 * MARGIN - NAMES
    step = wide / tally.gates
    shares = tally.crashed / max(tally.crashed.sum(), 1)
    late = np.nan_to_num(tally.lost_s).clip(0.0)
    clicked, bar = None, min(0.4 * step, 34)
    for gate in range(tally.gates):
        left, middle = first + gate * step, first + (gate + 0.5) * step
        box = (left + 2, crashes - 76, step - 4, lost - crashes + 104)
        if gate == chosen or ui.over(*box):
            ui.box(*box, 6, CHOSEN)
        if ui.clicked(*box):
            clicked = gate
        tall = 48 * shares[gate] / max(shares.max(), 0.01)
        ui.bar(middle - bar / 2, crashes, bar, tall, BAD)
        ui.words(percent(shares[gate]), middle, crashes - tall - 6, 18, INK, 0.5)
        tall = 26 * late[gate] / max(late.max(), 0.02)
        ui.bar(middle - bar / 2, lost, bar, tall, GOOD)
        if step > 74 and math.isfinite(tally.quickest_s):
            ui.words(f"{late[gate]:.2f}", middle + bar / 2 + 5, lost - 1, 16, FAINT)
        name = f"Gate {gate + 1}" if step > 60 else str(gate + 1)
        ui.words(name, middle, lost + 20, 18, INK if gate == chosen else QUIET, 0.5)
    for y in (crashes, lost):
        ui.fill(first, y, wide, 1, LINE)
    return clicked


def film_area(ui: Panels) -> tuple[float, float, float, float]:
    """Where the film can be dragged."""
    left = MARGIN + NAMES
    return left, ui.height - FILM - 14, ui.width - MARGIN - 90 - left, 28


def film(
    ui: Panels, at: float, words: str, where: str, runs: bool, tell: Callable[[float], str]
) -> bool:
    """The film: `at` is the share of it before what is shown, `where` the words for that, and
    tell() makes words of any other share. Whether its button was clicked."""
    left, _, wide, _ = film_area(ui)
    y = ui.height - FILM
    if runs:
        ui.fill(MARGIN + 1, y - 7, 4, 14, INK)
        ui.fill(MARGIN + 9, y - 7, 4, 14, INK)
    else:
        rl.draw_triangle((MARGIN, y - 8), (MARGIN, y + 8), (MARGIN + 14, y), INK)
        corners = [[MARGIN, y - 8], [MARGIN, y + 8], [MARGIN + 14, y], [MARGIN, y - 8]]
        ui.curve(np.array(corners), 1.5, INK)  # or its edges would be jagged
    ui.words(words, MARGIN + 28, y + 6, 18, QUIET)
    ui.track(left, y - 2, wide, at, 4, GOOD)
    ui.dot((left + wide * at, y), 7, INK)
    ui.words(where, ui.width - MARGIN, y + 6, 18, GOOD if where == "live" else INK, 1.0)
    if ui.over(*film_area(ui)):
        share = min(max((ui.mouse.x - left) / wide, 0.0), 1.0)
        ui.words(tell(share), ui.mouse.x, y - 14, 18, INK, 0.5)
    return ui.clicked(MARGIN - 10, y - 16, NAMES - 10, 32)


def pointer(
    ui: Panels,
    spot: tuple[float, float],
    area: tuple[float, float, float, float],
    title: str,
    below: str,
    line_below: float = 58.0,
) -> None:
    """A ring round a place, and beside it, away from the middle of the picture, what is there."""
    x, y, wide, high = area
    middle = np.array([x + wide / 2, y + high / 2])
    way = np.asarray(spot) - middle
    way = way / max(float(np.linalg.norm(way)), 1.0)
    side = 1.0 if way[0] >= 0 else -1.0
    ring = 24.0
    end = np.asarray(spot) + np.array([side * 120.0, line_below * (1.0 if way[1] >= 0 else -1.0)])
    end[0] = min(max(end[0], x + 180), x + wide - 180)
    end[1] = min(max(end[1], y + 30), y + high - 40)
    along = end - spot
    begin = spot + ring * along / max(float(np.linalg.norm(along)), 1.0)
    ui.ring(spot, ring - 1.5, ring, BAD)
    ui.line((begin[0], begin[1]), (end[0], end[1]), 1.5, BAD)
    align = 0.0 if side > 0 else 1.0
    ui.note(title, end[0] + 8 * side, end[1] + 6, 22, BAD, align)
    ui.note(below, end[0] + 8 * side, end[1] + 30, 18, QUIET, align)
