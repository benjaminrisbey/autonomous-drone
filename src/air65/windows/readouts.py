"""What is written around the picture in the thermal look of the race window.

Each panel is a function of its own. Those on the left take the height they begin at and return the
one they end at, so that they can stand in any order and any of them can be left out. White is what
was counted or measured. The colours of heat are only ever used for the chosen kind of heat.
"""

import math
from collections.abc import Callable, Sequence

import numpy as np
import pyray as rl

from air65.paths import LETTERS as FOLDER
from air65.tracks.circuit_race import LAPS_TIMED

from . import insight
from .causes import CAUSES, Causes
from .panels import LETTERS, Colour, Panels
from .swarm import pointer
from .tally import Tally
from .thermal import iron
from .warmth import CRASHES, Kind

WHITE, QUIET, FAINT = (255, 255, 255, 255), (188, 174, 222, 255), (255, 255, 255, 41)
SHADE, KEY, KEY_OVER = (0, 0, 0, 140), (255, 255, 255, 48), (255, 255, 255, 90)
MARGIN, WIDE = 48, 272  # of what is on the left
RIGHT_WIDE = 160
SCALE_TOP, SCALE_HIGH = 262, 372
STRIP = 96  # where the strip along the lap begins, up from the bottom
STRIP_HIGH, FILM = 22, 22
ENOUGH_CAUSES = 20  # before their shares are told
SPREAD = 62  # bars beside the scale
FINER, LARGE = 2, 30  # letters smaller than that are kept twice as big: Raylib rounds their widths
LINE, BASE = 1.3, 0.788  # of these letters: how high a line is, and where in it they stand


def percent(share: float) -> str:
    """As in the other look, but closer together."""
    return insight.percent(share).replace(" ", "")


class Pen:
    """Writes in the letters of this look. Each size is drawn for itself, so that it is sharp."""

    def __init__(self, ui: Panels) -> None:
        self.ui, self.scale = ui, ui.scale
        self.fonts: dict[tuple[bool, int], rl.Font] = {}

    def _high(self, size: float) -> float:
        """The height of a line, which is a whole number of pixels in the real window."""
        return max(round(size * LINE * self.ui.scale), 6) / self.ui.scale

    def _font(self, size: float, strong: bool) -> rl.Font:
        if self.ui.scale != self.scale:  # the window has another size now
            for font in self.fonts.values():
                rl.unload_font(font)
            self.fonts, self.scale = {}, self.ui.scale
        high = round(self._high(size) * self.scale) * (FINER if size < LARGE else 1)
        if (strong, high) not in self.fonts:
            name = FOLDER / f"IBMPlexSans-{'SemiBold' if strong else 'Regular'}.ttf"
            letters = rl.ffi.new("int[]", LETTERS)
            pointer_to = rl.ffi.cast("int *", letters)
            font = rl.load_font_ex(str(name), high, pointer_to, len(LETTERS))
            rl.set_texture_filter(font.texture, rl.TextureFilter.TEXTURE_FILTER_BILINEAR)
            self.fonts[strong, high] = font
        return self.fonts[strong, high]

    def wide(self, text: str, size: float, strong: bool = False) -> float:
        font = self._font(size, strong)
        return rl.measure_text_ex(font, text, self._high(size), 0).x

    def write(
        self,
        text: str,
        x: float,
        y: float,
        size: float,
        colour: Colour = WHITE,
        align: float = 0.0,
        strong: bool = False,
    ) -> float:
        """`y` is the line the letters stand on, and `align` the share of the text that is left of
        x. Returns its width."""
        font, wide = self._font(size, strong), self.wide(text, size, strong)
        high = self._high(size)
        # On whole pixels of the real window, or the letters blur.
        place = [round(v * self.scale) / self.scale for v in (x - align * wide, y - BASE * high)]
        rl.draw_text_ex(font, text, place, high, 0, colour)
        return wide

    def lines(
        self, text: str, x: float, y: float, size: float, wide: float, colour: Colour
    ) -> float:
        """Writes in as many lines as it takes. Returns where the next one would stand."""
        line = ""
        for word in text.split():
            longer = f"{line} {word}".strip()
            if line and self.wide(longer, size) > wide:
                self.write(line, x, y, size, colour)
                line, y = word, y + 1.32 * size
            else:
                line = longer
        self.write(line, x, y, size, colour)
        return y + 1.32 * size

    def tag(self, text: str, x: float, y: float, size: float = 19, align: float = 0.0) -> None:
        """On the picture, dark behind the letters."""
        wide = self.wide(text, size, strong=True)
        box = (x - align * wide - 9, y - size, wide + 18, 1.42 * size)
        rl.draw_rectangle_rounded(box, 0.3, 6, SHADE)
        self.write(text, x, y, size, WHITE, align, strong=True)

    def key(
        self, name: str, about: str, x: float, y: float, align: float = 0.0
    ) -> tuple[float, bool]:
        """A key and what it does. Returns how wide that is, and whether it was just clicked."""
        cap = max(self.wide(name, 14, strong=True) + 12, 21)
        wide = cap + (7 + self.wide(about, 16) if about else 0)
        x -= align * wide
        over = self.ui.over(x - 4, y - 20, wide + 8, 28)
        rl.draw_rectangle_rounded((x, y - 15.5, cap, 21), 0.35, 6, KEY_OVER if over else KEY)
        self.write(name, x + cap / 2, y, 14, WHITE, 0.5, strong=True)
        self.write(about, x + cap + 7, y, 16, WHITE if over else QUIET)
        return wide, self.ui.clicked(x - 4, y - 20, wide + 8, 28)


class Ramp:
    """A bar whose colours are heats along it."""

    def __init__(self, places: int, upright: bool = False) -> None:
        self.size = (1, places) if upright else (places, 1)
        self.upright = upright
        colours = rl.PixelFormat.PIXELFORMAT_UNCOMPRESSED_R8G8B8A8
        self.picture = rl.Texture(
            rl.rl_load_texture(rl.ffi.NULL, *self.size, colours, 1), *self.size, 1, colours
        )
        rl.set_texture_filter(self.picture, rl.TextureFilter.TEXTURE_FILTER_BILINEAR)
        rl.set_texture_wrap(self.picture, rl.TextureWrap.TEXTURE_WRAP_CLAMP)

    def heat(self, warm: np.ndarray) -> None:
        """From left to right, or from the bottom up."""
        solid = np.full((len(warm), 1), 255.0)
        colours = np.hstack((iron(warm), solid)).round().astype(np.uint8)
        colours = np.ascontiguousarray(colours[::-1] if self.upright else colours)
        rl.update_texture(self.picture, pointer(colours))

    def draw(self, x: float, y: float, wide: float, high: float) -> None:
        rl.draw_texture_pro(
            self.picture, (0, 0, *self.size), (x, y, wide, high), (0, 0), 0.0, rl.WHITE
        )


# On the left, from the top down.


def heading(pen: Pen, y: float, title: str, below: str) -> float:
    pen.write(title, MARGIN, y + 27, 30, strong=True)
    return pen.lines(below, MARGIN, y + 52, 16, WIDE, QUIET) - 16


def choices(pen: Pen, names: Sequence[str], here: int) -> int | None:
    """The tracks and their keys, in one line at the top. Returns which was clicked."""
    x, y, clicked = float(MARGIN), 38, None
    for i, name in enumerate(names):
        wide = pen.write(str(i + 1), x, y, 15, QUIET) + 6
        wide += pen.write(name, x + wide, y, 15, WHITE if i == here else QUIET, strong=i == here)
        if pen.ui.clicked(x - 6, y - 20, wide + 12, 28):
            clicked = i
        x += wide + 20
    return clicked


def finish(pen: Pen, y: float, tally: Tally) -> float:
    """How many get through a whole run, and how the runs that were begun have gone."""
    ui, share = pen.ui, tally.finish
    if share is None:
        pen.write("Not yet known", MARGIN, y + 34, 34, strong=True)
        y += 40
    else:
        # Below that the last gates may not have been tried often enough to say more.
        number = percent(share).removesuffix("%") if share >= 0.01 else "< 1"
        wide = pen.write(number, MARGIN - 4, y + 66, 88, strong=True)
        pen.write("%", MARGIN + wide + 3, y + 66, 42, strong=True)
        y += 72
    pen.write(f"finish {LAPS_TIMED} laps", MARGIN, y + 24, 20)
    done, flying, wrong = tally.attempts
    total, y = max(done + flying + wrong, 1), y + 46
    ui.fill(MARGIN, y, WIDE, 9, FAINT)
    ui.fill(MARGIN, y, WIDE * done / total, 9, WHITE)
    ui.fill(MARGIN + WIDE * done / total, y, WIDE * flying / total, 9, QUIET)
    for x, count, name, align in (
        (0, done, "finished", 0.0),
        (0.53 * WIDE, flying, "still flying", 0.5),
        (WIDE, wrong, "crashed", 1.0),
    ):
        pen.write(f"{count:,}", MARGIN + x, y + 38, 21, WHITE, align, strong=True)
        pen.write(name, MARGIN + x, y + 57, 16, QUIET, align)
    return y + 62


def times(pen: Pen, y: float, tally: Tally, replays: bool) -> tuple[float, bool]:
    """`replays` says whether the fastest run is still on the film. Returns also whether its button
    was clicked."""
    both = ((tally.typical_s, "typical"), (tally.quickest_s, "fastest"))
    for x, (time_s, name) in zip((0, WIDE / 2), both, strict=True):
        words = f"{time_s:.2f} s" if math.isfinite(time_s) else "not yet"
        pen.write(words, MARGIN + x, y + 20, 23, strong=True)
        pen.write(name, MARGIN + x, y + 40, 16, QUIET)
    return y + 45, replays and pen.key("F", "", MARGIN + WIDE, y + 18, 1.0)[1]


def reasons(pen: Pen, y: float, causes: Causes) -> float:
    """Why they crash, the most frequent reason first."""
    pen.write("Why they crash", MARGIN, y + 18, 19, strong=True)
    y += 50
    if causes.known < ENOUGH_CAUSES:
        pen.write("Too few crashes to say yet", MARGIN, y, 16, QUIET)
        return y + 5
    shares = causes.shares
    for i in np.argsort(-shares, kind="stable"):
        pen.write(CAUSES[i], MARGIN, y, 17)
        pen.write(percent(shares[i]), MARGIN + WIDE, y, 17, WHITE, 1.0, strong=True)
        pen.ui.fill(MARGIN, y + 9, WIDE, 5, FAINT)
        pen.ui.fill(MARGIN, y + 9, WIDE * shares[i], 5, WHITE)
        y += 43
    return y - 28


def table(pen: Pen, y: float, head: str, lines: Sequence[tuple[str, str]]) -> float:
    """Names and values under each other."""
    pen.write(head, MARGIN, y + 18, 19, strong=True)
    y += 47
    for name, value in lines:
        pen.write(name, MARGIN, y, 16, QUIET)
        pen.write(value, MARGIN + WIDE, y, 17, WHITE, 1.0, strong=True)
        y += 25
    return y - 20


def curve(pen: Pen, y: float, scores: Sequence[float], stage: int) -> tuple[float, int | None]:
    """How the score grew in training, a bar for each stage. Returns also which was clicked."""
    ui, high, step = pen.ui, 70, WIDE / len(scores)
    pen.write("Gates a minute, over the training", MARGIN, y + 16, 16, QUIET)
    y, clicked = y + 34, None
    for i, score in enumerate(scores):
        tall = max(high * score / max(*scores, 1e-9), 2)
        colour = WHITE if i == stage else (*QUIET[:3], 255 if i < stage else 90)
        ui.fill(MARGIN + i * step, y + high - tall, max(step - 2, 1), tall, colour)
        if ui.clicked(MARGIN + i * step, y, step, high):
            clicked = i
    pen.write(f"{60 * scores[stage]:.0f}", MARGIN + WIDE, y - 18, 17, WHITE, 1.0, strong=True)
    return y + high, clicked


# On the right.


def heat_choices(pen: Pen, kinds: Sequence[Kind], chosen: Kind) -> Kind | None:
    """What the heat can stand for. Returns what was clicked, or what comes next for the key."""
    ui, left = pen.ui, pen.ui.width - MARGIN - RIGHT_WIDE
    pen.write("Heat shows", left, 72, 17, QUIET)
    clicked = None
    if pen.key("Tab", "", ui.width - MARGIN, 72, 1.0)[1]:
        clicked = kinds[(kinds.index(chosen) + 1) % len(kinds)]
    for i, kind in enumerate(kinds):
        y, here = 104 + 31 * i, kind is chosen
        over = ui.over(left - 4, y - 22, RIGHT_WIDE, 30)
        if here:
            red, green, blue = iron(np.array([0.8]))[0].round().astype(int).tolist()
            rl.draw_circle_v((left + 5, y - 7), 5, (red, green, blue, 255))
        pen.write(kind.name, left + 20, y, 20, WHITE if here or over else QUIET, strong=here)
        if ui.clicked(left - 4, y - 22, RIGHT_WIDE, 30):
            clicked = kind
    return clicked


def scale(pen: Pen, ramp: Ramp, kind: Kind, spread: np.ndarray) -> None:
    """Which colour stands for how much, and beside it how many drones are there: `spread` is
    SPREAD shares of the most, from the coldest up."""
    right, top, high = pen.ui.width - MARGIN, SCALE_TOP, SCALE_HIGH
    left = right - 64
    ramp.draw(left, top, 26, high)
    if kind is CRASHES:
        pen.write("most", left + 34, top + 8, 17, strong=True)
        pen.write("none", left + 34, top + high + 4, 17, strong=True)
        return
    pen.write(kind.unit, left + 34, top - 16, 16, QUIET)
    pen.write(kind.about, right, top + high + 32, 16, QUIET, 1.0)
    for tick in kind.ticks:
        y = top + high * (1 - (tick - kind.cold) / (kind.hot - kind.cold))
        pen.ui.fill(left + 26, y - 0.75, 5, 1.5, WHITE)
        pen.write(f"{tick:g}", left + 34, y + 6, 17, strong=True)
    each = high / SPREAD
    colours = iron((np.arange(SPREAD) + 0.5) / SPREAD).round().astype(int).tolist()
    for i, (share, colour) in enumerate(zip(spread.tolist(), colours, strict=True)):
        y = top + high - (i + 1) * each
        pen.ui.fill(left - 6 - 84 * share, y + 0.8, 84 * share, each - 1.6, (*colour, 242))


# Below.


def keys(
    pen: Pen, choices: Sequence[tuple[str, str, Callable[[], None]]]
) -> Callable[[], None] | None:
    """Keys and what they do, at the right end above the strip. Returns what was clicked."""
    x, clicked = pen.ui.width - MARGIN, None
    for name, about, action in reversed(choices):
        wide, here = pen.key(name, about, x, pen.ui.height - STRIP - 86, 1.0)
        x -= wide + 18
        clicked = action if here else clicked
    return clicked


def lap(
    pen: Pen, ramp: Ramp, at: np.ndarray, shares: np.ndarray, chosen: int | None
) -> tuple[int | None, int | None]:
    """The lap from left to right, with each gate's share of the crashes above it. `at` is where on
    the lap each gate is, as a share. Returns the gate under the mouse, and the one just clicked."""
    ui, base = pen.ui, pen.ui.height - STRIP
    wide = ui.width - 2 * MARGIN
    title = pen.write("Along the lap", MARGIN, base - 86, 19, strong=True)
    pen.write("share of the crashes at each gate", MARGIN + title + 12, base - 86, 17, QUIET)
    ramp.draw(MARGIN, base, wide, STRIP_HIGH)
    worst = set(np.argsort(-shares, kind="stable")[:2].tolist()) if shares.any() else set()
    middles = [min(max(MARGIN + wide * share, MARGIN + 12), ui.width - MARGIN - 12) for share in at]
    apart = np.abs(ui.mouse.x - np.array(middles))
    near = ui.over(MARGIN, base - 74, wide, 74 + STRIP_HIGH + 24) and apart.min() < 40
    over = int(apart.argmin()) if near else None
    for gate, x in enumerate(middles):
        big = gate in worst or gate in (chosen, over)
        tall = 46 * shares[gate] / max(shares.max(), 1e-9)
        ui.fill(x - 4, base - 4 - tall, 8, tall, WHITE if big else (255, 255, 255, 178))
        size, colour = (17, WHITE) if big else (15, QUIET)
        pen.write(percent(shares[gate]), x, base - 11 - tall, size, colour, 0.5, strong=big)
        ui.fill(x - 1, base, 2, STRIP_HIGH, (0, 0, 0, 178))
        pen.write(str(gate + 1), x, base + STRIP_HIGH + 18, 16, colour, 0.5, strong=big)
        if gate == chosen:
            ui.fill(x - 9, base + STRIP_HIGH + 23, 18, 2, WHITE)
    left = rl.MouseButton.MOUSE_BUTTON_LEFT
    return over, over if rl.is_mouse_button_pressed(left) else None


def film_area(ui: Panels) -> tuple[float, float, float, float]:
    """Where the film can be dragged."""
    left = MARGIN + 120
    return left, ui.height - FILM - 12, ui.width - MARGIN - 90 - left, 24


def film(
    pen: Pen, at: float, words: str, where: str, runs: bool, tell: Callable[[float], str]
) -> bool:
    """The film, as in insight.film(). Whether its button was clicked."""
    ui, y = pen.ui, pen.ui.height - FILM
    left, _, wide, _ = film_area(ui)
    if runs:
        ui.fill(MARGIN, y - 6, 3.5, 12, WHITE)
        ui.fill(MARGIN + 7, y - 6, 3.5, 12, WHITE)
    else:
        rl.draw_triangle((MARGIN, y - 7), (MARGIN, y + 7), (MARGIN + 12, y), WHITE)
    pen.write(words, MARGIN + 22, y + 5.5, 16, QUIET)
    ui.fill(left, y - 1, wide, 2, FAINT)
    ui.fill(left, y - 1, wide * at, 2, WHITE)
    rl.draw_circle_v((left + wide * at, y), 5.5, WHITE)
    pen.write(where, ui.width - MARGIN, y + 5.5, 16, WHITE, 1.0, strong=where == "live")
    if ui.over(*film_area(ui)):
        share = min(max((ui.mouse.x - left) / wide, 0.0), 1.0)
        pen.tag(tell(share), ui.mouse.x, y - 14, 15, 0.5)
    return ui.clicked(MARGIN - 10, y - 14, 118, 28)


# On the picture.


def aim(spot: tuple[float, float]) -> None:
    """A cross-hair round a place."""
    x, y = spot
    for colour, thick in ((SHADE, 5.0), (WHITE, 2.4)):
        for across, down in ((1, 0), (-1, 0), (0, 1), (0, -1)):
            begin, end = (7 * across + x, 7 * down + y), (20 * across + x, 20 * down + y)
            rl.draw_line_ex(begin, end, thick, colour)
    rl.draw_ring(spot, 12, 14, 0, 360, 40, WHITE)
