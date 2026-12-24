"""The look of the playback window: that of the ground station and the dashboard, in their dark
colours and their typeface. Sizes are for a window of 1920 by 1080, as on those pages."""

import math
from itertools import pairwise
from pathlib import Path

import numpy as np
import pyray as rl

from .panels import Panels
from .smooth import Colour, Letters, Spot

INK, PANEL, PAGE = (242, 244, 246, 255), (24, 27, 32, 255), (13, 15, 18, 255)
GROUND, OFF, LINE = (18, 21, 25, 255), (44, 49, 57, 255), (59, 65, 74, 255)
FAINT, QUIET, GREY = (39, 43, 50, 255), (160, 168, 178, 255), (107, 115, 125, 255)
YELLOW, RED, GREEN = (247, 190, 0, 255), (207, 19, 34, 255), (14, 143, 99, 255)
BLUE, EARTH, MAGENTA = (22, 119, 210, 255), (138, 106, 69, 255), (238, 90, 171, 255)
BLACK, WHITE = (21, 24, 28, 255), (255, 255, 255, 255)
SLOWEST, MIDDLING, FASTEST = (110, 86, 12), (190, 146, 0), (255, 214, 64)  # of a trail

FONTS = Path(__file__).parent / "fonts"
MORE_LETTERS = "°±¼½é\u2013\u2212\u00d7\u2019"  # and dash, minus, times and apostrophe
EM = 1.088  # Raylib measures letters from the highest to the lowest, and a page by the em
ABOVE = 0.878  # the line, of an em


class Sheet(Panels):
    """Panels, and what the pages have: words in three weights, and boxes with a title."""

    def __init__(self) -> None:
        super().__init__(1920, 1080)
        self.weights = {
            name: Letters((str(FONTS / f"Archivo-{name}.ttf"),), size, MORE_LETTERS)
            for name, size in (("Medium", 80), ("Bold", 80), ("Black", 150))
        }

    def say(
        self,
        words: str,
        x: float,
        top: float,
        size: float = 15,
        colour: Colour = INK,
        align: float = 0.0,
        weight: str = "Medium",
        steady: bool = False,
    ) -> float:
        """`top` is where a line of 1.3 times the size begins. `align` is the share of the words
        that is left of x. `steady` gives each digit the same room, so that numbers that change
        don't tremble. Returns how wide they are."""
        letters = self.weights[weight]
        gap = -0.012 * size if size > 40 else 0.0
        wide = self.wide(words, size, weight, steady)
        x -= align * wide
        foot = top + (1.3 - EM) / 2 * size + ABOVE * size
        if not steady:
            letters.write(words, x, foot, EM * size, self.scale, colour, gap)
            return wide
        room = letters.width("0", EM * size, self.scale)
        for letter in words:
            own = letters.width(letter, EM * size, self.scale)
            aside = (room - own) / 2 if letter.isdigit() else 0.0
            letters.write(letter, x + aside, foot, EM * size, self.scale, colour, 0.0)
            x += room if letter.isdigit() else own
        return wide

    def wide(self, words: str, size: float, weight: str = "Medium", steady: bool = False) -> float:
        letters = self.weights[weight]
        if steady:
            return sum(
                letters.width("0" if letter.isdigit() else letter, EM * size, self.scale)
                for letter in words
            )
        return letters.width(words, EM * size, self.scale, -0.012 * size if size > 40 else 0.0)

    def big(
        self, number: str, unit: str, x: float, top: float, size: float = 44, align: float = 0.0
    ) -> None:
        """A number to be read from afar, with its unit."""
        small = 0.45 * size
        first, second = self.wide(number, size, "Black", True), self.wide(unit, small, "Bold")
        x -= align * (first + second + 5)
        self.say(number, x, top, size, INK, 0.0, "Black", True)
        # On the same line, though it is smaller.
        lower = (size - small) * ((1.3 - EM) / 2 + ABOVE)
        self.say(unit, x + first + 5, top + lower, small, INK, 0.0, "Bold")

    def frame(
        self, x: float, y: float, wide: float, high: float, colour: Colour, thick: float = 1.0
    ) -> None:
        """Only its edge."""
        for part in (
            (x, y, wide, thick),
            (x, y + high - thick, wide, thick),
            (x, y, thick, high),
            (x + wide - thick, y, thick, high),
        ):
            self.fill(*part, colour)

    def panel(
        self, x: float, y: float, wide: float, high: float, title: str = "", more: str = ""
    ) -> None:
        self.fill(x, y, wide, high, PANEL)
        self.frame(x, y, wide, high, LINE)
        if title:
            self.say(title, x + 17, y + 14, 16, weight="Bold")
            self.say(more, x + wide - 17, y + 15, 14, QUIET, 1.0, steady=True)

    def pair(self, name: str, value: str, x: float, y: float, wide: float, high: float) -> None:
        """What something is called and how much it is, under a faint line."""
        self.fill(x, y, wide, 1, FAINT)
        self.say(name, x, y + (high - 19) / 2, 15, QUIET)
        self.say(value, x + wide, y + (high - 19) / 2, 15, INK, 1.0, "Bold", True)

    def meter(self, x: float, y: float, wide: float, share: float) -> None:
        self.fill(x, y, wide, 14, OFF)
        self.fill(x, y, wide * min(max(share, 0.0), 1.0), 14, INK)

    def tag(self, words: str, x: float, y: float, align: float, high: float = 30) -> float:
        """Words that stand on a picture."""
        wide = self.wide(words, 14, "Bold", True) + 20
        self.fill(x - align * wide, y, wide, high, BLACK)
        self.say(words, x - align * wide + 10, y + high / 2 - 9, 14, INK, 0.0, "Bold", True)
        return wide

    def tile(
        self, x: float, y: float, wide: float, colours: tuple[Colour, Colour], top: str, below: str
    ) -> None:
        """A gate: its number, and what of it."""
        self.fill(x, y, wide, 52, colours[0])
        self.say(top, x + wide / 2, y + 5, 18, colours[1], 0.5, "Black")
        self.say(below, x + wide / 2, y + 28, 13, colours[1], 0.5, "Bold", True)

    def choices(
        self, x: float, y: float, words: list[str], chosen: int, wide: float = 0.0
    ) -> tuple[float, int | None]:
        """Buttons side by side, one of them chosen. Returns how wide they are in all and which
        was clicked."""
        sizes = [wide or self.wide(word, 14, "Bold") + 26 for word in words]
        self.fill(x, y, sum(sizes) + 2, 36, INK)
        at, clicked = x, None
        for i, (word, size) in enumerate(zip(words, sizes, strict=True)):
            over = self.over(at, y, size, 36)
            if i != chosen:
                self.fill(at + 2, y + 2, size - 2, 32, OFF if over else PANEL)
            colour = PANEL if i == chosen else INK
            self.say(word, at + 1 + size / 2, y + 9, 14, colour, 0.5, "Bold")
            if self.clicked(at, y, size, 36):
                clicked = i
            at += size
        return at - x + 2, clicked

    def shape(self, spots: np.ndarray, colour: Colour) -> None:
        """Fills a shape without dents, given by its corners (n, 2)."""
        for b, c in pairwise(spots[1:]):
            for one, two in ((b, c), (c, b)):  # Raylib only draws those that turn one way
                rl.draw_triangle(tuple(spots[0]), tuple(one), tuple(two), colour)

    def picture(self, texture: rl.Texture, x: float, y: float, wide: float, high: float) -> None:
        source = (0, 0, texture.width, texture.height)
        rl.draw_texture_pro(texture, source, (x, y, wide, high), (0, 0), 0.0, rl.WHITE)

    def inside(self, x: float, y: float, wide: float, high: float) -> None:
        """Nothing is drawn outside this, until everywhere()."""
        rl.begin_scissor_mode(*(round(self.scale * size) for size in (x, y, wide, high)))

    @staticmethod
    def everywhere() -> None:
        rl.end_scissor_mode()

    def horizon(self, spot: Spot, radius: float, roll_deg: float, pitch_deg: float) -> None:
        """Sky and earth as the drone has them, with its wings across."""
        self.dot(spot, radius, BLUE)
        line = min(max(pitch_deg, -60.0), 60.0) / 54 * radius  # how far below its middle
        half = math.acos(min(max(line / radius, -1.0), 1.0))
        round_ = np.linspace(-half, half, 40)
        x, y = radius * np.sin(round_), radius * np.cos(round_)
        c, s = math.cos(math.radians(-roll_deg)), math.sin(math.radians(-roll_deg))
        spots = np.column_stack((spot[0] + c * x - s * y, spot[1] + s * x + c * y))
        self.shape(spots, EARTH)
        ends = tuple(map(float, spots[0])), tuple(map(float, spots[-1]))
        self.line((ends[0][0], ends[0][1]), (ends[1][0], ends[1][1]), 2, WHITE)
        self.ring(spot, radius - 1, radius + 1, INK)
        for x0, wide, high in ((-0.63, 0.41, 5.0), (0.22, 0.41, 5.0), (-0.05, 0.1, 8.0)):
            left = spot[0] + x0 * radius
            self.fill(left, spot[1] - high / 2, wide * radius, high, YELLOW)

    def stick(self, x: float, y: float, size: float, across: float, up: float) -> None:
        self.fill(x + size / 2, y, 1, size, LINE)
        self.fill(x, y + size / 2, size, 1, LINE)
        self.frame(x, y, size, size, INK, 2)
        across, up = (min(max(v, -1.0), 1.0) * 0.39 * size for v in (across, up))
        self.dot((x + size / 2 + across, y + size / 2 - up), 8, MAGENTA)


def dashes(spots: np.ndarray, on: float, off: float) -> np.ndarray:
    """Pieces (n, 4) of the line through these places (k, 2), with gaps between them."""
    far = np.concatenate(([0.0], np.linalg.norm(np.diff(spots, axis=0), axis=1).cumsum()))
    begins = np.arange(0, far[-1], on + off)
    ends = np.minimum(begins + on, far[-1])
    x0, y0, x1, y1 = (np.interp(t, far, spots[:, i]) for t in (begins, ends) for i in (0, 1))
    return np.column_stack((x0, y0, x1, y1))


def of_speed(share: float) -> Colour:
    """The colour of a trail where it was flown so fast, from 0 to 1."""
    share = min(max(share, 0.0), 1.0)
    ways = np.array((SLOWEST, MIDDLING, FASTEST))
    red, green, blue = (round(np.interp(share, (0, 0.5, 1), ways[:, i])) for i in range(3))
    return red, green, blue, 255
