"""The look of the Raylib window: colours, letters, and buttons that also show their key.

Sizes are for a window of 1600 by 900. Everything grows and shrinks with the window.
"""

import numpy as np
import pyray as rl

from .smooth import Colour, Letters, Shapes, Spot

FONTS = (  # the first is from Windows
    "/mnt/c/Windows/Fonts/bahnschrift.ttf",
    "C:/Windows/Fonts/bahnschrift.ttf",
    "/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf",
    "/usr/share/fonts/truetype/liberation/LiberationSans-Regular.ttf",
)
PLAIN_FONTS = (
    "/mnt/c/Windows/Fonts/segoeui.ttf",
    "C:/Windows/Fonts/segoeui.ttf",
    *reversed(FONTS[2:]),
)
THIN_FONTS = (
    "/mnt/c/Windows/Fonts/segoeuil.ttf",
    "C:/Windows/Fonts/segoeuil.ttf",
    "/usr/share/fonts/truetype/dejavu/DejaVuSans-ExtraLight.ttf",
    *FONTS,
)
FONT_SIZE, THIN_SIZE = 96, 160
BIG = 25  # letters from this size on are thin. Smaller ones would be hard to read

INK, FAINT = (245, 245, 245, 255), (173, 173, 173, 255)
DOCK, RAISED, LINE = (0, 0, 0, 255), (28, 28, 28, 255), (56, 56, 56, 255)
GOOD, BAD, SLOW = (236, 64, 178, 255), (255, 150, 84, 255), (245, 196, 81, 255)
HALL, SHADE = (0, 0, 0, 255), (0, 0, 0, 170)
QUIET, CHOSEN = (205, 205, 210, 255), (30, 30, 33, 255)


class Panels:
    """Call begin() before drawing panels, and end() after. In between, places and sizes are for a
    window that is `width` by `height`: at least as big as is given here."""

    def __init__(self, wide: float = 1600, high: float = 900) -> None:
        self.least = wide, high
        self.font = Letters(FONTS, FONT_SIZE)
        self.plain, self.thin = Letters(PLAIN_FONTS, FONT_SIZE), Letters(THIN_FONTS, THIN_SIZE)
        self.shapes = Shapes()
        self.measure()

    def measure(self) -> None:
        wide, high = rl.get_screen_width(), rl.get_screen_height()
        self.scale = self.shapes.scale = max(min(wide / self.least[0], high / self.least[1]), 0.4)
        self.width, self.height = wide / self.scale, high / self.scale
        mouse = rl.get_mouse_position()
        self.mouse = rl.Vector2(mouse.x / self.scale, mouse.y / self.scale)

    def begin(self) -> None:
        rl.begin_mode_2d(rl.Camera2D(rl.Vector2(0, 0), rl.Vector2(0, 0), 0.0, self.scale))
        self.shapes.begin()

    def end(self) -> None:
        self.shapes.end()
        rl.end_mode_2d()

    def over(self, x: float, y: float, wide: float, high: float) -> bool:
        return rl.check_collision_point_rec(self.mouse, (x, y, wide, high))

    def clicked(self, x: float, y: float, wide: float, high: float) -> bool:
        left = rl.MouseButton.MOUSE_BUTTON_LEFT
        return self.over(x, y, wide, high) and rl.is_mouse_button_pressed(left)

    def text_width(self, text: str, size: float) -> float:
        return self.font.width(text, size, self.scale)

    def text(
        self, text: str, x: float, y: float, size: float, colour: Colour = INK, align: float = 0.0
    ) -> float:
        """`align` is the share of the text that is left of x: 0.5 centres it. Returns its width."""
        wide = self.text_width(text, size)
        foot = y + self.font.foot * size
        self.font.write(text, x - align * wide, foot, size, self.scale, colour, 0.0)
        return wide

    def words_width(self, text: str, size: float, gap: float = 0.0) -> float:
        letters = self.thin if size >= BIG else self.plain
        return letters.width(text, size, self.scale, gap)

    def words(
        self,
        text: str,
        x: float,
        y: float,
        size: float,
        colour: Colour = INK,
        align: float = 0.0,
        gap: float = 0.0,
    ) -> float:
        """Like text(), in another typeface with a gap between the letters, and y is the line they
        stand on. Returns the width."""
        wide = self.words_width(text, size, gap)
        letters = self.thin if size >= BIG else self.plain
        letters.write(text, x - align * wide, y, size, self.scale, colour, gap)
        return wide

    def note(
        self, text: str, x: float, y: float, size: float, colour: Colour = INK, align: float = 0.0
    ) -> None:
        """Like words(), but dark behind the letters, so that they can be read on the track."""
        wide = self.words_width(text, size)
        self.box(x - align * wide - 6, y - 0.8 * size - 2, wide + 12, size + 5, 4, SHADE)
        self.words(text, x, y, size, colour, align)

    def fill(self, x: float, y: float, wide: float, high: float, colour: Colour) -> None:
        self.shapes.fill(x, y, wide, high, colour)

    def box(
        self, x: float, y: float, wide: float, high: float, radius: float, colour: Colour
    ) -> None:
        """Like fill(), but with round corners."""
        self.shapes.box(x, y, wide, high, radius, colour)

    def bar(self, x: float, foot: float, wide: float, tall: float, colour: Colour) -> None:
        """A bar of a chart, round at its end. It hangs down if it is less than 0 tall."""
        self.shapes.box(
            x, foot - max(tall, 0.0), wide, abs(tall), 3, colour, above=tall > 0, below=tall < 0
        )

    def track(
        self, x: float, y: float, wide: float, share: float, high: float, colour: Colour
    ) -> None:
        """A bar that lies on its side, round at both ends and full up to this share."""
        self.box(x, y, wide, high, high / 2, LINE)
        if share > 0:
            self.box(x, y, max(share * wide, high), high, high / 2, colour)

    def ring(self, spot: Spot, inner: float, outer: float, colour: Colour) -> None:
        self.shapes.ring(spot, inner, outer, colour)

    def dot(self, spot: Spot, radius: float, colour: Colour) -> None:
        self.shapes.dot(spot, radius, colour)

    def line(self, begin: Spot, end: Spot, wide: float, colour: Colour) -> None:
        self.shapes.line(begin, end, wide, colour)

    def curve(self, spots: np.ndarray, wide: float, colour: Colour) -> None:
        """A line through all these places (n, 2)."""
        self.shapes.curve(spots, wide, colour)

    def lines(self, pieces: np.ndarray, wide: float, colour: Colour) -> None:
        """Many lines (n, 4), each from the place of its first two numbers to that of the others."""
        self.shapes.lines(pieces, wide, colour)

    def button(
        self, x: float, y: float, label: str, key: str = "", align: float = 0.0
    ) -> tuple[float, bool]:
        """A button of 32 high with its key beside the label. Returns its width and whether it was
        just clicked."""
        pad, high, size = 11, 32, 17
        key_wide = self.text_width(key, 14) + 12 if key else 0
        wide = 2 * pad + self.text_width(label, size) + (key_wide + 9 if key else 0)
        x -= align * wide
        over = self.over(x, y, wide, high)
        self.box(x, y, wide, high, 5, LINE if over else RAISED)
        at = x + pad
        if key:
            self.box(at, y + 6, key_wide, 20, 4, DOCK)
            self.text(key, at + key_wide / 2, y + 9, 14, FAINT, 0.5)
            at += key_wide + 9
        self.text(label, at, y + 8, size)
        return wide, self.clicked(x, y, wide, high)
