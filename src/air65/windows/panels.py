"""The look of the Raylib window: colours, letters, and buttons that also show their key.

Sizes are for a window of 1600 by 900. Everything grows and shrinks with the window.
"""

from pathlib import Path

import pyray as rl

FONTS = (  # the first is from Windows
    "/mnt/c/Windows/Fonts/bahnschrift.ttf",
    "C:/Windows/Fonts/bahnschrift.ttf",
    "/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf",
    "/usr/share/fonts/truetype/liberation/LiberationSans-Regular.ttf",
)
THIN_FONTS = (
    "/mnt/c/Windows/Fonts/segoeuil.ttf",
    "C:/Windows/Fonts/segoeuil.ttf",
    "/usr/share/fonts/truetype/dejavu/DejaVuSans-ExtraLight.ttf",
    *FONTS,
)
FONT_SIZE = 64  # drawn smaller, so that it stays sharp
THIN_SIZE = 144
LETTERS = list(range(ord(" "), ord("z") + 1))

type Colour = tuple[int, int, int, int]  # red, green, blue and how solid it is, each up to 255

INK, FAINT = (245, 245, 245, 255), (173, 173, 173, 255)
DOCK, RAISED, LINE = (0, 0, 0, 255), (28, 28, 28, 255), (56, 56, 56, 255)
GOOD, BAD, SLOW = (236, 64, 178, 255), (255, 150, 84, 255), (245, 196, 81, 255)
HALL, SHADE = (0, 0, 0, 255), (0, 0, 0, 170)
QUIET = (205, 205, 210, 255)


class Panels:
    """Call begin() before drawing panels, and end() after. In between, places and sizes are for a
    window that is `width` by `height`."""

    def __init__(self) -> None:
        self.font = self._font(FONTS, FONT_SIZE)
        self.thin = self._font(THIN_FONTS, THIN_SIZE)
        self.measure()

    @staticmethod
    def _font(paths: tuple[str, ...], size: int) -> rl.Font:
        for path in paths:
            if Path(path).exists():
                letters = rl.ffi.new("int[]", LETTERS)
                pointer = rl.ffi.cast("int *", letters)
                font = rl.load_font_ex(path, size, pointer, len(LETTERS))
                rl.gen_texture_mipmaps(font.texture)
                rl.set_texture_filter(font.texture, rl.TextureFilter.TEXTURE_FILTER_TRILINEAR)
                return font
        return rl.get_font_default()

    def measure(self) -> None:
        wide, high = rl.get_screen_width(), rl.get_screen_height()
        self.scale = max(min(wide / 1600, high / 900), 0.5)
        self.width, self.height = wide / self.scale, high / self.scale
        mouse = rl.get_mouse_position()
        self.mouse = rl.Vector2(mouse.x / self.scale, mouse.y / self.scale)

    def begin(self) -> None:
        rl.begin_mode_2d(rl.Camera2D(rl.Vector2(0, 0), rl.Vector2(0, 0), 0.0, self.scale))

    def end(self) -> None:
        rl.end_mode_2d()

    def over(self, x: float, y: float, wide: float, high: float) -> bool:
        return rl.check_collision_point_rec(self.mouse, (x, y, wide, high))

    def clicked(self, x: float, y: float, wide: float, high: float) -> bool:
        left = rl.MouseButton.MOUSE_BUTTON_LEFT
        return self.over(x, y, wide, high) and rl.is_mouse_button_pressed(left)

    def text_width(self, text: str, size: float) -> float:
        return rl.measure_text_ex(self.font, text, size, 0).x

    def text(
        self, text: str, x: float, y: float, size: float, colour: Colour = INK, align: float = 0.0
    ) -> float:
        """`align` is the share of the text that is left of x: 0.5 centres it. Returns its width."""
        wide = self.text_width(text, size)
        # On whole pixels of the real window, or the letters blur.
        place = [round(v * self.scale) / self.scale for v in (x - align * wide, y)]
        rl.draw_text_ex(self.font, text, place, size, 0, colour)
        return wide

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
        """Like text(), in thin letters with a gap between them, and y is the line they stand on.
        Returns the width."""
        wide = rl.measure_text_ex(self.thin, text, size, gap).x
        place = [round(v * self.scale) / self.scale for v in (x - align * wide, y - 0.81 * size)]
        rl.draw_text_ex(self.thin, text, place, size, gap, colour)
        return wide

    def note(
        self, text: str, x: float, y: float, size: float, colour: Colour = INK, align: float = 0.0
    ) -> None:
        """Like words(), but dark behind the letters, so that they can be read on the track."""
        wide = rl.measure_text_ex(self.thin, text, size, 0).x
        box = (x - align * wide - 5, y - 0.8 * size - 2, wide + 10, size + 5)
        rl.draw_rectangle_rounded(box, 0.3, 6, SHADE)
        self.words(text, x, y, size, colour, align)

    def fill(self, x: float, y: float, wide: float, high: float, colour: Colour) -> None:
        rl.draw_rectangle_rec((x, y, wide, high), colour)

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
        rl.draw_rectangle_rounded((x, y, wide, high), 0.22, 6, LINE if over else RAISED)
        at = x + pad
        if key:
            rl.draw_rectangle_rounded((at, y + 6, key_wide, 20), 0.25, 6, DOCK)
            self.text(key, at + key_wide / 2, y + 9, 14, FAINT, 0.5)
            at += key_wide + 9
        self.text(label, at, y + 8, size)
        return wide, self.clicked(x, y, wide, high)
