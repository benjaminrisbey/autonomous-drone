"""The look of the Raylib window: colours, letters, and buttons that also show their key.

Sizes are for a window of 1600 by 900. Everything grows and shrinks with the window.
"""

from pathlib import Path

import pyray as rl

FONTS = (  # the first is the browser viewer's, from Windows
    "/mnt/c/Windows/Fonts/bahnschrift.ttf",
    "C:/Windows/Fonts/bahnschrift.ttf",
    "/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf",
    "/usr/share/fonts/truetype/liberation/LiberationSans-Regular.ttf",
)
FONT_SIZE = 64  # drawn smaller, so that it stays sharp
LETTERS = list(range(ord(" "), ord("z") + 1))

INK, FAINT = (239, 245, 248, 255), (165, 185, 197, 255)
DOCK, RAISED, LINE = (20, 35, 45, 255), (32, 52, 63, 255), (48, 72, 90, 255)
GOOD, BAD, SLOW = (54, 214, 190, 255), (255, 125, 110, 255), (245, 196, 81, 255)
HALL, WALL = (22, 36, 46, 255), (30, 47, 58, 255)
FLOOR, METRES = (38, 57, 69, 255), (58, 82, 96, 255)
GATE, LEG = (255, 129, 38, 255), (160, 178, 188, 255)


class Panels:
    """Call begin() before drawing panels, and end() after. In between, places and sizes are for a
    window that is `width` by `height`."""

    def __init__(self):
        self.font = self._font()
        self.measure()

    @staticmethod
    def _font() -> rl.Font:
        for path in FONTS:
            if Path(path).exists():
                letters = rl.ffi.new("int[]", LETTERS)
                pointer = rl.ffi.cast("int *", letters)
                font = rl.load_font_ex(path, FONT_SIZE, pointer, len(LETTERS))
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

    def text(self, text: str, x: float, y: float, size: float, colour=INK, align=0.0) -> float:
        """`align` is the share of the text that is left of x: 0.5 centres it. Returns its width."""
        wide = self.text_width(text, size)
        # On whole pixels of the real window, or the letters blur.
        place = [round(v * self.scale) / self.scale for v in (x - align * wide, y)]
        rl.draw_text_ex(self.font, text, place, size, 0, colour)
        return wide

    def fill(self, x: float, y: float, wide: float, high: float, colour) -> None:
        rl.draw_rectangle_rec((x, y, wide, high), colour)

    def button(self, x: float, y: float, label: str, key: str = "") -> tuple[float, bool]:
        """A button of 32 high with its key beside the label. Returns its width and whether it was
        just clicked."""
        pad, high, size = 11, 32, 17
        key_wide = self.text_width(key, 14) + 12 if key else 0
        wide = 2 * pad + self.text_width(label, size) + (key_wide + 9 if key else 0)
        over = self.over(x, y, wide, high)
        rl.draw_rectangle_rounded((x, y, wide, high), 0.22, 6, LINE if over else RAISED)
        at = x + pad
        if key:
            rl.draw_rectangle_rounded((at, y + 6, key_wide, 20), 0.25, 6, DOCK)
            self.text(key, at + key_wide / 2, y + 9, 14, FAINT, 0.5)
            at += key_wide + 9
        self.text(label, at, y + 8, size)
        return wide, self.clicked(x, y, wide, high)
