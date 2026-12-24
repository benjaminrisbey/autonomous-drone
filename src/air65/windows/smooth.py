"""Letters, bars, rings and curves with clean edges, in a window of any size.

Letters and round shapes are drawn once, bigger than they are ever needed. PIXEL_FS shrinks them:
each pixel of the window averages exactly the part of the big picture that it covers. Flat edges and
the feet of the letters are put on whole pixels, where they are sharp.
"""

from functools import cache
from pathlib import Path

import numpy as np
import pyray as rl

from .shaders import COMMON, RIBBON, Numbers, Program, no_corners, pointer, put_away

LETTERS = list(range(ord(" "), ord("z") + 1))
GREYS = rl.PixelFormat.PIXELFORMAT_UNCOMPRESSED_GRAY_ALPHA
BIGGER = 4  # than in the window: the pictures of round shapes
STRETCH = 0.08  # that letters may be, or shrunk, to fill whole pixels
MOST_PIECES = 1024  # of one curve

type Spot = tuple[float, float]
type Colour = tuple[int, int, int, int]  # red, green, blue and how solid it is, each up to 255

PIXEL_VS = """#version 330
in vec3 vertexPosition;
in vec2 vertexTexCoord;
in vec4 vertexColor;
uniform mat4 mvp;
out vec2 at;
out vec4 tint;
void main() {
    at = vertexTexCoord;
    tint = vertexColor;
    gl_Position = mvp * vec4(vertexPosition, 1.0);
}
"""

PIXEL_FS = """#version 330
in vec2 at;
in vec4 tint;
uniform sampler2D texture0;
out vec4 colour;
void main() {
    vec2 right = dFdx(at) / 4.0, down = dFdy(at) / 4.0;
    vec4 sum = vec4(0.0);
    for (int i = 0; i < 16; i++) {
        vec2 aside = (float(i % 4) - 1.5) * right + (float(i / 4) - 1.5) * down;
        sum += textureLod(texture0, at + aside, 0.0);
    }
    colour = tint * sum / 16.0;
}
"""

# One instance is one piece of a curve.
CURVE_VS = (
    COMMON
    + RIBBON
    + """
uniform sampler2D pieces;  // for each: where it begins and ends in the window
uniform int count;
uniform float reach;  // how far from its middle it is drawn, in pixels

vec4 piece(int number) { return texelFetch(pieces, ivec2(0, clamp(number, 0, count - 1)), 0); }
vec4 place(vec2 at) { return mvp * vec4(at, 0.0, 1.0); }

void main() {
    vec4 before = piece(gl_InstanceID - 1), here = piece(gl_InstanceID);
    vec4 after = piece(gl_InstanceID + 1);
    bvec2 ends = bvec2(before.zw != here.xy, here.zw != after.xy);
    ribbon(place(before.xy), place(here.xy), place(here.zw), place(after.zw), ends, vec2(reach));
}
"""
)

CURVE_FS = """#version 330
in float across;
noperspective in vec2 beyond;
uniform float reach;
uniform vec4 paint;
out vec4 colour;
void main() {
    float off = reach * length(vec2(across, max(max(beyond.x, beyond.y), 0.0)));
    colour = vec4(paint.rgb, paint.a * clamp(reach - 0.5 - off, 0.0, 1.0));
}
"""


class Letters:
    """A typeface: the first of these files that is there. `size` is in pixels, and the biggest
    letters should not be drawn much bigger. `more` are letters that LETTERS lacks."""

    def __init__(self, paths: tuple[str, ...], size: int, more: str = "") -> None:
        there = [path for path in paths if Path(path).exists()]
        if there:
            wanted = LETTERS + [ord(letter) for letter in more]
            letters = rl.ffi.new("int[]", wanted)
            chosen = rl.ffi.cast("int *", letters)
            self.font = rl.load_font_ex(there[0], size, chosen, len(wanted))
            rl.set_texture_filter(self.font.texture, rl.TextureFilter.TEXTURE_FILTER_BILINEAR)
        else:
            self.font = rl.get_font_default()
        big, small = (rl.get_glyph_atlas_rec(self.font, ord(letter)).height for letter in "Hx")
        above = rl.get_glyph_info(self.font, ord("H")).offsetY
        # Of a letter of size 1: from its top to the line it stands on, and how high they are.
        self.foot = (above + big) / self.font.baseSize
        self.big, self.small = big / self.font.baseSize, small / self.font.baseSize
        self.fitted = cache(self._fitted)

    def _fitted(self, size: float, scale: float, small: bool) -> float:
        high = scale * (self.small if small else self.big)
        whole = max(round(size * high), 1) / high
        return whole if abs(whole / size - 1) < STRETCH else size

    def fit(self, text: str, size: float, scale: float) -> float:
        """The size nearest to this one at which the letters are a whole number of pixels high in
        a window this much bigger than planned."""
        return self.fitted(size, scale, any(map(str.islower, text)))

    def width(self, text: str, size: float, scale: float, gap: float = 0.0) -> float:
        return rl.measure_text_ex(self.font, text, self.fit(text, size, scale), gap).x

    def write(
        self,
        text: str,
        x: float,
        foot: float,
        size: float,
        scale: float,
        colour: Colour,
        gap: float,
    ) -> None:
        """`foot` is the line they stand on."""
        size = self.fit(text, size, scale)
        place = round(x * scale) / scale, round(foot * scale) / scale - self.foot * size
        rl.draw_text_ex(self.font, text, place, size, gap, colour)


class Shapes:
    """Call begin() before drawing any of them, or letters, and end() after. `scale` is how many
    pixels of the window belong to 1 of the sizes that are given."""

    def __init__(self) -> None:
        self.scale = 1.0
        self.program = Program(PIXEL_VS, PIXEL_FS)
        self.curves, self.mesh = Program(CURVE_VS, CURVE_FS), no_corners()
        self.pieces = Numbers(1, MOST_PIECES)
        self.rounds: dict[tuple[int, int], rl.Texture] = {}

    def begin(self) -> None:
        rl.begin_shader_mode(self.program.shader)

    @staticmethod
    def end() -> None:
        rl.end_shader_mode()

    def _whole(self, *places: float) -> list[float]:
        """The nearest places between two pixels."""
        return [round(place * self.scale) / self.scale for place in places]

    def _round(self, inner: float, outer: float) -> rl.Texture:
        """A picture with a ring between these radii in its middle, BIGGER than it is drawn."""
        key = round(BIGGER * inner * self.scale), max(round(BIGGER * outer * self.scale), 1)
        if key not in self.rounds:
            half = key[1] + BIGGER  # so that nothing is cut off
            off = np.hypot(*np.mgrid[0.5 - half : half, 0.5 - half : half])
            solid = (key[1] + 0.5 - off).clip(0, 1) * (off - key[0] + 0.5).clip(0, 1)
            pixels = np.full((2 * half, 2 * half, 2), 255, dtype=np.uint8)
            pixels[..., 1] = np.rint(255 * solid)
            number = rl.rl_load_texture(pointer(pixels), 2 * half, 2 * half, GREYS, 1)
            picture = rl.Texture(number, 2 * half, 2 * half, 1, GREYS)
            rl.set_texture_filter(picture, rl.TextureFilter.TEXTURE_FILTER_BILINEAR)
            rl.set_texture_wrap(picture, rl.TextureWrap.TEXTURE_WRAP_CLAMP)
            self.rounds[key] = picture
        return self.rounds[key]

    def ring(self, spot: Spot, inner: float, outer: float, colour: Colour) -> None:
        picture = self._round(inner, outer)
        wide = picture.width / BIGGER / self.scale
        whole = (0, 0, picture.width, picture.height)
        goal = (spot[0] - wide / 2, spot[1] - wide / 2, wide, wide)
        rl.draw_texture_pro(picture, whole, goal, (0, 0), 0.0, colour)

    def dot(self, spot: Spot, radius: float, colour: Colour) -> None:
        self.ring(spot, 0.0, radius, colour)

    def fill(self, x: float, y: float, wide: float, high: float, colour: Colour) -> None:
        """At least one pixel wide and high, unless there is nothing of it."""
        if wide <= 0 or high <= 0:
            return
        left, top, right, below = self._whole(x, y, x + wide, y + high)
        least = 1 / self.scale
        size = max(right - left, least), max(below - top, least)
        rl.draw_rectangle_rec((left, top, *size), colour)

    def box(
        self,
        x: float,
        y: float,
        wide: float,
        high: float,
        radius: float,
        colour: Colour,
        *,
        above: bool = True,
        below: bool = True,
    ) -> None:
        """Like fill(), but its corners `above` and `below` are round."""
        if wide <= 0 or high <= 0:
            return
        left, top, right, bottom = self._whole(x, y, x + wide, y + high)
        (radius,) = self._whole(min(radius, (right - left) / 2, (bottom - top) / (above + below)))
        if radius <= 0:
            self.fill(x, y, wide, high, colour)
            return
        picture = self._round(0.0, radius)
        half, corner = picture.width / 2, BIGGER * radius * self.scale
        for is_round, edge, part in ((above, top, half - corner), (below, bottom - radius, half)):
            if is_round:
                for start, column in ((left, half - corner), (right - radius, half)):
                    source, goal = (column, part, corner, corner), (start, edge, radius, radius)
                    rl.draw_texture_pro(picture, source, goal, (0, 0), 0.0, colour)
                middle = right - left - 2 * radius
                rl.draw_rectangle_rec((left + radius, edge, middle, radius), colour)
        begin, end = top + above * radius, bottom - below * radius
        rl.draw_rectangle_rec((left, begin, right - left, end - begin), colour)

    def lines(self, pieces: np.ndarray, wide: float, colour: Colour) -> None:
        """Straight pieces (n, 4), each from its first two numbers to the last two. Where one
        begins at the very place where the one before it ended, they are joined."""
        program, count = self.curves, min(len(pieces), MOST_PIECES)
        if not count:
            return
        self.pieces.write(0, pieces[:count, None])
        program.use(self.mesh)
        program.look_up(pieces=self.pieces.id)
        program.set(
            screen=(float(rl.get_render_width()), float(rl.get_render_height())),
            count=count,
            reach=max(wide * self.scale, 1.0) / 2 + 1.0,
            paint=tuple(part / 255 for part in colour),
        )
        rl.rl_draw_vertex_array_instanced(0, 6, count)
        put_away()

    def curve(self, spots: np.ndarray, wide: float, colour: Colour) -> None:
        """A line through all these places (n, 2)."""
        self.lines(np.column_stack((spots[:-1], spots[1:])), wide, colour)

    def line(self, begin: Spot, end: Spot, wide: float, colour: Colour) -> None:
        self.lines(np.array([[*begin, *end]]), wide, colour)
