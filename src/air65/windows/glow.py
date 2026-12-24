"""Lines of light on black, for the Raylib window.

Everything that shines is added up in a picture that can hold far more than white. At the end that
is squeezed into what a screen can show, with a soft glow around the bright parts. So a thousand
routes on top of each other turn pale instead of flat, and a single one can still be seen.
"""

import math
from collections.abc import Sequence

import numpy as np
import pyray as rl

# pyray has these four too, but its list of names puts them in classes that aren't there.
from raylib import (
    RL_ATTACHMENT_COLOR_CHANNEL0,
    RL_ATTACHMENT_DEPTH,
    RL_ATTACHMENT_RENDERBUFFER,
    RL_ATTACHMENT_TEXTURE2D,
)

from .swarm import COMMON, STRIP, STRIP_FS, Numbers, Program, no_corners

MAX_LINES = 512
HALF_FLOATS = rl.PixelFormat.PIXELFORMAT_UNCOMPRESSED_R16G16B16A16
DEPTHS = 19  # the format that Raylib's own LoadRenderTexture() gives a picture's depths
SMALLER = 4  # the glow is worked out in a picture this many times smaller
FLOOR_LIGHT = 0.12  # of the lines on the floor

# One instance is one line. It takes its ends, brightness and colour from a picture of numbers.
LINE_VS = (
    COMMON
    + STRIP
    + """
uniform sampler2D lines;  // for each line: one end and its brightness, the other end
uniform vec3 colour;
uniform float longer;
out vec4 tint;

void main() {
    vec4 a = texelFetch(lines, ivec2(0, gl_InstanceID), 0);
    vec4 b = texelFetch(lines, ivec2(1, gl_InstanceID), 0);
    tint = vec4(colour, a.w);
    strip(a.xyz, b.xyz, 0.008, 1.5, longer);
}
"""
)

SCREEN_VS = """#version 330
in vec3 vertexPosition;
in vec2 vertexTexCoord;
uniform mat4 mvp;
out vec2 at;
void main() { at = vertexTexCoord; gl_Position = mvp * vec4(vertexPosition, 1.0); }
"""

# Blurs one way. Doing it once each way blurs all round.
BLUR_FS = """#version 330
in vec2 at;
uniform sampler2D texture0;
uniform vec2 step;
out vec4 colour;
void main() {
    vec3 sum = vec3(0.0);
    float all = 0.0;
    for (int i = -12; i <= 12; i++) {
        float share = exp(-float(i * i) / 30.0);
        vec3 light = texture(texture0, at + float(i) * step).rgb;
        sum += share * min(light, 6.0);
        all += share;
    }
    colour = vec4(sum / all, 1.0);
}
"""

FINISH_FS = """#version 330
in vec2 at;
uniform sampler2D texture0, glow;
out vec4 colour;
void main() {
    vec3 light = texture(texture0, at).rgb + 0.07 * texture(glow, at).rgb;
    float most = max(max(light.r, light.g), max(light.b, 1e-5));
    light *= log(1.0 + most) / most;  // keeps the hue
    // A little noise, or the faint glow shows as bands.
    float noise = fract(sin(dot(gl_FragCoord.xy, vec2(12.9898, 78.233))) * 43758.5453) - 0.5;
    colour = vec4(1.0 - exp(-1.25 * light) + noise / 255.0, 1.0);
}
"""


class Canvas:
    """A picture to draw on whose colours have no upper limit."""

    def __init__(self, width: int, height: int) -> None:
        self.width, self.height = width, height
        self.id = rl.rl_load_framebuffer()
        colour = rl.rl_load_texture(rl.ffi.NULL, width, height, HALF_FLOATS, 1)
        depth = rl.rl_load_texture_depth(width, height, True)
        for picture, part, kind in (
            (colour, RL_ATTACHMENT_COLOR_CHANNEL0, RL_ATTACHMENT_TEXTURE2D),
            (depth, RL_ATTACHMENT_DEPTH, RL_ATTACHMENT_RENDERBUFFER),
        ):
            rl.rl_framebuffer_attach(self.id, picture, part, kind, 0)
        if not rl.rl_framebuffer_complete(self.id):
            raise RuntimeError("the graphics card refused a picture of floats")
        self.texture = rl.Texture(colour, width, height, 1, HALF_FLOATS)
        depths = rl.Texture(depth, width, height, 1, DEPTHS)
        self.target = rl.RenderTexture(self.id, self.texture, depths)
        rl.set_texture_filter(self.texture, rl.TextureFilter.TEXTURE_FILTER_BILINEAR)
        rl.set_texture_wrap(self.texture, rl.TextureWrap.TEXTURE_WRAP_CLAMP)

    def begin(self) -> None:
        rl.begin_texture_mode(self.target)
        rl.clear_background(rl.BLANK)

    def end(self) -> None:
        rl.end_texture_mode()

    def draw(self, width: float, height: float) -> None:
        """Stretched over a whole picture of this size. Drawn pictures are upside down."""
        source = (0, 0, self.width, -self.height)
        rl.draw_texture_pro(self.texture, source, (0, 0, width, height), (0, 0), 0.0, rl.WHITE)

    def close(self) -> None:
        rl.unload_render_texture(self.target)


class Glow:
    """Call begin() before drawing what shines and end() after it, then show()."""

    def __init__(self) -> None:
        self.canvases: list[Canvas] = []
        self.blur, self.finish = Program(SCREEN_VS, BLUR_FS), Program(SCREEN_VS, FINISH_FS)

    def begin(self) -> None:
        width, height = max(rl.get_render_width(), 64), max(rl.get_render_height(), 64)
        if not self.canvases or (self.canvases[0].width, self.canvases[0].height) != (
            width,
            height,
        ):
            for canvas in self.canvases:
                canvas.close()
            small = width // SMALLER, height // SMALLER
            self.canvases = [Canvas(width, height), Canvas(*small), Canvas(*small)]
        self.canvases[0].begin()

    def end(self) -> None:
        full, one, other = self.canvases
        full.end()
        for source, goal, step in (
            (full, one, (1.0 / one.width, 0.0)),
            (one, other, (0.0, 1.0 / one.height)),
        ):
            goal.begin()
            rl.begin_shader_mode(self.blur.shader)
            self.blur.set(step=step)
            source.draw(goal.width, goal.height)
            rl.end_shader_mode()
            goal.end()

    def show(self) -> None:
        """Puts the finished picture in the window."""
        full, _, glow = self.canvases
        shader = self.finish.shader
        rl.begin_shader_mode(shader)
        place = rl.get_shader_location(shader, "glow")
        rl.set_shader_value_texture(shader, place, glow.texture)
        full.draw(rl.get_screen_width(), rl.get_screen_height())
        rl.end_shader_mode()


class Lines:
    """Glowing lines that stay where they are."""

    def __init__(self, most: int = MAX_LINES) -> None:
        self.program, self.mesh = Program(LINE_VS, STRIP_FS), no_corners()
        self.numbers, self.count, self.most = Numbers(2, most), 0, most

    def place(self, lines: np.ndarray) -> None:
        """Lines are (n, 2, 4): both ends in the simulator's axes, each with the brightness."""
        if len(lines) > self.most:
            raise ValueError(f"{len(lines)} lines, and there is only room for {self.most}")
        self.count = len(lines)
        if self.count:
            self.numbers.write(0, lines)

    def draw(self, colour: tuple[float, float, float], joined: bool = False) -> None:
        """Call between begin_mode_3d and end_mode_3d. `joined` is for many short lines that make
        one long one: their ends don't stick out then."""
        with self.program.adding_light(self.mesh):
            self.program.look_up(lines=self.numbers.id)
            self.program.set(colour=colour, longer=0.0 if joined else 0.4)
            rl.rl_draw_vertex_array_instanced(0, 6, self.count)


def route_lines(places: np.ndarray, light: np.ndarray) -> np.ndarray:
    """The way through these places (k, 3), as bright at each as `light` (k,) says, for Lines."""
    ends = np.column_stack((places, light)).astype(np.float32)
    return np.stack((ends[:-1], ends[1:]), 1)


def pipe_lines(pipes: np.ndarray, joints: np.ndarray) -> np.ndarray:
    """Pipes (p, 2, 3) for Lines, with a bright spot at each joint (j, 3)."""
    half = np.array([0.0, 0.0, 0.02])
    ends = np.concatenate((pipes, np.stack((joints - half, joints + half), 1)))
    bright = np.concatenate((np.full(len(pipes), 2.0), np.full(len(joints), 6.0)))
    light = np.broadcast_to(bright[:, None, None], (len(ends), 2, 1))
    return np.concatenate((ends, light), -1).astype(np.float32)


def floor_lines(length_m: float, width_m: float) -> np.ndarray:
    """Squares of a metre that cover the floor of a room, for Lines."""
    north, east = (math.ceil(size / 2) for size in (length_m, width_m))
    corners = np.meshgrid(np.arange(-north, north + 1), np.arange(-east, east + 1), indexing="ij")
    on_floor = np.zeros_like(corners[0])
    places = np.stack((*corners, on_floor, on_floor), -1).astype(np.float32)
    places[..., 3] = FLOOR_LIGHT
    return np.concatenate(
        [
            np.stack((begin, end), -2).reshape(-1, 2, 4)
            for begin, end in ((places[1:], places[:-1]), (places[:, 1:], places[:, :-1]))
        ]
    )


def gate_lines(
    gates: Sequence[tuple[Sequence[float], float]], opening_m: float, board_m: float
) -> np.ndarray:
    """The outlines of gates (middle, heading), for Lines: the hole bright, the board's edge dim."""
    lines = []
    for (north, east, down), heading in gates:
        right = np.array([-np.sin(heading), np.cos(heading), 0.0])
        below = np.array([0.0, 0.0, 1.0])
        for size, bright in ((opening_m, 1.5), (board_m, 0.55)):
            corners = [
                np.array([north, east, down]) + size / 2 * (x * right + y * below)
                for x, y in ((-1, -1), (1, -1), (1, 1), (-1, 1))
            ]
            for a, b in zip(corners, corners[1:] + corners[:1], strict=True):
                lines.append([[*a, bright], [*b, bright]])
    return np.array(lines, dtype=np.float32).reshape(-1, 2, 4)
