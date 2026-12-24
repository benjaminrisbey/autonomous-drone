"""What the windows' shaders have in common: lines without gaps, settings by name, and pictures
whose pixels are numbers.

The simulator's axes are north, east, down. Raylib's are x, y up, z: north, up, east.
"""

from collections.abc import Generator
from contextlib import contextmanager

import numpy as np
import pyray as rl

FLOATS = rl.PixelFormat.PIXELFORMAT_UNCOMPRESSED_R32G32B32A32
BYTES = rl.PixelFormat.PIXELFORMAT_UNCOMPRESSED_R8G8B8A8

COMMON = """#version 330
vec3 up_is_y(vec3 ned) { return vec3(ned.x, -ned.z, ned.y); }
const vec4 NOWHERE = vec4(2.0, 2.0, 2.0, 1.0);  // outside the picture, so nothing is drawn
"""

# One piece of a long line. It meets the pieces before and after it halfway round the bend, so that
# they neither overlap nor leave a gap. Where the line ends, it is round.
RIBBON = """
uniform mat4 mvp;
uniform vec2 screen;
out float across;  // -1 at one edge, 1 at the other
noperspective out vec2 beyond;  // how far past each end, as a share of half the width
out float thin;  // how much of the light is left where pieces lie on each other, or too near
const vec2 CORNERS[6] = vec2[6](
    vec2(0, -1), vec2(1, -1), vec2(1, 1), vec2(0, -1), vec2(1, 1), vec2(0, 1));

vec2 pixels(vec4 place) { return 0.5 * screen * place.xy / place.w; }

// The tangent of half the angle from one way to the next.
float bend(vec2 one, vec2 next) {
    one /= max(length(one), 1e-3);
    return (one.x * next.y - one.y * next.x) / max(1.0 + dot(one, next), 1e-3);
}

// From a to b, as wide on each side as `wide` says for either end, in pixels. `ends` says whether
// the line ends there, and if not, the piece before starts at `before` or the next ends at `after`.
void ribbon(vec4 before, vec4 a, vec4 b, vec4 after, bvec2 ends, vec2 wide) {
    const float SHARP = 1.7;  // about 120 degrees. Pieces that turn back like that don't meet
    gl_Position = NOWHERE;
    across = 0.0;
    beyond = vec2(-1.0);
    thin = 1.0;
    vec2 from = pixels(a), to = pixels(b), way = to - from;
    float far = length(way);
    if (far < 1e-3) return;
    way /= far;
    vec2 bends = vec2(0.0), next = pixels(after) - to;
    if (!ends.x) bends.x = bend(from - pixels(before), way);
    if (!ends.y) bends.y = bend(way, next / max(length(next), 1e-3));
    vec2 corner = CORNERS[gl_VertexID], side = vec2(-way.y, way.x);
    bool second = corner.x > 0.5;
    float half_wide = second ? wide.y : wide.x, slant = second ? -bends.y : bends.x;
    vec2 off = corner.y * (side + (abs(slant) < SHARP ? slant : 0.0) * way);
    if (second ? ends.y : ends.x) off += second ? way : -way;
    // In a bend tighter than the line is wide, the pieces lie on top of each other.
    float over = abs(dot(wide, clamp(bends, -SHARP, SHARP)));
    if (over > far) thin = 2.0 * far * over / (far * far + over * over);
    off *= half_wide;
    across = corner.y;
    float along = dot((second ? to : from) + off - from, way);
    if (ends.x) beyond.x = -along / wide.x;
    if (ends.y) beyond.y = (along - far) / wide.y;
    vec4 place = second ? b : a;
    place.xy += 2.0 * off / screen * place.w;
    gl_Position = place;
}
"""

# The same in a room, always facing the viewer.
STRIP = (
    RIBBON
    + """
// The place on the way from a, which is nearer than that, to b where it is just so near.
vec4 cut(vec4 a, vec4 b, float near) { return mix(a, b, (near - a.w) / (b.w - a.w)); }

// `metres` is how wide the bright middle is, but never under `least` pixels (in a window 900 high),
// and never so wide close by that it hides the rest.
void strip(vec3 before, vec3 a, vec3 b, vec3 after, bvec2 ends, float metres, float least) {
    const float NEAR = 0.06;
    gl_Position = NOWHERE;
    across = 0.0;
    beyond = vec2(-1.0);
    thin = 1.0;
    vec4 p = mvp * vec4(up_is_y(a), 1.0), q = mvp * vec4(up_is_y(b), 1.0);
    vec4 o = mvp * vec4(up_is_y(before), 1.0), r = mvp * vec4(up_is_y(after), 1.0);
    if (max(p.w, q.w) < NEAR) return;
    // What lies behind the viewer is cut off. The line goes on there, so it isn't round.
    if (p.w < NEAR) { o = p = cut(p, q, NEAR); ends.x = false; }
    if (q.w < NEAR) { r = q = cut(q, p, NEAR); ends.y = false; }
    if (o.w < NEAR) o = cut(o, p, NEAR);
    if (r.w < NEAR) r = cut(r, q, NEAR);
    vec2 wide = screen.y * clamp(metres / vec2(p.w, q.w), least / 900.0, 1.0 / 150.0);
    ribbon(o, p, q, r, ends, 2.0 * wide);
    float away = CORNERS[gl_VertexID].x < 0.5 ? p.w : q.w;
    thin *= smoothstep(NEAR, 4.0 * NEAR, away);  // or it would end in mid-air
}
"""
)

STRIP_FS = """#version 330
in float across;
noperspective in vec2 beyond;
in float thin;
in vec4 tint;
out vec4 colour;
void main() {
    float past = max(max(beyond.x, beyond.y), 0.0);
    float off = min(across * across + past * past, 1.0);
    // A fine bright line in the middle of a soft one, so that it is sharp and still glows.
    float light = 0.4 * exp(-4.5 * off) + 0.85 * exp(-18.0 * off);
    colour = vec4(tint.rgb, tint.a * thin * light * (1.0 - off));
}
"""


def pointer(numbers: np.ndarray) -> object:
    """Where the numbers are, as Raylib takes it. cffi has no types to say more."""
    return rl.ffi.cast("void *", numbers.ctypes.data)


class Program:
    """A shader, and its settings by name."""

    def __init__(self, vertex: str, fragment: str) -> None:
        self.shader = rl.load_shader_from_memory(vertex, fragment)
        if not rl.is_shader_valid(self.shader) or self.shader.id == rl.rl_get_shader_id_default():
            raise RuntimeError("the graphics card refused a shader; Raylib's log above says why")
        self._places: dict[str, int] = {}

    def place(self, name: str) -> int:
        """Where the shader keeps this setting. Asked only once, because that takes a while."""
        if name not in self._places:
            self._places[name] = rl.get_shader_location(self.shader, name)
        return self._places[name]

    def set(self, **values: float | tuple[float, ...]) -> None:
        """Whole numbers, floats, or two to four floats, as the shader declares them."""
        kinds = rl.ShaderUniformDataType
        for name, value in values.items():
            place = self.place(name)
            if isinstance(value, int):
                rl.set_shader_value(
                    self.shader, place, rl.ffi.new("int *", value), kinds.SHADER_UNIFORM_INT
                )
            elif isinstance(value, float):
                rl.set_shader_value(
                    self.shader, place, rl.ffi.new("float *", value), kinds.SHADER_UNIFORM_FLOAT
                )
            else:
                kind = {
                    2: kinds.SHADER_UNIFORM_VEC2,
                    3: kinds.SHADER_UNIFORM_VEC3,
                    4: kinds.SHADER_UNIFORM_VEC4,
                }[len(value)]
                rl.set_shader_value(self.shader, place, rl.ffi.new("float[]", value), kind)

    def look_up(self, **textures: int) -> None:
        """Makes textures readable for the shader, which must be the one in use."""
        for slot, (name, texture) in enumerate(textures.items()):
            rl.rl_active_texture_slot(slot)
            rl.rl_enable_texture(texture)
            self.set(**{name: slot})

    def use(self, mesh: int) -> None:
        """Draws with this shader from now on, as seen by Raylib's camera."""
        rl.rl_draw_render_batch_active()  # what Raylib has saved up goes first
        view = rl.matrix_multiply(rl.rl_get_matrix_modelview(), rl.rl_get_matrix_projection())
        rl.rl_enable_shader(self.shader.id)
        rl.rl_set_uniform_matrix(self.place("mvp"), view)
        rl.rl_enable_vertex_array(mesh)
        rl.rl_disable_backface_culling()

    @contextmanager
    def adding_light(self, mesh: int) -> Generator[None]:
        """What is drawn meanwhile hides nothing, and adds its light to what is there."""
        rl.begin_blend_mode(rl.BlendMode.BLEND_ADDITIVE)  # first, because it ends any shader
        self.use(mesh)
        self.set(screen=(float(rl.get_render_width()), float(rl.get_render_height())))
        rl.rl_disable_depth_mask()
        yield
        rl.rl_enable_depth_mask()
        rl.end_blend_mode()
        put_away()


def put_away() -> None:
    """Leaves things as Raylib expects them."""
    for slot in (2, 1, 0):
        rl.rl_active_texture_slot(slot)
        rl.rl_disable_texture()
    rl.rl_disable_vertex_array()
    rl.rl_disable_shader()
    rl.rl_enable_backface_culling()


def no_corners() -> int:
    """For shaders that need no mesh, because OpenGL wants one."""
    return rl.rl_load_vertex_array()


class Numbers:
    """A picture on the graphics card whose pixels are four floats each, or, if it is a `rough` one,
    four numbers from 0 to 1 that take a quarter of the room."""

    def __init__(self, width: int, height: int, rough: bool = False) -> None:
        self.width, self.height, self.rough = width, height, rough
        self.kind = BYTES if rough else FLOATS
        self.id = rl.rl_load_texture(rl.ffi.NULL, width, height, self.kind, 1)
        self.fill(-1.0)

    def fill(self, value: float) -> None:
        self.write(0, np.full((self.height, self.width, 4), value, dtype=np.float32))

    def write(self, column: int, numbers: np.ndarray) -> None:
        """Replaces columns, from this one on, with numbers of shape (height, columns, 4)."""
        if self.rough:
            numbers = np.ascontiguousarray(numbers.clip(0.0, 1.0) * 255, dtype=np.uint8)
        else:
            numbers = np.ascontiguousarray(numbers, dtype=np.float32)
        height, width, _ = numbers.shape
        rl.rl_update_texture(self.id, column, 0, width, height, self.kind, pointer(numbers))
