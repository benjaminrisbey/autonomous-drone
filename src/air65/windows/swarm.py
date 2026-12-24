"""Draws many drones and their routes with Raylib, quickly.

Python is too slow to hand over every line. So the positions go to the graphics card as pictures
whose pixels are numbers, and the shaders look up there where each drone is and has been.

The simulator's axes are north, east, down. Raylib's are x, y up, z: north, up, east.
"""

from collections.abc import Generator
from contextlib import contextmanager

import numpy as np
import pyray as rl
from raylib.defines import RL_FLOAT  # pyray has it too, but not in its list of names

from air65.paths import SMALL_MODEL

from .crowd import FASTEST_MPS, Moment

FLOATS = rl.PixelFormat.PIXELFORMAT_UNCOMPRESSED_R32G32B32A32
BYTES = rl.PixelFormat.PIXELFORMAT_UNCOMPRESSED_R8G8B8A8
MARKS = 4096  # places of crashes that are remembered
MAP_LIGHT = 40.0  # of all of them together, on the crash map
LATER_S = 1e6  # than any crash

COMMON = """#version 330
vec3 up_is_y(vec3 ned) { return vec3(ned.x, -ned.z, ned.y); }
const vec4 NOWHERE = vec4(2.0, 2.0, 2.0, 1.0);  // outside the picture, so nothing is drawn
"""

# A thin strip between two places, soft at the edges, that always faces the viewer.
STRIP = """
uniform mat4 mvp;
uniform vec2 screen;
out float across;  // -1 at one edge, 1 at the other
const vec2 CORNERS[6] = vec2[6](
    vec2(0, -1), vec2(1, -1), vec2(1, 1), vec2(0, -1), vec2(1, 1), vec2(0, 1));

// `metres` is how wide the bright middle is, but never under `least` pixels (in a window 900 high),
// and never so wide close by that it hides the rest.
// `longer` is how far the ends stick out, as a share of the width.
void strip(vec3 a, vec3 b, float metres, float least, float longer) {
    const float NEAR = 0.06;
    gl_Position = NOWHERE;
    across = 0.0;
    vec4 pa = mvp * vec4(up_is_y(a), 1.0), pb = mvp * vec4(up_is_y(b), 1.0);
    if (max(pa.w, pb.w) < NEAR) return;
    if (pa.w < NEAR) pa = mix(pa, pb, (NEAR - pa.w) / (pb.w - pa.w));
    if (pb.w < NEAR) pb = mix(pb, pa, (NEAR - pb.w) / (pa.w - pb.w));
    vec2 way = (pb.xy / pb.w - pa.xy / pa.w) * screen;
    if (dot(way, way) < 1e-6) return;
    way = normalize(way);
    vec2 corner = CORNERS[gl_VertexID];
    vec4 p = corner.x < 0.5 ? pa : pb;
    float wide = 2.0 * clamp(metres * screen.y / p.w, least * screen.y / 900.0, screen.y / 150.0);
    across = corner.y;
    vec2 off = vec2(-way.y, way.x) * corner.y + way * (2.0 * corner.x - 1.0) * longer;
    p.xy += off * wide * 2.0 / screen * p.w;
    gl_Position = p;
}
"""

STRIP_FS = """#version 330
in float across;
in vec4 tint;
out vec4 colour;
void main() {
    float off = across * across;
    colour = vec4(tint.rgb, tint.a * exp(-4.5 * off) * (1.0 - off));
}
"""

# Colours of light: how much red, green and blue. More of it on one place turns pale.
MAGENTA = (1.0, 0.17, 0.72)
BLUE = (0.1, 0.62, 1.0)  # of what is set apart: the quickest drone's lap, the second of two flights
PIPE_WHITE = (0.75, 0.88, 1.0)
CRASHED = (1.0, 0.42, 0.12)
CLOSE, ASTRAY = (1.0, 0.95, 0.9), (0.12, 1.0, 0.55)  # to a pipe, and from its own place
FULL_LIGHT_MPS = 6.0  # a drone this fast shines fully

# One instance is one piece of a route.
ROUTE_VS = (
    (
        COMMON
        + STRIP
        + """
uniform sampler2D routes;  // a row for each drone, a column for each moment
uniform sampler2D poses;
uniform sampler2D troubles;  // the same, but with how close and how lost it was, from 0 to 1
uniform int newest, columns, shown, followed, every;
uniform float strength;
uniform vec3 usual, bad, close, lost;
uniform bool marked;  // whether the troubles are shown
out vec4 tint;

int column(int age) { return (newest - age + 1 + columns) % columns; }

vec4 point(int drone, int age) {  // the first is where the drone is drawn
    if (age == 0) return texelFetch(poses, ivec2(0, drone), 0);
    return texelFetch(routes, ivec2(column(age), drone), 0);
}

void main() {
    int drone = gl_InstanceID / shown, age = gl_InstanceID % shown;
    vec4 a = point(drone, age), b = point(drone, age + 1);
    gl_Position = NOWHERE;
    across = 0.0;
    tint = vec4(0.0);
    bool lead = drone == followed;
    if ((every == 0 || drone % every != 0) && !lead) return;
    if (a.w < 0.0 || floor(a.w) != floor(b.w)) return;
    strip(a.xyz, b.xyz, 0.007, 0.9, 0.0);

    float fade = 1.0 - (float(age) + CORNERS[gl_VertexID].x) / float(shown);
    float fast = 0.35 + 0.65 * min(fract(a.w) * FASTEST / FULL, 1.0);
    // Not all alike, so that single drones can be told apart in a dense stream.
    float own = 0.25 + 3.5 * pow(fract(sin(float(drone) * 12.9898) * 43758.5453), 6.0);
    vec4 now = texelFetch(poses, ivec2(0, drone), 0);
    bool crashed = texelFetch(poses, ivec2(2, drone), 0).w > 0.0 && floor(now.w) == floor(a.w);
    vec3 light = mix(usual, vec3(1.0, 0.8, 0.95), clamp(0.3 * own - 0.2, 0.0, 0.8));
    tint = vec4(crashed ? bad : light, fade * strength * (lead ? 2.5 : own * fast));
    if (marked && !crashed) {
        vec2 trouble = texelFetch(troubles, ivec2(column(max(age, 1)), drone), 0).xy;
        float most = max(trouble.x, trouble.y);
        light = mix(usual, trouble.x > trouble.y ? close : lost, min(3.0 * most, 1.0));
        tint = vec4(light, fade * strength * (0.25 + 9.0 * most));
    }
}
"""
    )
    .replace("FASTEST", f"{FASTEST_MPS:.1f}")
    .replace("FULL", f"{FULL_LIGHT_MPS:.1f}")
)

FLAT_FS = """#version 330
in vec4 tint;
out vec4 colour;
void main() { colour = tint; }
"""

# One instance is one drone. The mesh is in body axes: forward, right, down.
DRONE_VS = (
    COMMON
    + """
layout(location = 0) in vec3 corner;
layout(location = 1) in vec3 normal;
layout(location = 2) in vec3 paint;
uniform sampler2D poses;
uniform mat4 mvp;
uniform float size;
uniform int followed, every;
uniform vec3 aside;  // how far from its place to draw it, m
uniform vec3 spirit;  // the light of a drone that isn't there, or black
out vec4 tint;

vec3 turned(vec4 q, vec3 v) { return v + 2.0 * cross(q.yzw, cross(q.yzw, v) + q.x * v); }

void main() {
    gl_Position = NOWHERE;
    tint = vec4(0.0);
    if ((every == 0 || gl_InstanceID % every != 0) && gl_InstanceID != followed) return;
    vec4 place = texelFetch(poses, ivec2(0, gl_InstanceID), 0);
    vec4 attitude = texelFetch(poses, ivec2(1, gl_InstanceID), 0);
    vec4 motion = texelFetch(poses, ivec2(2, gl_InstanceID), 0);
    vec3 at = place.xyz + aside + turned(attitude, corner * size);
    gl_Position = mvp * vec4(up_is_y(at), 1.0);
    float light = 0.55 + 0.45 * max(0.0, dot(up_is_y(turned(attitude, normal)),
                                             normalize(vec3(0.3, 1.0, 0.4))));
    vec3 base = paint;
    if (gl_InstanceID == followed) base = mix(paint, vec3(1.0), 0.7);
    if (motion.w > 0.0) base = vec3(1.0, 0.18, 0.14);
    bool there = spirit == vec3(0.0);
    tint = vec4(there ? base * light * 1.6 : spirit * light, 1.0);  // light, as in glow.py
}
"""
)

# One instance is one crash: a spark that fades.
MARK_VS = (
    COMMON
    + """
uniform sampler2D marks;  // position, and when it happened
uniform mat4 mvp;
uniform vec2 screen;
uniform float now_s, last_s, strength, size;
uniform vec3 bad;
out vec2 spot;
out vec4 tint;
const vec2 CORNERS[6] = vec2[6](
    vec2(-1, -1), vec2(1, -1), vec2(1, 1), vec2(-1, -1), vec2(1, 1), vec2(-1, 1));

void main() {
    vec4 mark = texelFetch(marks, ivec2(gl_InstanceID, 0), 0);
    float age = (now_s - mark.w) / last_s;
    gl_Position = NOWHERE;
    tint = vec4(0.0);
    spot = CORNERS[gl_VertexID];
    if (mark.w < 0.0 || age < 0.0 || age > 1.0) return;
    vec4 place = mvp * vec4(up_is_y(mark.xyz), 1.0);
    if (place.w < 0.6) return;  // it would fill the picture
    gl_Position = place;
    float metres = size * (1.0 + age);
    gl_Position.xy += spot * metres * 2.1 * vec2(screen.y / screen.x, 1.0);
    tint = vec4(bad, strength * (1.0 - age) * (1.0 - age));
}
"""
)

SPARK_FS = """#version 330
in vec2 spot;
in vec4 tint;
out vec4 colour;
void main() {
    float r = min(length(spot), 1.0);
    colour = vec4(tint.rgb, tint.a * (exp(-30.0 * r * r) + 0.12 * (1.0 - r) * (1.0 - r)));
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
        """Whole numbers, floats, or two or three floats, as the shader declares them."""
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
                kind = {2: kinds.SHADER_UNIFORM_VEC2, 3: kinds.SHADER_UNIFORM_VEC3}[len(value)]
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


class Swarm:
    """Keeps what the graphics card knows about the drones up to date, and draws them."""

    def __init__(self, drones: int, points: int) -> None:
        self.drones, self.points = drones, points
        self.routes, self.poses = Numbers(points, drones), Numbers(3, drones)
        self.troubles = Numbers(points, drones, rough=True)
        self.marks = Numbers(MARKS, 1)
        self.newest = self.next_mark = 0
        self.known = self.crashes = 0  # moments that were passed, and crashes in them
        self.was_down = np.zeros(drones, dtype=bool)
        self.route_program = Program(ROUTE_VS, STRIP_FS)
        self.drone_program = Program(DRONE_VS, FLAT_FS)
        self.mark_program = Program(MARK_VS, SPARK_FS)

        mesh = np.load(SMALL_MODEL)  # of each corner: where, normal, paint
        self.corners = len(mesh)
        self.mesh = rl.rl_load_vertex_array()
        rl.rl_enable_vertex_array(self.mesh)
        rl.rl_load_vertex_buffer(pointer(mesh), mesh.nbytes, False)
        for place in range(3):
            rl.rl_set_vertex_attribute(place, 3, RL_FLOAT, False, mesh.strides[0], 12 * place)
            rl.rl_enable_vertex_attribute(place)
        rl.rl_disable_vertex_array()
        self.no_mesh = no_corners()

    def forget(self) -> None:
        """Clears the routes and the crash marks."""
        self.marks.fill(-1.0)
        self.known = self.crashes = 0

    def pass_moment(self, moment: Moment, now_s: float, troubles: np.ndarray | None = None) -> None:
        """Adds a moment to the routes, and marks the new crashes. `troubles` (n, 2) are how close
        to a pipe and how lost everybody is, from 0 to 1."""
        self.newest, self.known = (self.newest + 1) % self.points, self.known + 1
        self.routes.write(self.newest, moment.poses[:, :1])
        if troubles is not None:
            both = np.zeros((self.drones, 1, 4), dtype=np.float32)
            both[:, 0, :2] = troubles
            self.troubles.write(self.newest, both)
        down = moment.down
        crashes = moment.poses[down & ~self.was_down, 0].copy()
        crashes[:, 3] = now_s
        self.crashes += len(crashes)
        while len(crashes):  # in one go, or two at the end of the row
            some = crashes[: MARKS - self.next_mark]
            self.marks.write(self.next_mark, some[None])
            self.next_mark = (self.next_mark + len(some)) % MARKS
            crashes = crashes[len(some) :]
        self.was_down = down

    def place(self, poses: np.ndarray) -> None:
        """Puts the drones where they are to be drawn, as in Moment.poses."""
        self.poses.write(0, poses)

    def draw(
        self,
        now_s: float,
        shown: int,
        strength: float,
        marks_last_s: float,
        followed: int = -1,
        every: int = 1,
        bodies: bool = False,
        back: int = 0,
        marked: bool = False,
    ) -> None:
        """Call between begin_mode_3d and end_mode_3d, on a glow.Canvas. `shown` is how many points
        of each route to draw, `strength` how bright they are, `followed` a drone to pick out. With
        `every` 20, only one drone in 20 is drawn, and with 0 only the one that is picked out.
        Without `bodies`, only their routes are. `marked` shows the troubles that were passed. The
        drones are where they were `back` moments before the last that was passed."""
        if bodies:
            self.draw_bodies(followed, every)

        shown = max(1, min(shown, self.points - 1, self.known - back - 1))
        with self.route_program.adding_light(self.no_mesh):
            self.route_program.look_up(
                routes=self.routes.id, poses=self.poses.id, troubles=self.troubles.id
            )
            self.route_program.set(
                newest=(self.newest - back) % self.points,
                columns=self.points,
                shown=shown,
                followed=followed,
                every=every,
                strength=strength,
                usual=MAGENTA,
                bad=CRASHED,
                close=CLOSE,
                lost=ASTRAY,
                marked=int(marked),
            )
            rl.rl_draw_vertex_array_instanced(0, 6, self.drones * shown)

        if every:
            self._draw_marks(now_s, marks_last_s, 1.2, 0.05)

    def draw_bodies(self, followed: int = -1, every: int = 1, size: float = 1.0) -> None:
        """The drones alone, `size` times as big as they are."""
        self.drone_program.use(self.mesh)
        self.drone_program.look_up(poses=self.poses.id)
        nothing = (0.0, 0.0, 0.0)
        self.drone_program.set(
            size=size,
            followed=followed,
            every=every,
            aside=nothing,
            spirit=nothing,
        )
        rl.rl_draw_vertex_array_instanced(0, self.corners, self.drones)
        put_away()

    def draw_spirit(
        self, drone: int, aside: tuple[float, ...], light: tuple[float, float, float]
    ) -> None:
        """This drone once more, all of light, so many metres (north, east, down) from where it
        is. Call it where draw() is called."""
        with self.drone_program.adding_light(self.mesh):
            self.drone_program.look_up(poses=self.poses.id)
            self.drone_program.set(size=1.0, followed=drone, every=0, aside=aside, spirit=light)
            rl.rl_draw_vertex_array_instanced(0, self.corners, self.drones)

    def draw_crash_map(self) -> None:
        """All the crashes that are remembered, so that places with many of them glow. It is as
        bright after a thousand as after a hundred. Call it where draw() is called."""
        light = MAP_LIGHT / max(min(self.crashes, MARKS), MARKS / 40)
        self._draw_marks(LATER_S, 1000 * LATER_S, light, 0.09)

    def _draw_marks(self, now_s: float, last_s: float, strength: float, size: float) -> None:
        with self.mark_program.adding_light(self.no_mesh):
            self.mark_program.look_up(marks=self.marks.id)
            self.mark_program.set(
                now_s=now_s, last_s=last_s, strength=strength, size=size, bad=CRASHED
            )
            rl.rl_draw_vertex_array_instanced(0, 6, MARKS)
