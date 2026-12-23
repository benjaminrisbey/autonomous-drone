"""Draws many drones and their routes with Raylib, quickly.

Python is too slow to hand over every line. So the positions go to the graphics card as pictures
whose pixels are numbers, and the shaders look up there where each drone is and has been.

The simulator's axes are north, east, down. Raylib's are x, y up, z: north, up, east.
"""

from itertools import pairwise

import numpy as np
import pyray as rl

from .crowd import FASTEST_MPS, Moment

FLOATS = rl.PixelFormat.PIXELFORMAT_UNCOMPRESSED_R32G32B32A32
MARKS = 1024  # places of crashes that are remembered

COMMON = """#version 330
vec3 up_is_y(vec3 ned) { return vec3(ned.x, -ned.z, ned.y); }
const vec4 NOWHERE = vec4(2.0, 2.0, 2.0, 1.0);  // outside the picture, so nothing is drawn
"""

# A route's colour by its speed: from the share of FULL_COLOUR_MPS to red, green and blue.
ROUTE_COLOURS = ((0.0, (0.25, 0.47, 1.0)), (0.6, (0.10, 0.90, 0.80)), (1.0, (1.0, 0.80, 0.30)))
FULL_COLOUR_MPS = 6.0
CRASHED = (1.0, 0.24, 0.18)

SPEED_COLOUR = """
vec3 speed_colour(float mps) {
    vec3 slow = SLOW, middle = MIDDLE, fast = FAST;
    float x = clamp(mps / FULL, 0.0, 1.0);
    return x < TURN ? mix(slow, middle, x / TURN) : mix(middle, fast, (x - TURN) / (1.0 - TURN));
}
"""
for _name, _value in (
    ("SLOW", f"vec3{ROUTE_COLOURS[0][1]}"),
    ("MIDDLE", f"vec3{ROUTE_COLOURS[1][1]}"),
    ("FAST", f"vec3{ROUTE_COLOURS[2][1]}"),
    ("FULL", f"{FULL_COLOUR_MPS}"),
    ("TURN", f"{ROUTE_COLOURS[1][0]}"),
):
    SPEED_COLOUR = SPEED_COLOUR.replace(_name, _value)

# One instance is one piece of a route: a thin strip that always faces the viewer.
ROUTE_VS = (
    (
        COMMON
        + SPEED_COLOUR
        + """
uniform sampler2D routes;  // a row for each drone, a column for each moment
uniform sampler2D poses;
uniform mat4 mvp;
uniform vec2 screen;
uniform int newest, columns, shown, followed;
uniform float strength;
out vec4 tint;
const vec2 CORNERS[6] = vec2[6](
    vec2(0, -1), vec2(1, -1), vec2(1, 1), vec2(0, -1), vec2(1, 1), vec2(0, 1));

vec4 point(int drone, int age) {  // the first is where the drone is drawn
    if (age == 0) return texelFetch(poses, ivec2(0, drone), 0);
    return texelFetch(routes, ivec2((newest - age + 1 + columns) % columns, drone), 0);
}

void main() {
    int drone = gl_InstanceID / shown, age = gl_InstanceID % shown;
    vec4 a = point(drone, age), b = point(drone, age + 1);
    gl_Position = NOWHERE;
    tint = vec4(0.0);
    if (a.w < 0.0 || floor(a.w) != floor(b.w)) return;
    vec4 pa = mvp * vec4(up_is_y(a.xyz), 1.0), pb = mvp * vec4(up_is_y(b.xyz), 1.0);
    if (pa.w < 0.05 || pb.w < 0.05) return;
    vec2 way = (pa.xy / pa.w - pb.xy / pb.w) * screen;
    if (dot(way, way) < 1e-6) return;
    vec2 side = normalize(vec2(-way.y, way.x));
    vec2 corner = CORNERS[gl_VertexID];
    vec4 p = corner.x < 0.5 ? pa : pb;
    bool lead = drone == followed;
    p.xy += side * corner.y * (lead ? 2.5 : 1.0) / screen * p.w;
    gl_Position = p;

    float fade = 1.0 - (float(age) + corner.x) / float(shown);
    vec4 now = texelFetch(poses, ivec2(0, drone), 0);
    bool crashed = texelFetch(poses, ivec2(2, drone), 0).w > 0.0 && floor(now.w) == floor(a.w);
    vec3 colour = crashed ? vec3(CRASHED) : speed_colour(fract(a.w) * FASTEST);
    tint = vec4(lead ? vec3(1.0) : colour, fade * (lead ? 1.0 : strength * (crashed ? 2.0 : 1.0)));
}
"""
    )
    .replace("FASTEST", f"{FASTEST_MPS:.1f}")
    .replace("vec3(CRASHED)", f"vec3{CRASHED}")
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
out vec4 tint;

vec3 turned(vec4 q, vec3 v) { return v + 2.0 * cross(q.yzw, cross(q.yzw, v) + q.x * v); }

void main() {
    gl_Position = NOWHERE;
    tint = vec4(0.0);
    if (gl_InstanceID % every != 0 && gl_InstanceID != followed) return;
    vec4 place = texelFetch(poses, ivec2(0, gl_InstanceID), 0);
    vec4 attitude = texelFetch(poses, ivec2(1, gl_InstanceID), 0);
    vec4 motion = texelFetch(poses, ivec2(2, gl_InstanceID), 0);
    gl_Position = mvp * vec4(up_is_y(place.xyz + turned(attitude, corner * size)), 1.0);
    float light = 0.55 + 0.45 * max(0.0, dot(up_is_y(turned(attitude, normal)),
                                             normalize(vec3(0.3, 1.0, 0.4))));
    vec3 base = paint;
    if (gl_InstanceID == followed) base = mix(paint, vec3(1.0), 0.7);
    if (motion.w > 0.0) base = vec3(1.0, 0.18, 0.14);
    tint = vec4(base * light, 1.0);
}
"""
)

# One instance is one drone's shadow, straight below it: wider and fainter the higher it flies.
SHADOW_VS = (
    COMMON
    + """
uniform sampler2D poses;
uniform mat4 mvp;
uniform float dark;
out vec2 spot;
out vec4 tint;
const vec2 CORNERS[6] = vec2[6](
    vec2(-1, -1), vec2(1, -1), vec2(1, 1), vec2(-1, -1), vec2(1, 1), vec2(-1, 1));

void main() {
    vec3 place = texelFetch(poses, ivec2(0, gl_InstanceID), 0).xyz;
    float high = max(0.0, -place.z);
    spot = CORNERS[gl_VertexID];
    vec2 at = place.xy + spot * (0.06 + 0.05 * high);
    gl_Position = mvp * vec4(at.x, 0.008, at.y, 1.0);
    tint = vec4(0.0, 0.0, 0.0, dark / (1.0 + high));
}
"""
)

BLOB_FS = """#version 330
in vec2 spot;
in vec4 tint;
out vec4 colour;
void main() { colour = vec4(tint.rgb, tint.a * (1.0 - smoothstep(0.2, 1.0, length(spot)))); }
"""

# One instance is one crash: a small ring that grows and fades.
MARK_VS = (
    COMMON
    + """
uniform sampler2D marks;  // position, and when it happened
uniform mat4 mvp;
uniform vec2 screen;
uniform float now_s, last_s;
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
    float metres = 0.05 + 0.07 * sqrt(age);
    gl_Position.xy += spot * metres * 1.9 * vec2(screen.y / screen.x, 1.0);
    tint = vec4(1.0, 0.25, 0.15, 0.55 * (1.0 - age));
}
"""
)

RING_FS = """#version 330
in vec2 spot;
in vec4 tint;
out vec4 colour;
void main() {
    float r = length(spot);
    float ring = smoothstep(0.55, 0.75, r) * (1.0 - smoothstep(0.85, 1.0, r));
    colour = vec4(tint.rgb, tint.a * ring);
}
"""


def _pointer(numbers: np.ndarray):
    return rl.ffi.cast("void *", numbers.ctypes.data)


class Program:
    """A shader, and its settings by name."""

    def __init__(self, vertex: str, fragment: str):
        self.shader = rl.load_shader_from_memory(vertex, fragment)
        if not rl.is_shader_valid(self.shader) or self.shader.id == rl.rl_get_shader_id_default():
            raise RuntimeError("the graphics card refused a shader; Raylib's log above says why")
        self.places: dict[str, int] = {}

    def set(self, **values: float | tuple[float, float]) -> None:
        """Whole numbers, floats, or pairs of floats, as the shader declares them."""
        kinds = rl.ShaderUniformDataType
        for name, value in values.items():
            place = self.places.setdefault(name, rl.get_shader_location(self.shader, name))
            if isinstance(value, int):
                rl.set_shader_value(
                    self.shader, place, rl.ffi.new("int *", value), kinds.SHADER_UNIFORM_INT
                )
            elif isinstance(value, float):
                rl.set_shader_value(
                    self.shader, place, rl.ffi.new("float *", value), kinds.SHADER_UNIFORM_FLOAT
                )
            else:
                pair = rl.ffi.new("float[2]", value)
                rl.set_shader_value(self.shader, place, pair, kinds.SHADER_UNIFORM_VEC2)

    def look_up(self, **textures: int) -> None:
        """Makes textures readable for the shader, which must be the one in use."""
        for slot, (name, texture) in enumerate(textures.items()):
            rl.rl_active_texture_slot(slot)
            rl.rl_enable_texture(texture)
            self.set(**{name: slot})


class Numbers:
    """A picture on the graphics card whose pixels are four floats each."""

    def __init__(self, width: int, height: int):
        self.width, self.height = width, height
        self.id = rl.rl_load_texture(rl.ffi.NULL, width, height, FLOATS, 1)
        self.fill(-1.0)

    def fill(self, value: float) -> None:
        self.write(0, np.full((self.height, self.width, 4), value, dtype=np.float32))

    def write(self, column: int, numbers: np.ndarray) -> None:
        """Replaces columns, from this one on, with numbers of shape (height, columns, 4)."""
        numbers = np.ascontiguousarray(numbers, dtype=np.float32)
        height, width, _ = numbers.shape
        rl.rl_update_texture(self.id, column, 0, width, height, FLOATS, _pointer(numbers))


def _drone_mesh() -> np.ndarray:
    """Triangles of a small ducted drone about the size of an Air65: corner, normal, paint."""
    parts = []

    def add(corners: list[np.ndarray], paint: tuple[float, float, float]) -> None:
        a, b, c = corners
        normal = np.cross(b - a, c - a)
        normal = normal / np.linalg.norm(normal)
        parts.extend(np.concatenate((corner, normal, paint)) for corner in corners)

    def quad(a, b, c, d, paint) -> None:
        a, b, c, d = (np.array(p, dtype=float) for p in (a, b, c, d))
        add([a, b, c], paint)
        add([a, c, d], paint)

    x, y, z = 0.018, 0.012, 0.012
    body = (0.95, 0.55, 0.18)
    quad((x, -y, -z), (x, y, -z), (-x, y, -z), (-x, -y, -z), body)
    quad((x, -y, z), (-x, -y, z), (-x, y, z), (x, y, z), body)
    quad((x, -y, -z), (x, -y, z), (x, y, z), (x, y, -z), (1.0, 0.95, 0.85))  # the camera's end
    quad((-x, -y, -z), (-x, y, -z), (-x, y, z), (-x, -y, z), body)
    quad((x, y, -z), (x, y, z), (-x, y, z), (-x, y, -z), body)
    quad((x, -y, -z), (-x, -y, -z), (-x, -y, z), (x, -y, z), body)

    middle, radius, tall, sides = 0.0325 / 2**0.5, 0.019, 0.007, 10
    angles = np.linspace(0, 2 * np.pi, sides + 1)
    for forward in (-1, 1):
        for right in (-1, 1):
            hub = np.array([forward * middle, right * middle, 0.0])
            rim = [hub + radius * np.array([np.cos(t), np.sin(t), 0.0]) for t in angles]
            high, low = np.array([0, 0, -tall]), np.array([0, 0, tall])
            for p, q in pairwise(rim):
                quad(p + high, p + low, q + low, q + high, (0.62, 0.70, 0.82))
                add([hub, p, q], (0.20, 0.25, 0.33))
    return np.array(parts, dtype=np.float32)


class Swarm:
    """Keeps what the graphics card knows about the drones up to date, and draws them."""

    def __init__(self, drones: int, points: int):
        self.drones, self.points = drones, points
        self.routes, self.poses = Numbers(points, drones), Numbers(3, drones)
        self.marks = Numbers(MARKS, 1)
        self.newest = self.next_mark = 0
        self.was_down = np.zeros(drones, dtype=bool)
        self.route_program = Program(ROUTE_VS, FLAT_FS)
        self.drone_program = Program(DRONE_VS, FLAT_FS)
        self.mark_program = Program(MARK_VS, RING_FS)
        self.shadow_program = Program(SHADOW_VS, BLOB_FS)

        mesh = _drone_mesh()
        self.corners = len(mesh)
        self.mesh = rl.rl_load_vertex_array()
        rl.rl_enable_vertex_array(self.mesh)
        rl.rl_load_vertex_buffer(_pointer(mesh), mesh.nbytes, False)
        for place in range(3):
            rl.rl_set_vertex_attribute(place, 3, rl.RL_FLOAT, False, mesh.strides[0], 12 * place)
            rl.rl_enable_vertex_attribute(place)
        rl.rl_disable_vertex_array()
        self.no_mesh = rl.rl_load_vertex_array()  # routes and marks need none, but OpenGL wants one

    def forget(self) -> None:
        """Clears the routes and the crash marks."""
        self.routes.fill(-1.0)
        self.marks.fill(-1.0)

    def pass_moment(self, moment: Moment, now_s: float) -> None:
        """Adds a moment to the routes, and marks the new crashes."""
        self.newest = (self.newest + 1) % self.points
        self.routes.write(self.newest, moment.poses[:, :1])
        down = moment.poses[:, 2, 3] > 0
        for position in moment.poses[down & ~self.was_down, 0, :3]:
            self.marks.write(self.next_mark, np.array([[[*position, now_s]]]))
            self.next_mark = (self.next_mark + 1) % MARKS
        self.was_down = down

    def place(self, poses: np.ndarray) -> None:
        """Puts the drones where they are to be drawn, as in Moment.poses."""
        self.poses.write(0, poses)

    def draw(
        self,
        now_s: float,
        shown: int,
        strength: float,
        size: float,
        marks_last_s: float,
        followed: int = -1,
        every: int = 1,
    ) -> None:
        """Call between begin_mode_3d and end_mode_3d. `shown` is how many points of each route to draw, `followed` a drone to pick out. With
        `every` 20, only one body in 20 is drawn, but still all the routes."""
        rl.rl_draw_render_batch_active()  # what Raylib has saved up goes first
        view = rl.matrix_multiply(rl.rl_get_matrix_modelview(), rl.rl_get_matrix_projection())
        screen = (rl.get_render_width(), rl.get_render_height())
        rl.rl_disable_backface_culling()

        self._begin(self.drone_program, view, self.mesh)
        self.drone_program.look_up(poses=self.poses.id)
        self.drone_program.set(size=size, followed=followed, every=every)
        rl.rl_draw_vertex_array_instanced(0, self.corners, self.drones)

        # Routes hide nothing, but gates and drones hide them.
        rl.begin_blend_mode(rl.BlendMode.BLEND_ALPHA)
        rl.rl_disable_depth_mask()
        self._begin(self.shadow_program, view, self.no_mesh)
        self.shadow_program.look_up(poses=self.poses.id)
        # Many of them lie on top of each other, and together they shouldn't be black.
        self.shadow_program.set(dark=min(0.5, 2.5 / self.drones**0.5))
        rl.rl_draw_vertex_array_instanced(0, 6, self.drones)

        shown = max(1, min(shown, self.points - 1))
        self._begin(self.route_program, view, self.no_mesh)
        self.route_program.look_up(routes=self.routes.id, poses=self.poses.id)
        self.route_program.set(
            screen=screen,
            newest=self.newest,
            columns=self.points,
            shown=shown,
            followed=followed,
            strength=strength,
        )
        rl.rl_draw_vertex_array_instanced(0, 6, self.drones * shown)

        self._begin(self.mark_program, view, self.no_mesh)
        self.mark_program.look_up(marks=self.marks.id)
        self.mark_program.set(screen=screen, now_s=now_s, last_s=marks_last_s)
        rl.rl_draw_vertex_array_instanced(0, 6, MARKS)

        for slot in (1, 0):
            rl.rl_active_texture_slot(slot)
            rl.rl_disable_texture()
        rl.rl_disable_vertex_array()
        rl.rl_disable_shader()
        rl.rl_enable_depth_mask()
        rl.end_blend_mode()
        rl.rl_enable_backface_culling()

    def _begin(self, program: Program, view: rl.Matrix, mesh: int) -> None:
        rl.rl_enable_shader(program.shader.id)
        place = program.places.setdefault("mvp", rl.get_shader_location(program.shader, "mvp"))
        rl.rl_set_uniform_matrix(place, view)
        rl.rl_enable_vertex_array(mesh)
