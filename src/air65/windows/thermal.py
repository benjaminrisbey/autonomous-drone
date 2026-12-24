"""The race window's picture as a thermal camera would take it.

Everything has a heat from 0, black, to 1, white. The drones and the air behind them are as warm as
one of the quantities in warmth.py says, and the pipes as warm as what has happened next to them.
Like a real thermal camera's, the picture has far fewer pixels than the window and is a little soft
and grainy.
"""

from collections.abc import Sequence

import numpy as np
import pyray as rl

from .glow import BLUR_FS, SCREEN_VS, SMALLER, Canvas
from .swarm import COMMON, STRIP, STRIP_FS, Mesh, Numbers, Program, Swarm, no_corners, put_away
from .warmth import ASTRAY, CLOSE, CRASHES, KINDS, PIPE_PIECES, SPEED, Kind

LINES = 630  # in the picture, however high the window is
KNOTS = (  # the colours of heat, evenly spaced from 0 to 1
    (3, 0, 13),
    (41, 0, 107),
    (128, 5, 153),
    (209, 41, 97),
    (247, 115, 20),
    (255, 204, 46),
    (255, 255, 237),
)
PIPE_THICK_M, JOINT_THICK_M, SLEEVE_M = 0.0134, 0.0196, 0.045  # a little thicker than they are
FRAME_THICK_M = 0.008  # of a gate
SIDES = 12  # of a pipe
FLOOR_M, FLOOR_PIECES = 9.0, 160  # how far it goes each way, and how finely its heat is known
WARM_FLOOR_M = 5.0  # further out it is all alike
STREAMS, BODIES = 1500, 150  # of so many drones the warm air is drawn, and of so many the body
STREAK = 3  # times as long as in the other look
WAYS = 70  # moments of the way of those that are pointed out
MARKS_LAST_S = 0.7

# The warm air behind the drones, for each kind: how warm it always is, how much a hot drone adds,
# and from which heat on it does.
AIR = {
    SPEED: (0.005, 0.04, 0.0),
    CRASHES: (0.0035, 0.0, 0.0),
    CLOSE: (0.003, 0.16, 0.55),
    ASTRAY: (0.003, 0.3, 0.0),
}

IRON = f"""
const vec3 KNOTS[{len(KNOTS)}] = vec3[{len(KNOTS)}](
    {", ".join(f"vec3({r}.0, {g}.0, {b}.0)" for r, g, b in KNOTS)});
vec3 iron(float heat) {{
    float at = clamp(heat, 0.0, 1.0) * {len(KNOTS) - 1}.0;
    int i = int(min(at, {len(KNOTS) - 2}.0));
    return mix(KNOTS[i], KNOTS[i + 1], at - float(i)) / 255.0;
}}
"""

# In what is drawn first, red is heat, blue is how much the air in front of it adds, and green is
# that air.
STAND_VS = (
    COMMON
    + """
layout(location = 0) in vec3 corner;
layout(location = 1) in vec3 normal;
layout(location = 2) in vec3 place;  // which map of heat, and where on it
uniform mat4 mvp;
out vec3 at, facing, spot;
void main() {
    at = up_is_y(corner);
    facing = up_is_y(normal);
    spot = place;
    gl_Position = mvp * vec4(at, 1.0);
}
"""
)
STAND_FS = """#version 330
in vec3 at, facing, spot;
uniform sampler2D pipes, ground;
uniform vec3 eye;
uniform float usual;  // how warm the pipes are where nothing happens
uniform float strength;  // of the warm floor under the way round
out vec4 colour;
void main() {
    float heat;
    if (spot.x < 0.5) {
        vec2 floor_ = texture(ground, spot.yz).rg;
        heat = 0.17 + 0.13 * strength * floor_.r + 0.03 * floor_.g;
    } else {
        float round_ = abs(dot(normalize(facing), normalize(eye - at)));
        heat = (usual + 0.75 * texture(pipes, spot.yz).r) * (0.88 + 0.12 * round_);
    }
    colour = vec4(heat, 0.0, 1.0, 1.0);
}
"""

# One instance is one drone. The mesh is in body axes: forward, right, down.
BODY_VS = (
    COMMON
    + """
layout(location = 0) in vec3 corner;
layout(location = 1) in vec3 normal;
layout(location = 2) in vec3 paint;
uniform sampler2D poses, heats;
uniform mat4 mvp;
uniform vec3 eye;
uniform int first, every, newest, kind, parts;
uniform float least;
out float heat;

vec3 turned(vec4 q, vec3 v) { return v + 2.0 * cross(q.yzw, cross(q.yzw, v) + q.x * v); }

// Motors are the hottest, then the battery. The paint says which part a corner belongs to.
float part() {
    if (paint.r > 0.7 && paint.r < 0.85) return 1.0;   // motor
    if (paint.r > 0.9 && paint.b < 0.3) return 0.8;    // battery
    if (paint.b > 0.96) return 0.4;                    // propeller
    if (paint.r > 0.9) return 0.5;                     // canopy
    if (paint.r > 0.4) return 0.58;                    // frame
    return 0.68;                                       // board
}

void main() {
    int drone = first + gl_InstanceID * every;
    vec4 place = texelFetch(poses, ivec2(0, drone), 0);
    vec4 attitude = texelFetch(poses, ivec2(1, drone), 0);
    vec3 at = up_is_y(place.xyz + turned(attitude, corner));
    gl_Position = mvp * vec4(at, 1.0);
    if (parts == 1) {
        float round_ = abs(dot(up_is_y(turned(attitude, normal)), normalize(eye - at)));
        heat = 0.9 * part() + 0.16 * (round_ - 0.6);
    } else {
        heat = max(least, 0.05 + 1.04 * texelFetch(heats, ivec2(newest, drone), 0)[kind]);
    }
}
"""
)
BODY_FS = """#version 330
in float heat;
out vec4 colour;
void main() { colour = vec4(heat, 0.0, 0.12, 1.0); }
"""

# One instance is one piece of a drone's way.
AIR_VS = (
    COMMON
    + STRIP
    + """
uniform sampler2D routes, poses, heats;
uniform int newest, columns, shown, first, every, kind;
uniform vec3 air;
uniform float wide, strength;
out vec4 tint;

vec4 point(int drone, int age) {  // the first is where the drone is drawn
    if (age == 0) return texelFetch(poses, ivec2(0, drone), 0);
    return texelFetch(routes, ivec2((newest - age + 1 + columns) % columns, drone), 0);
}

void main() {
    int drone = first + (gl_InstanceID / shown) * every, age = gl_InstanceID % shown;
    vec4 a = point(drone, age), b = point(drone, age + 1);
    gl_Position = NOWHERE;
    across = 0.0;
    tint = vec4(0.0);
    if (a.w < 0.0 || floor(a.w) != floor(b.w)) return;
    float hot = texelFetch(heats, ivec2((newest - age + columns) % columns, drone), 0)[kind];
    strip(a.xyz, b.xyz, wide, 0.7, 0.0);
    float fade = 1.0 - (float(age) + CORNERS[gl_VertexID].x) / float(shown);
    float glow = air.x + air.y * hot * smoothstep(air.z, 1.0, hot);
    tint = vec4(0.0, 1.0, 0.0, strength * glow * pow(max(fade, 0.0), 1.5));
}
"""
)

WARM_FS = """#version 330
in vec2 at;
uniform sampler2D texture0;
out vec4 colour;
void main() {
    vec3 found = texture(texture0, at).rgb;
    bool nothing = found.b == 0.0;
    float heat = nothing ? 0.1 + 0.05 * at.y : found.r;
    heat += (nothing ? 1.0 : found.b) * 0.75 * (1.0 - exp(-1.1 * found.g));
    colour = vec4(heat, 0.0, 0.0, 1.0);
}
"""

FINISH_FS = (
    """#version 330
in vec2 at;
uniform sampler2D texture0, wide;
uniform vec2 size;
uniform vec4 cool;  // how far the picture gets darker from its left, right, upper and lower edge
uniform float grain;  // changes with every picture
out vec4 colour;
"""
    + IRON
    + """
float chance(vec2 p) { return fract(sin(dot(p, vec2(12.9898, 78.233))) * 43758.5453); }
float edge(float x, float far) { return far > 0.0 ? smoothstep(0.35 * far, far, x) : 1.0; }
void main() {
    float heat = 0.86 * texture(texture0, at).r + 0.3 * texture(wide, at).r;
    vec2 cell = floor(at * size);
    heat += 0.02 * (chance(cell + grain) - 0.5) + 0.012 * (chance(vec2(cell.x, 7.0)) - 0.5);
    heat = 1.12 * (heat - 0.1);
    float clear = edge(at.x, cool.x) * edge(1.0 - at.x, cool.y);
    clear *= edge(1.0 - at.y, cool.z) * edge(at.y, cool.w);
    colour = vec4(iron(heat * mix(0.1, 1.0, clear)), 1.0);
}
"""
)


def iron(heat: np.ndarray) -> np.ndarray:
    """The colours (k, 3) of so much heat (k,), from 0 to 255, as the shader has them."""
    at = np.linspace(0.0, 1.0, len(KNOTS))
    return np.column_stack([np.interp(heat, at, light) for light in zip(*KNOTS, strict=True)])


def tube(start: np.ndarray, end: np.ndarray, thick_m: float, spots: np.ndarray) -> np.ndarray:
    """The corners (k, 9) of a round pipe, open at its ends: where, normal, and the spot (2, 3) of
    the end it belongs to."""
    way = (end - start) / np.linalg.norm(end - start)
    aside = np.cross(way, [1.0, 0.0, 0.0] if abs(way[0]) < 0.7 else [0.0, 1.0, 0.0])
    aside /= np.linalg.norm(aside)
    turn = np.linspace(0.0, 2 * np.pi, SIDES + 1)[:, None]
    out = np.cos(turn) * aside + np.sin(turn) * np.cross(way, aside)
    rings = [
        np.column_stack((at + thick_m * out, out, np.broadcast_to(spot, out.shape)))
        for at, spot in zip((start, end), spots, strict=True)
    ]
    a, b = rings
    return np.stack((a[:-1], b[:-1], b[1:], a[:-1], b[1:], a[1:]), 1).reshape(-1, 9)


def standing(pipes: np.ndarray, joints: np.ndarray, thick_m: float) -> np.ndarray:
    """The corners (k, 9) of the floor and of all pipes (p, 2, 3), with a sleeve at every end that
    is at one of the joints (j, 3)."""
    far, edge = FLOOR_M, FLOOR_M / WARM_FLOOR_M / 2
    flat = [
        [x * far, y * far, 0, 0, 0, -1, 0, 0.5 + x * edge, 0.5 + y * edge]
        for x, y in ((-1, -1), (1, -1), (1, 1), (-1, -1), (1, 1), (-1, 1))
    ]
    parts = [np.array(flat)]
    pipes = pipes.astype(np.float64)
    for i, (start, end) in enumerate(zip(pipes[:, 0], pipes[:, 1], strict=True)):
        row, length = (i + 0.5) / len(pipes), np.linalg.norm(end - start)
        parts.append(tube(start, end, thick_m, np.array([[1, 0, row], [1, 1, row]])))
        for here, way, at, on in ((start, end - start, 0.0, 1.0), (end, start - end, 1.0, -1.0)):
            if np.linalg.norm(joints - here, axis=-1).min(initial=np.inf) > SLEEVE_M:
                continue
            reach = way / length
            spots = np.array([[1, at, row], [1, at + on * SLEEVE_M / length, row]])
            begin = here - 0.6 * JOINT_THICK_M * reach
            parts.append(tube(begin, here + SLEEVE_M * reach, JOINT_THICK_M, spots))
    return np.concatenate(parts).astype(np.float32)


def ground(legs: np.ndarray) -> np.ndarray:
    """How warm the floor is under the way round (gates, points, 3), and how uneven: a picture of
    (FLOOR_PIECES, FLOOR_PIECES, 4)."""
    side = (np.arange(FLOOR_PIECES) + 0.5) / FLOOR_PIECES
    north, east = np.meshgrid(WARM_FLOOR_M * (2 * side - 1), WARM_FLOOR_M * (2 * side - 1))
    way = legs[:, ::2].reshape(-1, 3)
    off = (north[..., None] - way[:, 0]) ** 2 + (east[..., None] - way[:, 1]) ** 2 + way[:, 2] ** 2
    picture = np.zeros((FLOOR_PIECES, FLOOR_PIECES, 4), dtype=np.float32)
    picture[..., 0] = np.exp(-9.0 * off.min(-1))
    random = np.random.default_rng(0)
    for coarse, share in ((8, 0.5), (20, 0.3), (40, 0.2)):  # clouds in three sizes
        cells = np.linspace(0, coarse - 1, FLOOR_PIECES)
        cloud = random.uniform(-0.5, 0.5, (coarse, coarse))
        rows = np.array([np.interp(cells, np.arange(coarse), row) for row in cloud])
        whole = np.array([np.interp(cells, np.arange(coarse), row) for row in rows.T]).T
        picture[..., 1] += share * whole
    return picture


class Thermal:
    """Knows how warm everybody was, and draws the picture. Call begin() before draw() and end()
    after it, then show(), as with a Glow."""

    def __init__(self, swarm: Swarm) -> None:
        self.swarm = swarm  # which knows where everybody was
        self.heats = Numbers(swarm.points, swarm.drones, short=True)
        self.canvases: list[Canvas] = []
        self.stand_program = Program(STAND_VS, STAND_FS)
        self.body_program = Program(BODY_VS, BODY_FS)
        self.air_program = Program(AIR_VS, STRIP_FS)
        self.warm, self.blur = Program(SCREEN_VS, WARM_FS), Program(SCREEN_VS, BLUR_FS)
        self.finish = Program(SCREEN_VS, FINISH_FS)
        self.no_mesh = no_corners()
        self.standing: tuple[Mesh, Numbers, Numbers] | None = None

    def stand(self, pipes: np.ndarray, joints: np.ndarray, legs: np.ndarray) -> None:
        """Puts this track up in place of the last one. Without joints the pipes are the frames of
        gates, which are thinner."""
        if self.standing:
            for old in self.standing:
                old.close()
        self.cold = np.zeros((len(pipes), PIPE_PIECES))
        thick = PIPE_THICK_M if len(joints) else FRAME_THICK_M
        self.standing = (
            Mesh(standing(pipes, joints, thick)),
            Numbers(PIPE_PIECES, len(pipes), smooth=True),
            Numbers(FLOOR_PIECES, FLOOR_PIECES, smooth=True),
        )
        self.standing[2].write(0, ground(legs))
        self.warm_pipes(self.cold)

    def warm_pipes(self, warmth: np.ndarray) -> None:
        """How warm each pipe is along its way: (pipes, PIPE_PIECES), from 0 to 1."""
        if self.standing:
            self.standing[1].write(0, np.repeat(warmth[..., None], 4, 2))

    def pass_moment(self, warm: np.ndarray) -> None:
        """How warm everybody is, as heats() gives it, in the moment that the swarm was just told
        about."""
        self.heats.write(self.swarm.newest, warm[:, None])

    @property
    def size(self) -> tuple[int, int]:
        return self.canvases[0].width, self.canvases[0].height

    def begin(self) -> None:
        wide = round(LINES * rl.get_screen_width() / max(rl.get_screen_height(), 1))
        wide = max(wide // SMALLER * SMALLER, 64)
        if not self.canvases or self.size != (wide, LINES):
            for canvas in self.canvases:
                canvas.close()
            small = wide // SMALLER, LINES // SMALLER
            self.canvases = [
                *(Canvas(wide, LINES) for _ in range(3)),
                *(Canvas(*small) for _ in range(2)),
            ]
        self.canvases[0].begin()

    def draw(
        self,
        kind: Kind,
        eye: rl.Vector3,
        now_s: float,
        shown: int,
        followed: int = -1,
        back: int = 0,
        *,
        astray: Sequence[int] = (),
        close: bool = False,
        alone: bool = False,
        spots: bool = True,
    ) -> None:
        """Call between begin_mode_3d and end_mode_3d. The drones are where they were `back`
        moments before the last that was passed, each with the last `shown` points of its way.
        `followed` is drawn part by part, and if the camera is `close` behind it, so are the
        others. With `alone` there are no others. For ASTRAY, a long way is drawn behind those who
        are `astray`, and for CRASHES the places of crashes, if `spots`."""
        swarm = self.swarm
        self._draw_standing(kind, eye)
        newest = (swarm.newest - back) % swarm.points
        if not alone:
            every = max(swarm.drones // BODIES, 1)
            self._draw_bodies(kind, eye, newest, every // 2, every, parts=close)
        for drone in astray if kind is ASTRAY and not close else ():
            self._draw_bodies(kind, eye, newest, drone, swarm.drones, parts=False)
        if followed >= 0:
            self._draw_bodies(kind, eye, newest, followed, swarm.drones, parts=True)

        every = max(-(-swarm.drones // STREAMS), 1)
        first, streams = (followed, 1) if alone else (0, -(-swarm.drones // every))
        shown = swarm.shortened(STREAK * shown, back)
        # However many are drawn, and however long, together they are as warm.
        strength = min(STREAMS * 26 / (streams * shown), 12.0)
        self._draw_air(kind, newest, shown, [first], every, streams, strength)
        if kind is ASTRAY and not close:
            self._draw_air(
                kind, newest, swarm.shortened(WAYS, back), astray, strength=3.6, wide=0.028
            )
        air = 0.0, 1.0, 0.0
        if kind is CRASHES and spots:
            swarm.draw_crash_map(air, self.size, 0.4)
        if not alone:
            swarm.draw_marks(now_s, MARKS_LAST_S, 1.5, 0.05, air, self.size)

    def _draw_standing(self, kind: Kind, eye: rl.Vector3) -> None:
        if not self.standing:
            return
        mesh, pipes, floor = self.standing
        program = self.stand_program
        program.use(mesh.id)
        program.look_up(pipes=pipes.id, ground=floor.id)
        fast = kind is SPEED
        program.set(
            eye=(eye.x, eye.y, eye.z),
            usual=0.36 if fast else 0.24,
            strength=1.0 if fast else 0.35,
        )
        rl.rl_draw_vertex_array(0, mesh.corners)
        put_away()

    def _draw_bodies(
        self, kind: Kind, eye: rl.Vector3, newest: int, first: int, every: int, *, parts: bool
    ) -> None:
        program, drone = self.body_program, self.swarm.drone
        program.use(drone.id)
        program.look_up(poses=self.swarm.poses.id, heats=self.heats.id)
        program.set(
            eye=(eye.x, eye.y, eye.z),
            first=first,
            every=every,
            newest=newest,
            kind=KINDS.index(kind),
            parts=int(parts),
            least=0.3 if kind is SPEED else 0.25,
        )
        many = -(-(self.swarm.drones - first) // every)
        rl.rl_draw_vertex_array_instanced(0, drone.corners, many)
        put_away()

    def _draw_air(
        self,
        kind: Kind,
        newest: int,
        shown: int,
        drones: Sequence[int],  # and after each of them
        every: int = 1,  # as far on
        many: int = 1,  # so many in all
        strength: float = 1.0,
        wide: float = 0.017,
    ) -> None:
        program = self.air_program
        with program.adding_light(self.no_mesh, self.size):
            rl.rl_disable_depth_test()  # the air is warm in front of a pipe and behind it
            swarm = self.swarm
            program.look_up(routes=swarm.routes.id, poses=swarm.poses.id, heats=self.heats.id)
            program.set(
                newest=newest,
                columns=swarm.points,
                shown=shown,
                every=every,
                kind=KINDS.index(kind),
                air=AIR[kind],
                wide=wide,
                strength=strength,
            )
            for first in drones:
                program.set(first=first)
                rl.rl_draw_vertex_array_instanced(0, 6, many * shown)
            rl.rl_enable_depth_test()

    def end(self) -> None:
        full, warm, other, one, two = self.canvases
        full.end()
        self._pass(self.warm, full, warm)
        # Wide first, because the softening after it uses the picture up.
        for source, goal, step in (
            (warm, one, (1.45 / one.width, 0.0)),
            (one, two, (0.0, 1.45 / one.height)),
            (warm, other, (0.38 / warm.width, 0.0)),
            (other, warm, (0.0, 0.38 / warm.height)),
        ):
            self._pass(self.blur, source, goal, step=step)

    @staticmethod
    def _pass(
        program: Program, source: Canvas, goal: Canvas, **values: float | tuple[float, ...]
    ) -> None:
        goal.begin()
        rl.begin_shader_mode(program.shader)
        program.set(**values)
        source.draw(goal.width, goal.height)
        rl.end_shader_mode()
        goal.end()

    def show(self, cool: tuple[float, float, float, float], grain: float) -> None:
        """Puts the finished picture in the window, darker towards the edges where something is to
        be read: `cool` is how far in from the left, right, top and bottom, as shares."""
        soft, wide = self.canvases[1], self.canvases[4]
        shader = self.finish.shader
        rl.begin_shader_mode(shader)
        width, height = self.size
        self.finish.set(cool=cool, grain=grain, size=(float(width), float(height)))
        rl.set_shader_value_texture(shader, self.finish.place("wide"), wide.texture)
        soft.draw(rl.get_screen_width(), rl.get_screen_height())
        rl.end_shader_mode()
