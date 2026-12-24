"""Draws many drones and their routes with Raylib, quickly.

Python is too slow to hand over every line. So the positions go to the graphics card as pictures
whose pixels are numbers, and the shaders look up there where each drone is and has been.

The simulator's axes are north, east, down. Raylib's are x, y up, z: north, up, east.
"""

import math

import numpy as np
import pyray as rl
from raylib.defines import RL_FLOAT  # pyray has it too, but not in its list of names

from air65.paths import SMALL_MODEL

from .crowd import FASTEST_MPS, Moment
from .shaders import COMMON, STRIP, STRIP_FS, Numbers, Program, no_corners, pointer, put_away

MARKS = 4096  # places of crashes that are remembered
MAP_LIGHT = 40.0  # of all of them together, on the crash map
LATER_S = 1e6  # than any crash

# Colours of light: how much red, green and blue. More of it on one place turns pale.
MAGENTA = (1.0, 0.17, 0.72)
BLUE = (0.1, 0.62, 1.0)  # of what is set apart: the quickest drone's lap, the second of two flights
PIPE_WHITE = (0.75, 0.88, 1.0)
CRASHED = (1.0, 0.42, 0.12)
CLOSE, ASTRAY = (1.0, 0.95, 0.9), (0.12, 1.0, 0.55)  # to a pipe, and from its own place
SMOOTH = 4  # straight pieces from one moment to the next, so that routes look round
MOST_PIECES = 130_000  # of all routes together, before the long ones get fewer than that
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
uniform int newest, columns, shown, followed;
uniform int first, every;  // which drones: this one, and every so many after it
uniform int parts;  // straight ones that each piece of the way between two moments is drawn in
uniform float ahead;  // how long ago the newest moment was, if one moment to the next is 1
uniform float strength;
uniform vec3 usual, bad, close, lost;
uniform bool marked;  // whether the troubles are shown
out vec4 tint;

int column(int age) { return (newest - age + 1 + columns) % columns; }

vec4 point(int drone, int age) {  // the first is where the drone is drawn
    if (age == 0) return texelFetch(poses, ivec2(0, drone), 0);
    return texelFetch(routes, ivec2(column(age), drone), 0);
}

bool together(vec4 a, vec4 b) { return a.w >= 0.0 && floor(a.w) == floor(b.w); }  // one flight

bool begins(int drone, int age) {
    return age == (ahead > 0.02 ? 0 : 1) || !together(point(drone, age - 1), point(drone, age));
}

bool stops(int drone, int age) {
    return age >= shown || !together(point(drone, age), point(drone, age + 1));
}

// Where a drone was `part` of the way from one moment to the one before it, on a smooth curve
// through all the places that are known.
vec3 way(int drone, int age, int part) {
    if (part < 0) { age -= 1; part += parts; }
    if (part > parts) { age += 1; part -= parts; }
    vec3 a = point(drone, age).xyz, b = point(drone, age + 1).xyz;
    float share = float(part) / float(parts), took = age == 0 ? ahead : 1.0;
    vec3 leaves = (b - a) / took, comes = leaves;  // how it moves at a and at b
    if (!begins(drone, age)) {
        float before = age == 1 ? ahead : 1.0;
        vec3 earlier = (a - point(drone, age - 1).xyz) / before;
        leaves = (leaves * before + earlier * took) / (before + took);
    }
    if (!stops(drone, age + 1)) {
        comes = (comes + (point(drone, age + 2).xyz - b) * took) / (1.0 + took);
    }
    vec3 way = b - a;
    leaves = leaves * took - way;
    comes = way - comes * took;
    return a + share * way + share * (1.0 - share) * ((1.0 - share) * leaves + share * comes);
}

void main() {
    int drone = first + every * (gl_InstanceID / (shown * parts));
    int piece = gl_InstanceID % (shown * parts);
    int age = piece / parts, part = piece % parts;
    vec4 a = point(drone, age), b = point(drone, age + 1);
    gl_Position = NOWHERE;
    across = 0.0;
    beyond = vec2(-1.0);
    thin = 1.0;
    tint = vec4(0.0);
    if (!together(a, b) || (age == 0 && !begins(drone, 0))) return;
    bvec2 ends = bvec2(part == 0 && begins(drone, age),
                       part == parts - 1 && stops(drone, age + 1));
    vec3 from = way(drone, age, part), to = way(drone, age, part + 1);
    vec3 before = ends.x ? from : way(drone, age, part - 1);
    vec3 after = ends.y ? to : way(drone, age, part + 2);
    strip(before, from, to, after, ends, 0.007, 0.9);

    float share = (float(part) + CORNERS[gl_VertexID].x) / float(parts);
    float fade = 1.0 - (float(age) + share) / float(shown);
    float fast = 0.35 + 0.65 * min(mix(fract(a.w), fract(b.w), share) * FASTEST / FULL, 1.0);
    bool lead = drone == followed;
    // Not all alike, so that single drones can be told apart in a dense stream.
    float own = 0.25 + 3.5 * pow(fract(sin(float(drone) * 12.9898) * 43758.5453), 6.0);
    vec4 now = texelFetch(poses, ivec2(0, drone), 0);
    bool crashed = texelFetch(poses, ivec2(2, drone), 0).w > 0.0 && floor(now.w) == floor(a.w);
    vec3 light = mix(usual, vec3(1.0, 0.8, 0.95), clamp(0.3 * own - 0.2, 0.0, 0.8));
    tint = vec4(crashed ? bad : light, fade * strength * (lead ? 2.5 : own * fast));
    if (marked && !crashed) {
        vec2 trouble = mix(texelFetch(troubles, ivec2(column(max(age, 1)), drone), 0).xy,
                           texelFetch(troubles, ivec2(column(age + 1), drone), 0).xy, share);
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
uniform int followed, first, every;  // as for the routes
uniform vec3 aside;  // how far from its place to draw it, m
uniform vec3 spirit;  // the light of a drone that isn't there, or black
out vec4 tint;

vec3 turned(vec4 q, vec3 v) { return v + 2.0 * cross(q.yzw, cross(q.yzw, v) + q.x * v); }

void main() {
    int drone = first + every * gl_InstanceID;
    vec4 place = texelFetch(poses, ivec2(0, drone), 0);
    vec4 attitude = texelFetch(poses, ivec2(1, drone), 0);
    vec4 motion = texelFetch(poses, ivec2(2, drone), 0);
    vec3 at = place.xyz + aside + turned(attitude, corner * size);
    gl_Position = mvp * vec4(up_is_y(at), 1.0);
    float light = 0.55 + 0.45 * max(0.0, dot(up_is_y(turned(attitude, normal)),
                                             normalize(vec3(0.3, 1.0, 0.4))));
    vec3 base = paint;
    if (drone == followed) base = mix(paint, vec3(1.0), 0.7);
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


def rows(drones: int, followed: int, every: int) -> list[tuple[int, int, int]]:
    """Which of them to draw, as in Swarm.draw(): the first of a row, every how many there is
    another, and how many that makes. The graphics card is only told of these, because it would
    spend a lot of time on each that it has to leave out."""
    some = [(0, every, math.ceil(drones / every))] if every else []
    if followed >= 0 and not (every and followed % every == 0):
        some.append((followed, 1, 1))
    return some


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

    def forget(self, drones: int | None = None) -> None:
        """Clears the routes and the crash marks. From then on there may be fewer drones than there
        is room for."""
        self.drones = drones or self.drones
        self.was_down = np.zeros(self.drones, dtype=bool)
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
        ahead: float = 0.0,
        marked: bool = False,
    ) -> None:
        """Call between begin_mode_3d and end_mode_3d, on a glow.Canvas. `shown` is how many points
        of each route to draw, `strength` how bright they are, `followed` a drone to pick out. With
        `every` 20, only one drone in 20 is drawn, and with 0 only the one that is picked out.
        Without `bodies`, only their routes are. `marked` shows the troubles that were passed. The
        drones are where they were `back` moments before the last that was passed, or by the share
        `ahead` of a moment later."""
        if bodies:
            self.draw_bodies(followed, every)

        shown = max(1, min(shown, self.points - 1, self.known - back - 1))
        some = rows(self.drones, followed, every)
        pieces = shown * sum(count for *_, count in some)
        parts = min(max(MOST_PIECES // max(pieces, 1), 1), SMOOTH)
        with self.route_program.adding_light(self.no_mesh):
            self.route_program.look_up(
                routes=self.routes.id, poses=self.poses.id, troubles=self.troubles.id
            )
            self.route_program.set(
                newest=(self.newest - back) % self.points,
                columns=self.points,
                shown=shown,
                parts=parts,
                ahead=ahead,
                followed=followed,
                strength=strength,
                usual=MAGENTA,
                bad=CRASHED,
                close=CLOSE,
                lost=ASTRAY,
                marked=int(marked),
            )
            for first, step, count in some:
                self.route_program.set(first=first, every=step)
                rl.rl_draw_vertex_array_instanced(0, 6, count * shown * parts)

        if every:
            self._draw_marks(now_s, marks_last_s, 1.2, 0.05)

    def draw_bodies(self, followed: int = -1, every: int = 1, size: float = 1.0) -> None:
        """The drones alone, `size` times as big as they are."""
        self.drone_program.use(self.mesh)
        self.drone_program.look_up(poses=self.poses.id)
        nothing = (0.0, 0.0, 0.0)
        self.drone_program.set(size=size, followed=followed, aside=nothing, spirit=nothing)
        for first, step, count in rows(self.drones, followed, every):
            self.drone_program.set(first=first, every=step)
            rl.rl_draw_vertex_array_instanced(0, self.corners, count)
        put_away()

    def draw_spirit(
        self,
        drone: int,
        aside: tuple[float, ...],
        light: tuple[float, float, float],
        size: float = 1.0,
    ) -> None:
        """This drone once more, all of light, so many metres (north, east, down) from where it
        is. Call it where draw() is called."""
        with self.drone_program.adding_light(self.mesh):
            self.drone_program.look_up(poses=self.poses.id)
            self.drone_program.set(size=size, followed=drone, aside=aside, spirit=light)
            self.drone_program.set(first=drone, every=1)
            rl.rl_draw_vertex_array_instanced(0, self.corners, 1)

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
