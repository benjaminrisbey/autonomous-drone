"""The pipes of a track as they are, of white plastic with pink joints, in the light of the room
they are in, and the ground. For playback.py: the other windows draw them as lines of light."""

import math

import numpy as np
import pyray as rl
from raylib.defines import RL_FLOAT  # pyray has it too, but not in its list of names

from air65.tracks.circuit import AT_JOINT_M, JOINT_RADIUS_M, PIPE_RADIUS_M
from air65.vision.pipework import MAGENTA

from .look import LOOK, SHOWN, Look
from .rooms import GAIN
from .shaders import Numbers, Program, no_corners, pointer, put_away
from .shine import DEVELOPED, Shine

SIDES, PIECE_M = 24, 0.02  # of a pipe
WHITE, PINK = (0.86, 0.86, 0.83), MAGENTA  # of white light, how much they send back
COLLAR_M, LIP_M = 0.007, 0.0018  # the ring at the mouth of a joint: how long, and how much thicker
DIM = 0.8  # seen from outside the drone, or its light would be lost in front of a bright pipe

PIPE_VS = (
    """#version 330
layout(location = 0) in vec3 corner;
layout(location = 1) in vec3 outward;
layout(location = 2) in vec3 paint;
layout(location = 3) in vec3 where;
uniform mat4 mvp;
out vec3 tint, facing, place, mark;
out float angle;
"""
    + LOOK
    + """
void main() {
    tint = paint;
    facing = outward;
    place = corner;
    mark = where;
    angle = 0.0;
    gl_Position = lens.x > 0.0 ? through_lens(corner, angle) : mvp * vec4(corner, 1.0);
}
"""
)

PIPE_FS = (
    """#version 330
in vec3 tint, facing, place;
in vec3 mark;  // metres along the pipe, metres round it, and its number, or -1 for a joint
in float angle;
uniform vec3 eye;
uniform sampler2D soft, gloss;
uniform float turn;
out vec4 colour;
"""
    + SHOWN
    + DEVELOPED
    + """
vec2 at(vec3 way) {  // where that is in the panorama
    float c = cos(turn), s = sin(turn);
    vec2 flat_way = vec2(c * way.x + s * way.z, c * way.z - s * way.x);
    return vec2(atan(flat_way.y, flat_way.x) / 6.28318 + 0.5,
        clamp(0.5 - asin(clamp(way.y, -1.0, 1.0)) / 3.14159, 0.02, 0.98));
}
float chance(vec2 p) { return fract(sin(dot(p, vec2(12.9898, 78.233))) * 43758.547); }
float blotches(vec2 p) {
    vec2 cell = floor(p), u = p - cell;
    u = u * u * (3.0 - 2.0 * u);
    return mix(mix(chance(cell), chance(cell + vec2(1, 0)), u.x),
        mix(chance(cell + vec2(0, 1)), chance(cell + vec2(1, 1)), u.x), u.y);
}
void main() {
    if (angle > 2.4) discard;  // behind the lens
    vec3 out_ = normalize(facing), back = normalize(eye - place), base = tint;
    vec2 spot = mark.xy + 7.3 * mark.z;
    float smudge = blotches(spot * vec2(14.0, 60.0)), worn = blotches(spot * vec2(90.0, 700.0));
    base *= 1.0 - 0.09 * smudge - 0.10 * smoothstep(0.72, 0.95, worn);
    if (mark.z >= 0.0) {  // what the maker prints on a pipe, once in every 30 cm
        float along = mod(spot.x, 0.3), up = (mark.y - 0.012) / 0.0045;
        vec2 letter = vec2(floor(along / 0.0035), floor(up * 5.0));
        float ink = step(0.0, up) * step(up, 1.0) * step(along, 0.13)
            * step(0.45, chance(letter + mark.z)) * step(0.22, fract(along / 0.0035));
        float fine = fwidth(mark.x) / 0.0035;  // too small to be read, it is a grey line
        ink = mix(ink, 0.45 * step(0.0, up) * step(up, 1.0) * step(along, 0.13),
            clamp(fine, 0.0, 1.0));
        base = mix(base, vec3(0.1, 0.13, 0.25), 0.55 * ink);
    }
    float floor_near = mix(0.45, 1.0, smoothstep(0.0, 0.05, place.y));
    vec3 light = base * floor_near * texture(soft, at(out_)).rgb;
    float rim = pow(1.0 - clamp(dot(out_, back), 0.0, 1.0), 5.0);
    vec3 mirrored = min(texture(gloss, at(reflect(-back, out_))).rgb, vec3(4.0));
    light += (0.045 + 0.4 * rim) * (1.0 - 0.5 * worn) * floor_near * mirrored;
    colour = vec4(light_for(developed(light)), 1.0);
}
"""
)

GROUND_VS = """#version 330
uniform vec4 area;
out vec2 spot;
const vec2 CORNERS[6] = vec2[6](
    vec2(-1, -1), vec2(1, -1), vec2(1, 1), vec2(-1, -1), vec2(1, 1), vec2(-1, 1));
void main() {
    spot = CORNERS[gl_VertexID];
    gl_Position = vec4(area.xy + area.zw * spot, 0.0, 1.0);
}
"""

GROUND_FS = (
    """#version 330
in vec2 spot;
out vec4 colour;
"""
    + LOOK
    + SHOWN
    + """
void main() {
    vec3 way = normalize(way_at(spot)), sky = mix(vec3(0.075, 0.085, 0.1), vec3(0.03),
        clamp(way.y * 1.5, 0.0, 1.0));
    vec3 paint = sky;
    if (way.y < -1e-3 && eye.y > 0.0) {
        float far = -eye.y / way.y;
        vec2 at = eye.xz + far * way.xz, wide = max(fwidth(at), vec2(1e-5));
        vec2 off = abs(fract(at - 0.5) - 0.5) / wide;  // from the next line, in pixels
        float line = 1.0 - smoothstep(0.6, 2.2, min(off.x, off.y));
        line *= 1.0 - smoothstep(0.15, 0.5, max(wide.x, wide.y));  // too fine to be seen there
        vec3 floor_paint = mix(vec3(0.085, 0.095, 0.11), vec3(0.3, 0.33, 0.38), line);
        paint = mix(sky, floor_paint, exp(-far / 25.0));
    }
    colour = vec4(light_for(paint), 1.0);
}
"""
)


def _round(way: np.ndarray) -> np.ndarray:
    """Ways (SIDES + 1, 3) that all are square to this one, once round it."""
    one = np.cross(way, [0.0, 1.0, 0.0] if abs(way[1]) < 0.9 else [1.0, 0.0, 0.0])
    one /= np.linalg.norm(one)
    turn = np.linspace(0, 2 * math.pi, SIDES + 1)[:, None]
    return np.cos(turn) * one + np.sin(turn) * np.cross(way, one)


def tube(
    begin: np.ndarray, end: np.ndarray, radius: float, paint: tuple[float, ...], number: int = -1
) -> np.ndarray:
    """Triangles (3 k, 12) round the way from one place to the other: corner, outward, paint, and
    how far along and round it that is, with its number."""
    way = end - begin
    long = float(np.linalg.norm(way))
    way = way / max(long, 1e-9)
    outward = _round(way)
    along = np.linspace(0, long, max(math.ceil(long / PIECE_M), 1) + 1)[:, None, None]
    corners = begin + along * way + radius * outward
    round_ = np.linspace(0, 2 * math.pi * radius, SIDES + 1)[None, :, None]
    mark = np.concatenate(np.broadcast_arrays(along, round_, np.float64(number)), -1)
    return _quads(corners, np.broadcast_to(outward, corners.shape), paint, mark)


def ring(
    middle: np.ndarray, way: np.ndarray, radii: tuple[float, float], paint: tuple[float, ...]
) -> np.ndarray:
    """A flat one that faces this way."""
    corners = middle + np.array(radii)[:, None, None] * _round(way)
    return _quads(corners, np.broadcast_to(way, corners.shape), paint)


def ball(middle: np.ndarray, radius: float, paint: tuple[float, ...]) -> np.ndarray:
    up, round_ = np.linspace(-math.pi / 2, math.pi / 2, 13), np.linspace(0, 2 * math.pi, SIDES + 1)
    flat, turn = np.meshgrid(up, round_, indexing="ij")
    outward = np.stack((np.cos(flat) * np.cos(turn), np.sin(flat), np.cos(flat) * np.sin(turn)), -1)
    return _quads(middle + radius * outward, outward, paint)


def mouth(joint: np.ndarray, end: np.ndarray, paint: tuple[float, ...]) -> list[np.ndarray]:
    """The arm of a joint that holds a pipe, with a thicker ring where the pipe goes in."""
    way = end - joint
    long = float(np.linalg.norm(way))
    if long < COLLAR_M:
        return []
    way, wide = way / long, JOINT_RADIUS_M + LIP_M
    begin = end - COLLAR_M * way
    return [
        tube(joint, end, JOINT_RADIUS_M, paint),
        tube(begin, end, wide, paint),
        ring(begin, -way, (JOINT_RADIUS_M, wide), paint),
        ring(end, way, (PIPE_RADIUS_M, wide), paint),
    ]


def _quads(
    corners: np.ndarray,
    outward: np.ndarray,
    paint: tuple[float, ...],
    mark: np.ndarray | None = None,
) -> np.ndarray:
    if mark is None:
        mark = np.concatenate(
            (corners[..., :2] + corners[..., 2:], -np.ones_like(corners[..., :1])), -1
        )
    all_ = np.concatenate((corners, outward, np.broadcast_to(paint, corners.shape), mark), -1)
    a, b, c, d = all_[:-1, :-1], all_[:-1, 1:], all_[1:, 1:], all_[1:, :-1]
    return np.stack((a, b, c, a, c, d), 2).reshape(-1, 12).astype(np.float32)


def in_raylib(places: np.ndarray) -> np.ndarray:
    """North, east, down as x, y up, z."""
    return places[..., [0, 2, 1]] * (1.0, -1.0, 1.0)


def pipework(pipes: np.ndarray, joints: np.ndarray) -> np.ndarray:
    """Pipes (p, 2, 3) and joints (j, 3) in the simulator's axes, as triangles in Raylib's. A joint
    has an arm round every pipe that it holds."""
    pipes, joints = in_raylib(pipes), in_raylib(joints)
    parts = [ball(joint, JOINT_RADIUS_M, PINK) for joint in joints]
    for number, (begin, end) in enumerate(pipes):
        parts.append(tube(begin, end, PIPE_RADIUS_M, WHITE, number))
        long = max(float(np.linalg.norm(end - begin)), 1e-9)
        for joint in joints:
            along = float((joint - begin) @ (end - begin)) / long
            nearest = begin + np.clip(along, 0, long) * (end - begin) / long
            if np.linalg.norm(nearest - joint) < AT_JOINT_M / 2:
                for held in np.clip([along - AT_JOINT_M, along + AT_JOINT_M], 0, long) / long:
                    parts += mouth(nearest, begin + held * (end - begin), PINK)
    return np.concatenate(parts) if parts else np.zeros((0, 12), dtype=np.float32)


class Pipes:
    """Draws the pipes of one track."""

    def __init__(self, pipes: np.ndarray, joints: np.ndarray) -> None:
        mesh = pipework(pipes, joints)
        self.corners, self.program = len(mesh), Program(PIPE_VS, PIPE_FS)
        self.mesh = rl.rl_load_vertex_array()
        rl.rl_enable_vertex_array(self.mesh)
        self.buffer = rl.rl_load_vertex_buffer(pointer(mesh), mesh.nbytes, False)
        for place in range(4):
            rl.rl_set_vertex_attribute(place, 3, RL_FLOAT, False, mesh.strides[0], 12 * place)
            rl.rl_enable_vertex_attribute(place)
        rl.rl_disable_vertex_array()
        self.many = len(pipes)
        self.ends = Numbers(max(self.many, 1), 2)  # for their shadows
        if self.many:
            ends = in_raylib(pipes).swapaxes(0, 1)
            self.ends.write(0, np.concatenate((ends, np.ones_like(ends[..., :1])), -1))

    def draw(self, look: Look, area: tuple[float, float, float, float], shine: Shine) -> None:
        self.program.use(self.mesh)
        shine.tell(self.program)
        look.tell(self.program, area)
        self.program.set(dim=1.0 if look.bends else DIM, gain=GAIN)
        rl.rl_draw_vertex_array(0, self.corners)
        put_away()

    def close(self) -> None:
        rl.rl_unload_vertex_array(self.mesh)
        rl.rl_unload_vertex_buffer(self.buffer)
        rl.rl_unload_texture(self.ends.id)
        rl.unload_shader(self.program.shader)


class Ground:
    """A dark floor with a line every metre, and what is above it. Draw it before anything else."""

    def __init__(self) -> None:
        self.program, self.mesh = Program(GROUND_VS, GROUND_FS), no_corners()

    def draw(self, look: Look, area: tuple[float, float, float, float]) -> None:
        self.program.use(self.mesh)
        look.tell(self.program, area)
        rl.rl_disable_depth_test()
        rl.rl_draw_vertex_array(0, 6)
        rl.rl_enable_depth_test()
        put_away()
