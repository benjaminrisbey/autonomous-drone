"""The pipes of a track as they are, white with pink joints, and the ground. For playback.py: the
other windows draw them as lines of light."""

import math

import numpy as np
import pyray as rl
from raylib.defines import RL_FLOAT  # pyray has it too, but not in its list of names

from air65.tracks.circuit import AT_JOINT_M, JOINT_RADIUS_M, PIPE_RADIUS_M

from .look import LOOK, SHOWN, Look
from .shaders import Program, no_corners, pointer, put_away

SIDES, PIECE_M = 14, 0.02  # of a pipe
WHITE, PINK = (0.95, 0.95, 0.96), (0.95, 0.14, 0.82)

PIPE_VS = (
    """#version 330
layout(location = 0) in vec3 corner;
layout(location = 1) in vec3 outward;
layout(location = 2) in vec3 paint;
uniform mat4 mvp;
out vec3 tint, facing;
out float angle;
"""
    + LOOK
    + """
void main() {
    tint = paint;
    facing = outward;
    angle = 0.0;
    gl_Position = lens.x > 0.0 ? through_lens(corner, angle) : mvp * vec4(corner, 1.0);
}
"""
)

PIPE_FS = (
    """#version 330
in vec3 tint, facing;
in float angle;
out vec4 colour;
"""
    + SHOWN
    + """
void main() {
    if (angle > 2.4) discard;  // behind the lens
    float lit = 0.84 + 0.16 * dot(normalize(facing), normalize(vec3(0.35, 0.9, 0.25)));
    colour = vec4(light_for(tint * lit), 1.0);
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


def tube(begin: np.ndarray, end: np.ndarray, radius: float, paint: tuple[float, ...]) -> np.ndarray:
    """Triangles (3 k, 9) round the way from one place to the other: corner, outward, paint."""
    way = end - begin
    long = float(np.linalg.norm(way))
    way = way / max(long, 1e-9)
    one = np.cross(way, [0.0, 1.0, 0.0] if abs(way[1]) < 0.9 else [1.0, 0.0, 0.0])
    one /= np.linalg.norm(one)
    round_ = np.linspace(0, 2 * math.pi, SIDES + 1)[:, None]
    outward = np.cos(round_) * one + np.sin(round_) * np.cross(way, one)
    along = np.linspace(0, long, max(math.ceil(long / PIECE_M), 1) + 1)[:, None, None]
    corners = begin + along * way + radius * outward
    return _quads(corners, np.broadcast_to(outward, corners.shape), paint)


def ball(middle: np.ndarray, radius: float, paint: tuple[float, ...]) -> np.ndarray:
    up, round_ = np.linspace(-math.pi / 2, math.pi / 2, 9), np.linspace(0, 2 * math.pi, SIDES + 1)
    flat, turn = np.meshgrid(up, round_, indexing="ij")
    outward = np.stack((np.cos(flat) * np.cos(turn), np.sin(flat), np.cos(flat) * np.sin(turn)), -1)
    return _quads(middle + radius * outward, outward, paint)


def _quads(corners: np.ndarray, outward: np.ndarray, paint: tuple[float, ...]) -> np.ndarray:
    all_ = np.concatenate((corners, outward, np.broadcast_to(paint, corners.shape)), -1)
    a, b, c, d = all_[:-1, :-1], all_[:-1, 1:], all_[1:, 1:], all_[1:, :-1]
    return np.stack((a, b, c, a, c, d), 2).reshape(-1, 9).astype(np.float32)


def pipework(pipes: np.ndarray, joints: np.ndarray) -> np.ndarray:
    """Pipes (p, 2, 3) and joints (j, 3) in the simulator's axes, as triangles in Raylib's. A joint
    holds a piece of every pipe that ends in it."""
    pipes, joints = (x[..., [0, 2, 1]] * (1.0, -1.0, 1.0) for x in (pipes, joints))
    parts = [ball(joint, JOINT_RADIUS_M * 1.15, PINK) for joint in joints]
    for begin, end in pipes:
        parts.append(tube(begin, end, PIPE_RADIUS_M, WHITE))
        long = float(np.linalg.norm(end - begin))
        for joint in joints:
            along = float((joint - begin) @ (end - begin)) / max(long, 1e-9)
            nearest = begin + np.clip(along, 0, long) * (end - begin) / max(long, 1e-9)
            if np.linalg.norm(nearest - joint) < AT_JOINT_M / 2:
                held = np.clip([along - AT_JOINT_M, along + AT_JOINT_M], 0, long) / max(long, 1e-9)
                ends = (begin + share * (end - begin) for share in held)
                parts.append(tube(*ends, JOINT_RADIUS_M, PINK))
    return np.concatenate(parts) if parts else np.zeros((0, 9), dtype=np.float32)


class Pipes:
    """Draws the pipes of one track."""

    def __init__(self, pipes: np.ndarray, joints: np.ndarray) -> None:
        mesh = pipework(pipes, joints)
        self.corners, self.program = len(mesh), Program(PIPE_VS, PIPE_FS)
        self.mesh = rl.rl_load_vertex_array()
        rl.rl_enable_vertex_array(self.mesh)
        self.buffer = rl.rl_load_vertex_buffer(pointer(mesh), mesh.nbytes, False)
        for place in range(3):
            rl.rl_set_vertex_attribute(place, 3, RL_FLOAT, False, mesh.strides[0], 12 * place)
            rl.rl_enable_vertex_attribute(place)
        rl.rl_disable_vertex_array()

    def draw(self, look: Look, area: tuple[float, float, float, float]) -> None:
        self.program.use(self.mesh)
        look.tell(self.program, area)
        rl.rl_draw_vertex_array(0, self.corners)
        put_away()

    def close(self) -> None:
        rl.rl_unload_vertex_array(self.mesh)
        rl.rl_unload_vertex_buffer(self.buffer)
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
