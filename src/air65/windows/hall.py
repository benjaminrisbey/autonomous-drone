"""The scanned room that a run was flown in, drawn with Raylib round the track.

A room is a picture of everything round one spot, with how far away each part of it is. Here that
becomes a skin of small triangles. What could not be seen from the spot is not known, so behind a
pillar the skin is drawn out."""

import math
from pathlib import Path

import numpy as np
import pyray as rl
import torch
from raylib.defines import RL_FLOAT  # pyray has it too, but not in its list of names

from air65.tracks.circuit import PIPE_RADIUS_M

from .look import LOOK, SHOWN, Look
from .rooms import GAIN, Scan
from .shaders import Numbers, Program, pointer, put_away
from .shine import DEVELOPED, SHADOW, Shine
from .solid import Pipes

HIGH, WIDE = 240, 480  # pieces of the skin, up and round
FARTHEST_M = 60.0
DIM = 0.5  # seen from outside the drone, or its light would be lost in front of a bright wall

SKIN_VS = (
    """#version 330
layout(location = 0) in vec3 corner;
layout(location = 1) in vec2 where;
uniform mat4 mvp;
out vec2 at;
out vec3 place;
out float angle;
"""
    + LOOK
    + """
void main() {
    at = where;
    place = corner;
    angle = 0.0;
    gl_Position = lens.x > 0.0 ? through_lens(corner, angle) : mvp * vec4(corner, 1.0);
}
"""
)

SKIN_FS = (
    """#version 330
in vec2 at;
in vec3 place;
in float angle;
uniform sampler2D light;
uniform vec3 eye;
out vec4 colour;
"""
    + SHOWN
    + DEVELOPED
    + SHADOW
    + """
void main() {
    if (angle > 2.4) discard;  // behind the lens
    vec3 facing = normalize(cross(dFdx(place), dFdy(place)) + 1e-12);
    if (dot(facing, eye - place) < 0.0) facing = -facing;
    vec3 seen = texture(light, at).rgb * left_by_pipes(place, facing);
    colour = vec4(light_for(developed(seen)), 1.0);
}
"""
)


def skin(near: np.ndarray, spot: np.ndarray, turn: float, size: float) -> np.ndarray:
    """Triangles (3 k, 5): each corner in Raylib's axes, and where in the panorama it is. `near` is
    one over the distance from the spot for each pixel, in metres of a room of size 1."""
    rows, columns = near.shape
    row, column = np.linspace(0, rows, HIGH + 1), np.linspace(0, columns, WIDE + 1)
    # The mean of the pixels that meet at a corner, or edges would be as jagged as they are.
    above, below = (np.clip(row + shift, 0, rows - 1).astype(int) for shift in (-1, 0))
    left, right = ((column + shift).astype(int) % columns for shift in (-1, 0))
    mean = sum(near[np.ix_(r, c)] for r in (above, below) for c in (left, right)) / 4
    down, round_ = (row / rows - 0.5) * math.pi, (column / columns - 0.5) * 2 * math.pi + turn
    flat = np.cos(down)[:, None]
    ways = np.stack(
        (
            flat * np.cos(round_),
            flat * np.sin(round_),
            np.broadcast_to(np.sin(down)[:, None], mean.shape),
        ),
        -1,
    )
    places = spot + ways * np.minimum(size / np.maximum(mean, 1e-6), FARTHEST_M)[..., None]
    corners = np.empty((*mean.shape, 5), dtype=np.float32)
    corners[..., 0], corners[..., 1], corners[..., 2] = (
        places[..., 0],
        -places[..., 2],
        places[..., 1],
    )
    corners[..., 3], corners[..., 4] = (column / columns)[None], (row / rows)[:, None]
    a, b, c, d = corners[:-1, :-1], corners[:-1, 1:], corners[1:, 1:], corners[1:, :-1]
    return np.stack((a, b, c, a, c, d), 2).reshape(-1, 5)


class Hall:
    """Draws the scanned room of a kept run."""

    @classmethod
    def of(cls, path: Path) -> "Hall | None":
        """The room in this file, the place.pt of a kept run, or None if it was a made-up one."""
        kept = torch.load(path, map_location="cpu", weights_only=True)
        if not kept.get("rooms"):
            return None
        room, scene = kept["rooms"], kept["scene"]
        which = int(scene["which"][0])
        light, near = (room[name][which].float().numpy() for name in ("light", "near"))
        scan = Scan(light, near, float(room["height_m"][which]))
        turn, size = float(scene["turn"][0]), float(scene["size"][0])
        return cls(scan, scene["spot"][0].numpy(), turn, size)

    def __init__(self, scan: Scan, spot: np.ndarray, turn: float, size: float) -> None:
        mesh, light = skin(scan.near, spot, turn, size), scan.light
        self.shine = Shine(light, turn)
        self.corners = len(mesh)
        self.program = Program(SKIN_VS, SKIN_FS)
        self.light = Numbers(light.shape[1], light.shape[0])
        self.light.write(0, np.dstack((light, np.ones(light.shape[:2], dtype=np.float32))))
        texture = rl.Texture(self.light.id, self.light.width, self.light.height, 1, self.light.kind)
        rl.set_texture_filter(texture, rl.TextureFilter.TEXTURE_FILTER_BILINEAR)
        self.mesh = rl.rl_load_vertex_array()
        rl.rl_enable_vertex_array(self.mesh)
        self.buffer = rl.rl_load_vertex_buffer(pointer(mesh), mesh.nbytes, False)
        for place, (numbers, begins) in enumerate(((3, 0), (2, 12))):
            rl.rl_set_vertex_attribute(place, numbers, RL_FLOAT, False, mesh.strides[0], begins)
            rl.rl_enable_vertex_attribute(place)
        rl.rl_disable_vertex_array()

    def draw(
        self, look: Look, area: tuple[float, float, float, float], pipes: Pipes | None
    ) -> None:
        """With the shadows of these pipes. Call between begin_mode_3d and end_mode_3d, before what
        glows."""
        self.program.use(self.mesh)
        self.program.look_up(light=self.light.id, **({"pipes": pipes.ends.id} if pipes else {}))
        self.program.set(many=pipes.many if pipes else 0, thick=PIPE_RADIUS_M, lamp=self.shine.lamp)
        look.tell(self.program, area)
        self.program.set(dim=1.0 if look.bends else DIM, gain=GAIN)
        rl.rl_draw_vertex_array(0, self.corners)
        put_away()

    def close(self) -> None:
        rl.rl_unload_vertex_array(self.mesh)
        rl.rl_unload_vertex_buffer(self.buffer)
        rl.rl_unload_texture(self.light.id)
        self.shine.close()
        rl.unload_shader(self.program.shader)
