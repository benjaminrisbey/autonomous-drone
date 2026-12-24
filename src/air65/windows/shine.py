"""How the light of a room falls on the pipes in it, and which shadows they throw. For playback.py.

The light that a surface gets from all round, and what a slightly rough one mirrors, are worked out
once from the room's panorama. The shadows are worked out for each pixel.
"""

import math

import numpy as np
import pyray as rl

from .shaders import Numbers, Program

SOFT, GLOSS = (32, 64), (90, 180)  # pixels of what is kept: high, wide
LAMP = 0.35  # rad round the brightest way that count as the lamp
LOWEST = math.sin(math.radians(25))  # A window lower than this throws shadows too long to be known.

# For the pixels of whatever stands in the room.
DEVELOPED = """
uniform float dim, gain;
vec3 developed(vec3 x) {  // as best_film.py develops it
    x *= gain;
    x = (x * (2.51 * x + 0.03)) / (x * (2.43 * x + 0.59) + 0.14);
    return dim * pow(clamp(x, 0.0, 1.0), vec3(1.0 / 2.2));
}
"""

# How much of the light the pipes leave at a place.
SHADOW = """
uniform sampler2D pipes;  // both ends of each, one below the other
uniform int many;
uniform vec4 lamp;  // the way to it, and its share of the light on the floor
uniform float thick;
float left_by_pipes(vec3 place, vec3 facing) {
    float near = 0.0, before_lamp = 0.0;
    for (int i = 0; i < many; i++) {
        vec3 a = texelFetch(pipes, ivec2(i, 0), 0).xyz - place;
        vec3 line = texelFetch(pipes, ivec2(i, 1), 0).xyz - place - a;
        float long2 = max(dot(line, line), 1e-6);
        float off = length(a + clamp(-dot(a, line) / long2, 0.0, 1.0) * line);
        near += min(thick / max(off, thick), 1.0) * exp(-off / 0.2);
        // Where the way to the lamp comes nearest to the pipe.
        float slant = dot(line, lamp.xyz), level = max(long2 - slant * slant, 1e-6);
        float share = clamp((dot(a, lamp.xyz) * slant - dot(a, line)) / level, 0.0, 1.0);
        vec3 there = a + share * line;
        float far = dot(there, lamp.xyz);
        if (far <= 0.0) continue;
        float blur = 0.12 * far, apart = length(there - far * lamp.xyz);
        before_lamp += min(thick / (0.5 * blur + 1e-4), 1.0)
            * (1.0 - smoothstep(max(thick - blur, 0.0), thick + blur, apart));
    }
    float faces = clamp(3.0 * dot(facing, lamp.xyz), 0.0, 1.0);
    return (1.0 - 0.55 * min(near, 1.0)) * (1.0 - faces * lamp.w * min(before_lamp, 1.0));
}
"""


def smaller(light: np.ndarray, high: int, wide: int) -> np.ndarray:
    """A panorama (h, w, 3) with fewer pixels, each the mean of those in it."""
    for axis, most in enumerate((high, wide)):
        there = light.shape[axis]
        size = min(most, there)
        begins = np.arange(size) * there // size
        many = np.diff([*begins, there]).reshape([-1 if i == axis else 1 for i in range(3)])
        light = np.add.reduceat(light, begins, axis=axis, dtype=np.float32) / many
    return light


def ways(high: int, wide: int) -> tuple[np.ndarray, np.ndarray]:
    """Where each pixel of a panorama is, (high, wide, 3) in the simulator's axes, and how much of
    all there is round the spot it has."""
    down = ((np.arange(high) + 0.5) / high - 0.5) * math.pi
    round_ = ((np.arange(wide) + 0.5) / wide - 0.5) * 2 * math.pi
    down, round_ = np.meshgrid(down, round_, indexing="ij")
    flat = np.cos(down)
    way = np.stack((flat * np.cos(round_), flat * np.sin(round_), np.sin(down)), -1)
    return way, flat * (math.pi / high) * (2 * math.pi / wide)


def soft(light: np.ndarray) -> np.ndarray:
    """What a white, dull surface sends back, by the way it faces: a small panorama of that."""
    light = smaller(light, *SOFT)
    way, part = ways(*light.shape[:2])
    way = way.reshape(-1, 3)
    falls = np.maximum(way @ way.T, 0.0) * part.reshape(-1) / math.pi
    return (falls @ light.reshape(-1, 3)).reshape(light.shape).astype(np.float32)


def lamp(light: np.ndarray) -> tuple[np.ndarray, float]:
    """The way to where most light comes from, in the simulator's axes, and its share of the light
    that falls on the floor."""
    grey = smaller(light, *SOFT).mean(-1)
    way, part = ways(*grey.shape)
    way, power = way.reshape(-1, 3), (grey * part).reshape(-1)
    within = way @ way.T > math.cos(LAMP)
    gathered = np.where(-way[:, 2] > LOWEST, within @ power, -1.0)
    here = within[gathered.argmax()]
    middle = (way * (power * here)[:, None]).sum(0)
    on_floor = power * np.maximum(-way[:, 2], 0.0)
    share = float((on_floor * here).sum() / max(on_floor.sum(), 1e-9))
    return middle / max(float(np.linalg.norm(middle)), 1e-9), share


def studio() -> np.ndarray:
    """Light for when there is no room: a wide lamp overhead, and a dark floor."""
    way, _ = ways(*GLOSS)
    up = -way[..., 2]
    grey = 0.28 + 0.5 * np.clip(up, 0, 1) + 2.2 * np.clip((up - 0.75) / 0.1, 0, 1)
    return np.repeat(grey[..., None], 3, -1).astype(np.float32)


class Shine:
    """The light round the pipes, on the graphics card."""

    def __init__(self, light: np.ndarray, turn: float = 0.0) -> None:
        """`light` is a panorama, whose middle is `turn` from north."""
        self.turn = turn
        self.soft, self.gloss = self._kept(soft(light)), self._kept(smaller(light, *GLOSS))
        way, share = lamp(light)
        c, s = math.cos(turn), math.sin(turn)
        north, east = c * way[0] - s * way[1], s * way[0] + c * way[1]
        self.lamp = (float(north), float(-way[2]), float(east), share)  # in Raylib's axes

    @staticmethod
    def _kept(light: np.ndarray) -> Numbers:
        high, wide = light.shape[:2]
        numbers = Numbers(wide, high)
        numbers.write(0, np.dstack((light, np.ones((high, wide), dtype=np.float32))))
        texture = rl.Texture(numbers.id, wide, high, 1, numbers.kind)
        rl.set_texture_filter(texture, rl.TextureFilter.TEXTURE_FILTER_BILINEAR)
        return numbers

    def tell(self, program: Program) -> None:
        """For the pipes' own shader, the one in use."""
        program.look_up(soft=self.soft.id, gloss=self.gloss.id)
        program.set(turn=self.turn)

    def close(self) -> None:
        for numbers in (self.soft, self.gloss):
            rl.rl_unload_texture(numbers.id)
