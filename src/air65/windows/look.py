"""How the playback window looks at a room: as a plain camera does, or through the drone's own wide
lens, which bends straight lines.

A graphics card only knows plain cameras. So here every corner is put where the lens
puts it, and long things are cut into pieces so short that they follow the bend.
"""

import math
from collections.abc import Mapping
from dataclasses import dataclass

import numpy as np

from air65.vision.camera import HEIGHT, WIDTH, Lens

from .shaders import Program

LINES = 180.0  # of the camera's own HEIGHT that are shown, the middle ones

# For Program: where a corner lands, and which way a place in the picture looks.
LOOK = """
uniform vec3 eye, ahead, right, below;
uniform vec4 lens;  // pixels per radian, bend and middle; no pixels mean a plain camera
uniform vec2 whole;  // how wide and high the picture is: in pixels, or for each metre ahead
uniform vec4 area;  // its middle in the window and half its size, from -1 to 1
const vec2 PIXELS = vec2(320.0, 240.0);  // of the camera's own picture

vec4 through_lens(vec3 corner, out float angle) {
    vec3 way = corner - eye;
    vec2 side = vec2(dot(way, right), dot(way, below));
    float off = max(length(side), 1e-6), far = length(way);
    angle = atan(off, dot(way, ahead));
    float r = angle;
    for (int i = 0; i < 4; i++) {  // Newton, to undo the bend
        float slope = max(1.0 + 3.0 * lens.y * r * r, 0.1);
        r = clamp(r - (r * (1.0 + lens.y * r * r) - angle) / slope, 0.0, 3.14159);
    }
    vec2 spot = (lens.zw + lens.x * r * side / off - PIXELS / 2.0) / whole * 2.0;
    return vec4(area.xy + area.zw * spot * vec2(1.0, -1.0), 2.0 * far / (far + 1.0) - 1.0, 1.0);
}

vec3 way_at(vec2 spot) {  // from -1 to 1, up is more
    vec2 side = spot * vec2(1.0, -1.0) * whole / 2.0;
    if (lens.x == 0.0) return ahead + side.x * right + side.y * below;
    side = (side + PIXELS / 2.0 - lens.zw) / lens.x;
    float r = max(length(side), 1e-6), angle = r * (1.0 + lens.y * r * r);
    return cos(angle) * ahead + sin(angle) * (side.x * right + side.y * below) / r;
}
"""

# What glow.py's last step makes of light, undone: this light comes out as that colour.
SHOWN = """
vec3 light_for(vec3 colour) {
    vec3 light = -log(1.0 - clamp(colour, 0.0, 0.96)) / 1.25;
    float most = max(max(light.r, light.g), max(light.b, 1e-5));
    return light * (exp(most) - 1.0) / most;
}
"""


@dataclass(frozen=True)
class Look:
    """From where, which way and through what. All in Raylib's axes."""

    eye: np.ndarray
    ahead: np.ndarray
    right: np.ndarray
    below: np.ndarray
    whole: tuple[float, float]
    lens: tuple[float, float, float, float] = (0.0, 0.0, 0.0, 0.0)

    @classmethod
    def plain(cls, eye: np.ndarray, middle: np.ndarray, wide_deg: float, shape: float) -> "Look":
        """Raylib's own camera, never tilted to a side. `shape` is width over height."""
        ahead = (middle - eye) / max(float(np.linalg.norm(middle - eye)), 1e-9)
        right = np.cross(ahead, [0.0, 1.0, 0.0])
        right = right / max(float(np.linalg.norm(right)), 1e-9)
        high = 2 * math.tan(math.radians(wide_deg) / 2)
        return cls(eye, ahead, right, np.cross(ahead, right), (high * shape, high))

    @classmethod
    def aboard(
        cls,
        eye: np.ndarray,
        ahead: np.ndarray,
        over: np.ndarray,
        shape: float,
        told: Mapping[str, float] | None = None,
    ) -> "Look":
        """Through the drone's lens, as a kept run tells of it, or the usual one."""
        lens = dict(vars(Lens())) | dict(told or {})
        scale = math.hypot(WIDTH, HEIGHT) / math.radians(lens["diagonal_deg"])
        numbers = scale, lens["bend"], lens["middle_x"], lens["middle_y"]
        return cls(eye, ahead, np.cross(ahead, over), -over, (LINES * shape, LINES), numbers)

    @property
    def bends(self) -> bool:
        return self.lens[0] > 0

    def tell(self, program: Program, area: tuple[float, float, float, float]) -> None:
        """Sets LOOK's settings."""
        four = [tuple(map(float, x)) for x in (self.eye, self.ahead, self.right, self.below)]
        program.set(eye=four[0], ahead=four[1], right=four[2], below=four[3])
        program.set(lens=tuple(map(float, self.lens)), whole=self.whole, area=area)

    def see(self, places: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        """Where places (k, 3) are in the picture, as shares of its width and height, and how far
        ahead: 1 is right ahead, 0 to the side, and less is behind."""
        way = places - self.eye
        side = np.column_stack((way @ self.right, way @ self.below))
        ahead, off = way @ self.ahead, np.maximum(np.linalg.norm(side, axis=1), 1e-6)
        straight = ahead / np.hypot(ahead, off)
        if not self.bends:
            return 0.5 + side / np.maximum(ahead, 1e-6)[:, None] / self.whole, straight
        scale, bend, *middle = self.lens
        angle = np.arctan2(off, ahead)
        r = angle
        for _ in range(4):
            slope = np.maximum(1 + 3 * bend * r * r, 0.1)
            r = np.clip(r - (r * (1 + bend * r * r) - angle) / slope, 0, math.pi)
        pixels = np.array(middle) + scale * (r / off)[:, None] * side
        return 0.5 + (pixels - (WIDTH / 2, HEIGHT / 2)) / self.whole, straight
