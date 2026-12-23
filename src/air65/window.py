"""What the Raylib windows of live.py and solo.py have in common."""

import math
import os
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pyray as rl

from .panels import HALL, INK, Panels

PICTURES_A_SECOND = 60  # more would only take the graphics card from the drones
BEHIND_S = 0.26  # how far the camera flies behind a drone
NUMBERS_EVERY_S = 0.25  # quicker than this, nobody could read them
HINT_S = 3.0  # how long the keys are shown after the mouse has moved


def use_the_graphics_card() -> None:
    """In WSL, Linux programs draw on the CPU unless told otherwise, and Wayland windows get no
    title bar. Call before the window opens. What the user has set stays."""
    if Path("/dev/dxg").exists():
        os.environ.setdefault("GALLIUM_DRIVER", "d3d12")
        os.environ.setdefault("MESA_D3D12_DEFAULT_ADAPTER_NAME", "NVIDIA")
        if os.environ.get("DISPLAY"):
            os.environ.pop("WAYLAND_DISPLAY", None)
            os.environ["XDG_SESSION_TYPE"] = "x11"


def open_window(title: str, width: int = 1600, height: int = 900) -> None:
    use_the_graphics_card()
    flags = rl.ConfigFlags
    rl.set_trace_log_level(rl.TraceLogLevel.LOG_WARNING)
    rl.set_config_flags(
        flags.FLAG_MSAA_4X_HINT | flags.FLAG_VSYNC_HINT | flags.FLAG_WINDOW_RESIZABLE
    )
    rl.init_window(width, height, title)
    rl.set_target_fps(PICTURES_A_SECOND)
    for _ in range(2):  # the first picture may be lost while the window opens
        rl.begin_drawing()
        rl.clear_background(HALL)
        rl.draw_text("Getting the drones ready. This can take half a minute.", 40, 40, 30, INK)
        rl.end_drawing()


@dataclass
class Eye:
    """Where the viewer looks from."""

    ways = ("around", "behind", "above")
    way: str = "around"
    turn: float = 0.6  # rad
    lift: float = 0.36
    away: float = 6.0  # m
    middle: tuple[float, float] = (0.0, 0.0)  # m north and east, what it turns round
    drifts: bool = True  # turns slowly until somebody drags

    def look_at(self, places: np.ndarray) -> None:
        """Goes as near as it can with all these places (k, 3) in the picture."""
        places = places[:, :2]
        lowest, highest = places.min(0), places.max(0)
        self.middle = tuple((lowest + highest) / 2)
        self.away = float(np.clip(1.05 * np.linalg.norm(highest - lowest), 3.0, 12.0))

    def next(self) -> None:
        self.way = self.ways[(self.ways.index(self.way) + 1) % len(self.ways)]

    def handle_mouse(self, on_panel: bool) -> None:
        if rl.is_mouse_button_down(rl.MouseButton.MOUSE_BUTTON_LEFT) and not on_panel:
            moved = rl.get_mouse_delta()
            if moved.x or moved.y:
                self.drifts = False
            self.turn += 0.005 * moved.x
            self.lift = min(max(self.lift + 0.005 * moved.y, 0.05), 1.5)
        self.away = min(max(self.away * 0.9 ** rl.get_mouse_wheel_move(), 1.5), 30.0)

    def camera(self, now: np.ndarray, was: np.ndarray, dt: float, old):
        """Raylib's camera for this picture. `now` is where the followed drone is, `was` where it
        was a moment ago, and `old` the camera before, for smooth following."""
        up = rl.Vector3(0, 1, 0)
        if self.way == "around":
            self.turn += 0.06 * dt * self.drifts
            flat = self.away * math.cos(self.lift)
            north, east = self.middle
            middle = rl.Vector3(north, 1.0, east)
            place = rl.Vector3(
                north + flat * math.cos(self.turn),
                1.0 + self.away * math.sin(self.lift),
                east + flat * math.sin(self.turn),
            )
        elif self.way == "above":
            north, east = self.middle
            # A little to one side: straight down would leave "up" undefined.
            place = rl.Vector3(north, 1.0 + 1.25 * self.away, east + 0.01)
            middle = rl.Vector3(north, 0, east)
            up = rl.Vector3(0, 0, -1)
        else:
            # It flies the drone's own route a moment later, so it goes through the gates as well.
            way = now - was
            length = float(np.linalg.norm(way))
            way = way / length if length > 0.05 else np.array([1.0, 0.0, 0.0])
            behind = now - way * max(length, 0.5)
            wanted = rl.Vector3(behind[0], 0.08 - behind[2], behind[1])
            share = 1.0 - math.exp(-20.0 * dt)
            place = rl.vector3_lerp(old.position, wanted, share)
            middle = rl.vector3_lerp(old.target, rl.Vector3(now[0], -now[2], now[1]), share)
        return rl.Camera3D(place, middle, up, 50.0, rl.CameraProjection.CAMERA_PERSPECTIVE)


class Scene:
    """What every window has: panels that can be hidden, and somebody looking at the track."""

    def __init__(self):
        self.panels, self.panelled = Panels(), True
        self.eye = Eye()
        self.camera = rl.Camera3D(
            rl.Vector3(8, 6, 6), rl.Vector3(0, 0, 0), rl.Vector3(0, 1, 0), 50.0, 0
        )

    def hide_panels(self) -> None:
        self.panelled = not self.panelled

    def _stage_area(self) -> tuple[float, float, float, float]:
        """Where the track is drawn: left, top, width, height."""
        return 0, 0, self.panels.width, 0.84 * self.panels.height  # the captions are below

    def _aim(self) -> None:
        """Fits what the camera sees between the panels rather than in the whole window."""
        ui, (x, y, wide, high) = self.panels, self._stage_area()
        lens = rl.matrix_perspective(math.radians(self.camera.fovy), wide / high, 0.05, 200.0)
        # From the whole picture, which goes from -1 to 1 each way, to this part of it.
        across, along = wide / ui.width, high / ui.height
        right, up = (2 * x + wide) / ui.width - 1, 1 - (2 * y + high) / ui.height
        part = rl.Matrix(across, 0, 0, right, 0, along, 0, up, 0, 0, 1, 0, 0, 0, 0, 1)
        lens = rl.matrix_multiply(lens, part)
        rl.rl_set_matrix_projection(lens)
        both = rl.matrix_multiply(rl.rl_get_matrix_modelview(), lens)
        self.view = np.array([getattr(both, f"m{i}") for i in range(16)]).reshape(4, 4).T

    def _on_screen(self, x: float, y: float, z: float) -> tuple[float, float] | None:
        """Where a place in the room is in the window, or None if it is behind the camera or under a
        panel."""
        right, up, _, depth = self.view @ (x, y, z, 1.0)
        if depth < 0.05:
            return None
        ui, (left, top, wide, high) = self.panels, self._stage_area()
        at = (1 + right / depth) / 2 * ui.width, (1 - up / depth) / 2 * ui.height
        inside = left < at[0] < left + wide and top < at[1] < top + high
        return at if inside else None
