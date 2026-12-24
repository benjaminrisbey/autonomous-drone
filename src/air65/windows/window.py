"""What the Raylib windows of live.py and solo.py have in common."""

import math
import os
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
import pyray as rl

from air65.vision.camera import TILT_DEG

from .panels import HALL, QUIET, Panels

WIDTH, HEIGHT = 1600, 900  # of the window, on a screen that is
USUAL_WIDTH, USUAL_HEIGHT = 2560, 1440  # or smaller
PICTURES_A_SECOND = 60  # more would only take the graphics card from the drones
BEHIND_S = 0.26  # how far the camera flies behind a drone
NUMBERS_EVERY_S = 0.25  # quicker than this, nobody could read them
HINT_S = 3.0  # how long the keys are shown after the mouse has moved
SKIP_S = 0.5  # what the arrow keys wind, where there is something to wind
WALK_MPS = 2.5  # with the keys
WIDE_DEG = 50.0  # that the viewer sees from top to bottom
ABOARD_DEG = 110.0  # and through a drone's eyes. Its real lens sees more, and bends it
FAR_M = 10.0  # from the middle of the room, where there is nothing left to look at


def use_the_graphics_card() -> None:
    """In WSL, Linux programs draw on the CPU unless told otherwise, and Wayland windows get no
    title bar. Call before the window opens. What the user has set stays."""
    if Path("/dev/dxg").exists():
        os.environ.setdefault("GALLIUM_DRIVER", "d3d12")
        os.environ.setdefault("MESA_D3D12_DEFAULT_ADAPTER_NAME", "NVIDIA")
        if os.environ.get("DISPLAY"):
            os.environ.pop("WAYLAND_DISPLAY", None)
            os.environ["XDG_SESSION_TYPE"] = "x11"


def open_window(title: str, width: int = 0, height: int = 0) -> None:
    """As big as fits the screen, unless a size is given."""
    use_the_graphics_card()
    flags = rl.ConfigFlags
    rl.set_trace_log_level(rl.TraceLogLevel.LOG_WARNING)
    rl.set_config_flags(
        flags.FLAG_MSAA_4X_HINT | flags.FLAG_VSYNC_HINT | flags.FLAG_WINDOW_RESIZABLE
    )
    rl.init_window(width or WIDTH, height or HEIGHT, title)
    if not (width or height):
        _fit_the_screen()
    rl.set_target_fps(PICTURES_A_SECOND)
    ui = Panels()
    for _ in range(2):  # the first picture may be lost while the window opens
        rl.begin_drawing()
        rl.clear_background(HALL)
        ui.measure()
        ui.begin()
        words = "Getting the drones ready. This can take half a minute."
        ui.words(words, 80, ui.height - 64, 36, QUIET)
        ui.end()
        rl.end_drawing()


def _fit_the_screen() -> None:
    """On a screen with small pixels, makes the window bigger by as much, and everything in it."""
    screen = rl.get_current_monitor()
    wide, high = rl.get_monitor_width(screen), rl.get_monitor_height(screen)
    more = min(wide / USUAL_WIDTH, high / USUAL_HEIGHT)
    if more > 1:
        size = round(more * WIDTH), round(more * HEIGHT)
        rl.set_window_size(*size)
        corner = rl.get_monitor_position(screen)
        left, top = (wide - size[0]) // 2, (high - size[1]) // 2
        rl.set_window_position(int(corner.x) + left, int(corner.y) + top)


@dataclass
class Eye:
    """Where the viewer looks from."""

    ways: tuple[str, ...] = ("around", "behind", "above")  # and "aboard", if it is told attitudes
    way: str = "around"
    turn: float = 0.6  # rad
    lift: float = 0.36
    away: float = 6.0  # m
    north: float = 0.0  # m, what it turns round
    east: float = 0.0
    height: float = 1.0
    drifts: bool = True  # turns slowly until somebody drags
    # Which way the followed drone flew last, so that the view stays where it is once it lies still.
    heading: np.ndarray = field(default_factory=lambda: np.array([1.0, 0.0, 0.0]))

    def look_at(self, places: np.ndarray) -> None:
        """Goes as near as it can with all these places (k, 3) in the picture."""
        lowest, highest = places.min(0), places.max(0)
        self.north, self.east, down = map(float, (lowest + highest) / 2)
        self.height = min(max(-down, 0.4), 1.5)
        across = np.linalg.norm((highest - lowest)[:2])
        self.away = float(np.clip(1.05 * across, 3.0, 12.0))

    @property
    def rides(self) -> bool:
        """Whether it goes along with a drone."""
        return self.way in ("behind", "aboard")

    def next(self) -> None:
        self.way = self.ways[(self.ways.index(self.way) + 1) % len(self.ways)]

    def move(self, right: float, ahead: float, up: float = 0.0) -> None:
        """Moves what it looks at by so many metres, as seen from where it is."""
        if not (right or ahead or up):
            return
        self.drifts = False
        north, east = -math.cos(self.turn), -math.sin(self.turn)
        if self.way == "above":
            north, east = 0.0, -1.0
        self.north = min(max(self.north + ahead * north - right * east, -FAR_M), FAR_M)
        self.east = min(max(self.east + ahead * east + right * north, -FAR_M), FAR_M)
        self.height = min(max(self.height + up, 0.0), FAR_M / 2)

    def handle_mouse(self, on_panel: bool) -> None:
        """The left button turns it, the right one moves it, and the wheel goes nearer."""
        if rl.is_mouse_button_down(rl.MouseButton.MOUSE_BUTTON_LEFT) and not on_panel:
            moved = rl.get_mouse_delta()
            if moved.x or moved.y:
                self.drifts = False
            self.turn += 0.005 * moved.x
            self.lift = min(max(self.lift + 0.005 * moved.y, 0.05), 1.5)
        if rl.is_mouse_button_down(rl.MouseButton.MOUSE_BUTTON_RIGHT) and not on_panel:
            moved, metres = rl.get_mouse_delta(), self.away / rl.get_screen_height()
            self.move(-metres * moved.x, metres * moved.y)
        self.away = min(max(self.away * 0.9 ** rl.get_mouse_wheel_move(), 1.5), 30.0)

    def camera(
        self,
        now: np.ndarray,
        was: np.ndarray,
        dt: float,
        old: rl.Camera3D,
        attitude: np.ndarray | None = None,
    ) -> rl.Camera3D:
        """Raylib's camera for this picture. `now` is where the followed drone is, `was` where it
        was a moment ago, and `old` the camera before, for smooth following."""
        up, wide = rl.Vector3(0, 1, 0), WIDE_DEG
        if self.way == "around":
            self.turn += 0.06 * dt * self.drifts
            flat = self.away * math.cos(self.lift)
            middle = rl.Vector3(self.north, self.height, self.east)
            place = rl.Vector3(
                self.north + flat * math.cos(self.turn),
                self.height + self.away * math.sin(self.lift),
                self.east + flat * math.sin(self.turn),
            )
        elif self.way == "above":
            # A little to one side: straight down would leave "up" undefined.
            place = rl.Vector3(self.north, self.height + 1.25 * self.away, self.east + 0.01)
            middle = rl.Vector3(self.north, 0, self.east)
            up = rl.Vector3(0, 0, -1)
        elif self.way == "aboard" and attitude is not None:
            ahead, above = looking(attitude)
            place, wide = rl.Vector3(now[0], -now[2], now[1]), ABOARD_DEG
            middle = rl.vector3_add(place, rl.Vector3(ahead[0], -ahead[2], ahead[1]))
            up = rl.Vector3(above[0], -above[2], above[1])
        else:
            # It flies the drone's own route a moment later, so it goes through the gates as well.
            way = now - was
            length = float(np.linalg.norm(way))
            if length > 0.05:
                self.heading = way / length
            behind = now - self.heading * max(length, 0.5)
            wanted = rl.Vector3(behind[0], 0.08 - behind[2], behind[1])
            share = 1.0 - math.exp(-20.0 * dt)
            place = rl.vector3_lerp(old.position, wanted, share)
            middle = rl.vector3_lerp(old.target, rl.Vector3(now[0], -now[2], now[1]), share)
        return rl.Camera3D(place, middle, up, wide, rl.CameraProjection.CAMERA_PERSPECTIVE)


def looking(attitude: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Where a drone's own camera looks and what is up in its picture, in the simulator's axes."""
    w, x, y, z = attitude.tolist()
    ahead = np.array([1 - 2 * (y * y + z * z), 2 * (x * y + w * z), 2 * (x * z - w * y)])
    below = np.array([2 * (x * z + w * y), 2 * (y * z - w * x), 1 - 2 * (x * x + y * y)])
    tilt = math.radians(TILT_DEG)
    return (
        math.cos(tilt) * ahead - math.sin(tilt) * below,
        -math.sin(tilt) * ahead - math.cos(tilt) * below,
    )


class Scene:
    """What every window has: panels that can be hidden, and somebody looking at the track."""

    def __init__(self, panels: Panels | None = None) -> None:
        self.panels, self.panelled = panels or Panels(), True
        self.eye = Eye()
        self.camera = rl.Camera3D(
            rl.Vector3(8, 6, 6), rl.Vector3(0, 0, 0), rl.Vector3(0, 1, 0), 50.0, 0
        )

    def hide_panels(self) -> None:
        self.panelled = not self.panelled

    def walk(self, dt: float) -> None:
        """Moves the view while W, A, S, D, Q or E is held."""
        key, down = rl.KeyboardKey, rl.is_key_down
        right, ahead, up = (
            WALK_MPS * dt * (down(more) - down(less))
            for more, less in (
                (key.KEY_D, key.KEY_A),
                (key.KEY_W, key.KEY_S),
                (key.KEY_E, key.KEY_Q),
            )
        )
        self.eye.move(right, ahead, up)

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
        across, down = self._all_on_screen(np.array([[x, z, -y]]))[0].tolist()
        return None if math.isnan(across) else (across, down)

    def _all_on_screen(self, places: np.ndarray) -> np.ndarray:
        """The same for many places (k, 3) in the simulator's axes: (k, 2), nan for None."""
        ones = np.ones(len(places))
        spots = np.column_stack((places[:, 0], -places[:, 2], places[:, 1], ones)) @ self.view.T
        depth = np.where(spots[:, 3] < 0.05, math.nan, spots[:, 3])
        ui, (left, top, wide, high) = self.panels, self._stage_area()
        x = (1 + spots[:, 0] / depth) / 2 * ui.width
        y = (1 - spots[:, 1] / depth) / 2 * ui.height
        inside = (left < x) & (x < left + wide) & (top < y) & (y < top + high)
        return np.where(inside[:, None], np.column_stack((x, y)), math.nan)
