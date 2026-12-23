"""Watch hundreds of drones learn to race, live, in a window drawn with Raylib.

    uv run --group live python -m air65.live

It flies copies of one policy that were kept while it was learning, from the first try to the
finished one, all on the same track. Nothing is recorded: the drones really fly while you watch.
"""

import argparse
import math
import os
from collections import deque
from collections.abc import Callable
from concurrent.futures import Future, ThreadPoolExecutor
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pyray as rl
import torch

from .course import Room, random_tracks
from .crowd import MOMENT, Crowd, Moment
from .history import History
from .swarm import Swarm

SAVED = Path(__file__).parents[2] / "policies" / "learning.pt"
STAGE_S = 10.0  # each stage is shown this long, while they play by themselves
SPEEDS = (0.1, 0.25, 0.5, 1.0, 2.0, 4.0)
LONGEST_ROUTE_S, SHORTEST_ROUTE_S = 6.0, 0.25
# The GPU flies this far ahead of what is shown, so that the picture runs on while it is busy with
# other work. Below the second number, the film slows down until the GPU has caught up.
AHEAD_S, SHORT_S = 0.4, 0.15
BATCH = 5  # moments flown at a time
MARKS_LAST_S = 5.0
BEHIND_S = 0.26  # how far the camera flies behind a drone
FONTS = (
    "/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf",
    "/usr/share/fonts/truetype/liberation/LiberationSans-Regular.ttf",
)
FONT_SIZE = 40  # drawn smaller, so that it stays sharp

INK, FAINT = (232, 238, 247, 255), (142, 156, 178, 255)
GOOD, BAD, PICKED = (54, 214, 190, 255), (255, 84, 66, 255), (255, 255, 255, 255)
BACK, PANEL = (9, 12, 20, 255), (16, 21, 33, 215)
GATE, FLOOR, WALL = (255, 122, 24, 255), (38, 48, 70, 255), (70, 88, 122, 255)

HELP = (
    "Space  pause",
    "Left, Right  stage of the training",
    "A  play the stages by themselves",
    "T  another track",
    "C  camera: around, behind a drone, from above",
    "N  follow another drone",
    "Up, Down  length of the routes",
    "- +  slower, faster",
    "Mouse  drag to turn, wheel to zoom",
    "F11  full screen      H  hide this",
)


def use_the_graphics_card() -> None:
    """In WSL, Linux programs draw on the CPU unless told otherwise, and Wayland windows get no
    title bar. Call before the window opens. What the user has set stays."""
    if Path("/dev/dxg").exists():
        os.environ.setdefault("GALLIUM_DRIVER", "d3d12")
        os.environ.setdefault("MESA_D3D12_DEFAULT_ADAPTER_NAME", "NVIDIA")
        if os.environ.get("DISPLAY"):
            os.environ.pop("WAYLAND_DISPLAY", None)
            os.environ["XDG_SESSION_TYPE"] = "x11"


def duration(seconds: float) -> str:
    for unit, size in (("days", 86400.0), ("hours", 3600.0), ("minutes", 60.0)):
        if seconds >= 1.5 * size:
            return f"{seconds / size:.0f} {unit}"
    return f"{seconds:.0f} seconds"


@dataclass
class Eye:
    """Where the viewer looks from."""

    ways = ("around", "behind", "above")
    way: str = "around"
    turn: float = 0.6  # rad
    lift: float = 0.62
    away: float = 10.5  # m
    drifts: bool = True  # turns slowly until somebody drags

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

    def camera(self, now: np.ndarray, was: np.ndarray, dt: float, room: Room, old):
        """Raylib's camera for this picture. `now` is where the followed drone is, `was` where it
        was a moment ago, and `old` the camera before, for smooth following."""
        up = rl.Vector3(0, 1, 0)
        if self.way == "around":
            self.turn += 0.06 * dt * self.drifts
            flat = self.away * math.cos(self.lift)
            middle = rl.Vector3(0, 0.6, 0)
            place = rl.Vector3(
                flat * math.cos(self.turn),
                0.6 + self.away * math.sin(self.lift),
                flat * math.sin(self.turn),
            )
        elif self.way == "above":
            tall = 1.3 * max(room.width_m, room.length_m * 0.6)
            # A little to one side: straight down would leave "up" undefined.
            place, middle = rl.Vector3(0, tall + room.ceiling_m, 0.01), rl.Vector3(0, 0, 0)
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


class Show:
    """The window: what is flying, what it looks like, and what the keys do."""

    def __init__(self, crowd: Crowd, history: History, stage: int, plays: bool):
        self.crowd, self.history = crowd, history
        self.moment_s = MOMENT * crowd.stick_dt
        # The drones fly in a thread of their own, because the GPU keeps whoever asks it something
        # waiting while it is busy. Everything that changes the crowd has to happen there.
        self.pilots = ThreadPoolExecutor(1, initializer=torch.set_grad_enabled, initargs=(False,))
        self.coming: Future[list[Moment]] | None = None
        points = round(LONGEST_ROUTE_S / self.moment_s) + 1
        self.swarm = Swarm(len(crowd), points)
        self.font = self._font()
        self.eye = Eye()
        self.camera = rl.Camera3D(
            rl.Vector3(8, 6, 6), rl.Vector3(0, 0, 0), rl.Vector3(0, 1, 0), 50.0, 0
        )
        self.plays, self.paused, self.helps = plays, False, True
        self.speed, self.route_s, self.followed = 1.0, 1.5, 0
        self.shown_s = self.now_s = 0.0
        # Where everyone was lately, oldest first.
        self.trail: deque[np.ndarray] = deque(maxlen=round(BEHIND_S / self.moment_s))
        self.go_to(stage)

    @staticmethod
    def _font() -> rl.Font:
        for path in FONTS:
            if Path(path).exists():
                font = rl.load_font_ex(path, FONT_SIZE, rl.ffi.NULL, 0)
                rl.gen_texture_mipmaps(font.texture)
                rl.set_texture_filter(font.texture, rl.TextureFilter.TEXTURE_FILTER_TRILINEAR)
                return font
        return rl.get_font_default()

    @property
    def copy(self):
        return self.history.copies[self.stage]

    def go_to(self, stage: int) -> None:
        self.stage = min(max(stage, 0), len(self.history.copies) - 1)
        self._start_again(lambda: self.crowd.fly_like(self.copy))

    def _start_again(self, change: Callable[[], None]) -> None:
        """Makes a change to the crowd, and shows it from there on."""

        def fly() -> list[Moment]:
            change()
            return self.crowd.fly(BATCH)

        self.coming = None  # what was still on its way is of no use now
        # What is shown is `share` of the way from the first of these moments to the second.
        self.moments = deque(self.pilots.submit(fly).result())
        self.swarm.forget()
        # Each gate's middle and heading, in the simulator's axes. Asked for once, because the
        # answer comes from the GPU.
        tracks, track = self.crowd.tracks, self.crowd.track
        used = int(tracks.count[track])
        middles, headings = tracks.middles[track, :used], tracks.headings[track, :used]
        self.gates = list(zip(middles.tolist(), headings.tolist(), strict=True))
        self.trail.clear()
        self.shown_s = 0.0
        self.share, self.rate = 0.0, self.speed
        self._pass()

    def _pass(self) -> None:
        """The first moment is now."""
        self.swarm.pass_moment(self.moments[0], self.now_s)
        self.trail.append(self.moments[0].poses[:, 0, :3])

    def advance(self, dt: float) -> None:
        """Shows the flight dt seconds further on. This never waits for the GPU."""
        if self.coming and self.coming.done():
            self.moments.extend(self.coming.result())
            self.coming = None
        ready_s = (len(self.moments) - 1 - self.share) * self.moment_s
        if self.coming is None and ready_s < AHEAD_S * max(self.speed, 1.0):
            self.coming = self.pilots.submit(self.crowd.fly, BATCH)
        if self.paused:
            return
        self._play_stages(dt)
        enough_s = SHORT_S * max(self.speed, 1.0)
        self.rate = self.speed * min(max(ready_s, 0.0) / enough_s, 1.0)
        self.share += dt * self.rate / self.moment_s
        while self.share >= 1.0 and len(self.moments) > 2:
            self.share -= 1.0
            self.now_s += self.moment_s
            self.moments.popleft()
            self._pass()
        self.share = min(self.share, 1.0)

    def _play_stages(self, dt: float) -> None:
        self.shown_s += dt
        if self.plays and self.shown_s > STAGE_S:
            if self.stage == len(self.history.copies) - 1:
                self.plays = False
            else:
                self.go_to(self.stage + 1)

    def handle_keys(self) -> None:
        key = rl.KeyboardKey
        pressed = rl.is_key_pressed
        if pressed(key.KEY_SPACE):
            self.paused = not self.paused
        if step := pressed(key.KEY_RIGHT) - pressed(key.KEY_LEFT):
            self.plays = False
            self.go_to(self.stage + step)
        if pressed(key.KEY_A):
            self.plays = not self.plays
            self.shown_s = 0.0
            if self.plays and self.stage == len(self.history.copies) - 1:
                self.go_to(0)
        if pressed(key.KEY_T):
            self._start_again(self.crowd.change_track)
        if pressed(key.KEY_C):
            self.eye.next()
        if pressed(key.KEY_N):
            self.followed = (self.followed + 1) % len(self.crowd)
        if rl.is_key_down(key.KEY_UP):
            self.route_s = min(self.route_s * 1.02, LONGEST_ROUTE_S)
        if rl.is_key_down(key.KEY_DOWN):
            self.route_s = max(self.route_s / 1.02, SHORTEST_ROUTE_S)
        faster = pressed(key.KEY_EQUAL) or pressed(key.KEY_KP_ADD)
        slower = pressed(key.KEY_MINUS) or pressed(key.KEY_KP_SUBTRACT)
        if step := faster - slower:
            place = SPEEDS.index(self.speed) + step
            self.speed = SPEEDS[min(max(place, 0), len(SPEEDS) - 1)]
        if pressed(key.KEY_H):
            self.helps = not self.helps
        if pressed(key.KEY_F11):
            rl.toggle_borderless_windowed()

    # Drawing.

    def draw(self, dt: float) -> None:
        room = self.crowd.tracks.room
        poses = self.moments[0].towards(self.moments[1], self.share)
        self.swarm.place(poses)
        now, was = poses[self.followed, 0, :3], self.trail[0][self.followed]
        self.camera = self.eye.camera(now, was, dt, room, self.camera)
        picked = self.followed if self.eye.way == "behind" else -1
        rl.begin_drawing()
        rl.clear_background(BACK)
        rl.begin_mode_3d(self.camera)
        self._room(room)
        self._gates(room)
        shown = round(self.route_s / self.moment_s)
        # The more routes lie on top of each other, the fainter each is.
        strength = min(0.9, 9.0 / math.sqrt(len(self.crowd) * self.route_s))
        every = 25 if picked >= 0 else 1
        self.swarm.draw(self.now_s, shown, strength, 1.0, MARKS_LAST_S, picked, every)
        rl.end_mode_3d()
        self._gate_numbers()
        self._panel()
        self._timeline()
        if self.helps:
            self._help()
        rl.end_drawing()

    def _room(self, room: Room) -> None:
        a, b, top = room.length_m / 2, room.width_m / 2, room.ceiling_m
        for i in range(math.ceil(-a), math.floor(a) + 1):
            rl.draw_line_3d((i, 0, -b), (i, 0, b), FLOOR)
        for i in range(math.ceil(-b), math.floor(b) + 1):
            rl.draw_line_3d((-a, 0, i), (a, 0, i), FLOOR)
        rl.draw_cube_wires((0, top / 2, 0), 2 * a, top, 2 * b, WALL)

    def _gates(self, room: Room) -> None:
        hole, board = room.gate_opening_m, room.gate_board_m
        edge, thick = (board - hole) / 2, 0.02
        for (north, east, down), heading in self.gates:
            rl.rl_push_matrix()
            rl.rl_translatef(north, -down, east)
            rl.rl_rotatef(-math.degrees(heading), 0, 1, 0)
            for side in (-1, 1):
                off = side * (hole + edge) / 2
                rl.draw_cube((0, off, 0), thick, edge, board, GATE)
                rl.draw_cube((0, 0, off), thick, hole, edge, GATE)
            # An arrow on top points the way through.
            high = board / 2 + 0.05
            tip, left, right = (0.13, high, 0), (-0.05, high, -0.07), (-0.05, high, 0.07)
            rl.draw_triangle_3d(tip, left, right, INK)
            rl.draw_triangle_3d(tip, right, left, INK)
            rl.rl_pop_matrix()

    def _text(self, text: str, x: float, y: float, size: float, colour, middle=False) -> None:
        if middle:
            x -= rl.measure_text_ex(self.font, text, size, 0).x / 2
        rl.draw_text_ex(self.font, text, (round(x), round(y)), size, 0, colour)

    def _gate_numbers(self) -> None:
        eye = self.camera
        forward = rl.vector3_subtract(eye.target, eye.position)
        for number, ((north, east, down), _) in enumerate(self.gates, 1):
            place = rl.Vector3(north, -down + 0.52, east)
            if rl.vector3_dot_product(forward, rl.vector3_subtract(place, eye.position)) > 0:
                at = rl.get_world_to_screen(place, eye)
                self._text(str(number), at.x, at.y - 10, 20, INK, middle=True)

    def _panel(self) -> None:
        rl.draw_rectangle_rounded((20, 20, 400, 218), 0.06, 8, PANEL)
        copy, last = self.copy, self.stage == len(self.history.copies) - 1
        title = (
            "Before any training"
            if copy.updates == 0
            else "Fully trained"
            if last
            else f"After {copy.elapsed_s:.0f} seconds of training"
        )
        self._text(title, 38, 34, 26, INK)
        flown = duration(self.history.flown_s(copy))
        practice = f"{flown} of flying practice" if copy.updates else "It has never flown"
        self._text(practice, 38, 68, 18, FAINT)
        rows = (
            ("Drones flying", f"{len(self.crowd):,}", INK),
            ("Gates passed, each drone", f"{60 * self.moments[0].gates_per_s:.0f} a minute", GOOD),
            ("Crashes, each drone", f"{60 * self.moments[0].crashes_per_s:.1f} a minute", BAD),
            ("Playback speed", self._speed_in_words(), INK),
        )
        for i, (name, value, colour) in enumerate(rows):
            self._text(name, 38, 104 + 30 * i, 18, FAINT)
            width = rl.measure_text_ex(self.font, value, 20, 0).x
            self._text(value, 402 - width, 103 + 30 * i, 20, colour)

    def _speed_in_words(self) -> str:
        if self.paused:
            return "paused"
        if self.rate < 0.9 * self.speed:
            return f"{self.rate:.1f}x, GPU is busy"
        return f"{self.speed:g}x"

    def _bars(self) -> rl.Rectangle:
        width = min(rl.get_screen_width() - 40, 1100)
        left = (rl.get_screen_width() - width) / 2
        return rl.Rectangle(left, rl.get_screen_height() - 160, width, 140)

    def _timeline(self) -> None:
        """A column for each stage: gates upwards, crashes downwards. Clicking one goes there."""
        copies, area = self.history.copies, self._bars()
        rl.draw_rectangle_rounded(area, 0.08, 8, PANEL)
        labels = 128.0
        middle, tall, low = area.y + 72, 50.0, 26.0
        self._text("Gates passed", area.x + 14, middle - 34, 16, GOOD)
        self._text("Crashes", area.x + 14, middle + 7, 16, BAD)
        self._text("Training", area.x + 14, area.y + 112, 16, FAINT)
        most_gates = max(c.gates_per_s or 0.0 for c in copies) or 1.0
        most_crashes = max(c.crashes_per_s or 0.0 for c in copies) or 1.0
        step = (area.width - labels - 14) / len(copies)
        mouse = rl.get_mouse_position()
        for i, copy in enumerate(copies):
            column = rl.Rectangle(area.x + labels + i * step, area.y + 6, step, area.height - 12)
            over = rl.check_collision_point_rec(mouse, column)
            if i == self.stage or over:
                shade = (255, 255, 255, 34 if i == self.stage else 16)
                rl.draw_rectangle_rounded(column, 0.15, 6, shade)
            if over and rl.is_mouse_button_pressed(rl.MouseButton.MOUSE_BUTTON_LEFT):
                self.plays = False
                self.go_to(i)
            x, wide = column.x + 0.28 * step, 0.44 * step
            up = tall * (copy.gates_per_s or 0.0) / most_gates
            down = low * (copy.crashes_per_s or 0.0) / most_crashes
            rl.draw_rectangle_rec((x, middle - up, wide, up), GOOD)
            rl.draw_rectangle_rec((x, middle + 2, wide, down), BAD)
            when = f"{copy.elapsed_s:.0f} s" if copy.updates else "start"
            ink = PICKED if i == self.stage else FAINT
            self._text(when, column.x + step / 2, area.y + 112, 16, ink, middle=True)
        if self.plays and not self.paused:
            left = area.x + labels + self.stage * step + 0.1 * step
            done = min(self.shown_s / STAGE_S, 1.0)
            rl.draw_rectangle_rec((left, area.y + 131, 0.8 * step * done, 3), PICKED)

    def _help(self) -> None:
        left = rl.get_screen_width() - 410
        rl.draw_rectangle_rounded((left, 20, 390, 22 + 24 * len(HELP)), 0.06, 8, PANEL)
        for i, line in enumerate(HELP):
            self._text(line, left + 16, 32 + 24 * i, 16, FAINT)

    def run(self) -> None:
        while not rl.window_should_close():
            dt = min(rl.get_frame_time(), 0.1)
            self.handle_keys()
            on_panel = rl.check_collision_point_rec(rl.get_mouse_position(), self._bars())
            self.eye.handle_mouse(on_panel)
            self.advance(dt)
            self.draw(dt)
        self.pilots.shutdown(cancel_futures=True)


def open_window(width: int = 1600, height: int = 900) -> None:
    use_the_graphics_card()
    flags = rl.ConfigFlags
    rl.set_trace_log_level(rl.TraceLogLevel.LOG_WARNING)
    rl.set_config_flags(
        flags.FLAG_MSAA_4X_HINT | flags.FLAG_VSYNC_HINT | flags.FLAG_WINDOW_RESIZABLE
    )
    rl.init_window(width, height, "Drones learning to race")
    for _ in range(2):  # the first picture may be lost while the window opens
        rl.begin_drawing()
        rl.clear_background(BACK)
        rl.draw_text("Getting the drones ready. This can take half a minute.", 40, 40, 30, INK)
        rl.end_drawing()


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("--drones", type=int, default=1000)
    parser.add_argument("--history", type=Path, default=SAVED, help="from train --keep-history")
    parser.add_argument("--trained", action="store_true", help="start with the finished policy")
    parser.add_argument("--seed", type=int, default=0, help="which tracks and drones")
    args = parser.parse_args()
    torch.set_grad_enabled(False)
    history = History.load(args.history)
    open_window()
    tracks = random_tracks(Room(), 50, args.seed, "cuda", oval_share=0.0)
    crowd = Crowd(args.drones, tracks, args.seed)
    crowd.change_track()  # the first is a plain oval
    last = len(history.copies) - 1
    Show(crowd, history, last if args.trained else 0, plays=not args.trained).run()
    rl.close_window()


if __name__ == "__main__":
    main()
