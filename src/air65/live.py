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
from functools import partial
from itertools import pairwise
from pathlib import Path

import numpy as np
import pyray as rl
import torch

from .course import Room, random_tracks
from .crowd import FASTEST_MPS, MOMENT, Crowd, Moment
from .history import History
from .panels import (
    BAD,
    DOCK,
    FAINT,
    FLOOR,
    GATE,
    GOOD,
    HALL,
    INK,
    LEG,
    LINE,
    METRES,
    RAISED,
    SLOW,
    WALL,
    Panels,
)
from .swarm import CRASHED, FULL_COLOUR_MPS, ROUTE_COLOURS, Swarm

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
TOP, DOCK_WIDE, CHART_HIGH = 52, 340, 206  # sizes of the panels
NUMBERS_EVERY_S = 0.25  # quicker than this, nobody could read them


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
    away: float = 10.0  # m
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
            tall = 1.15 * max(room.width_m, room.length_m * 0.6)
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
        self.panels, self.panelled = Panels(), True
        self.eye = Eye()
        self.camera = rl.Camera3D(
            rl.Vector3(8, 6, 6), rl.Vector3(0, 0, 0), rl.Vector3(0, 1, 0), 50.0, 0
        )
        self.plays, self.paused = plays, False
        self.speed, self.route_s, self.followed = 1.0, 1.5, 0
        self.shown_s = self.now_s = 0.0
        self.numbers_s = 0.0  # until the numbers in the panels are read again
        self.numbers: dict[str, float] = {}
        self.wanted: list[Callable[[], None]] = []  # by clicks, for when the picture is finished
        # Where everyone was lately, oldest first.
        self.trail: deque[np.ndarray] = deque(maxlen=round(BEHIND_S / self.moment_s))
        self.go_to(stage)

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

    # What the keys and the buttons do.

    def pause(self) -> None:
        self.paused = not self.paused

    def pick_stage(self, stage: int) -> None:
        self.plays = False
        self.go_to(stage)

    def play(self) -> None:
        self.plays = not self.plays
        self.shown_s = 0.0
        if self.plays and self.stage == len(self.history.copies) - 1:
            self.go_to(0)

    def change_track(self) -> None:
        self._start_again(self.crowd.change_track)

    def follow_next(self) -> None:
        self.followed = (self.followed + 1) % len(self.crowd)
        self.numbers_s = 0.0

    def change_speed(self, step: int) -> None:
        place = SPEEDS.index(self.speed) + step
        self.speed = SPEEDS[min(max(place, 0), len(SPEEDS) - 1)]

    def change_routes(self, factor: float) -> None:
        self.route_s = min(max(self.route_s * factor, SHORTEST_ROUTE_S), LONGEST_ROUTE_S)

    def handle_keys(self) -> None:
        key, pressed = rl.KeyboardKey, rl.is_key_pressed
        for keys, action in (
            ((key.KEY_SPACE,), self.pause),
            ((key.KEY_RIGHT,), lambda: self.pick_stage(self.stage + 1)),
            ((key.KEY_LEFT,), lambda: self.pick_stage(self.stage - 1)),
            ((key.KEY_A,), self.play),
            ((key.KEY_T,), self.change_track),
            ((key.KEY_C,), self.eye.next),
            ((key.KEY_N,), self.follow_next),
            ((key.KEY_EQUAL, key.KEY_KP_ADD), lambda: self.change_speed(1)),
            ((key.KEY_MINUS, key.KEY_KP_SUBTRACT), lambda: self.change_speed(-1)),
            ((key.KEY_H,), self.hide_panels),
            ((key.KEY_F11,), rl.toggle_borderless_windowed),
        ):
            if any(pressed(k) for k in keys):
                action()
        if rl.is_key_down(key.KEY_UP):
            self.change_routes(1.02)
        if rl.is_key_down(key.KEY_DOWN):
            self.change_routes(1 / 1.02)

    def hide_panels(self) -> None:
        self.panelled = not self.panelled

    # Drawing.

    def _stage_area(self) -> tuple[float, float, float, float]:
        """Where the room is drawn, between the panels: left, top, width, height."""
        ui = self.panels
        if not self.panelled:
            return 0, 0, ui.width, ui.height
        return 0, TOP, ui.width - DOCK_WIDE, ui.height - TOP - CHART_HIGH

    def draw(self, dt: float) -> None:
        room = self.crowd.tracks.room
        poses = self.moments[0].towards(self.moments[1], self.share)
        self.swarm.place(poses)
        now, was = poses[self.followed, 0, :3], self.trail[0][self.followed]
        self.camera = self.eye.camera(now, was, dt, room, self.camera)
        picked = self.followed if self.eye.way == "behind" else -1
        self._read_numbers(poses, dt)
        rl.begin_drawing()
        rl.clear_background(HALL)
        rl.begin_mode_3d(self.camera)
        self._aim()
        self._room(room)
        self._gates(room)
        shown = round(self.route_s / self.moment_s)
        # The more routes lie on top of each other, the fainter each is.
        strength = min(0.9, 9.0 / math.sqrt(len(self.crowd) * self.route_s))
        every = 25 if picked >= 0 else 1
        self.swarm.draw(self.now_s, shown, strength, 1.0, MARKS_LAST_S, picked, every)
        rl.end_mode_3d()
        self.panels.begin()
        self._labels(room, now)
        if self.panelled:
            self._toolbar()
            self._dock()
            self._timeline()
        else:
            self.panels.text("Press H to show the panels", 18, self.panels.height - 32, 17, FAINT)
        self.panels.end()
        rl.end_drawing()
        for action in self.wanted:
            action()
        self.wanted.clear()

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

    def _room(self, room: Room) -> None:
        a, b, top = room.length_m / 2, room.width_m / 2, room.ceiling_m
        corners = [(-a, -b), (-a, b), (a, b), (a, -b)]
        low = [rl.Vector3(x, 0, z) for x, z in corners]
        rl.draw_triangle_3d(low[0], low[1], low[2], FLOOR)
        rl.draw_triangle_3d(low[0], low[2], low[3], FLOOR)
        # The walls face inwards, so the near ones don't show.
        for (x, z), (x2, z2) in zip(corners, corners[1:] + corners[:1], strict=True):
            foot, next_foot = rl.Vector3(x, 0, z), rl.Vector3(x2, 0, z2)
            head, next_head = rl.Vector3(x, top, z), rl.Vector3(x2, top, z2)
            rl.draw_triangle_3d(foot, head, next_head, WALL)
            rl.draw_triangle_3d(foot, next_head, next_foot, WALL)
        lift = 0.004  # over the floor, or they flicker
        for i in range(math.ceil(-a), math.floor(a) + 1):
            rl.draw_line_3d((i, lift, -b), (i, lift, b), METRES)
        for i in range(math.ceil(-b), math.floor(b) + 1):
            rl.draw_line_3d((-a, lift, i), (a, lift, i), METRES)
        rl.draw_cube_wires((0, top / 2, 0), 2 * a, top, 2 * b, METRES)

    def _gates(self, room: Room) -> None:
        hole, board = room.gate_opening_m, room.gate_board_m
        edge, thick = (board - hole) / 2, 0.02
        for (north, east, down), heading in self.gates:
            rl.rl_push_matrix()
            rl.rl_translatef(north, -down, east)
            rl.rl_rotatef(-math.degrees(heading), 0, 1, 0)
            legs = -down - board / 2
            for side in (-1, 1):
                off = side * (hole + edge) / 2
                rl.draw_cube((0, off, 0), thick, edge, board, GATE)
                rl.draw_cube((0, 0, off), thick, hole, edge, GATE)
                rl.draw_cube((0, -(board + legs) / 2, off), thick, legs, thick, LEG)
            # An arrow on top points the way through.
            high = board / 2 + 0.05
            tip, left, right = (0.13, high, 0), (-0.05, high, -0.07), (-0.05, high, 0.07)
            rl.draw_triangle_3d(tip, left, right, INK)
            rl.draw_triangle_3d(tip, right, left, INK)
            rl.rl_pop_matrix()

    def _labels(self, room: Room, now: np.ndarray) -> None:
        for number, ((north, east, down), _) in enumerate(self.gates, 1):
            if at := self._on_screen(north, -down + room.gate_board_m / 2 + 0.22, east):
                aside = 20 if self.eye.way == "above" else 0  # or it lies on the arrow
                self.panels.text(str(number), at[0] + aside, at[1] - 11, 22, INK, 0.5)
        if self.eye.way != "behind" and (at := self._on_screen(now[0], -now[2], now[1])):
            rl.draw_ring(at, 13, 15, 0, 360, 36, INK)
            self.panels.text(f"Drone {self.followed + 1}", at[0] + 21, at[1] - 9, 17, INK)

    def _toolbar(self) -> None:
        ui = self.panels
        ui.fill(0, 0, ui.width, TOP, DOCK)
        ui.fill(0, TOP - 1, ui.width, 1, LINE)
        x = 18 + ui.text("Drones learning to race", 18, 15, 22) + 26
        for label, key, action in (
            ("Carry on" if self.paused else "Pause", "Space", self.pause),
            ("Slower", "-", lambda: self.change_speed(-1)),
            ("Faster", "+", lambda: self.change_speed(1)),
            (f"View: {self.eye.way}", "C", self.eye.next),
            ("Next drone", "N", self.follow_next),
            ("New track", "T", self.change_track),
            ("Full screen", "F11", rl.toggle_borderless_windowed),
            ("Hide panels", "H", self.hide_panels),
        ):
            wide, clicked = ui.button(x, 10, label, key)
            x += wide + 8
            if clicked:
                self.wanted.append(action)
        words, colour = self._speed_in_words()
        ui.text(words, 18, TOP + 14, 18, colour)

    def _speed_in_words(self) -> tuple[str, tuple[int, int, int, int]]:
        if self.paused:
            return "Paused", INK
        if self.rate < 0.9 * self.speed:
            return f"{self.rate:.1f}x speed: the graphics card is busy", SLOW
        return f"{self.speed:g}x speed", FAINT

    def _read_numbers(self, poses: np.ndarray, dt: float) -> None:
        self.numbers_s -= dt
        if self.numbers_s > 0 and self.numbers:
            return
        self.numbers_s = NUMBERS_EVERY_S
        flying = poses[:, 2, 3] == 0
        speed = poses[:, 0, 3] % 1.0 * FASTEST_MPS
        self.numbers = {
            "flying": int(flying.sum()),
            "speed": float(speed[flying].mean()) if flying.any() else 0.0,
            "its speed": float(speed[self.followed]),
            "its height": max(0.0, -float(poses[self.followed, 0, 2])),
            "it flies": bool(flying[self.followed]),
        }

    def _stage_in_words(self) -> str:
        if self.copy.updates == 0:
            return "Before any training"
        if self.stage == len(self.history.copies) - 1:
            return "Fully trained"
        return f"After {self.copy.elapsed_s:.0f} s of training"

    def _dock(self) -> None:
        ui, copy, now = self.panels, self.copy, self.numbers
        left, right = ui.width - DOCK_WIDE + 20, ui.width - 20
        ui.fill(ui.width - DOCK_WIDE, TOP, DOCK_WIDE, ui.height - TOP, DOCK)
        ui.fill(ui.width - DOCK_WIDE, TOP, 1, ui.height - TOP, LINE)

        def line(y: float) -> None:
            ui.fill(left - 20, y, DOCK_WIDE, 1, LINE)

        def row(y: float, name: str, value: str, colour=INK) -> None:
            ui.text(name, left, y, 18, FAINT)
            ui.text(value, right, y, 18, colour, 1.0)

        y = TOP + 20
        ui.text(self._stage_in_words(), left, y, 28)
        flown = duration(self.history.flown_s(copy))
        practice = f"{flown} of flying practice in all" if copy.updates else "It has never flown"
        ui.text(practice, left, y + 36, 18, FAINT)

        y += 80
        line(y)
        ui.text("Each drone, a minute", left, y + 16, 18, FAINT)
        for x, name, value in (
            (left, "gates passed", f"{60 * self.moments[0].gates_per_s:.0f}"),
            (left + 160, "crashes", f"{60 * self.moments[0].crashes_per_s:.1f}"),
        ):
            ui.text(value, x, y + 42, 50)
            ui.fill(x, y + 101, 10, 10, GOOD if x == left else BAD)
            ui.text(name, x + 17, y + 96, 18, FAINT)

        y += 138
        line(y)
        row(y + 16, "In the air", f"{now['flying']:,} of {len(self.crowd):,}")
        wide = right - left
        ui.fill(left, y + 44, wide, 6, RAISED)
        ui.fill(left, y + 44, wide * now["flying"] / len(self.crowd), 6, INK)
        row(y + 62, "Their average speed", f"{now['speed']:.1f} m/s")

        y += 100
        line(y)
        ui.text(f"Drone {self.followed + 1}", left, y + 16, 20)
        state = ("Flying", INK) if now["it flies"] else ("Crashed", BAD)
        ui.text(state[0], right, y + 17, 18, state[1], 1.0)
        row(y + 46, "Speed", f"{now['its speed']:.1f} m/s")
        row(y + 72, "Height", f"{now['its height']:.2f} m")

        y += 110
        line(y)
        self._routes(left, right, y)

    def _routes(self, left: float, right: float, y: float) -> None:
        """What the colours of the routes mean, and how long they are."""
        ui, wide = self.panels, right - left
        ui.text("Routes", left, y + 16, 20)
        ui.text(f"last {self.route_s:.1f} s", right, y + 17, 18, INK, 1.0)
        at = left
        for (start, colour), (end, following) in pairwise(ROUTE_COLOURS):
            part = wide * (end - start)
            one, other = (tuple(round(255 * v) for v in c) + (255,) for c in (colour, following))
            rl.draw_rectangle_gradient_ex((at, y + 48, part, 10), one, one, other, other)
            at += part
        ui.text("0", left, y + 64, 17, FAINT)
        ui.text(f"{FULL_COLOUR_MPS / 2:.0f}", left + wide / 2, y + 64, 17, FAINT, 0.5)
        ui.text(f"{FULL_COLOUR_MPS:.0f} m/s or more", right, y + 64, 17, FAINT, 1.0)
        ui.fill(left, y + 95, 26, 4, tuple(round(255 * v) for v in CRASHED) + (255,))
        ui.text("ended in a crash", left + 36, y + 87, 18, FAINT)
        step, clicked = ui.button(left, y + 118, "Shorter", "Down")
        if clicked:
            self.wanted.append(lambda: self.change_routes(1 / 1.5))
        if ui.button(left + step + 8, y + 118, "Longer", "Up")[1]:
            self.wanted.append(lambda: self.change_routes(1.5))

    def _timeline(self) -> None:
        """Two bars for each stage of the training. Clicking one goes there."""
        ui, copies = self.panels, self.history.copies
        top, wide = ui.height - CHART_HIGH, ui.width - DOCK_WIDE
        ui.fill(0, top, wide, CHART_HIGH, DOCK)
        ui.fill(0, top, wide, 1, LINE)
        ui.text(f"Training, stage {self.stage + 1} of {len(copies)}", 18, top + 14, 20)
        x = wide - 18
        for label, key, action in reversed(
            (
                ("Earlier", "Left", lambda: self.pick_stage(self.stage - 1)),
                ("Later", "Right", lambda: self.pick_stage(self.stage + 1)),
                ("Stop playing" if self.plays else "Play all stages", "A", self.play),
            )
        ):
            size = ui.text_width(label, 17) + ui.text_width(key, 14) + 43
            x -= size
            if ui.button(x, top + 9, label, key)[1]:
                self.wanted.append(action)
            x -= 8

        labels, first = 196, top + 50
        step = (wide - labels - 18) / len(copies)
        rows = (
            (
                "Gates passed a minute",
                first + 66,
                GOOD,
                [60 * (c.gates_per_s or 0) for c in copies],
            ),
            ("Crashes a minute", first + 116, BAD, [60 * (c.crashes_per_s or 0) for c in copies]),
        )
        talls = (44, 26)
        for name, base, _, _ in rows:
            ui.text(name, 18, base - 17, 16, FAINT)
            ui.fill(labels, base, wide - labels - 18, 1, LINE)
        ui.text("Trained for", 18, first + 126, 16, FAINT)
        for i, copy in enumerate(copies):
            left, here = labels + i * step, i == self.stage
            box = (left, first, step, CHART_HIGH - 56)
            over = ui.over(*box)
            if here or over:
                rl.draw_rectangle_rounded(box, 0.08, 6, LINE if here else RAISED)
            if ui.clicked(*box):
                self.wanted.append(partial(self.pick_stage, i))
            for (_, base, colour, values), tall in zip(rows, talls, strict=True):
                high = max(tall * values[i] / (max(values) or 1.0), 1.0)
                bar = min(0.4 * step, 24)
                ui.fill(left + step / 2 - bar / 2, base - high, bar, high, colour)
                if here or over:
                    digits = 0 if values[i] >= 10 else 1
                    ui.text(
                        f"{values[i]:.{digits}f}", left + step / 2, base - high - 17, 16, INK, 0.5
                    )
            when = f"{copy.elapsed_s:.0f} s" if copy.updates else "0 s"
            ui.text(when, left + step / 2, first + 126, 16, INK if here else FAINT, 0.5)
        if self.plays:
            done = min(self.shown_s / STAGE_S, 1.0)
            ui.fill(labels + self.stage * step, first + 146, step * done, 3, INK)

    def run(self) -> None:
        while not rl.window_should_close():
            dt = min(rl.get_frame_time(), 0.1)
            self.panels.measure()
            self.handle_keys()
            self.eye.handle_mouse(on_panel=not self.panels.over(*self._stage_area()))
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
        rl.clear_background(HALL)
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
