"""Plays a flight again in 3D, in a window drawn with Raylib.

    uv run --group live air65 playback                   the newest flight there is
    uv run --group live air65 playback LOG00001.BFL      a blackbox file of Betaflight
    uv run --group live air65 playback runs/best/swift1  a kept run, in its scanned room

It plays kept best runs, flight logs of ours and blackbox files. Beside a blackbox flight, the same
sticks fly in the simulator. The panels look like those of the dashboard and the ground station.
"""

import argparse
import math
from collections.abc import Callable
from concurrent.futures import Future, ThreadPoolExecutor
from pathlib import Path
from typing import override

import numpy as np
import pyray as rl
import torch

from air65.dashboard.dashboard import kept
from air65.trials.playable import Playable

from .glow import Glow, Lines, floor_lines, pipe_lines, route_lines
from .hall import Hall
from .swarm import Swarm
from .take import AXES, KINDS, Shelf, Take, listed, looking_back
from .window import ABOARD_DEG, WIDE_DEG, Scene, looking, open_window

# The dark colours of the dashboard's style.css.
INK, PANEL, PAGE = (242, 244, 246, 255), (24, 27, 32, 255), (13, 15, 18, 255)
OFF, LINE, QUIET = (44, 49, 57, 255), (59, 65, 74, 255), (160, 168, 178, 255)
YELLOW, BLACK, RED = (247, 190, 0, 255), (21, 24, 28, 255), (255, 92, 102, 255)
MAGENTA = (238, 90, 171, 255)
# The same as light, for what glows: the drone's way, the simulated one's, pipes and floor.
WAYS = ((1.0, 0.25, 0.65), (1.0, 0.68, 0.05))
WHITE = (0.75, 0.88, 1.0)

HEAD, FOOT, SIDE, GAP = 60, 84, 350, 10  # sizes, in a window of 1600 by 900
SPEEDS = (0.1, 0.25, 0.5, 1.0, 2.0)
VIEWS = ("Chase", "On board", "Around", "Free")
SKIP_S, STEP_S = 0.5, 0.01
TRAIL_S, TOLD_S = 1.6, 2.0
KEYS = "Drag to look, W A S D to fly around, F to see it all, Space to pause, H to hide the panels"
CURVES_S = 1.5  # shown before and after now
MOST_LINES = 8192
FLOOR_M = 40.0
FLOOR_LIGHT = np.array([1.0, 1.0, 1.0, 2.0], dtype=np.float32)  # of its lines, as many times
BACK_S = 0.25  # how far back it is looked for where the drone came from
WALK_MPS = 3.0


def in_raylib(place: np.ndarray) -> np.ndarray:
    """North, east, down as x, y up, z."""
    return np.array([place[0], -place[2], place[1]])


class Viewpoint:
    """Where the viewer looks from: behind the drone, through its eyes, round it, or anywhere."""

    def __init__(self) -> None:
        self.view = "Chase"
        self.turn, self.lift = 0.6, 0.35  # rad: round the drone, or where the free one looks
        self.away = {"Chase": 0.55, "Around": 1.6}  # m
        self.eye, self.middle = np.array([-2.0, 1.5, 0.0]), np.zeros(3)
        self.jumps = True  # to its place, instead of gliding there

    def go(self, view: str) -> None:
        if view == "Free":  # goes on from where it is looked from now
            way = self.middle - self.eye
            way = way / max(float(np.linalg.norm(way)), 1e-6)
            self.turn, self.lift = math.atan2(way[2], way[0]), math.asin(min(max(way[1], -1), 1))
        elif self.view == "Free":
            self.lift = 0.35
        self.view, self.jumps = view, True

    def look_at_all(self, spots: np.ndarray) -> None:
        """Freely, from where all these places are in the picture."""
        low, high = spots.min(0), spots.max(0)
        middle = in_raylib((low + high) / 2)
        far = min(max(1.1 * float(np.linalg.norm((high - low)[:2])), 3.0), 40.0)
        self.eye, self.middle = middle + far * np.array([-0.75, 0.55, -0.45]), middle
        self.go("Free")

    def handle(self, dt: float, on_stage: bool) -> None:
        """The left button turns, the wheel goes nearer, and W, A, S, D, Q and E walk."""
        if on_stage and rl.is_mouse_button_down(rl.MouseButton.MOUSE_BUTTON_LEFT):
            moved = rl.get_mouse_delta()
            way = 1 if self.view == "Around" else -1
            self.turn += 0.004 * moved.x
            self.lift = min(max(self.lift + way * 0.004 * moved.y, -1.5), 1.5)
        wheel = rl.get_mouse_wheel_move() if on_stage else 0.0
        if wheel and self.view in self.away:
            self.away[self.view] = min(max(self.away[self.view] * 0.88**wheel, 0.2), 15.0)
        key, down = rl.KeyboardKey, rl.is_key_down
        ahead, right, up = (
            down(more) - down(less)
            for more, less in (
                (key.KEY_W, key.KEY_S),
                (key.KEY_D, key.KEY_A),
                (key.KEY_E, key.KEY_Q),
            )
        )
        if ahead or right or up:
            if self.view != "Free":
                self.go("Free")
            quick = 3.0 if down(key.KEY_LEFT_SHIFT) else 1.0
            look, metres = self._look(), quick * WALK_MPS * dt
            aside = np.array([-math.sin(self.turn), 0.0, math.cos(self.turn)])
            self.eye = self.eye + metres * (ahead * look + right * aside + up * np.eye(3)[1])
        if wheel and self.view == "Free":
            self.eye = self.eye + 0.4 * wheel * self._look()

    def _look(self) -> np.ndarray:
        flat = math.cos(self.lift)
        return np.array(
            [flat * math.cos(self.turn), math.sin(self.lift), flat * math.sin(self.turn)]
        )

    def camera(
        self, place: np.ndarray, attitude: np.ndarray, back: np.ndarray, dt: float
    ) -> rl.Camera3D:
        """`back` is the flat direction (north, east) that the drone came from."""
        here, wide, above = in_raylib(place), WIDE_DEG, np.array([0.0, 1.0, 0.0])
        if self.view == "On board":
            ahead, over = looking(attitude)
            eye, middle, wide, above = here, here + in_raylib(ahead), ABOARD_DEG, in_raylib(over)
        elif self.view == "Free":
            eye, middle = self.eye, self.eye + self._look()
        elif self.view == "Around":
            eye, middle = here + self.away["Around"] * self._look(), here
            eye[1] = max(eye[1], 0.03)
        else:
            away = self.away["Chase"]
            wanted = here + np.array([away * back[0], 0.35 * away, away * back[1]])
            share = 1.0 if self.jumps else 1.0 - math.exp(-9.0 * dt)
            old = self.eye - self.middle  # it glides round the drone, and never loses it
            off = old + share * (wanted - here - old)
            eye = here + off * (float(np.linalg.norm(wanted - here)) / np.linalg.norm(off))
            middle = here
        self.eye, self.middle, self.jumps = eye, middle, False
        return rl.Camera3D(
            rl.Vector3(*eye),
            rl.Vector3(*middle),
            rl.Vector3(*above),
            wide,
            rl.CameraProjection.CAMERA_PERSPECTIVE,
        )

    @property
    def size(self) -> float:
        """How much bigger than they are drones are drawn, or from afar they could not be seen."""
        if self.view in self.away:
            return min(max(0.9 * self.away[self.view], 1.0), 3.0)
        return 1.0 if self.view == "On board" else 2.5


class Playback(Scene):
    """The window."""

    def __init__(self, shelf: Shelf) -> None:
        super().__init__()
        self.shelf, self.take = shelf, None
        self.reader = ThreadPoolExecutor(1)
        self.greeted = False
        self.coming: Future[Take] | None = None
        self.says, self.says_s = "", 0.0
        self.shown: list[Playable] | None = None  # the list, while it is open
        self.first = 0  # row of it that is at the top
        self.at, self.speed, self.paused, self.winding = 0.0, 1.0, False, False
        self.point = Viewpoint()
        self.glow, self.swarm = Glow(), Swarm(2, 2)
        self.floor, self.pipes = Lines(MOST_LINES), Lines()
        self.floor.place(floor_lines(FLOOR_M, FLOOR_M) * FLOOR_LIGHT)
        self.ways, self.trails = ([Lines(MOST_LINES) for _ in range(2)] for _ in range(2))
        self.hall: Hall | None = None
        self.in_hall = True

    # What there is to play.

    def play(self, run: Playable) -> None:
        self.shown = None
        self.coming = self.reader.submit(self.shelf.take, run)

    def put_on(self, take: Take) -> None:
        """Shows this flight from its beginning."""
        self.take, self.at, self.paused = take, 0.0, False
        for way in self.ways:
            way.count = 0
        for flyer, way in zip(take.flyers, self.ways, strict=False):
            places = flyer.place[:: len(flyer.place) // MOST_LINES + 1]
            if len(places) > 1:
                way.place(route_lines(places, np.full(len(places), 0.13)))
        self.pipes.count = 0
        if track := take.track:
            self.pipes.place(pipe_lines(np.array(track["pipes"]), np.array(track["joints"])))
        if self.hall:
            self.hall.close()
        self.hall = Hall(take.room) if take.room else None
        self.point.jumps = True
        if not self.greeted:
            self.greeted = True
            self.tell(KEYS)

    def collect(self) -> None:
        """Takes the flight that was asked for, once it is read."""
        if self.coming and self.coming.done():
            coming, self.coming = self.coming, None
            try:
                self.put_on(coming.result())
            except (OSError, ValueError, KeyError) as error:
                self.tell(f"It can't be played: {error}")

    def tell(self, words: str) -> None:
        self.says, self.says_s = words, 8.0

    def show_list(self) -> None:
        self.shown = None if self.shown is not None else self.shelf.all()
        self.first = 0

    # What the keys and the mouse do.

    @property
    def seconds(self) -> float:
        return self.take.seconds if self.take else 0.0

    def go_to(self, t: float) -> None:
        if abs(t - self.at) > 0.3:
            self.point.jumps = True
        self.at = min(max(t, 0.0), self.seconds)

    def step(self, seconds: float) -> None:
        self.paused = True
        self.go_to(self.at + seconds)

    def pause(self) -> None:
        if self.at >= self.seconds:
            self.paused = False
            self.go_to(0.0)
        else:
            self.paused = not self.paused

    def change_speed(self, step: int) -> None:
        place = SPEEDS.index(self.speed) + step
        self.speed = SPEEDS[min(max(place, 0), len(SPEEDS) - 1)]

    def next_lap(self, way: int) -> None:
        """To the next begin of a lap or event, or the one before."""
        if self.take:
            times = [*self.take.crossings, *(t for t, _ in self.take.events)]
            there = [t for t in times if way * (t - self.at) > 0.05]
            if there:
                self.go_to(min(there) if way > 0 else max(there))

    def next_view(self) -> None:
        self.point.go(VIEWS[(VIEWS.index(self.point.view) + 1) % len(VIEWS)])

    def see_all(self) -> None:
        if self.take:
            self.point.look_at_all(self.take.spots())

    def leave_hall(self) -> None:
        self.in_hall = not self.in_hall

    def handle_keys(self) -> None:
        key, pressed = rl.KeyboardKey, rl.is_key_pressed
        views = (key.KEY_ONE, key.KEY_TWO, key.KEY_THREE, key.KEY_FOUR)
        actions: list[tuple[int, Callable[[], None]]] = [
            (key.KEY_SPACE, self.pause),
            (key.KEY_L, self.show_list),
            (key.KEY_C, self.next_view),
            (key.KEY_F, self.see_all),
            (key.KEY_R, self.leave_hall),
            (key.KEY_EQUAL, lambda: self.change_speed(1)),
            (key.KEY_KP_ADD, lambda: self.change_speed(1)),
            (key.KEY_MINUS, lambda: self.change_speed(-1)),
            (key.KEY_KP_SUBTRACT, lambda: self.change_speed(-1)),
            (key.KEY_HOME, lambda: self.go_to(0.0)),
            (key.KEY_END, lambda: self.go_to(self.seconds)),
            (key.KEY_H, self.hide_panels),
            (key.KEY_F11, rl.toggle_borderless_windowed),
            *((k, lambda v=v: self.point.go(v)) for k, v in zip(views, VIEWS, strict=True)),
        ]
        for name, action in actions:
            if pressed(name):
                action()
        for name, action in (  # these go on while they are held
            (key.KEY_LEFT, lambda: self.go_to(self.at - SKIP_S)),
            (key.KEY_RIGHT, lambda: self.go_to(self.at + SKIP_S)),
            (key.KEY_COMMA, lambda: self.step(-STEP_S)),
            (key.KEY_PERIOD, lambda: self.step(STEP_S)),
            (key.KEY_LEFT_BRACKET, lambda: self.next_lap(-1)),
            (key.KEY_RIGHT_BRACKET, lambda: self.next_lap(1)),
        ):
            if pressed(name) or rl.is_key_pressed_repeat(name):
                action()

    def handle_mouse(self, dt: float) -> None:
        ui, (left, top, wide, high) = self.panels, self._film_area()
        if self.shown is None and self.panelled and ui.clicked(left, top, wide, high):
            self.winding = True
        if self.winding:
            share = min(max((ui.mouse.x - left) / wide, 0.0), 1.0)
            self.go_to(share * self.seconds)
            self.winding = rl.is_mouse_button_down(rl.MouseButton.MOUSE_BUTTON_LEFT)
        free = self.shown is None and not self.winding
        self.point.handle(dt, free and ui.over(*self._stage_area()))

    def advance(self, dt: float) -> None:
        if self.take and not self.paused and not self.winding and self.shown is None:
            self.at = min(self.at + dt * self.speed, self.seconds)
            self.paused = self.at >= self.seconds

    # Drawing.

    @override
    def _stage_area(self) -> tuple[float, float, float, float]:
        ui = self.panels
        if not self.panelled:
            return 0, 0, ui.width, ui.height
        side = SIDE + 2 * GAP if self.take else 0
        return 0, HEAD, ui.width - side, ui.height - HEAD - FOOT

    def _film_area(self) -> tuple[float, float, float, float]:
        ui = self.panels
        return 460, ui.height - FOOT + 16, ui.width - 460 - 24, FOOT - 32

    def draw(self, dt: float) -> None:
        take = self.take
        self.glow.begin()
        if take:
            self._stage(take, dt)
        self.glow.end()
        rl.begin_drawing()
        rl.clear_background(PAGE)
        self.glow.show()
        ui = self.panels
        ui.begin()
        if take and self.shown is None:
            self._names(take)
        if self.panelled:
            self._head(take)
            if take:
                self._side(take)
                self._foot(take)
        if self.shown is not None:
            self._list(self.shown)
        self._words(dt)
        ui.end()
        rl.end_drawing()

    def _stage(self, take: Take, dt: float) -> None:
        row = self.at / take.dt
        poses = np.zeros((2, 3, 4), dtype=np.float32)
        poses[:, 1, 0] = 1.0
        for i, flyer in enumerate(take.flyers):
            poses[i, 0, :3], poses[i, 1] = flyer.at(row)
            first = max(int(row - TRAIL_S / take.dt), 0)
            places = np.concatenate((flyer.place[first : int(row) + 1], poses[i, :1, :3]))
            self.trails[i].place(route_lines(places, np.linspace(0.0, 1.8, len(places))))
        self.swarm.place(poses)
        back = looking_back(take.flyers[0].place, take.row(self.at), round(BACK_S / take.dt))
        self.camera = self.point.camera(poses[0, 0, :3], poses[0, 1], back, dt)
        rl.begin_mode_3d(self.camera)
        self._aim()
        if self.hall and self.in_hall:
            self.hall.draw()
        else:
            self.floor.draw(WHITE)
        aboard = self.point.view == "On board"
        if not aboard:
            self.swarm.draw_bodies(every=2, size=self.point.size)
        if take.track:
            self.pipes.draw(WHITE)
        for i in range(len(take.flyers)):
            self.ways[i].draw(WAYS[i])
            if not aboard:
                self.trails[i].draw(WAYS[i])
        if len(take.flyers) > 1 and not aboard:  # it would be in front of the camera
            self.swarm.draw_spirit(1, (0.0, 0.0, 0.0), WAYS[1], self.point.size)
        rl.end_mode_3d()

    def _names(self, take: Take) -> None:
        """Written beside the drones, and the numbers of the gates."""
        ui = self.panels
        if self.point.view in ("Around", "Free"):
            for i, flyer in enumerate(take.flyers):
                place, _ = flyer.at(self.at / take.dt)
                if at := self._on_screen(place[0], -place[2], place[1]):
                    side = 1 - 2 * i  # one name to the right of its drone, the other to the left
                    self._tag(flyer.name, at[0] + 34 * side, at[1] - 9, i, float(i))
        if take.track and self.point.view != "On board":
            gates: dict[tuple[float, ...], list[str]] = {}
            for i, middle in enumerate(take.track["middle"], 1):
                gates.setdefault(tuple(round(v, 2) for v in middle), []).append(str(i))
            for (north, east, down), numbers in gates.items():
                if at := self._on_screen(north, -down, east):
                    ui.text(", ".join(numbers), at[0], at[1] - 9, 18, INK, 0.5)

    def _tag(self, words: str, x: float, y: float, which: int, align: float) -> None:
        ui, colours = self.panels, ((MAGENTA, INK), (YELLOW, BLACK))
        wide = ui.text_width(words, 15) + 14
        ui.fill(x - align * wide, y, wide, 21, colours[which][0])
        ui.text(words, x - align * wide + 7, y + 3, 15, colours[which][1])

    def _button(
        self, x: float, y: float, wide: float, high: float, words: str, chosen: bool = False
    ) -> bool:
        """A flat one, as on the dashboard. Whether it was clicked."""
        ui = self.panels
        over = ui.over(x, y, wide, high)
        ui.fill(x, y, wide, high, INK if chosen else LINE if over else OFF)
        ui.text(words, x + wide / 2, y + high / 2 - 9, 17, BLACK if chosen else INK, 0.5)
        return ui.clicked(x, y, wide, high)

    def _head(self, take: Take | None) -> None:
        ui = self.panels
        ui.fill(0, 0, ui.width, HEAD, PANEL)
        ui.fill(0, HEAD - 1, ui.width, 1, INK)
        if self._button(0, 0, 130, HEAD - 1, "Flights  L", self.shown is not None):
            self.show_list()
        if not take:
            return
        x = 150.0
        for words, value in (("Playing", take.title), (KINDS[take.kind], take.below)):
            ui.text(words, x, 11, 14, QUIET)
            x += max(ui.text(value, x, 29, 18), ui.text_width(words, 14)) + 30
        wide = 118
        left = ui.width - len(VIEWS) * wide
        for i, view in enumerate(VIEWS):
            words = f"{view}  {i + 1}"
            if self._button(left + i * wide, 0, wide - 1, HEAD - 1, words, view == self.point.view):
                self.point.go(view)

    def _panel(self, y: float, high: float, title: str, more: str = "") -> tuple[float, float]:
        """One on the right. Returns the left and the right edge of what is in it."""
        ui = self.panels
        x = ui.width - SIDE - GAP
        ui.fill(x, y, SIDE, high, PANEL)
        ui.text(title, x + 16, y + 13, 18)
        ui.text(more, x + SIDE - 16, y + 15, 14, QUIET, 1.0)
        return x + 16, x + SIDE - 16

    def _side(self, take: Take) -> None:
        ui, rows, i = self.panels, take.rows, take.row(self.at)
        ui.fill(ui.width - SIDE - 2 * GAP, HEAD, SIDE + 2 * GAP, ui.height - HEAD - FOOT, PAGE)
        y = HEAD + GAP
        worked_out = "worked out" if take.kind == "blackbox" else ""
        left, right = self._panel(y, 214, "Speed and sticks", worked_out)
        for x, words, value in (
            (left, "Speed, m/s", f"{take.speed[i]:.1f}"),
            (left + 112, "Height, m", f"{max(-take.flyers[0].place[i, 2], 0.0):.1f}"),
        ):
            ui.text(words, x, y + 46, 14, QUIET)
            ui.text(value, x, y + 62, 40)
        if "volts" in rows:
            volts = rows["volts"][i]
            low = volts / take.cells < 3.3
            ui.text("Battery, V", left + 224, y + 46, 14, QUIET)
            ui.text(f"{volts:.1f}", left + 224, y + 62, 40, RED if low else INK)
        self._sticks(left, right, y + 118, rows["sticks"][i])
        y += 214 + GAP
        y = self._rates(take, y) if "sim_rate" in rows else self._laps(take, y)
        if "motors" in rows:
            self._motors(take, i, y)

    def _sticks(self, left: float, right: float, y: float, sticks: np.ndarray) -> None:
        """As on a radio: throttle and yaw on the left, pitch and roll on the right."""
        ui, (roll, pitch, yaw, throttle), size = self.panels, sticks, 80
        for x, across, up in ((left, yaw, 2 * throttle - 1), (left + size + 14, roll, pitch)):
            ui.fill(x, y, size, size, OFF)
            ui.fill(x + size / 2, y, 1, size, LINE)
            ui.fill(x, y + size / 2, size, 1, LINE)
            ui.dot((x + size / 2 * (1 + 0.86 * across), y + size / 2 * (1 - 0.86 * up)), 6, MAGENTA)
        x = left + 2 * size + 36
        ui.text("Throttle", x, y + 4, 14, QUIET)
        ui.text(f"{100 * throttle:.0f} %", x, y + 20, 26)
        ui.fill(x, y + 58, right - x, 8, OFF)
        ui.fill(x, y + 58, (right - x) * min(max(throttle, 0.0), 1.0), 8, INK)

    def _rates(self, take: Take, y: float) -> float:
        """How fast the drone turns, and the simulated one with the same sticks."""
        ui, high = self.panels, 312
        left, right = self._panel(y, high, "Turning", "degrees a second")
        x = left
        for words, colour in (("Drone", INK), ("Simulator, same sticks", YELLOW)):
            ui.fill(x, y + 48, 16, 3, colour)
            x += 22 + ui.text(words, x + 22, y + 41, 14, QUIET) + 18
        rows = round(CURVES_S / take.dt)
        now = self.at / take.dt
        begin, end = max(int(now) - rows, 0), min(int(now) + rows + 1, len(take.speed))
        across = left + (right - left) * (np.arange(begin, end) - now + rows) / (2 * rows)
        for axis, name in enumerate(AXES):
            middle, tall = y + 104 + 82 * axis, 30
            real, sim = take.rows["rate"][:, axis], take.rows["sim_rate"][:, axis]
            most = max(float(np.abs(real).max()), float(np.abs(sim).max()), 60.0)
            ui.fill(left, middle, right - left, 1, LINE)
            for values, colour in ((sim, YELLOW), (real, INK)):
                spots = np.column_stack((across, middle - tall * values[begin:end] / most))
                if len(spots) > 1:
                    ui.curve(spots, 1.6, colour)
            ui.text(name, left, middle - 42, 14)
            if axis < len(take.apart):
                off = f"{take.apart[axis]['dps']:.0f} apart, typically"
                ui.text(off, right, middle - 42, 14, QUIET, 1.0)
        ui.fill((left + right) / 2, y + 70, 1, high - 80, MAGENTA)
        return y + high + GAP

    def _laps(self, take: Take, y: float) -> float:
        ui = self.panels
        fit = max(int((ui.height - FOOT - GAP - y - 120) / 24), 1)  # so many laps are listed
        first = min(max(take.lap(self.at) - fit // 2, 0), max(len(take.laps) - fit, 0))
        shown = take.laps[first : first + fit]
        high = 120 + 24 * max(len(shown), 1)
        left, right = self._panel(y, high, "Laps", "seconds")
        lap = take.lap(self.at)
        words = f"Lap {lap}" if 0 < lap <= len(take.laps) else "Before lap 1" if not lap else "Over"
        ui.fill(left, y + 44, right - left, 54, YELLOW)
        ui.text(words, left + 12, y + 59, 24, BLACK)
        if 0 < lap <= len(take.laps):
            running = self.at - take.crossings[lap - 1]
            ui.text(f"{running:.2f}", right - 12, y + 59, 24, BLACK, 1.0)
        if not take.laps:
            ui.text("No lap was finished", left, y + 116, 16, QUIET)
            return y + high + GAP
        most, best = max(take.laps), min(take.laps)
        for i, seconds in enumerate(shown, first + 1):
            at = y + 112 + 24 * (i - first - 1)
            done = i < lap
            ui.text(str(i), left, at, 15, QUIET)
            wide = (right - left - 90) * seconds / most
            colour = YELLOW if seconds == best else INK
            ui.fill(left + 26, at + 4, wide, 9, colour if done else OFF)
            ui.text(f"{seconds:.2f}", right, at, 15, INK if done else QUIET, 1.0)
        return y + high + GAP

    def _motors(self, take: Take, i: int, y: float) -> None:
        ui = self.panels
        high = ui.height - FOOT - GAP - y
        if high < 130:
            return
        heavy = f"{100 * take.weight:.0f} % of the simulator's weight" if take.weight else ""
        left, right = self._panel(y, high, "Motors, %", heavy)
        names, step = ("Rear right", "Front right", "Rear left", "Front left"), (high - 48) / 4
        for k, name in enumerate(names):
            at = y + 46 + step * k
            ui.text(name, left, at, 14, QUIET)
            for j, (rows, colour) in enumerate((("motors", INK), ("sim_motors", YELLOW))):
                share = float(take.rows[rows][i, k])
                ui.fill(left + 88, at + 1 + 9 * j, right - left - 132, 6, OFF)
                ui.fill(left + 88, at + 1 + 9 * j, (right - left - 132) * share, 6, colour)
            ui.text(f"{100 * take.rows['motors'][i, k]:.0f}", right, at, 14, INK, 1.0)

    def _foot(self, take: Take) -> None:
        ui = self.panels
        top = ui.height - FOOT
        ui.fill(0, top, ui.width, FOOT, PANEL)
        ui.fill(0, top, ui.width, 1, INK)
        y, high = top + 22, 40
        if self._button(24, y, 76, high, "Play" if self.paused else "Pause", chosen=self.paused):
            self.pause()
        for i, speed in enumerate(SPEEDS):
            chosen = speed == self.speed
            if self._button(108 + 52 * i, y, 51, high, f"{speed:g}x", chosen):
                self.speed = speed
        ui.text(f"{self.at:.2f}", 440, y + 2, 20, INK, 1.0)
        ui.text(f"of {take.seconds:.1f} s", 440, y + 24, 14, QUIET, 1.0)
        left, base, wide, tall = self._film_area()
        ui.fill(left, base, wide, tall, OFF)
        every = max(len(take.speed) // 800, 1)
        speeds = take.speed[::every]
        across = left + wide * np.arange(len(speeds)) * every / max(len(take.speed) - 1, 1)
        heights = base + tall - 4 - (tall - 10) * speeds / max(float(take.speed.max()), 0.5)
        if len(speeds) > 1:
            ui.curve(np.column_stack((across, heights)), 1.4, QUIET)
        for t in take.crossings:
            ui.fill(self._across(t), base, 1, tall, LINE)
        for t, _ in take.events:
            ui.fill(self._across(t) - 1, base, 2, tall, YELLOW)
        now = self._across(self.at)
        ui.fill(now - 1, base - 6, 2, tall + 12, MAGENTA)
        ui.dot((now, base - 6), 5, MAGENTA)

    def _across(self, t: float) -> float:
        left, _, wide, _ = self._film_area()
        return left + wide * t / max(self.seconds, 1e-6)

    def _list(self, runs: list[Playable]) -> None:
        """Every flight there is. A click plays one."""
        ui = self.panels
        bottom = ui.height - FOOT if self.take else ui.height
        ui.fill(0, HEAD, ui.width, bottom - HEAD, PAGE)
        step, y = 46, HEAD + 24.0
        room = int((bottom - y) // step)
        self.first -= round(rl.get_mouse_wheel_move())
        self.first = min(max(self.first, 0), max(len(runs) - room, 0))
        if not runs:
            words = (
                "No flight is there yet. Copy a log into the folder logs, or start with its name."
            )
            ui.text(words, 24, y + 8, 20, QUIET)
        for run in runs[self.first : self.first + room]:
            what, more, when = listed(run)
            over = ui.over(24, y, ui.width - 48, step - 4)
            ui.fill(24, y, ui.width - 48, step - 4, LINE if over else PANEL)
            ui.text(KINDS[run.kind], 40, y + 12, 17, QUIET)
            ui.text(what, 190, y + 12, 18)
            ui.text(more, 0.62 * ui.width, y + 12, 17, QUIET)
            ui.text(when, ui.width - 40, y + 12, 17, QUIET, 1.0)
            if ui.clicked(24, y, ui.width - 48, step - 4):
                self.play(run)
            y += step

    def _words(self, dt: float) -> None:
        """What has happened, or what it is doing."""
        ui, words = self.panels, ""
        self.says_s -= dt
        if self.coming:
            words = (
                "Reading the flight. The sticks of a blackbox file are flown in the simulator first"
            )
        elif self.says_s > 0:
            words = self.says
        elif self.take and self.shown is None:
            words = next((w for t, w in self.take.events if t <= self.at < t + TOLD_S), "")
        if not words:
            return
        x, y, wide, high = self._stage_area()
        if self.shown is not None:  # below the list and not over it
            y += high - 80
        size = ui.text_width(words, 19) + 36
        ui.fill(x + (wide - size) / 2, y + 18, size, 44, INK)
        ui.text(words, x + wide / 2, y + 30, 19, BLACK, 0.5)

    def run(self) -> None:
        while not rl.window_should_close():
            dt = min(rl.get_frame_time(), 0.1)
            self.panels.measure()
            self.collect()
            self.handle_keys()
            self.handle_mouse(dt)
            self.advance(dt)
            self.draw(dt)
        self.reader.shutdown(wait=False, cancel_futures=True)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("flight", type=Path, nargs="?", help="a log, or the folder of a kept run")
    parser.add_argument("--runs", type=Path, nargs="+", default=[Path("runs")])
    parser.add_argument(
        "--kept", type=Path, default=kept(), help="where to keep what it has worked out"
    )
    args = parser.parse_args()
    torch.set_num_threads(4)
    shelf = Shelf(args.runs, args.kept)
    try:
        run = shelf.open(args.flight) if args.flight else shelf.newest()
    except (OSError, ValueError) as error:
        parser.exit(1, f"{args.flight} can't be played: {error}\n")
    open_window("Playback")
    window = Playback(shelf)
    if run:
        window.play(run)
    else:
        window.show_list()
    window.run()
    rl.close_window()


if __name__ == "__main__":
    main()
