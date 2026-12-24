"""Plays a flight again in 3D, in a window drawn with Raylib.

    uv run --group live air65 playback                   the newest flight there is
    uv run --group live air65 playback LOG00001.BFL      a blackbox file of Betaflight
    uv run --group live air65 playback runs/best/swift1  a kept run, in its scanned room

It plays kept best runs, flight logs of ours and blackbox files. Beside a blackbox flight, the same
sticks fly in the simulator. Round the picture stands what the drone did and saw at that moment,
laid out and coloured as the dashboard and the ground station are.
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

from .board import EDGE, GAP, PLAY, TOP, Board
from .glow import Glow, Lines, route_lines
from .hall import Hall
from .look import Look
from .sheet import BLACK, GREY, INK, LINE, MAGENTA, PAGE, PANEL, QUIET, WHITE, YELLOW, Sheet, dashes
from .solid import Ground, Pipes
from .swarm import Swarm
from .take import KINDS, Shelf, Take, listed, looking_back
from .window import ABOARD_DEG, WIDE_DEG, Scene, looking, open_window

# Light, for what glows: the drone's way and the simulated one's, and a neutral one.
WAYS = ((1.0, 0.25, 0.65), (1.0, 0.68, 0.05))

NAMES = {"run": "Best run", "log": "Flight log", "blackbox": "Blackbox"}
SPEEDS = {0.25: "¼", 0.5: "½", 1.0: "1\u00d7", 2.0: "2\u00d7"}
VIEWS = ("On board", "Chase", "Around", "Free")
SAID = {
    "On board": "From the drone's camera, drawn sharp",
    "Chase": "From behind the drone",
    "Around": "From beside the drone",
    "Free": "From where you like",
}
SKIP_S, STEP_S = 0.5, 0.01
TRAIL_S, TOLD_S = 1.6, 2.0
KEYS = "Drag to look, W A S D to fly around, F to see it all, Space to pause, H to hide the panels"
MOST_LINES = 8192
BACK_S = 0.25  # how far back it is looked for where the drone came from
WALK_MPS = 3.0
HALO_IN_ROOM = 0.012  # in front of bright walls, or they would cover everything with haze


def in_raylib(place: np.ndarray) -> np.ndarray:
    """North, east, down as x, y up, z."""
    return np.array([place[0], -place[2], place[1]])


class Viewpoint:
    """Where the viewer looks from: behind the drone, through its eyes, round it, or anywhere."""

    def __init__(self) -> None:
        self.view = "On board"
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
        self.sheet = Sheet()
        super().__init__(self.sheet)
        self.shelf, self.take = shelf, None
        self.board: Board | None = None
        self.reader = ThreadPoolExecutor(1)
        self.greeted = False
        self.coming: Future[Take] | None = None
        self.says, self.says_s = "", 0.0
        self.shown: list[Playable] | None = None  # the list, while it is open
        self.first = 0  # row of it that is at the top
        self.at, self.speed, self.paused, self.winding = 0.0, 1.0, False, False
        self.point = Viewpoint()
        self.glow, self.swarm = Glow(), Swarm(2, 2)
        self.ground, self.pipes = Ground(), None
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
        for old in (self.pipes, self.hall, self.board):
            if old:
                old.close()
        track = take.track
        self.pipes = Pipes(np.array(track["pipes"]), np.array(track["joints"])) if track else None
        self.hall = Hall.of(take.room) if take.room else None
        self.board = Board(self.sheet, take)
        # A blackbox knows of no track, so there is more to see from behind.
        self.point.go("On board" if track else "Chase")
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
        speeds = list(SPEEDS)
        place = speeds.index(self.speed) + step
        self.speed = speeds[min(max(place, 0), len(speeds) - 1)]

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
        ui, (left, top, wide, high) = self.sheet, Board.film(self.sheet)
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
        ui = self.sheet
        return Board.stage(ui) if self.panelled else (0, 0, ui.width, ui.height)

    def draw(self, dt: float) -> None:
        take = self.take
        self.glow.begin()
        if take:
            self._stage(take, dt)
        self.glow.end()
        rl.begin_drawing()
        rl.clear_background(PAGE)
        if take and self.hall and self.in_hall:
            self.glow.show(HALO_IN_ROOM)
        else:
            self.glow.show()
        ui = self.sheet
        ui.begin()
        if take and self.board and self.shown is None:
            if self.panelled:
                self._margins()
            self._over_picture(take)
            if self.panelled:
                self.board.draw(self.at)
                self._controls()
        if self.panelled:
            self._head()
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
        place, attitude = take.flyers[0].at(row)
        self.camera = self.point.camera(place, attitude, back, dt)
        x, y, wide, high = self._stage_area()
        aboard = self.point.view == "On board"
        if aboard:
            ahead, over = map(in_raylib, looking(attitude))
            shape, lens = wide / high, take.more.get("lens")
            self.look = Look.aboard(in_raylib(place), ahead, over, shape, lens)
        else:
            self.look = Look.plain(self.point.eye, self.point.middle, WIDE_DEG, wide / high)
        full_wide, full_high = self.sheet.width, self.sheet.height
        area = (
            (2 * x + wide) / full_wide - 1,
            1 - (2 * y + high) / full_high,
            wide / full_wide,
            high / full_high,
        )
        rl.begin_mode_3d(self.camera)
        self._aim()
        self.ground.draw(self.look, area)
        if self.hall and self.in_hall:
            self.hall.draw(self.look, area)
        if self.pipes:
            self.pipes.draw(self.look, area)
        if not aboard:  # the drones would be in front of the camera
            self.swarm.draw_bodies(every=2, size=self.point.size)
            for i in range(len(take.flyers)):
                if not take.track:  # on a track the whole way would hide the pipes
                    self.ways[i].draw(WAYS[i])
                self.trails[i].draw(WAYS[i])
            if len(take.flyers) > 1:
                self.swarm.draw_spirit(1, (0.0, 0.0, 0.0), WAYS[1], self.point.size)
        rl.end_mode_3d()

    def _margins(self) -> None:
        """What was drawn beside the picture is covered."""
        ui, (x, y, wide, high) = self.sheet, self._stage_area()
        ui.fill(0, 0, ui.width, y, PAGE)
        ui.fill(0, y + high, ui.width, ui.height - y - high, PAGE)
        ui.fill(0, y, x, high, PAGE)
        ui.fill(x + wide, y, ui.width - x - wide, high, PAGE)

    def _over_picture(self, take: Take) -> None:
        """The next gates, names, and what one looks at."""
        ui, (x, y, wide, high) = self.sheet, self._stage_area()
        ui.inside(x, y, wide, high)
        laps = take.standing(self.at)
        if take.track and not laps.over:
            gates, gate = len(take.track["middle"]), int(take.rows["gate"][take.row(self.at)])
            if self.point.view == "On board":
                for spots in self._edges(take.outline((gate + 1) % gates)):
                    ui.lines(dashes(spots, 9, 8), 2, (*WHITE[:3], 190))
            edges = self._edges(take.outline(gate))
            for spots in edges:
                ui.curve(spots, 5 if self.point.view == "On board" else 3, YELLOW)
            self._name_gate(f"Gate {gate + 1}", edges)
        if self.point.view in ("Around", "Free") and len(take.flyers) > 1:
            for i, flyer in enumerate(take.flyers):
                place, _ = flyer.at(self.at / take.dt)
                if at := self._on_screen(place[0], -place[2], place[1]):
                    # One name to the right of its drone, the other to the left.
                    self._name(flyer.name, at[0] + 34 * (1 - 2 * i), at[1] - 14, i, float(i))
        ui.everywhere()
        if self.panelled:
            said = SAID[self.point.view]
            if take.kind == "blackbox" and self.point.view != "On board":
                said += ", its path worked out"
            ui.tag(said, x, y, 0.0)
            ui.tag(
                f"{self.at:.2f} s into the {'run' if take.kind == 'run' else 'flight'}",
                x + wide,
                y,
                1.0,
            )
            sizes = [ui.wide(view, 14, "Bold") + 26 for view in VIEWS]
            chosen = VIEWS.index(self.point.view)
            _, clicked = ui.choices(x + wide - sum(sizes) - 14, y + high - 48, list(VIEWS), chosen)
            if clicked is not None and self.shown is None:
                self.point.go(VIEWS[clicked])

    def _edges(self, places: np.ndarray) -> list[np.ndarray]:
        """A line through these places as it is in the window, in as many parts as are in front."""
        x, y, wide, high = self._stage_area()
        shares, straight = self.look.see(places * (1, 1, -1) @ np.eye(3)[[0, 2, 1]])
        spots = shares * (wide, high) + (x, y)
        there = np.flatnonzero(straight > (-0.25 if self.look.bends else 0.05))
        parts = np.split(there, np.flatnonzero(np.diff(there) > 1) + 1)
        return [spots[part] for part in parts if len(part) > 1]

    def _name_gate(self, name: str, edges: list[np.ndarray]) -> None:
        """At the highest place of its edge that is in the picture."""
        ui, (x, y, wide, high) = self.sheet, self._stage_area()
        if not edges:
            return
        spots = np.concatenate(edges)
        inside = spots[((spots > (x, y)) & (spots < (x + wide, y + high))).all(1)]
        if len(inside):
            across, down = inside[inside[:, 1].argmin()]
            size = ui.wide(name, 15, "Bold") + 20
            left = min(max(across - size / 2, x + 8), x + wide - size - 8)
            self._name(name, left, min(max(down - 32, y + 38), y + high - 36), 1, 0.0)

    def _name(self, words: str, x: float, y: float, which: int, align: float) -> None:
        ui, (back, ink) = self.sheet, ((MAGENTA, INK), (YELLOW, BLACK))[which]
        wide = ui.wide(words, 15, "Bold") + 20
        ui.fill(x - align * wide, y, wide, 28, back)
        ui.say(words, x - align * wide + 10, y + 4, 15, ink, 0.0, "Bold")

    def _head(self) -> None:
        ui, take = self.sheet, self.take
        ui.fill(0, 0, ui.width, TOP, PANEL)
        ui.fill(0, TOP - 2, ui.width, 2, INK)
        ui.say(NAMES[take.kind] if take else "Flights", 16, 19, 20, weight="Black")
        listing = self.shown is not None
        for i, (words, chosen) in enumerate((("Replay", not listing), ("Runs", listing))):
            x = 150 + 96 * i
            over = ui.over(x, 0, 96, TOP - 2)
            if chosen:
                ui.fill(x, 0, 96, TOP - 2, INK)
            colour = PANEL if chosen else INK if over else QUIET
            ui.say(words, x + 48, 21, 16, colour, 0.5, "Bold")
            if ui.clicked(x, 0, 96, TOP - 2) and not chosen and (take or not listing):
                self.show_list()
                return
        if take and self.board:
            self.board.head(342, self.at)

    def _controls(self) -> None:
        """The strip below: one lap back or on, pause, how fast, and where."""
        ui = self.sheet
        y = ui.height - EDGE - PLAY
        ui.panel(EDGE, y, ui.width - 2 * EDGE, PLAY)
        left, top = EDGE + 17.0, y + 20.0
        wide, clicked = ui.choices(left, top, ["", "", ""], 1, 42)
        if clicked is not None:
            (lambda: self.next_lap(-1), self.pause, lambda: self.next_lap(1))[clicked]()
        for middle, way in ((left + 22, -1), (left + 106, 1)):
            ui.fill(middle + 6 * way - 1.5, top + 11, 3, 14, INK)
            tip = np.array([(5 * way, 0), (-6 * way, -7), (-6 * way, 7)])
            ui.shape(np.add(tip, (middle, top + 18)), INK)
        if self.paused:
            ui.shape(np.add([(-5, -8), (8, 0), (-5, 8)], (left + 64, top + 18)), PANEL)
        else:
            for aside in (-6, 2):
                ui.fill(left + 64 + aside, top + 12, 4, 13, PANEL)
        speeds = list(SPEEDS)
        words, chosen = list(SPEEDS.values()), speeds.index(self.speed)
        _, clicked = ui.choices(left + wide + 14, top, words, chosen, 42)
        if clicked is not None:
            self.speed = speeds[clicked]
        if self.board:
            self.board.line(self.at)

    def _list(self, runs: list[Playable]) -> None:
        """Every flight there is. A click plays one."""
        ui = self.sheet
        ui.fill(0, TOP, ui.width, ui.height - TOP, PAGE)
        x, y, wide, step = EDGE, TOP + GAP, ui.width - 2 * EDGE, 52
        ui.panel(x, y, wide, ui.height - y - EDGE, "Runs and flights", "choose one to play it")
        columns = ((0.01, "Kind"), (0.13, "What"), (0.6, "More"), (0.86, "When"))
        for share, words in columns:
            ui.say(words, x + share * wide + 8, y + 48, 13, QUIET)
        y += 74
        room = int((ui.height - EDGE - 10 - y) // step)
        self.first -= round(rl.get_mouse_wheel_move())
        self.first = min(max(self.first, 0), max(len(runs) - room, 0))
        if not runs:
            words = (
                "No flight is there yet. Copy a log into the folder logs, or start with its name."
            )
            ui.say(words, x + 24, y + 14, 18, QUIET)
        for run in runs[self.first : self.first + room]:
            what, more, when = listed(run)
            over = ui.over(x + 9, y, wide - 18, step)
            ui.fill(x + 9, y, wide - 18, 1, LINE)
            if over:
                ui.fill(x + 9, y, wide - 18, step, INK)
            ink, quiet = (PANEL, GREY) if over else (INK, QUIET)
            for (share, _), words, colour, weight in zip(
                columns,
                (KINDS[run.kind], what, more, when),
                (quiet, ink, ink, quiet),
                ("Medium", "Bold", "Medium", "Medium"),
                strict=True,
            ):
                ui.say(words, x + share * wide + 8, y + 16, 15, colour, 0.0, weight)
            if ui.clicked(x + 9, y, wide - 18, step):
                self.play(run)
            y += step

    def _words(self, dt: float) -> None:
        """What has happened, or what it is doing."""
        ui, words = self.sheet, ""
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
        size = ui.wide(words, 17, "Bold") + 40
        ui.fill(x + (wide - size) / 2, y + 44, size, 48, INK)
        ui.say(words, x + wide / 2, y + 57, 17, PANEL, 0.5, "Bold")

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
    rl.maximize_window()  # there is much to read in it
    window = Playback(shelf)
    if run:
        window.play(run)
    else:
        window.show_list()
    window.run()
    rl.close_window()


if __name__ == "__main__":
    main()
