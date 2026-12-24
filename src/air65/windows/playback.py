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
import time
from collections.abc import Callable
from concurrent.futures import Future, ThreadPoolExecutor
from functools import partial
from pathlib import Path
from typing import override

import numpy as np
import pyray as rl
import torch

from air65.dashboard.dashboard import kept
from air65.trials.playable import Playable

from .again import Again, Camera, best_device
from .board import EDGE, GAP, PLAY, TOP, Board
from .glow import Glow, Lines, route_lines
from .hall import Hall
from .look import Look
from .pick import pick
from .rooms import DEEP, Room, real, rooms, scan, small, stand
from .shaders import pointer
from .sheet import (
    BLACK,
    GREY,
    INK,
    LINE,
    MAGENTA,
    OFF,
    PAGE,
    PANEL,
    QUIET,
    WHITE,
    YELLOW,
    Sheet,
    dashes,
)
from .shine import Shine, studio
from .solid import Ground, Pipes
from .swarm import Swarm
from .take import KINDS, Shelf, Take, listed, looking_back
from .window import ABOARD_DEG, WIDE_DEG, Scene, looking, open_window

# Light, for what glows: the drone's way and the simulated one's, and a neutral one.
WAYS = ((1.0, 0.25, 0.65), (1.0, 0.68, 0.05))

NAMES = {"run": "Best run", "log": "Flight log", "blackbox": "Blackbox"}
SPEEDS = (0.1, 0.25, 0.5, 1.0, 2.0, 4.0)  # for the keys. The slider has all between, too
PAGES = ("Replay", "Runs", "Rooms")
READING = "Reading the flight. The sticks of a blackbox file are flown in the simulator first"
CHOOSING = "Choose a flight log in the file window that opens"
VIEWS = ("On board", "Chase", "Around", "Free")
SAID = {
    "On board": "From the drone's camera, drawn sharp",
    "Chase": "From behind the drone",
    "Around": "From beside the drone",
    "Free": "From where you like",
}
SKIP_S, STEP_S = 0.5, 0.01
TRAIL_S, TOLD_S = 1.6, 2.0
KEYS = "Drag to look, W A S D to fly around, Space to pause, O to open a log, H to hide the panels"
MOST_LINES = 8192
BACK_S = 0.25  # how far back it is looked for where the drone came from
WALK_MPS = 3.0
AGAIN_S = 0.35  # between the two clicks of a double click
CARD, CARD_HIGH = 256, 190  # a room in the list, with the gap after it
HALO_IN_ROOM = 0.012  # in front of bright walls, or they would cover everything with haze


def speed_at(share: float) -> float:
    """How fast it plays with the slider so far to the right, 0 to 1. It stays at 1 near there."""
    speed = SPEEDS[0] * (SPEEDS[-1] / SPEEDS[0]) ** min(max(share, 0.0), 1.0)
    return 1.0 if abs(math.log(speed)) < 0.12 else speed


def share_of(speed: float) -> float:
    return math.log(speed / SPEEDS[0]) / math.log(SPEEDS[-1] / SPEEDS[0])


def in_raylib(place: np.ndarray) -> np.ndarray:
    """North, east, down as x, y up, z."""
    return np.array([place[0], -place[2], place[1]])


def _camera(take: Take, room: Room, spot: np.ndarray, size: float) -> Camera:
    return Camera(take, real(room), spot, size, best_device())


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

    def __init__(self, shelf: Shelf, places: list[Path] | None = None) -> None:
        """`places` are the folders of runs beside which rooms are."""
        self.sheet = Sheet()
        super().__init__(self.sheet)
        self.shelf, self.take = shelf, None
        self.board: Board | None = None
        self.reader = ThreadPoolExecutor(1)
        self.greeted = False
        self.coming: Future[Take | None] | None = None
        self.waits_for = READING
        self.says, self.says_s = "", 0.0
        self.page = "Replay"
        self.shown: list[Playable] = []  # in the list of runs
        self.first = 0  # row of a list that is at the top
        self.at, self.speed, self.paused = 0.0, 1.0, False
        self.held = ""  # what the mouse has hold of, while a button is down
        self.pressed_s = -1.0  # when the bird's-eye view was last clicked
        self.point = Viewpoint()
        self.glow, self.swarm = Glow(), Swarm(2, 2)
        self.ground, self.pipes, self.studio = Ground(), None, Shine(studio())
        self.ways, self.trails = ([Lines(MOST_LINES) for _ in range(2)] for _ in range(2))
        self.hall: Hall | None = None
        self.in_hall = True
        self.again: Again | None = None  # what the network gets in a chosen room
        self.places, self.rooms = places or [], None
        self.room: Room | None = None  # that was chosen, instead of the flight's own
        self.deep: dict[str, Room] = {}  # the same rooms with depth, by name
        self.solid = True  # they are shown with it, and not as photos on a box
        self.painter = ThreadPoolExecutor(2)
        self.paintings: dict[Room, Future[np.ndarray]] = {}
        self.cards: dict[Room, rl.Texture] = {}

    # What there is to play.

    def play(self, run: Playable) -> None:
        self.page, self.waits_for = "Replay", READING
        self.coming = self.reader.submit(self.shelf.take, run)

    def open_log(self) -> None:
        """Asks for a file and plays it."""
        if not self.coming:
            self.waits_for = CHOOSING
            self.coming = self.reader.submit(self._opened)

    def _opened(self) -> Take | None:
        path = pick()
        if path is None:
            return None
        self.waits_for = READING
        return self.shelf.take(self.shelf.open(path))

    def put_on(self, take: Take) -> None:
        """Shows this flight from its beginning."""
        self.take, self.at, self.paused, self.page = take, 0.0, False, "Replay"
        for way in self.ways:
            way.count = 0
        for flyer, way in zip(take.flyers, self.ways, strict=False):
            places = flyer.place[:: len(flyer.place) // MOST_LINES + 1]
            if len(places) > 1:
                way.place(route_lines(places, np.full(len(places), 0.13)))
        for old in (self.pipes, self.board):
            if old:
                old.close()
        track = take.track
        self.pipes = Pipes(np.array(track["pipes"]), np.array(track["joints"])) if track else None
        self.board = Board(self.sheet, take)
        self.furnish()
        # A blackbox knows of no track, so there is more to see from behind.
        self.point.go("On board" if track else "Chase")
        if not self.greeted:
            self.greeted = True
            self.tell(KEYS)

    def furnish(self) -> None:
        """Puts the chosen room round the flight, or the one that it was flown in."""
        if self.hall:
            self.hall.close()
        if self.again:
            self.again.close()
        self.hall, self.again, take = None, None, self.take
        if take and self.room:
            room = self.deep.get(self.room.name, self.room) if self.solid else self.room
            flown = np.concatenate([flyer.place[::10] for flyer in take.flyers])
            track = np.array(take.track["pipes"]).reshape(-1, 3) if take.track else np.zeros((0, 3))
            there = scan(room)
            spot, size = stand(there, flown, track)
            self.hall = Hall(there, spot, 0.0, size)
            if take.track:
                self.again = Again(take, partial(_camera, take, room, spot, size))
        elif take and take.room:
            self.hall = Hall.of(take.room)

    def choose(self, room: Room | None, *, empty: bool = False) -> None:
        """A room, or None for the flight's own. `empty` is without any."""
        self.in_hall, self.page = not empty, "Replay"
        if not empty:
            self.room = room
            try:
                self.furnish()
            except (OSError, RuntimeError) as error:
                self.room = None
                self.tell(f"This room can't be read: {error}")

    def make_solid(self, solid: bool) -> None:
        """Photo rooms with the estimated depth, or flat on a box as they were."""
        if solid != self.solid:
            self.solid = solid
            if self.room and self.room.name in self.deep:
                self.furnish()

    def collect(self) -> None:
        """Takes the flight that was asked for, once it is read."""
        if self.coming and self.coming.done():
            coming, self.coming = self.coming, None
            try:
                if take := coming.result():
                    self.put_on(take)
            except (OSError, ValueError, KeyError) as error:
                self.tell(f"It can't be played: {error}")

    def tell(self, words: str) -> None:
        self.says, self.says_s = words, 8.0

    def turn_to(self, page: str) -> None:
        self.page, self.first = page, 0
        if page == "Runs":
            self.shown = self.shelf.all()
        elif page == "Rooms" and self.rooms is None:
            self.rooms = rooms(self.places)
            self.deep = {room.name: room for room in rooms(self.places, DEEP)}
            self.paintings = {room: self.painter.submit(small, room) for room in self.rooms}

    def show(self, page: str) -> None:
        """This page, or the flight again if it is there already."""
        self.turn_to("Replay" if self.page == page else page)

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
        there = [speed for speed in SPEEDS if step * (speed - self.speed) > 1e-6]
        if there:
            self.speed = min(there) if step > 0 else max(there)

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
            (key.KEY_L, lambda: self.show("Runs")),
            (key.KEY_O, self.open_log),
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
        """What the mouse takes hold of it keeps until its button is let go, wherever it goes."""
        ui, areas = self.sheet, {"picture": self._stage_area()}
        if self.panelled and self.board:
            areas |= {"time": Board.film(ui), "speed": self._slider(), "sky": self.board.sky()}
        over = next((name for name, area in areas.items() if ui.over(*area)), "")
        if self.page != "Replay" or not self.take:
            over = ""
        left, right = rl.MouseButton.MOUSE_BUTTON_LEFT, rl.MouseButton.MOUSE_BUTTON_RIGHT
        if rl.is_mouse_button_pressed(left) or rl.is_mouse_button_pressed(right):
            self.held = over or "nothing"
        elif not rl.is_mouse_button_down(left) and not rl.is_mouse_button_down(right):
            self.held = ""
        if self.held in ("time", "speed"):
            begin, _, wide, _ = areas[self.held]
            share = min(max((ui.mouse.x - begin) / wide, 0.0), 1.0)
            if self.held == "time":
                self.go_to(share * self.seconds)
            else:
                self.speed = speed_at(share)
        self._handle_sky(over)
        self.point.handle(dt, over == "picture" and self.held in ("", "picture"))

    def _handle_sky(self, over: str) -> None:
        """Drag turns the bird's-eye view, the right button moves it, and the wheel zooms."""
        ui, above = self.sheet, self.board.above if self.board else None
        if not above:
            return
        if self.held == "sky":
            moved = rl.get_mouse_delta()
            across, down = moved.x / ui.scale, moved.y / ui.scale
            if rl.is_mouse_button_down(rl.MouseButton.MOUSE_BUTTON_RIGHT):
                above.move(across, down)
            else:
                above.turn(0.006 * across, 0.006 * down)
            if rl.is_mouse_button_pressed(rl.MouseButton.MOUSE_BUTTON_LEFT):
                now = time.monotonic()
                if now - self.pressed_s < AGAIN_S:
                    above.back()
                self.pressed_s = now
        wheel = rl.get_mouse_wheel_move()
        if over == "sky" and wheel and self.board:
            left, top, _, _ = self.board.sky()
            above.zoom(1.15**wheel, self.board.in_sky(ui.mouse.x - left, ui.mouse.y - top))

    def advance(self, dt: float) -> None:
        if self.take and not self.paused and self.held != "time" and self.page == "Replay":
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
        if take and self.board and self.page == "Replay":
            if self.panelled:
                self._margins()
            self._over_picture(take)
            if self.panelled:
                self.board.again = self.again if self.in_hall else None
                self.board.draw(self.at)
                self._controls()
        if self.panelled:
            self._head()
        if self.page == "Runs":
            self._list(self.shown)
        elif self.page == "Rooms":
            self._rooms(self.rooms or [])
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
        hall = self.hall if self.in_hall else None
        if hall:
            hall.draw(self.look, area, self.pipes)
        if self.pipes:
            self.pipes.draw(self.look, area, hall.shine if hall else self.studio)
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
            if clicked is not None and self.page == "Replay":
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
        for i, words in enumerate(PAGES):
            x, chosen = 150 + 96 * i, self.page == words
            over = ui.over(x, 0, 96, TOP - 2)
            if chosen:
                ui.fill(x, 0, 96, TOP - 2, INK)
            colour = PANEL if chosen else INK if over else QUIET
            ui.say(words, x + 48, 21, 16, colour, 0.5, "Bold")
            if ui.clicked(x, 0, 96, TOP - 2) and not chosen:
                self.turn_to(words)
                return
        x, wide = 150 + 96 * len(PAGES) + 8, ui.wide("Open a log", 15, "Bold") + 28
        ui.fill(x, 13, wide, 36, INK)
        if not ui.over(x, 13, wide, 36):
            ui.fill(x + 2, 15, wide - 4, 32, PANEL)
        colour = PANEL if ui.over(x, 13, wide, 36) else INK
        ui.say("Open a log", x + wide / 2, 21, 15, colour, 0.5, "Bold")
        if ui.clicked(x, 13, wide, 36):
            self.open_log()
        if take and self.board:
            self.board.head(x + wide + 16, self.at)

    def _slider(self) -> tuple[float, float, float, float]:
        """Where the mouse takes hold of the speed."""
        return EDGE + 175, self.sheet.height - EDGE - PLAY + 18, 128, 40

    def _speed(self) -> None:
        """Slow on the left, and a mark where it is as fast as it was flown."""
        ui, (x, y, wide, high) = self.sheet, self._slider()
        middle, at = y + high / 2, x + share_of(self.speed) * wide
        ui.fill(x, middle - 3, wide, 6, OFF)
        ui.fill(x, middle - 3, at - x, 6, INK)
        ui.fill(x + share_of(1.0) * wide - 1, middle - 11, 2, 22, GREY)
        ui.dot((at, middle), 10, INK)
        ui.dot((at, middle), 8, YELLOW)
        words = f"{self.speed:.2f}" if self.speed < 1 else f"{self.speed:.1f}"
        ui.say(f"{words}\u00d7", x + wide + 18, y + 10, 15, INK, 0.0, "Bold", True)
        if ui.clicked(x + wide + 14, y, 50, high):
            self.speed = 1.0

    def _controls(self) -> None:
        """The strip below: one lap back or on, pause, how fast, and where."""
        ui = self.sheet
        y = ui.height - EDGE - PLAY
        ui.panel(EDGE, y, ui.width - 2 * EDGE, PLAY)
        left, top = EDGE + 17.0, y + 20.0
        _, clicked = ui.choices(left, top, ["", "", ""], 1, 42)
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
        self._speed()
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
            words = "No flight is there yet. Open a log with the button above."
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

    def _rooms(self, there: list[Room]) -> None:
        """Every scanned room, with a picture. A click puts it round the flight."""
        ui, own = self.sheet, bool(self.take and self.take.room)
        ui.fill(0, TOP, ui.width, ui.height - TOP, PAGE)
        x, y, wide = EDGE, TOP + GAP, ui.width - 2 * EDGE
        said = f"{len(there)}, the wheel shows more. What the network gets is drawn again in yours"
        ui.panel(x, y, wide, ui.height - y - EDGE, "Rooms", said)
        if self.deep:
            _, clicked = ui.choices(x + 84, y + 7, ["Photos in 3D", "Flat"], 1 - self.solid)
            if clicked is not None:
                self.make_solid(clicked == 0)
        across = int((wide - 34 + 12) // CARD)
        left, top = x + (wide + 12 - across * CARD) / 2, y + 50
        kinds: list[Room | str] = [*(["The flight's own"] if own else []), "No room", *there]
        rows = int((ui.height - EDGE - 8 - top) // CARD_HIGH)
        self.first -= round(rl.get_mouse_wheel_move())
        self.first = min(max(self.first, 0), max(math.ceil(len(kinds) / across) - rows, 0))
        chosen: Room | str = self.room or ("The flight's own" if own else "No room")
        if not self.in_hall:
            chosen = "No room"
        for i, kind in enumerate(kinds[self.first * across : (self.first + rows) * across]):
            a, b = left + i % across * CARD, top + i // across * CARD_HIGH
            size, high = CARD - 12, CARD_HIGH - 12
            ui.fill(a, b, size, high, INK if ui.over(a, b, size, high) else OFF)
            title = kind if isinstance(kind, str) else kind.title
            picture = None if isinstance(kind, str) else self._card(kind)
            if picture:
                ui.picture(picture, a + 2, b + 2, size - 4, high - 32)
            else:
                ui.fill(a + 2, b + 2, size - 4, high - 32, PANEL)
            ink = PANEL if ui.over(a, b, size, high) else INK
            ui.inside(a, b, size - 6, high)
            ui.say(title, a + 10, b + high - 25, 14, ink, 0.0, "Bold")
            ui.everywhere()
            if kind == chosen:
                ui.frame(a - 3, b - 3, size + 6, high + 6, YELLOW, 4)
            if ui.clicked(a, b, size, high) and self.take:
                self.choose(kind if isinstance(kind, Room) else None, empty=kind == "No room")
        if not there:
            words = (
                "No scanned rooms are here. They are the files in the folder rooms beside the runs."
            )
            ui.say(words, x + 24, top + 210, 18, QUIET)

    def _card(self, room: Room) -> "rl.Texture | None":
        """Its small picture, once it is ready."""
        if room not in self.cards and self.paintings[room].done():
            pixels = self.paintings[room].result()
            kind = rl.PixelFormat.PIXELFORMAT_UNCOMPRESSED_R8G8B8
            high, wide = pixels.shape[:2]
            number = rl.rl_load_texture(pointer(pixels), wide, high, kind, 1)
            self.cards[room] = rl.Texture(number, wide, high, 1, kind)
            rl.set_texture_filter(self.cards[room], rl.TextureFilter.TEXTURE_FILTER_BILINEAR)
        return self.cards.get(room)

    def _words(self, dt: float) -> None:
        """What has happened, or what it is doing."""
        ui, words = self.sheet, ""
        self.says_s -= dt
        if self.coming:
            words = self.waits_for
        elif self.says_s > 0:
            words = self.says
        elif self.take and self.page == "Replay":
            words = next((w for t, w in self.take.events if t <= self.at < t + TOLD_S), "")
        if not words:
            return
        x, y, wide, high = self._stage_area()
        if self.page != "Replay":  # below the list and not over it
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
        if self.again:
            self.again.close()
            self.again.worker.join(10)  # torch must not be stopped in the middle of a picture
        for workers in (self.reader, self.painter):
            workers.shutdown(wait=False, cancel_futures=True)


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
    window = Playback(shelf, args.runs)
    if run:
        window.play(run)
    else:
        window.turn_to("Runs")
    window.run()
    rl.close_window()


if __name__ == "__main__":
    main()
