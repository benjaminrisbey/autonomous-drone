"""Watch thousands of drones race, live, in a window drawn with Raylib.

    uv run --group live python -m air65.live

The keys 1 to 4 choose the track: two real race tracks built from pipes, made-up ones, or gates. The
pipes are flown by the finished pipe pilot. On the gates it flies copies of one policy that were
kept while it was learning, from the first try to the finished one. Nothing is recorded: the drones
really fly while you watch.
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

from .circuit import about, built, together
from .circuit_race import LAPS_TIMED
from .course import Room, random_tracks
from .crowd import (
    ANY_PIPE_PILOT,
    FASTEST_MPS,
    MOMENT,
    PIPE_PILOT,
    Crowd,
    Flock,
    Moment,
    PipeCrowd,
)
from .evaluate import UNSEEN  # training never uses these seeds
from .glow import Glow, Lines, gate_lines, pipe_lines
from .history import History
from .panels import (
    BAD,
    DOCK,
    FAINT,
    GOOD,
    HALL,
    INK,
    LINE,
    QUIET,
    RAISED,
    SLOW,
    Panels,
)
from .paths import SAVED
from .random_circuits import random_built
from .swarm import FULL_LIGHT_MPS, MAGENTA, PIPE_WHITE, Swarm

LEARNING = SAVED / "learning.pt"
STAGE_S = 10.0  # each stage is shown this long, while they play by themselves
SPEEDS = (0.1, 0.25, 0.5, 1.0, 2.0, 4.0)
LONGEST_ROUTE_S, SHORTEST_ROUTE_S = 6.0, 0.1
# The GPU flies this far ahead of what is shown, so that the picture runs on while it is busy with
# other work. Below the second number, the film slows down until the GPU has caught up.
AHEAD_S, SHORT_S = 0.4, 0.15
BATCH = 5  # moments flown at a time
MARKS_LAST_S = 0.7
BEHIND_S = 0.26  # how far the camera flies behind a drone
TOP, DOCK_WIDE, CHART_HIGH = 52, 340, 206  # sizes of the panels
NUMBERS_EVERY_S = 0.25  # quicker than this, nobody could read them
HINT_S = 3.0  # how long the keys are shown after the mouse has moved
PICTURES_A_SECOND = 60  # more would only take the graphics card from the drones

# What can be flown on, by the keys 1 to 4. Of the last two there are many.
CHOICES = {"track1": "Track 1", "track2": "Track 2", "random": "Random pipes", "gates": "Gates"}
REAL_TRACKS = ("track1", "track2")
MADE_UP, GATE_TRACKS = 20, 50
AMONG_PIPES = 0.3  # how bright the routes are there, where they lie close together


def use_the_graphics_card() -> None:
    """In WSL, Linux programs draw on the CPU unless told otherwise, and Wayland windows get no
    title bar. Call before the window opens. What the user has set stays."""
    if Path("/dev/dxg").exists():
        os.environ.setdefault("GALLIUM_DRIVER", "d3d12")
        os.environ.setdefault("MESA_D3D12_DEFAULT_ADAPTER_NAME", "NVIDIA")
        if os.environ.get("DISPLAY"):
            os.environ.pop("WAYLAND_DISPLAY", None)
            os.environ["XDG_SESSION_TYPE"] = "x11"


def duration(seconds: float) -> tuple[str, str]:
    """A number and its unit."""
    for unit, size in (
        ("year", 365.25 * 86400.0),
        ("month", 30.44 * 86400.0),
        ("day", 86400.0),
        ("hour", 3600.0),
        ("minute", 60.0),
        ("second", 1.0),
    ):
        if seconds >= (0.95 if unit == "year" else 1.5) * size:
            break
    number = f"{seconds / size:.0f}"
    return number, unit if number == "1" else unit + "s"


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


@dataclass(frozen=True)
class Place:
    """A track, and everybody already flying on it."""

    choice: str  # of CHOICES
    number: int  # which of those
    flock: Flock
    moments: list[Moment]
    lines: np.ndarray  # what stands there, for Lines
    spots: np.ndarray  # (k, 3), all of which should be in the picture
    labels: dict[tuple[float, float, float], str]  # the gates' numbers, by where they are written

    @property
    def title(self) -> str:
        if self.choice in REAL_TRACKS:
            return CHOICES[self.choice]
        return f"{'Gates' if self.choice == 'gates' else 'Random track'} {self.number + 1}"

    @property
    def about(self) -> dict:
        real = self.choice in REAL_TRACKS
        return about(self.choice) if real else {"title": "Made-up pipes", "records": {}}


class Grounds:
    """Every track there is. What flies on them is only made once somebody wants to see it."""

    def __init__(self, drones: int, seed: int):
        self.drones, self.seed = drones, seed
        self.gates: Crowd | None = None
        self.pipes: PipeCrowd | None = None

    def go(self, choice: str, number: int, copy) -> Place:
        """Takes a while the first time. `copy` is the policy to fly among gates like."""
        return self._gates(number, copy) if choice == "gates" else self._pipes(choice, number)

    def _gates(self, number: int, copy) -> Place:
        if not self.gates:
            tracks = random_tracks(Room(), GATE_TRACKS, self.seed, "cuda", oval_share=0.0)
            self.gates = Crowd(self.drones, tracks, self.seed)
        crowd = self.gates
        crowd.fly_like(copy)
        crowd.go_to(number)
        gates, room = crowd.gates(), crowd.room
        above = room.gate_board_m / 2 + 0.22
        return Place(
            "gates",
            number,
            crowd,
            crowd.fly(BATCH),
            gate_lines(gates, room.gate_opening_m, room.gate_board_m),
            np.array([middle for middle, _ in gates]),
            {(n, e, d - above): str(i) for i, ((n, e, d), _) in enumerate(gates, 1)},
        )

    def _pipes(self, choice: str, number: int) -> Place:
        if not self.pipes:
            circuits = together(
                built(list(REAL_TRACKS)) + random_built(MADE_UP, UNSEEN + self.seed)
            )
            pilots = [PIPE_PILOT] * len(REAL_TRACKS) + [ANY_PIPE_PILOT] * MADE_UP
            self.pipes = PipeCrowd(self.drones, circuits, pilots, self.seed)
        crowd = self.pipes
        real = choice in REAL_TRACKS
        crowd.go_to(REAL_TRACKS.index(choice) if real else len(REAL_TRACKS) + number)
        labels: dict[tuple[float, float, float], str] = {}
        for i, middle in enumerate(crowd.gates(), 1):  # some are flown through twice
            spot = tuple(round(v, 3) for v in middle)
            labels[spot] = f"{labels[spot]}, {i}" if spot in labels else str(i)
        pipes, joints = crowd.pipes(), crowd.joints()
        return Place(
            choice,
            number,
            crowd,
            crowd.fly(BATCH),
            pipe_lines(pipes, joints),
            joints,
            labels,
        )


class Show(Scene):
    """The window: what is flying, what it looks like, and what the keys do."""

    def __init__(self, grounds: Grounds, choice: str, history: History, stage: int, plays: bool):
        self.grounds, self.history = grounds, history
        # The drones fly in a thread of their own, because the GPU keeps whoever asks it something
        # waiting while it is busy. Everything that changes the crowd has to happen there.
        self.pilots = ThreadPoolExecutor(1, initializer=torch.set_grad_enabled, initargs=(False,))
        self.coming: Future[list[Moment]] | None = None
        self.orders: deque[Future[None]] = deque()  # only kept to hear if one goes wrong
        self.stage = min(max(stage, 0), len(history.copies) - 1)
        self.wanted_track = (choice, 0)
        self.arriving = self._send_to(*self.wanted_track)
        first = self.arriving.result()
        self.moment_s = MOMENT * first.flock.stick_dt
        points = round(LONGEST_ROUTE_S / self.moment_s) + 1
        self.swarm = Swarm(len(first.flock), points)
        super().__init__()
        self.panelled = False
        self.glow, self.lines, self.hint_s = Glow(), Lines(), 2 * HINT_S
        self.plays, self.paused = plays, False
        self.speed, self.route_s, self.followed = 1.0, 0.16, 0
        self.shown_s = self.now_s = 0.0
        self.numbers_s = 0.0  # until the numbers in the panels are read again
        self.numbers: dict[str, float] = {}
        self.wanted: list[Callable[[], None]] = []  # by clicks, for when the picture is finished
        # Where everyone was lately, oldest first.
        self.trail: deque[np.ndarray] = deque(maxlen=round(BEHIND_S / self.moment_s))
        self._arrive()

    @property
    def crowd(self) -> Flock:
        return self.place.flock

    @property
    def learns(self) -> bool:
        """Whether there are stages of a training to look at."""
        return self.place.choice == "gates"

    @property
    def copy(self):
        return self.history.copies[self.stage]

    def go_to(self, stage: int) -> None:
        if not self.learns:
            return
        self.stage = min(max(stage, 0), len(self.history.copies) - 1)
        self.shown_s = 0.0
        self.orders.append(self.pilots.submit(self.crowd.fly_like, self.copy))

    def _send_to(self, choice: str, number: int) -> Future[Place]:
        return self.pilots.submit(self.grounds.go, choice, number, self.copy)

    def pick_track(self, choice: str) -> None:
        """Goes there. Choosing the same again gives another one, where there are many."""
        many = {"random": MADE_UP, "gates": GATE_TRACKS}.get(choice, 1)
        now, number = self.wanted_track
        if choice == now and many == 1:
            return
        self.wanted_track = choice, (number + 1) % many if choice == now else 0
        self.arriving = self._send_to(*self.wanted_track)

    def next_track(self) -> None:
        names = list(CHOICES)
        self.pick_track(names[(names.index(self.wanted_track[0]) + 1) % len(names)])

    def _arrive(self) -> None:
        """Shows the track that was asked for, now that everybody is there."""
        self.place, self.arriving = self.arriving.result(), None
        self.coming = None  # what was still on its way is of no use now
        # What is shown is `share` of the way from the first of these moments to the second.
        self.moments = deque(self.place.moments)
        self.swarm.forget()
        self.eye.look_at(self.place.spots)
        self.lines.place(self.place.lines)
        self.trail.clear()
        self.shown_s = self.numbers_s = 0.0
        self.share, self.rate = 0.0, self.speed
        self._pass()

    def _pass(self) -> None:
        """The first moment is now."""
        self.swarm.pass_moment(self.moments[0], self.now_s)
        self.trail.append(self.moments[0].poses[:, 0, :3])

    def advance(self, dt: float) -> None:
        """Shows the flight dt seconds further on. This never waits for the GPU."""
        while self.orders and self.orders[0].done():
            self.orders.popleft().result()
        if self.arriving:
            if self.arriving.done():
                self._arrive()
            return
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
        if self.learns and self.plays and self.shown_s > STAGE_S:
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
        if not self.learns:
            return
        self.plays = not self.plays
        self.shown_s = 0.0
        if self.plays and self.stage == len(self.history.copies) - 1:
            self.go_to(0)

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
            ((key.KEY_T,), self.next_track),
            *(
                ((key.KEY_ONE + i, key.KEY_KP_1 + i), partial(self.pick_track, choice))
                for i, choice in enumerate(CHOICES)
            ),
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

    # Drawing.

    def _stage_area(self) -> tuple[float, float, float, float]:
        """Where the room is drawn, between the panels: left, top, width, height."""
        ui = self.panels
        if not self.panelled:
            return super()._stage_area()
        return 0, TOP, ui.width - DOCK_WIDE, ui.height - TOP - CHART_HIGH * self.learns

    def draw(self, dt: float) -> None:
        poses = self.moments[0].towards(self.moments[1], self.share)
        self.swarm.place(poses)
        now, was = poses[self.followed, 0, :3], self.trail[0][self.followed]
        self.camera = self.eye.camera(now, was, dt, self.camera)
        picked = self.followed if self.eye.way == "behind" else -1
        self._read_numbers(poses, dt)
        close = picked >= 0  # then a few others are enough
        every = max(len(self.crowd) // 40, 1) if close else 1
        shown = round(self.route_s / self.moment_s)
        # The more routes lie on top of each other, the fainter each is.
        strength = 1.0 if close else min(1.5, 24.0 / math.sqrt(len(self.crowd) * self.route_s))
        if not self.learns and not close:
            strength *= AMONG_PIPES
        self.glow.begin()
        rl.begin_mode_3d(self.camera)
        self._aim()
        self.swarm.draw(self.now_s, shown, strength, MARKS_LAST_S, picked, every, bodies=close)
        self.lines.draw(MAGENTA if self.learns else PIPE_WHITE)
        rl.end_mode_3d()
        self.glow.end()
        rl.begin_drawing()
        rl.clear_background(HALL)
        self.glow.show()
        self.panels.begin()
        if self.panelled:
            self._labels(now)
            self._toolbar()
            self._dock()
            if self.learns:
                self._timeline()
        else:
            self._captions(dt)
        self.panels.end()
        rl.end_drawing()
        for action in self.wanted:
            action()
        self.wanted.clear()

    def _labels(self, now: np.ndarray) -> None:
        for (north, east, down), number in self.place.labels.items():
            if at := self._on_screen(north, -down, east):
                self.panels.text(number, at[0], at[1] - 11, 22, INK, 0.5)
        if self.eye.way != "behind" and (at := self._on_screen(now[0], -now[2], now[1])):
            rl.draw_ring(at, 13, 15, 0, 360, 36, INK)
            self.panels.text(f"Drone {self.followed + 1}", at[0] + 21, at[1] - 9, 17, INK)

    def _captions(self, dt: float) -> None:
        """What they fly and how they do, in few words around the picture."""
        ui = self.panels
        left, right, base = 80, ui.width - 80, ui.height - 64
        ui.words("SIMULATION", left, 100, 21, QUIET, gap=2.6)
        self._choices(left + 180, 100)
        if self.learns:
            self._practice(left, base)
        else:
            ui.words(self.place.title, left - 3, base - 38, 80, INK)
            ui.words(f"{self.place.about['title']}. {self._pilot()}", left, base, 26, QUIET)

        crashes = self.numbers["crashes"]
        number = f"{crashes:.0f}" if crashes >= 9.5 or crashes < 0.05 else f"{crashes:.1f}"
        ui.words(number, right, base - 172, 58, INK, 1.0)
        ui.words("crashes a second", right, base - 138, 26, QUIET, 1.0)
        if self.learns:
            self._score(right - 462, base - 104, 462, 104)
        else:
            self._times(right, base)

        if self.arriving:
            name = CHOICES[self.wanted_track[0]]
            words = f"Getting {name} ready. The first time takes up to half a minute"
            ui.words(words, right, 100, 21, SLOW, 1.0)
        elif self.paused or self.rate < 0.9 * self.speed or self.speed != 1.0:
            words, colour = self._speed_in_words()
            ui.words(words, right, 100, 21, colour, 1.0)
        elif self.hint_s > 0:
            shade = round(150 * min(self.hint_s, 1.0))
            keys = "H  all numbers and buttons      C  view"
            if self.learns:
                keys += "      A  play the training"
            if self.place.choice not in REAL_TRACKS:
                keys += f"      {list(CHOICES).index(self.place.choice) + 1}  another one"
            ui.words(keys, right, 100, 21, (*FAINT[:3], shade), 1.0)
        self.hint_s -= dt
        moved = rl.get_mouse_delta()
        if moved.x or moved.y:
            self.hint_s = HINT_S

    def _choices(self, x: float, y: float) -> None:
        """The tracks and their keys. Clicking one goes there."""
        ui, here = self.panels, self.wanted_track[0]
        for i, (choice, name) in enumerate(CHOICES.items(), 1):
            start = x
            x += ui.words(str(i), x, y, 21, FAINT) + 8
            x += ui.words(name, x, y, 21, INK if choice == here else FAINT)
            if choice == here:
                ui.fill(start, y + 8, x - start, 1.5, GOOD)
            if ui.clicked(start - 8, y - 24, x - start + 16, 36):
                self.wanted.append(partial(self.pick_track, choice))
            x += 30

    def _pilot(self) -> str:
        real = self.place.choice in REAL_TRACKS
        return "Flown by the finished pilot" if real else "The pilot never practised on this one"

    def _practice(self, left: float, base: float) -> None:
        """How much they had flown by this stage of the training."""
        ui, copy = self.panels, self.copy
        number, unit = duration(self.history.flown_s(copy))
        x = left + ui.words(f"{number} {unit}", left - 3, base - 38, 80, INK) + 16
        ui.words("of flight", x, base - 38, 36, QUIET)
        after = f"after {' '.join(duration(copy.elapsed_s))} of training"
        ui.words(after if copy.updates else "before any training", left, base, 26, QUIET)

    def _runs(self) -> list[tuple[str, str, tuple[int, int, int, int]]]:
        """Times for three laps in a row: the quickest so far here, then the records."""
        best = self.moments[0].best_run_s
        shown = f"{best:.2f} s" if math.isfinite(best) else "not yet"
        rows = [("Quickest of these so far", shown, INK)]
        return rows + [(who, f"{t:.2f} s", FAINT) for who, t in self.place.about["records"].items()]

    def _times(self, right: float, base: float) -> None:
        ui, left = self.panels, right - 330
        ui.words(f"{LAPS_TIMED} laps in a row", left, base - 88, 22, QUIET)
        for i, (name, time, colour) in enumerate(self._runs()):
            y = base - 58 + 29 * i
            ui.words(name, left, y, 21, colour)
            ui.words(time, right, y, 21, colour, 1.0)

    def _score(self, x: float, y: float, wide: float, high: float) -> None:
        """How the score grew in training, up to the stage that flies. Clicking goes to a stage."""
        ui, copies = self.panels, self.history.copies
        ui.words("Score", x, y - 6, 22, QUIET)
        ui.words("gates a minute", x + 62, y - 6, 17, FAINT)
        rl.draw_line_ex((x, y + high), (x + wide, y + high), 1.5, (92, 92, 96, 255))
        last_s = copies[-1].elapsed_s or 1.0
        most = max(c.gates_per_s or 0.0 for c in copies) or 1.0
        points = [
            rl.Vector2(
                x + wide * c.elapsed_s / last_s,
                y + high - 0.86 * high * (c.gates_per_s or 0) / most,
            )
            for c in copies
        ]
        for i, (a, b) in enumerate(pairwise(points)):
            colour = GOOD if i < self.stage else (*GOOD[:3], 70)
            rl.draw_line_ex(a, b, 2.4, colour)
            if i < self.stage:
                rl.draw_circle_v(b, 1.2, colour)
        at = points[self.stage]
        rl.draw_circle_v(at, 5.5, INK)
        score = f"{60 * (self.copy.gates_per_s or 0):.0f}"
        ui.words(score, at.x, at.y - 13, 20, INK, 0.5)
        if ui.clicked(x - 8, y, wide + 16, high + 12):
            near = min(range(len(points)), key=lambda i: abs(points[i].x - ui.mouse.x))
            self.wanted.append(partial(self.pick_stage, near))

    def _toolbar(self) -> None:
        ui = self.panels
        ui.fill(0, 0, ui.width, TOP, DOCK)
        ui.fill(0, TOP - 1, ui.width, 1, LINE)
        x = 18 + ui.text("Drones racing", 18, 15, 22) + 26
        for label, key, action in (
            ("Carry on" if self.paused else "Pause", "Space", self.pause),
            ("Slower", "-", lambda: self.change_speed(-1)),
            ("Faster", "+", lambda: self.change_speed(1)),
            (f"View: {self.eye.way}", "C", self.eye.next),
            ("Next drone", "N", self.follow_next),
            ("Next track", "T", self.next_track),
            ("Full screen", "F11", rl.toggle_borderless_windowed),
            ("Hide panels", "H", self.hide_panels),
        ):
            wide, clicked = ui.button(x, 10, label, key)
            x += wide + 8
            if clicked:
                self.wanted.append(action)
        words, colour = self._speed_in_words()
        ui.text(words, 18, TOP + 46, 18, colour)
        self._choices(18, TOP + 28)

    def _speed_in_words(self) -> tuple[str, tuple[int, int, int, int]]:
        if self.arriving:
            return "Getting the track ready", SLOW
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
            "crashes": self.moments[0].crashes_per_s * len(self.crowd),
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
        if self.learns:
            title = self._stage_in_words()
            flown = " ".join(duration(self.history.flown_s(copy)))
            below = f"{flown} of flying practice in all" if copy.updates else "It has never flown"
        else:
            title, below = self.place.title, self._pilot()
        ui.text(title, left, y, 28)
        ui.text(below, left, y + 36, 18, FAINT)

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
        if not self.learns:
            y += 166
            line(y)
            ui.text(f"{LAPS_TIMED} laps in a row", left, y + 16, 20)
            for i, (name, time, colour) in enumerate(self._runs()):
                row(y + 46 + 26 * i, name, time, colour)

    def _routes(self, left: float, right: float, y: float) -> None:
        """What the colours of the routes mean, and how long they are."""
        ui, wide = self.panels, right - left
        ui.text("Routes", left, y + 16, 20)
        ui.text(f"last {self.route_s:.1f} s", right, y + 17, 18, INK, 1.0)
        dark, pale = (70, 12, 50, 255), (255, 190, 236, 255)
        half = wide / 2
        rl.draw_rectangle_gradient_ex((left, y + 48, half, 10), dark, dark, GOOD, GOOD)
        rl.draw_rectangle_gradient_ex((left + half, y + 48, half, 10), GOOD, GOOD, pale, pale)
        ui.text("Slow", left, y + 64, 17, FAINT)
        ui.text(f"{FULL_LIGHT_MPS:.0f} m/s, or many together", right, y + 64, 17, FAINT, 1.0)
        ui.fill(left, y + 95, 26, 4, BAD)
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


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("--track", choices=CHOICES, default="track1", help="where to start")
    parser.add_argument("--drones", type=int, default=4000)
    parser.add_argument("--history", type=Path, default=LEARNING, help="from train --keep-history")
    parser.add_argument(
        "--trained", action="store_true", help="gates: start with the finished policy"
    )
    parser.add_argument("--seed", type=int, default=0, help="which tracks and drones")
    args = parser.parse_args()
    torch.set_grad_enabled(False)
    history = History.load(args.history)
    open_window("Drones racing")
    last = len(history.copies) - 1
    grounds, stage = Grounds(args.drones, args.seed), last if args.trained else 0
    Show(grounds, args.track, history, stage, plays=not args.trained).run()
    rl.close_window()


if __name__ == "__main__":
    main()
