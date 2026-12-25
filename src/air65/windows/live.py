"""Watch thousands of drones race, live, in a window drawn with Raylib.

    uv run --group live air65 live

The keys 1 to 7 choose the track: two real race tracks built from pipes, made-up ones, gates, or the
three to start with. The real tracks are flown by the newest pilot that was trained, if runs/latest/
has one, and those to start with by the one in runs/latest-starter/. On the gates it
flies copies of one policy that were kept while it was learning, from the first try to the finished
one.

The drones really fly while you watch. The last half minute is kept, so it can be wound back, and
any crash in it replayed. Around the picture stands what has happened on this track since then: who
gets round, how fast, and which gates cost crashes and time.
"""

import argparse
import math
from collections import deque
from collections.abc import Callable
from concurrent.futures import Future
from dataclasses import dataclass
from functools import partial
from pathlib import Path
from typing import override

import numpy as np
import pyray as rl

from air65.paths import SAVED
from air65.tracks.circuit_race import LAPS_TIMED
from air65.training.history import Copy, History
from air65.trials.pipe_pilots import NEWEST, NEWEST_STARTER
from air65.vision.camera import HEIGHT, WIDTH

from . import facts, insight
from .aboard import Aboard, Shot
from .airfield import Airfield
from .causes import Causes, Crash
from .crowd import AIR, CHARGE, FASTEST_MPS, OFF, RaceMoment
from .film import Film
from .glow import MAX_LINES, Glow, Lines, floor_lines, route_lines
from .grounds import (
    BATCH,
    CHOICES,
    GATE_TRACKS,
    MADE_UP,
    ON_GATES,
    ON_PIPES,
    STARTERS,
    Grounds,
    Place,
)
from .insight import FASTEST, MARGIN
from .margins import ASTRAY_M, CLOSE_M, Margins, nearest_on_pipes, troubles
from .panels import BAD, FAINT, GOOD, HALL, INK, QUIET, SLOW
from .shaders import pointer
from .swarm import ASTRAY, BLUE, MAGENTA, PIPE_WHITE, SMOOTH, Swarm
from .tally import DRONE, DUE, GATE, NUMBER, PLACE, Tally
from .window import BEHIND_S, HINT_S, NUMBERS_EVERY_S, SKIP_S, Eye, Scene, open_window

LEARNING = SAVED / "learning.pt"
STAGE_S = 10.0  # each stage is shown this long, while they play by themselves
SPEEDS = (0.1, 0.25, 0.5, 1.0, 2.0, 4.0)
LONGEST_ROUTE_S, SHORTEST_ROUTE_S = 6.0, 0.1
FILM_S = 30.0  # how far it can be wound back
# The GPU flies this far ahead of what is shown, so that the picture runs on while it is busy with
# other work. Below the second number, the film slows down until the GPU has caught up.
AHEAD_S, SHORT_S = 0.4, 0.15
MOST_ASKED = 2  # batches of moments
MARKS_LAST_S = 0.7
AMONG_PIPES = 0.3  # how bright the routes are there, where they lie close together

# A crash is replayed from so long before it to so long after, at this speed.
BEFORE_S, AFTER_S, REPLAY_SPEED = 1.6, 0.5, 0.25
NEAR, NEAR_FLYING = 14.0, 40.0  # how close to something a click has to be
BESIDE = 26.0  # what is as near to the followed drone as this is written below its number
LABEL_WIDE, LABEL_HIGH = 46, 27  # of a gate's numbers
CLICK = 6.0  # if the mouse moves further before the button is let go, it was no click
ENOUGH_CRASHES = 50  # before the worst gates are pointed out
WAYS = ("around", "behind", "aboard", "above")  # to look at the track, by the key C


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


def tilt_deg(attitude: np.ndarray) -> float:
    """How far from level a drone is."""
    _, x, y, _ = attitude.tolist()
    return math.degrees(math.acos(min(max(1 - 2 * (x * x + y * y), -1.0), 1.0)))


def worst_gates(crashed: np.ndarray) -> list[int]:
    """At most two gates that cost clearly more crashes than the others."""
    total = crashed.sum()
    if total < ENOUGH_CRASHES:
        return []
    worst = np.argsort(-crashed, kind="stable")[:2]
    return [int(gate) for gate in worst if crashed[gate] > 1.5 * total / len(crashed)]


@dataclass(frozen=True)
class Replay:
    """A part of the film to look at, and how it was before."""

    drone: int
    begin: float  # moments
    end: float
    words: str
    way: str  # of Eye
    speed: float
    crash: Crash | None = None  # what is known of it, if that is what it shows


@dataclass(frozen=True)
class Found:
    """What is under the mouse."""

    spot: tuple[float, float]
    words: str
    choose: Callable[[], None]
    ringed: bool = True


class Show(Scene):
    """The window: what is flying, what it looks like, and what the keys do."""

    def __init__(
        self, airfield: Airfield, choice: str, history: History, stage: int, plays: bool
    ) -> None:
        self.airfield, self.history = airfield, history
        self.coming: deque[Future[list[RaceMoment]]] = deque()
        self.orders: deque[Future[None]] = deque()  # only kept to hear if one goes wrong
        self.stage = min(max(stage, 0), len(history.copies) - 1)
        self.wanted_track = (choice, 0)
        self.arriving: Future[Place] | None = None  # a track that was asked for and isn't ready
        first = self._send_to(*self.wanted_track).result()
        self.moment_s = first.moment_s
        self.film_length = round(FILM_S / self.moment_s)
        points = self.film_length + round(LONGEST_ROUTE_S / self.moment_s) + 1
        self.swarm = Swarm(max(first.drones, ON_GATES, ON_PIPES), points)
        super().__init__()
        self.eye.ways = WAYS
        self.glow, self.lines, self.fastest_lap = Glow(), Lines(), Lines(SMOOTH * MAX_LINES)
        self.flown, self.believed = (Lines(SMOOTH * MAX_LINES) for _ in range(2))  # up to a crash
        self.floor = Lines()  # so that whoever looks through a drone's eyes knows where down is
        self.informed, self.filmed = True, True  # whether that is shown, by the keys I and V
        self.marked = False  # whether close calls and lost drones are, by the key K
        self.aboard = Aboard(airfield.look)
        self.shot: Shot | None = None  # that `screen` shows
        blank = rl.gen_image_color(WIDTH, HEIGHT, rl.BLACK)
        self.screen = rl.load_texture_from_image(blank)
        rl.unload_image(blank)
        rl.set_texture_filter(self.screen, rl.TextureFilter.TEXTURE_FILTER_BILINEAR)
        self.hint_s = 3 * HINT_S
        self.plays, self.paused, self.maps = plays, False, True
        self.speed, self.route_s = 1.0, 0.16
        self.shown_s = 0.0  # this stage
        self.numbers_s = 0.0  # until the slower numbers are read again
        self.pressed: rl.Vector2 | None = None  # where the mouse button went down on the track
        self.winding = False  # the mouse holds the film
        self.wanted: list[Callable[[], None]] = []  # by clicks, for when the picture is finished
        self._arrive(first)

    @property
    def learns(self) -> bool:
        """Whether there are stages of a training to look at."""
        return self.place.learns

    @property
    def copy(self) -> Copy:
        return self.history.copies[self.stage]

    @property
    def followed(self) -> int:
        return self.drone or 0

    @property
    def knows(self) -> bool:
        """Whether there is more to tell about these drones than how the race stands."""
        return not self.learns

    @property
    def crash(self) -> Crash | None:
        """The one that is replayed, if any is."""
        return self.replay.crash if self.replay else None

    @property
    def tells(self) -> bool:
        """Whether that is shown."""
        return self.informed and self.knows

    def go_to(self, stage: int) -> None:
        if not self.learns:
            return
        self.go_live()
        self.stage = min(max(stage, 0), len(self.history.copies) - 1)
        self.shown_s = 0.0
        self.orders.append(self.airfield.fly_like(self.copy))
        # What has been flown up to now, or is on its way, is still from the stage before.
        self.counts_from = self.film.last + 1 + BATCH * len(self.coming)

    def _send_to(self, choice: str, number: int) -> Future[Place]:
        return self.airfield.go(choice, number, self.copy)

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

    def _arrive(self, place: Place) -> None:
        """Shows the track that was asked for, now that everybody is there."""
        self.place, self.arriving = place, None
        self.coming.clear()  # what was still on its way is of no use now
        self.film = Film(self.place.moments, self.film_length)
        self.counts_from = 0
        self.replay: Replay | None = None
        self.gate: int | None = None  # chosen by a click
        self.drone: int | None = None
        self.swarm.forget(place.drones)
        self.aboard.forget()
        self.eye.look_at(self.place.spots)
        self.lines.place(self.place.lines)
        self.floor.place(floor_lines(place.room.length_m, place.room.width_m))
        self.shown_s = self.numbers_s = 0.0
        self.rate, self.paused, self.winding = self.speed, False, False
        self._pass(0)

    def _pass(self, number: int) -> None:
        """This moment is shown for the first time."""
        moment = self.film[number]
        self.swarm.pass_moment(moment, number * self.moment_s, troubles(moment))
        if number == self.counts_from:
            drones, gates = self.place.drones, self.place.gates
            self.tally = Tally(drones, gates)
            self.causes = Causes(drones, gates, self.moment_s)
            self.margins = Margins(drones, gates)
            self.fastest_lap.place(np.zeros((0, 2, 4), dtype=np.float32))
        self.tally.add(moment, number)
        if self.knows:
            self.causes.add(moment)
            self.margins.add(moment)
        if self.tally.quickest_at == number:
            self._draw_fastest_lap()

    def _draw_fastest_lap(self) -> None:
        """The last lap of the quickest run, which has just ended."""
        tally = self.tally
        begin = tally.quickest_at - round(tally.quickest_lap_s / self.moment_s)
        route = self.film.route(tally.quickest_drone, begin, tally.quickest_at)
        route = route[:: len(route) // MAX_LINES + 1]
        self.fastest_lap.place(route_lines(route, np.full(len(route), 1.6), SMOOTH))

    def advance(self, dt: float) -> None:
        """Shows the flight dt seconds further on. This never waits for the GPU."""
        while self.orders and self.orders[0].done():
            self.orders.popleft().result()
        if self.arriving:
            if self.arriving.done():
                self._arrive(self.arriving.result())
            return
        while self.coming and self.coming[0].done():
            self.film.add(self.coming.popleft().result())
        ready_s = self.film.ahead * self.moment_s
        # Asking for some more before the last ones are there leaves nobody idle.
        wanted_s = AHEAD_S * max(self.speed, 1.0) - ready_s
        while len(self.coming) < min(wanted_s / (BATCH * self.moment_s), MOST_ASKED):
            self.coming.append(self.airfield.fly())
        if self.paused or self.winding:
            return
        self._play_stages(dt)
        enough_s = SHORT_S * max(self.speed, 1.0)
        self.rate = self.speed * min(max(ready_s, 0.0) / enough_s, 1.0)
        goal = self.film.at + dt * self.rate / self.moment_s
        if self.replay and goal >= self.replay.end:
            goal, self.paused = self.replay.end, True
        self.wind_to(goal)

    def _play_stages(self, dt: float) -> None:
        self.shown_s += dt
        if self.learns and self.plays and self.shown_s > STAGE_S and not self.behind_s:
            if self.stage == len(self.history.copies) - 1:
                self.plays = False
            else:
                self.go_to(self.stage + 1)

    # Winding the film.

    @property
    def behind_s(self) -> float:
        """How long ago it was live, s."""
        return max(self.film.seen - self.film.at, 0.0) * self.moment_s

    def wind_to(self, number: float) -> None:
        for new in self.film.go_to(number):
            self._pass(new)

    def wind(self, seconds: float) -> None:
        """Goes back or on, but not past what has been live."""
        self._stop_replay()
        goal = self.film.at + seconds / self.moment_s
        self.wind_to(min(goal, max(self.film.seen, self.film.at)))

    def step(self, moments: int) -> None:
        self._stop_replay()
        self.paused = True
        self.wind_to(round(self.film.at) + moments)

    def go_live(self) -> None:
        self._stop_replay()
        self.paused = False
        self.wind_to(self.film.seen)

    def play_part(
        self,
        drone: int,
        begin: float,
        end: float,
        words: str,
        speed: float,
        crash: Crash | None = None,
    ) -> None:
        """Shows this drone from one moment to another, from right behind it."""
        was = self.replay  # one replay after another goes back to what was before the first
        way, speed_before = (was.way, was.speed) if was else (self.eye.way, self.speed)
        replay = self.replay = Replay(drone, begin, end, words, way, speed_before, crash)
        self.drone, self.eye.way, self.speed = drone, "behind", speed
        self._again(replay)

    def _again(self, replay: Replay) -> None:
        self.paused = False
        self.wind_to(replay.begin)

    def _stop_replay(self) -> None:
        if self.replay:
            self.eye.way, self.speed = self.replay.way, self.replay.speed
            self.replay = None
            if self.gate is not None:
                self.drone = None  # back to the gate

    def replay_crash(self, crash: np.ndarray) -> None:
        number, drone, gate = (int(crash[i]) for i in (NUMBER, DRONE, GATE))
        words = f"Drone {drone + 1} crashes on the way to gate {gate + 1}"
        begin, end = (number + s / self.moment_s for s in (-BEFORE_S, AFTER_S))
        known = Crash.look(self.film, number, drone, self.place.pipes, self.moment_s, BEFORE_S)
        if known:  # its flight may only have begun after that
            begin = max(begin, known.begins)
        self.play_part(drone, begin, end, words, REPLAY_SPEED, known)

    def _crashes(self, gate: int | None = None) -> np.ndarray:
        """The crashes that can be replayed, as in Tally.crashes, before this gate or any."""
        # Its run-up must still be there a few seconds from now.
        crashes = self.tally.crashes_since(self.film.first + round(2 * BEFORE_S / self.moment_s))
        crashes = crashes[crashes[:, NUMBER] <= self.film.at] if self.behind_s else crashes
        return crashes if gate is None else crashes[crashes[:, GATE] == gate]

    def replay_last_crash(self) -> None:
        """The latest before what is shown, at the chosen gate if there is one."""
        crashes = self._crashes(self.gate)
        if len(crashes):
            self.replay_crash(crashes[crashes[:, NUMBER].argmax()])

    def _fastest(self) -> tuple[int, int, float] | None:
        """The quickest run that can still be replayed, as in Tally.recent."""
        there = (
            (number, drone, run_s)
            for number, drone, run_s in self.tally.recent
            if number - run_s / self.moment_s >= self.film.first
        )
        return min(there, key=lambda run: run[2], default=None)

    def replay_fastest(self) -> None:
        if fastest := self._fastest():
            number, drone, run_s = fastest
            words = f"Drone {drone + 1} flies the fastest {LAPS_TIMED} laps, {run_s:.2f} s"
            if run_s > self.tally.quickest_s:
                words += f", of the last {FILM_S:.0f} s"
            self.play_part(drone, number - run_s / self.moment_s, number, words, 1.0)

    # What the keys and the buttons do.

    def pause(self) -> None:
        if self.replay and self.paused and self.film.at >= self.replay.end:
            self._again(self.replay)
        else:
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

    def follow(self, drone: int | None) -> None:
        self._stop_replay()
        self.drone, self.gate = drone, None

    def choose_gate(self, gate: int) -> None:
        """Choosing it again lets go of it."""
        self.gate, self.drone = None if gate == self.gate else gate, None

    def change_view(self) -> None:
        self.eye.next()

    def fly_behind(self) -> None:
        self.eye.way = "behind"

    def reset_view(self) -> None:
        self._stop_replay()
        self.eye = Eye(WAYS)
        self.eye.look_at(self.place.spots)

    def inform(self) -> None:
        self.informed = not self.informed

    def show_video(self) -> None:
        self.filmed = not self.filmed

    def mark_troubles(self) -> None:
        self.marked = not self.marked

    def show_map(self) -> None:
        self.maps = not self.maps

    def change_speed(self, step: int) -> None:
        place = SPEEDS.index(self.speed) + step
        self.speed = SPEEDS[min(max(place, 0), len(SPEEDS) - 1)]

    def change_routes(self, factor: float) -> None:
        self.route_s = min(max(self.route_s * factor, SHORTEST_ROUTE_S), LONGEST_ROUTE_S)

    def handle_keys(self, dt: float) -> None:
        key, pressed = rl.KeyboardKey, rl.is_key_pressed
        for keys, action in (
            ((key.KEY_SPACE,), self.pause),
            ((key.KEY_L, key.KEY_END), self.go_live),
            ((key.KEY_X,), self.replay_last_crash),
            ((key.KEY_F,), self.replay_fastest),
            ((key.KEY_M,), self.show_map),
            ((key.KEY_I,), self.inform),
            ((key.KEY_V,), self.show_video),
            ((key.KEY_K,), self.mark_troubles),
            ((key.KEY_P,), self.play),
            ((key.KEY_RIGHT_BRACKET,), lambda: self.pick_stage(self.stage + 1)),
            ((key.KEY_LEFT_BRACKET,), lambda: self.pick_stage(self.stage - 1)),
            ((key.KEY_T,), self.next_track),
            *(
                ((key.KEY_ONE + i, key.KEY_KP_1 + i), partial(self.pick_track, choice))
                for i, choice in enumerate(CHOICES)
            ),
            ((key.KEY_C,), self.change_view),
            ((key.KEY_R,), self.reset_view),
            ((key.KEY_N,), lambda: self.follow((self.followed + 1) % self.place.drones)),
            ((key.KEY_EQUAL, key.KEY_KP_ADD), lambda: self.change_speed(1)),
            ((key.KEY_MINUS, key.KEY_KP_SUBTRACT), lambda: self.change_speed(-1)),
            ((key.KEY_H,), self.hide_panels),
            ((key.KEY_F11,), rl.toggle_borderless_windowed),
        ):
            if any(pressed(k) for k in keys):
                action()
        for name, action in (  # these go on while they are held
            (key.KEY_LEFT, lambda: self.wind(-SKIP_S)),
            (key.KEY_RIGHT, lambda: self.wind(SKIP_S)),
            (key.KEY_COMMA, lambda: self.step(-1)),
            (key.KEY_PERIOD, lambda: self.step(1)),
        ):
            if pressed(name) or rl.is_key_pressed_repeat(name):
                action()
        down = rl.is_key_down
        if down(key.KEY_UP) or down(key.KEY_DOWN):
            self.change_routes(1.02 if down(key.KEY_UP) else 1 / 1.02)
        self.walk(dt)

    # What the mouse does.

    def handle_mouse(self) -> None:
        ui, left = self.panels, rl.MouseButton.MOUSE_BUTTON_LEFT
        if self.panelled and ui.clicked(*insight.film_area(ui)):
            self._stop_replay()
            self.winding = True
        if self.winding:
            x, _, wide, _ = insight.film_area(ui)
            share = min(max((ui.mouse.x - x) / wide, 0.0), 1.0)
            self.wind_to(self.film.first + share * (self.film.seen - self.film.first))
            self.winding = rl.is_mouse_button_down(left)
            return
        on_track = ui.over(*self._stage_area())
        self.eye.handle_mouse(on_panel=not on_track)
        if on_track and rl.is_mouse_button_pressed(left):
            self.pressed = ui.mouse
        if self.pressed and rl.is_mouse_button_released(left):
            still = rl.vector2_distance(self.pressed, ui.mouse) < CLICK
            self.pressed = None
            if still:
                self.wanted.append(self._click)

    def _click(self) -> None:
        if found := self._found():
            found.choose()
        elif not self.replay:
            self.drone = self.gate = None

    def _found(self) -> Found | None:
        """What the mouse points at: a gate's number, or else the nearest drone or crash."""
        ui = self.panels
        if not ui.over(*self._stage_area()):
            return None
        mouse = np.array([ui.mouse.x, ui.mouse.y])

        def nearest(places: np.ndarray) -> tuple[float, int, tuple[float, float]]:
            if not len(places):
                return math.inf, -1, (0.0, 0.0)
            spots = self._all_on_screen(places)
            off = np.nan_to_num(np.linalg.norm(spots - mouse, axis=-1), nan=math.inf)
            i = int(off.argmin())
            return float(off[i]), i, tuple(spots[i])

        if self._labelled:
            off, i, spot = nearest(np.array(list(self.place.labels)))
            if off < NEAR:
                numbers = list(self.place.labels.values())[i]
                # Where it is flown through more than once, clicks go from one time to the next.
                after = numbers.index(self.gate) + 1 if self.gate in numbers else 0
                again = after == len(numbers)  # the last of them is chosen, and this lets go of it
                gate = numbers[-1] if again else numbers[after]
                words = "Let go" if again else f"Gate {gate + 1}"
                return Found(spot, words, partial(self.choose_gate, gate), ringed=False)

        crashes = self._crashes()
        at_crash, i, crash_spot = nearest(crashes[:, PLACE])
        at_drone, drone, drone_spot = nearest(self.film.poses()[:, 0, :3])
        # Drones that fly are hard to hit, so there a crash goes first and a miss is close enough.
        flying = not self.paused
        if at_crash < NEAR and (flying or at_crash <= at_drone + 1.0):
            words = f"Crash before gate {int(crashes[i, GATE]) + 1}. Click to replay"
            return Found(crash_spot, words, partial(self.replay_crash, crashes[i]))
        if at_drone >= (NEAR_FLYING if flying else NEAR):
            return None
        # Which one is nearest changes all the time while they fly, so it is not written there.
        words = "" if flying or drone == self.drone else f"Drone {drone + 1}"
        return Found(drone_spot, words, partial(self.follow, drone))

    # Drawing.

    @override
    def _stage_area(self) -> tuple[float, float, float, float]:
        if not self.panelled:
            return super()._stage_area()
        beside = MARGIN + facts.WIDE + 20 if self.tells or self.filmed else 0.0
        return insight.stage_area(self.panels, beside)

    @property
    def _labelled(self) -> bool:
        return self.panelled and not self.eye.rides

    @property
    def _marks_shown(self) -> bool:
        return self.marked and self.tells and not self.replay

    def draw(self, dt: float) -> None:
        film, drone = self.film, self.followed
        poses, close = film.poses(), self.eye.rides
        self.swarm.place(poses)
        now, was = poses[drone, 0, :3], film.earlier(drone, BEHIND_S / self.moment_s)
        self.camera = self.eye.camera(now, was, dt, self.camera, poses[drone, 1])
        every = max(self.place.drones // 40, 1) if close else 1  # then a few others are enough
        every = 0 if self.replay else every  # nobody else
        shown = round(self.route_s / self.moment_s)
        # The more routes lie on top of each other, the fainter each is.
        strength = 1.0 if close else min(1.5, 24.0 / math.sqrt(self.place.drones * self.route_s))
        if not self.learns and not close:
            strength *= AMONG_PIPES
        picked = drone if close or self.drone is not None else -1
        if self.eye.way == "aboard":  # they don't see each other, and none sees itself
            every, picked = 0, -1
        back = film.seen - math.floor(film.at)
        maps = self.maps and not (self.tells and self.crash)  # which has ways enough of its own
        self.glow.begin()
        rl.begin_mode_3d(self.camera)
        self._aim()
        self.swarm.draw(
            film.at * self.moment_s,
            shown,
            strength,
            MARKS_LAST_S,
            picked,
            every,
            bodies=close or self.replay is not None,
            back=back,
            ahead=film.at % 1.0,
            marked=self._marks_shown,
        )
        if maps and not close:
            self.swarm.draw_crash_map()
        self.lines.draw(MAGENTA if self.learns else PIPE_WHITE)
        if maps:
            self.fastest_lap.draw(BLUE)
        if self.eye.way == "aboard":
            self.floor.draw(PIPE_WHITE)
        if self.tells:
            self._draw_belief()
        rl.end_mode_3d()
        self.glow.end()

        rl.begin_drawing()
        rl.clear_background(HALL)
        self.glow.show()
        self.panels.begin()
        if self.panelled:
            insight.edges(self.panels, self._stage_area())
        self._captions()
        self._notice(dt)
        if self._labelled:
            self._labels(now)
        if self.tells:
            self._point_at_belief(poses)
        if self.panelled:
            self._numbers(poses)
            self._tell()
        self.panels.end()
        rl.end_drawing()
        for action in self.wanted:
            action()
        self.wanted.clear()

    # What the drones know about themselves.

    def _off(self, drone: int) -> np.ndarray:
        """How far from its place this drone takes itself to be, m: north, east, down. Once it has
        crashed in a replay, it is how far off it was then."""
        film, number = self.film, math.floor(self.film.at)
        if self.crash and film.at >= self.crash.number:
            return film[self.crash.number].state[drone, OFF]
        off, later = (film[i].state[drone, OFF] for i in (number, number + 1))
        same = film[number].flights[drone] == film[number + 1].flights[drone]
        return off + (film.at - number) * (later - off) if same else off

    def _draw_belief(self) -> None:
        """The followed drone where it takes itself to be, and the way there before a crash."""
        crash, drone, film = self.crash, self.followed, self.film
        if crash:
            begins = max(crash.begins, film.first)
            until = max(min(math.floor(film.at), crash.number), begins)
            route = film.route(drone, begins, until)
            off = [film[i].state[drone, OFF] for i in range(begins, until + 1)]
            self.flown.place(route_lines(route, np.full(len(route), 2.0), SMOOTH))
            believed = route_lines(route + off, np.full(len(route), 2.6), SMOOTH)
            dashes = np.arange(len(believed)) // SMOOTH % 2 == 0
            self.believed.place(believed[dashes])
            self.flown.draw(MAGENTA)
            self.believed.draw(ASTRAY)
        if crash or self.eye.way == "behind":
            off = np.nan_to_num(self._off(drone))
            self.swarm.draw_spirit(drone, tuple(off.tolist()), ASTRAY)

    def _point_at_belief(self, poses: np.ndarray) -> None:
        """The same in words, and how close the nearest pipe is."""
        ui, drone, off = self.panels, self.followed, self._off(self.followed)
        moment = self.film[math.floor(self.film.at)]
        if self.eye.way == "aboard":
            seen = moment.recognised(drone)
            joints = self.place.spots[[] if seen is None else seen]
            for spot in self._all_on_screen(joints).tolist():
                if not math.isnan(spot[0]):
                    ui.ring(spot, 13, 15, facts.BELIEF)
            return
        if self.eye.way != "behind" and not self.crash:
            return
        here = poses[drone, 0, :3]
        at = self._on_screen(here[0], -here[2], here[1])
        near = nearest_on_pipes(here, self.place.pipes)
        pipe = self._on_screen(near[0], -near[2], near[1])
        if at and pipe and not moment.down[drone]:
            facts.dashes(ui, at, pipe, INK)
            air_cm = 100 * max(moment.state[drone, AIR], 0.0)
            words, (left, _, wide, _) = f"{air_cm:.0f} cm to the pipe", self._stage_area()
            fits = pipe[0] + 24 + ui.words_width(words, 18) < left + wide
            x = pipe[0] + (12 if fits else -12)
            ui.note(words, x, pipe[1] - 10, 18, INK, 0.0 if fits else 1.0)
        there = here + off
        if not np.isnan(off).any() and (spot := self._on_screen(there[0], -there[2], there[1])):
            words = f"{100 * np.linalg.norm(off):.0f} cm off"
            if not self.eye.rides and at and math.dist(at, spot) < BESIDE:
                # Too near to point at, so it goes below the drone's number.
                ui.note(f"thought it was {words}", at[0] + 23, at[1] + 30, 18, facts.BELIEF)
                return
            thinks = "thought it was" if moment.down[drone] else "thinks it is"
            _, top, _, high = self._stage_area()
            # Below it, unless the pipe is there or the panels begin.
            above = (pipe and pipe[1] > spot[1]) or spot[1] + 90 > top + high
            aside = -60 if above else 76
            facts.ringed(ui, spot, f"where it {thinks}, {words}", facts.BELIEF, aside)

    def _tell(self) -> None:
        """The left column, as far as it is wanted."""
        ui, y, drone = self.panels, float(facts.TOP), self.followed
        if self.filmed:
            shot = self.aboard.look(self.film, drone, self.moment_s)
            if shot and shot is not self.shot:
                rl.update_texture(self.screen, pointer(shot.picture.pixels))
            self.shot = shot
            y, clicked = facts.video(ui, y, drone, shot, self.screen, self.aboard.full)
            if clicked:
                self.wanted.append(self.show_video)
        if not self.tells:
            return
        if self.crash:
            _, clicked = facts.story(ui, y, self.crash)
        elif self.drone is not None or self.eye.rides:
            _, clicked = facts.curves(ui, y, *facts.lately(self.film, drone, self.moment_s))
        else:
            _, clicked = facts.reasons(ui, y, self.causes.of(self.gate), self.gate)
        if clicked:
            self.wanted.append(self.inform)
        if self._marks_shown:
            left, top, _, high = self._stage_area()
            if facts.marks(ui, left + 30, top + high - 6, CLOSE_M, ASTRAY_M):
                self.wanted.append(self.mark_troubles)

    def _captions(self) -> None:
        """What is flown, and by whom."""
        ui = self.panels
        ui.words("SIMULATION", MARGIN, 62, 20, QUIET, gap=2.6)
        self._choices(MARGIN + 180, 62)
        crowd = f"{self.place.drones:,} drones at once"
        if self.learns:
            flown = " ".join(duration(self.history.flown_s(self.copy)))
            title = f"{flown} of practice" if self.copy.updates else "Before any practice"
            below = f"{crowd}, after {' '.join(duration(self.copy.elapsed_s))} of training"
        else:
            title = self.place.title
            below = f"{crowd}, flown by {self.place.pilot}"
            if not self.place.practised:
                below += ", which never practised on this track"
            if self.place.choice in STARTERS:
                below += ". It races: a real drone's first laps are flown slowly, without it"
        ui.words(title, MARGIN - 2, 132, 48, INK)
        ui.words(below, MARGIN, 160, 19, FAINT)

    def _choices(self, x: float, y: float) -> None:
        """The tracks and their keys. Clicking one goes there."""
        ui, here = self.panels, self.wanted_track[0]
        for i, (choice, name) in enumerate(CHOICES.items(), 1):
            start = x
            x += ui.words(str(i), x, y, 20, FAINT) + 8
            x += ui.words(name, x, y, 20, INK if choice == here else FAINT)
            if choice == here:
                ui.fill(start, y + 8, x - start, 1.5, GOOD)
            if ui.clicked(start - 8, y - 24, x - start + 16, 36):
                self.wanted.append(partial(self.pick_track, choice))
            x += 18

    def _notice(self, dt: float) -> None:
        """At the top right: what is going on, or else the keys."""
        ui, right, y = self.panels, self.panels.width - MARGIN, 62
        moved = rl.get_mouse_delta()
        self.hint_s = HINT_S if moved.x or moved.y else self.hint_s - dt
        if self.arriving:
            name = CHOICES[self.wanted_track[0]]
            words = f"Getting {name} ready. The first time takes up to half a minute"
            ui.words(words, right, y, 20, SLOW, 1.0)
        elif self.replay:
            ended = self.film.at >= self.replay.end
            words = (
                f"{self.replay.words}.   Space  {'again' if ended else 'pause'}   C  view   L  live"
            )
            ui.words(words, right, y, 20, FASTEST, 1.0)
        elif not self.paused and self.rate < 0.9 * self.speed:
            words = f"{self.rate:.1f}x speed, as fast as this computer can fly them now"
            ui.words(words, right, y, 20, SLOW, 1.0)
        elif self.hint_s > 0:
            keys = "Space  pause    Left, Right  wind    X  last crash    C  view    H  hide"
            more = "I  information    K  close calls    " * self.knows + "V  camera"
            if self.learns:
                keys = "P  play the training    [ ]  stage    " + keys
            elif self.behind_s:
                keys = "L  live    , .  step    " + keys
            shade = round(170 * min(self.hint_s, 1.0))
            for line in (keys, more):
                ui.words(line, right, y, 18, (*FAINT[:3], shade), 1.0)
                y += 26

    def _labels(self, now: np.ndarray) -> None:
        """The gates' numbers, the worst gates, and what the mouse or a click picked out."""
        ui = self.panels
        written: list[tuple[float, float]] = []
        for (north, east, down), gates in self.place.labels.items():
            if at := self._on_screen(north, -down, east):
                x, y = at
                for left, above in sorted(written, key=lambda spot: spot[1]):
                    if abs(x - left) < LABEL_WIDE and abs(y - above) < LABEL_HIGH:
                        y = above + LABEL_HIGH  # or they would hide each other
                written.append((x, y))
                colour = INK if self.gate in gates else QUIET
                number = ", ".join(str(gate + 1) for gate in gates)
                ui.note(number, x, y + 7, 20, colour, 0.5)
        if self.numbers_s <= 0:
            self.places = self.tally.crash_places()
        crashed = self.tally.crashed
        worst = [self.gate] if self.gate is not None else worst_gates(crashed)
        for gate in worst if self.maps and not self.crash else []:
            north, east, down = self.places[gate].tolist()
            if crashed[gate] and (at := self._on_screen(north, -down, east)):
                share = insight.percent(crashed[gate] / crashed.sum())
                title, below = f"Before gate {gate + 1}", f"{share} of the crashes"
                insight.pointer(ui, at, self._stage_area(), title, below)
        if self.drone is not None and (at := self._on_screen(now[0], -now[2], now[1])):
            ui.ring(at, 13, 14.5, INK)
            ui.note(f"Drone {self.drone + 1}", at[0] + 23, at[1] + 6, 18, INK)
        held = rl.is_mouse_button_down(rl.MouseButton.MOUSE_BUTTON_LEFT)
        if not held and (found := self._found()) and found.words:
            if found.ringed:
                ui.ring(found.spot, 9, 10.4, QUIET)
            ui.note(found.words, found.spot[0] + 18, found.spot[1] - 12, 18, INK)

    def _numbers(self, poses: np.ndarray) -> None:
        """Everything that has been counted, and the film."""
        ui, tally = self.panels, self.tally
        self.numbers_s = NUMBERS_EVERY_S if self.numbers_s <= 0 else self.numbers_s
        self.numbers_s -= rl.get_frame_time()
        insight.finish(ui, tally)
        if self.learns:
            self._score(ui.width - MARGIN - insight.COLUMN, 270, insight.COLUMN, 150)
        else:
            # At first only the quick runs have ended.
            counted_s = (self.film.seen - self.counts_from) * self.moment_s
            early = counted_s < 2.5 * tally.typical_s
            insight.times(ui, tally, self.place.about["records"], early)
        self._details(poses)
        gate = None
        if self.tells and self.crash:
            facts.timeline(
                ui, self.crash, self.film.at, self.crash.number + AFTER_S / self.moment_s
            )
        elif self.tells:
            gate = facts.gates(ui, tally, self.margins, self.gate)
        else:
            gate = insight.gates(ui, tally, self.gate)
        if gate is not None:
            self.wanted.append(partial(self.choose_gate, gate))

        film = self.film
        length = max(film.seen - film.first, 1)
        share = min((film.at - film.first) / length, 1.0)
        words, length_s = f"{self.speed:g}x speed", length * self.moment_s
        where = "live" if self.behind_s < 0.1 else f"{self.behind_s:.1f} s ago"

        def tell(share: float) -> str:
            return f"{(1 - share) * length_s:.1f} s back"

        if insight.film(ui, share, words, where, not self.paused, tell):
            self.wanted.append(self.pause)

    def _details(self, poses: np.ndarray) -> None:
        """What was picked out by a click, or else the fastest drone and a typical one."""
        ui, tally, y = self.panels, self.tally, 560
        button = None  # its words, its key, and what it does
        if self.gate is not None and not self.replay:
            gate = self.gate
            tries = int(tally.passes[gate] + tally.crashed[gate])
            usual, best = tally.typical_splits[gate], tally.quickest_splits[gate]
            lines = [
                ("Tries that end in a crash", insight.percent(tally.crashed[gate] / max(tries, 1))),
                ("Usually takes, from the last gate", f"{usual:.2f} s"),
                ("The fastest drone took", f"{best:.2f} s"),
            ]
            shown = [(name, value.replace("nan s", "not yet"), INK) for name, value in lines]
            insight.rows(ui, y, shown, f"Gate {gate + 1}")
            if len(self._crashes(gate)):
                button = "Replay a crash", "X", self.replay_last_crash
        elif self.drone is not None:
            position, _, motion = poses[self.drone]
            moment = self.film[math.floor(self.film.at)]
            state = ("Crashed", BAD) if motion[3] > 0 else ("Flying", INK)
            shown = [
                ("Speed", f"{position[3] % 1.0 * FASTEST_MPS:.1f} m/s", INK),
                ("Height", f"{max(-position[2], 0.0):.2f} m", INK),
                ("Next gate", str(int(moment.race[self.drone, DUE]) + 1), INK),
                ("Now", *state),
            ]
            if self.tells:  # then its speed is on the left
                charge = moment.state[self.drone, CHARGE]
                tilt = f"{tilt_deg(poses[self.drone, 1]):.0f} degrees"
                shown[:2] = ("Battery", insight.percent(charge), INK), ("Tilt", tilt, INK)
            insight.rows(ui, y, shown, f"Drone {self.drone + 1}")
            if self.eye.way == "around" and not self.replay:
                button = "Fly behind it", "C", self.fly_behind
            elif self.eye.way == "behind" and not self.replay:
                button = "Look through its eyes", "C", self.change_view
        else:
            quickest = f"{tally.quickest_s:.2f} s" if math.isfinite(tally.quickest_s) else "not yet"
            usual = f"{tally.typical_s:.2f} s" if tally.runs else "not yet"
            shown = [("Fastest drone", quickest, FASTEST), ("Typical drone", usual, GOOD)]
            insight.rows(ui, y, shown)
            y += 27 * len(shown) + 30
            if self._fastest():
                button = "Replay the fastest", "F", self.replay_fastest
        if button:
            words, key, action = button
            if ui.button(ui.width - MARGIN, y - 24, words, key, align=1.0)[1]:
                self.wanted.append(action)

    def _score(self, x: float, y: float, wide: float, high: float) -> None:
        """How the score grew in training, up to the stage that flies. Clicking goes to a stage."""
        ui, copies = self.panels, self.history.copies
        ui.words("Score", x, y - 18, 20, QUIET)
        ui.words("gates a minute, over the training", x + 56, y - 18, 18, FAINT)
        ui.fill(x, y + high, wide, 1.5, insight.AXIS)
        last_s = copies[-1].elapsed_s or 1.0
        most = max(c.gates_per_s or 0.0 for c in copies) or 1.0
        right = [x + wide * c.elapsed_s / last_s for c in copies]
        below = [y + high * (1 - 0.86 * (c.gates_per_s or 0.0) / most) for c in copies]
        points = np.column_stack((right, below))
        ui.curve(points[self.stage :], 2.4, (*GOOD[:3], 70))
        ui.curve(points[: self.stage + 1], 2.4, GOOD)
        across, down = points[self.stage].tolist()
        ui.dot((across, down), 5.5, INK)
        score = f"{60 * (self.copy.gates_per_s or 0):.0f}"
        ui.words(score, across, down - 13, 20, INK, 0.5)
        if ui.clicked(x - 8, y, wide + 16, high + 12):
            near = min(range(len(points)), key=lambda i: abs(points[i, 0] - ui.mouse.x))
            self.wanted.append(partial(self.pick_stage, near))

    def run(self) -> None:
        while not rl.window_should_close():
            dt = min(rl.get_frame_time(), 0.1)
            self.panels.measure()
            self.handle_keys(dt)
            self.handle_mouse()
            self.advance(dt)
            self.draw(dt)
        self.airfield.close()


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("--track", choices=CHOICES, default="track1", help="where to start")
    parser.add_argument(
        "--drones",
        type=int,
        metavar="NUMBER",
        help=f"how many fly, if not {ON_PIPES} among pipes and {ON_GATES} among gates",
    )
    parser.add_argument("--history", type=Path, default=LEARNING, help="from train --keep-history")
    parser.add_argument(
        "--trained", action="store_true", help="gates: start with the finished policy"
    )
    parser.add_argument(
        "--newest",
        type=Path,
        default=NEWEST,
        metavar="FOLDER",
        help="where the pilot for tracks 1 and 2 is, if not the one in policies/",
    )
    parser.add_argument(
        "--starter",
        type=Path,
        default=NEWEST_STARTER,
        metavar="FOLDER",
        help="and where the one for the tracks to start with is",
    )
    parser.add_argument("--seed", type=int, default=0, help="which tracks and drones")
    args = parser.parse_args()
    history = History.load(args.history)
    open_window("Drones racing")
    last = len(history.copies) - 1
    airfield = Airfield(partial(Grounds, args.drones, args.seed, args.newest, args.starter))
    stage = last if args.trained else 0
    Show(airfield, args.track, history, stage, plays=not args.trained).run()
    rl.close_window()


if __name__ == "__main__":
    main()
