"""The race window with a second look, that of a thermal camera: what the heat stands for can be
chosen, and around the picture stands why drones crash and where on the lap."""

import math
from collections.abc import Callable
from functools import partial
from typing import override

import numpy as np
import pyray as rl

from air65.training.history import History

from . import readouts
from .causes import Causes
from .crowd import AIR, CHARGE, FASTEST_MPS, OFF, PipeCrowd
from .grounds import CHOICES, Grounds, Place
from .panels import HALL
from .readouts import SPREAD, Pen, Ramp, percent
from .remembered import Remembered
from .show import Show, worst_gates
from .tally import DUE
from .thermal import Thermal
from .warmth import ASTRAY, CLOSE, CRASHES, KINDS, SPEED, Kind, Warmth, heats, known
from .window import NUMBERS_EVERY_S, Eye

# How far in from the left, right, top and bottom the picture is darker, so that what stands there
# can be read, as shares of the window.
EDGES, NO_EDGES = (0.27, 0.19, 0.09, 0.27), (0.0, 0.0, 0.0, 0.0)
ROOM = 1.12  # that the lens leaves round the track, because the drones fly wider than it is
WIDEST = 50.0  # degrees, as in the other look
ACROSS = 1.6  # times as wide as high is the picture between the panels
GAP = 28  # between the panels on the left
FIRST_PANEL = 55  # where they begin
MOST_ASTRAY = 14  # drones whose long way is drawn while the heat stands for getting lost
STRIP_PLACES = 750


def lens(eye: Eye, places: np.ndarray) -> float:
    """How many degrees from top to bottom the camera has to see, for all these places (k, 3) to
    stay in the picture while it goes round them."""
    turn = np.linspace(0.0, 2 * np.pi, 36, endpoint=False)[:, None]
    north, east = places[:, 0] - eye.north, places[:, 1] - eye.east
    up, nearer = -places[:, 2] - eye.height, north * np.cos(turn) + east * np.sin(turn)
    aside = east * np.cos(turn) - north * np.sin(turn)
    far = eye.away - nearer * math.cos(eye.lift) - up * math.sin(eye.lift)
    high = up * math.cos(eye.lift) - nearer * math.sin(eye.lift)
    most = (np.maximum(np.abs(high), np.abs(aside) / ACROSS) / np.maximum(far, 0.1)).max()
    return min(math.degrees(2 * math.atan(ROOM * float(most))), WIDEST)


class ThermalShow(Show):
    """The same window with both looks. All that Show can do works in either."""

    def __init__(
        self, grounds: Grounds, choice: str, history: History, stage: int, plays: bool
    ) -> None:
        super().__init__(grounds, choice, history, stage, plays)
        self.remembered = Remembered.load()
        self.thermal, self.pen = Thermal(self.swarm), Pen(self.panels)
        self.kinds: list[Kind] = [SPEED]
        names = {kind.name: kind for kind in KINDS}
        self.kind_wanted = names.get(self.remembered.heat, SPEED)
        self.lap_ramp, self.scale_ramp = Ramp(STRIP_PLACES), Ramp(256, upright=True)
        self.scale_ramp.heat(np.linspace(0.0, 1.0, 256))
        self.spread = np.zeros(SPREAD)
        self.astray: list[int] = []  # the warmest drones
        self.pointed: int | None = None  # the gate that the mouse is at, on the strip
        # What stands on the left, from the top down. Each may be left out, or stand elsewhere.
        self.on_the_left = (self._heading, self._finish, self._times, self._picked_or_reasons)

    @property
    def hot(self) -> bool:
        """Whether this is the look that is shown."""
        return self.remembered.look == "thermal"

    @property
    def kind(self) -> Kind:
        """What the heat stands for: what was chosen, if that is known of these drones."""
        return self.kind_wanted if self.kind_wanted in self.kinds else SPEED

    @property
    @override
    def more_keys(self) -> str:
        shown = self.hot and self.panelled  # by _keys()
        return "" if shown or self.learns else "    O  other look"  # there is no room for more

    def change_look(self) -> None:
        self.remembered.look = "light" if self.hot else "thermal"
        self.numbers_s = 0.0  # the other look has read none
        self.remembered.save()

    def show_heat(self, kind: Kind) -> None:
        self.kind_wanted = kind
        self.numbers_s = 0.0  # they are about another heat now
        self.remembered.heat = kind.name
        self.remembered.save()

    @override
    def handle_keys(self, dt: float) -> None:
        super().handle_keys(dt)
        if rl.is_key_pressed(rl.KeyboardKey.KEY_O):
            self.change_look()
        if self.hot and rl.is_key_pressed(rl.KeyboardKey.KEY_TAB):
            self.show_heat(self.kinds[(self.kinds.index(self.kind) + 1) % len(self.kinds)])

    # What is counted.

    @override
    def _arrive(self, place: Place) -> None:
        flock = place.flock
        self.legs, self.pipes = flock.legs(), place.lines[:, :, :3]
        joints = np.zeros((0, 3))
        if isinstance(flock, PipeCrowd):
            self.pipes, joints = flock.pipes(), flock.joints()
        self.thermal.stand(self.pipes, joints, self.legs)
        self.kinds = known(place.moments[0])
        super()._arrive(place)
        self.lens = lens(self.eye, self.pipes.reshape(-1, 3))

    @override
    def _pass(self, number: int) -> None:
        super()._pass(number)
        moment, drones = self.film[number], len(self.crowd)
        if number == self.counts_from:
            self.causes = Causes(drones, self.moment_s)
            self.warmth = Warmth(drones, self.legs, self.pipes)
        self.causes.add(moment)
        self.warmth.add(moment)
        self.thermal.pass_moment(self.warmth.now)

    def _read_again(self, dt: float) -> None:
        """Reads the slower numbers from what was counted, a few times a second."""
        self.numbers_s -= dt
        if self.numbers_s > 0:
            return
        self.numbers_s, kind, warmth = NUMBERS_EVERY_S, self.kind, self.warmth
        self.places = self.tally.crash_places()
        if kind is ASTRAY:
            self.thermal.warm_pipes(self.thermal.cold)
        elif kind is CRASHES:
            self.thermal.warm_pipes(warmth.hits.warmth())
        else:  # drones come close to them there
            self.thermal.warm_pipes((1.0 if kind is CLOSE else 0.55) * warmth.passes.warmth())
        self.lap_ramp.heat(warmth.lap.along(kind, STRIP_PLACES))
        moment = self.film[math.floor(self.film.at)]
        warm = heats(moment)[:, KINDS.index(kind)]
        warm[moment.down] = 0.0
        self.astray = np.argsort(-warm)[:MOST_ASTRAY].tolist()
        counts, _ = np.histogram(warm[warm > 0], SPREAD, (0.0, 1.0))
        self.spread = counts / max(int(counts.max()), 1)

    # Drawing.

    @override
    def _stage_area(self) -> tuple[float, float, float, float]:
        if not (self.hot and self.panelled):
            return super()._stage_area()
        ui, left = self.panels, readouts.MARGIN + readouts.WIDE + 20
        return left, 60, ui.width - left - 230, ui.height - 60 - 200

    @override
    def _film_area(self) -> tuple[float, float, float, float]:
        return readouts.film_area(self.panels) if self.hot else super()._film_area()

    @override
    def draw(self, dt: float) -> None:
        if not self.hot:
            super().draw(dt)
            return
        film, poses, thermal = self.film, self._look(dt), self.thermal
        close = self.eye.way == "behind"
        self.camera.fovy = self.camera.fovy if close else self.lens
        self._read_again(dt)
        thermal.begin()
        rl.begin_mode_3d(self.camera)
        self._aim()
        thermal.draw(
            self.kind,
            self.camera.position,
            film.at * self.moment_s,
            round(self.route_s / self.moment_s),
            self.followed if close or self.drone is not None else -1,
            film.seen - math.floor(film.at),
            close=close,
            alone=self.replay is not None,
            astray=self.astray,
            spots=self.maps,
        )
        rl.end_mode_3d()
        thermal.end()

        rl.begin_drawing()
        rl.clear_background(HALL)
        thermal.show(EDGES if self.panelled else NO_EDGES, film.at % 97.0)
        self.panels.begin()
        if self._labelled:
            self._point_out(poses)
        if self.panelled:
            y = float(FIRST_PANEL)
            for panel in self.on_the_left:
                y = panel(y, poses) + GAP
            self._heat()
            self._lap()
            self._keys()
            self._film()
        self._line(dt)
        self._done()

    def _line(self, dt: float) -> None:
        if news := self._news(dt):
            words, colour, _ = news
            self.pen.write(words, self.panels.width / 2 + 60, 38, 16, colour, 0.5)

    def _heading(self, y: float, _poses: np.ndarray) -> float:
        names = list(CHOICES)
        here = names.index(self.wanted_track[0])
        clicked = readouts.choices(self.pen, list(CHOICES.values()), here)
        if clicked is not None:
            self.wanted.append(partial(self.pick_track, names[clicked]))
        return readouts.heading(self.pen, y, *self._told())

    def _finish(self, y: float, _poses: np.ndarray) -> float:
        return readouts.finish(self.pen, y, self.tally)

    def _times(self, y: float, _poses: np.ndarray) -> float:
        if not self.learns:
            y, clicked = readouts.times(self.pen, y, self.tally, self._fastest() is not None)
            if clicked:
                self.wanted.append(self.replay_fastest)
            return y
        scores = [copy.gates_per_s or 0.0 for copy in self.history.copies]
        y, clicked = readouts.curve(self.pen, y, scores, self.stage)
        if clicked is not None:
            self.wanted.append(partial(self.pick_stage, clicked))
        return y

    def _picked_or_reasons(self, y: float, poses: np.ndarray) -> float:
        """What was picked out by a click, or else why drones crash."""
        pen = self.pen
        if self.gate is not None and not self.replay:
            crash, usual, best = self._of_gate(self.gate)
            lines = [
                ("Tries that end in a crash", crash),
                ("Usually, from the last gate", usual),
                ("The fastest drone", best),
            ]
            y = readouts.table(pen, y, f"Gate {self.gate + 1}", lines)
            if len(self._crashes(self.gate)):
                y = self._offer(y, "X", "Replay a crash", self.replay_last_crash)
            return y
        if self.drone is not None:
            y = readouts.table(pen, y, f"Drone {self.drone + 1:,}", self._of_drone(poses))
            if self.eye.way == "around" and not self.replay:
                y = self._offer(y, "C", "Fly behind it", self.fly_behind)
            return y
        return readouts.reasons(pen, y, self.causes) if ASTRAY in self.kinds else y

    def _offer(self, y: float, key: str, words: str, action: Callable[[], None]) -> float:
        if self.pen.key(key, words, readouts.MARGIN, y + 34)[1]:
            self.wanted.append(action)
        return y + 38

    def _of_drone(self, poses: np.ndarray) -> list[tuple[str, str]]:
        moment = self.film[math.floor(self.film.at)]
        state, speed = moment.state[self.followed], poses[self.followed, 0, 3] % 1.0 * FASTEST_MPS
        lines = [
            ("Now", "crashed" if moment.down[self.followed] else "flying"),
            ("Speed", f"{speed:.1f} m/s"),
            ("Next gate", str(int(moment.race[self.followed, DUE]) + 1)),
            ("Nearest pipe", f"{100 * max(state[AIR], 0.0):.0f} cm"),
            ("Wrong about its place", f"{100 * np.linalg.norm(state[OFF]):.0f} cm"),
            ("Battery", percent(state[CHARGE])),
        ]
        return [(name, value) for name, value in lines if "nan" not in value]

    def _heat(self) -> None:
        clicked = readouts.heat_choices(self.pen, self.kinds, self.kind)
        if clicked:
            self.wanted.append(partial(self.show_heat, clicked))
        readouts.scale(self.pen, self.scale_ramp, self.kind, self.spread)

    def _lap(self) -> None:
        crashed = self.tally.crashed
        shares = crashed / max(crashed.sum(), 1)
        at = self.warmth.lap.gate_at
        self.pointed, clicked = readouts.lap(self.pen, self.lap_ramp, at, shares, self.gate)
        if clicked is not None:
            self.wanted.append(partial(self.choose_gate, clicked))

    def _keys(self) -> None:
        clicked = readouts.keys(
            self.pen, (("H", "hide", self.hide_panels), ("O", "old look", self.change_look))
        )
        if clicked:
            self.wanted.append(clicked)

    def _film(self) -> None:
        film = self.film
        length = max(film.seen - film.first, 1)
        length_s, share = length * self.moment_s, min((film.at - film.first) / length, 1.0)
        where = "live" if self.behind_s < 0.1 else f"{self.behind_s:.1f} s ago"

        def tell(share: float) -> str:
            return f"{(1 - share) * length_s:.1f} s back"

        words = f"{self.speed:g}x speed"
        if readouts.film(self.pen, share, words, where, not self.paused, tell):
            self.wanted.append(self.pause)

    def _point_out(self, poses: np.ndarray) -> None:
        """The worst gates, and what the mouse or a click picked out."""
        pen, crashed = self.pen, self.tally.crashed
        chosen = [gate for gate in (self.gate, self.pointed) if gate is not None]
        for gate in chosen[:1]:
            for (north, east, down), gates in self.place.labels.items():
                if gate in gates and (at := self._on_screen(north, -down, east)):
                    rl.draw_ring(at, 15, 17, 0, 360, 40, readouts.WHITE)
                    pen.tag(f"Gate {gate + 1}", at[0] + 26, at[1] + 6)
        for gate in worst_gates(crashed) if self.maps and not chosen else []:
            north, east, down = self.places[gate].tolist()
            if at := self._on_screen(north, -down, east):
                readouts.aim(at)
                share = percent(crashed[gate] / crashed.sum())
                pen.tag(f"Gate {gate + 1}, {share} of crashes", at[0] + 30, at[1] - 14)
        if self.drone is not None:
            north, east, down = poses[self.drone, 0, :3].tolist()
            if at := self._on_screen(north, -down, east):
                rl.draw_ring(at, 15, 17, 0, 360, 40, readouts.WHITE)
                pen.tag(f"Drone {self.drone + 1:,}", at[0] + 26, at[1] + 6)
        held = rl.is_mouse_button_down(rl.MouseButton.MOUSE_BUTTON_LEFT)
        if not held and (found := self._found()) and found.words:
            if found.ringed:
                rl.draw_ring(found.spot, 9, 10.5, 0, 360, 30, readouts.WHITE)
            pen.tag(found.words, found.spot[0] + 20, found.spot[1] - 12, 16)
