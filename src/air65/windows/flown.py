"""Look at a flight again, beside another one, in a window drawn with Raylib.

    uv run --group live air65 flown                    the newest real flight in logs/
    uv run --group live air65 flown logs/real.jsonl logs/simulated.jsonl

It is meant for a real flight beside a simulated one round the same gates, but takes any flight
logs. Both start their clocks at the first gate. The look is that of live.py.
"""

import argparse
import math
from pathlib import Path
from typing import override

import numpy as np
import pyray as rl
import torch

from air65.records import debrief
from air65.records.flightlog import read
from air65.records.pair import Pair, Side, alike, newest
from air65.tracks.circuit import load, names
from air65.vision.camera import HEIGHT, WIDTH

from . import insight
from .crowd import FASTEST_MPS
from .glow import Glow, Lines, gate_lines, pipe_lines, route_lines
from .insight import AXIS, COLUMN, FASTEST, MARGIN
from .panels import BAD, FAINT, GOOD, HALL, INK, LINE, QUIET, SLOW
from .swarm import MAGENTA, PIPE_WHITE, Swarm
from .window import BEHIND_S, HINT_S, Scene, open_window

LOGS = Path("logs")
COLOURS = (GOOD, FASTEST)  # of the first flight and the second
LIGHTS = (MAGENTA, (0.1, 0.62, 1.0))
SPEEDS = (0.1, 0.25, 0.5, 1.0, 2.0)
TRAIL_S, STEP_S, SKIP_S = 0.9, 0.01, 0.5
MOST_LINES = 8192  # of a whole flight
SMALL = 2.5  # drones are drawn this much bigger than they are, or they could hardly be seen
TOLD_S = 1.5  # how long an event is written there

# What to compare: the names here, and those in debrief.py.
ROWS = (
    ("Ended", "Ended"),
    ("Laps", "Laps"),
    ("Typical lap, s", "Typical lap, s"),
    ("Top speed, m/s", "Top speed, m/s"),
    ("Battery at the end, V", "Battery at the end, V"),
    ("Pictures a second", "Pictures a second"),
    ("Times the video was lost", "Times the video was lost"),
    ("Corners seen in a picture", "Corners in a picture"),
    ("Of those, fit the track, %", "Of those, fit its map, %"),
    ("Delay until it obeys, ms", "Delay, camera to drone obeying, ms"),
    ("Stronger than usual, %", "Stronger than a typical Air65, %"),
    ("Off from the simulator, cm", "Simulator after 0.3 s, off by, cm"),
)


def cell(value: float | str) -> str:
    if isinstance(value, str):
        return value.split(":")[0].removeprefix("hit ")
    if isinstance(value, float) and math.isnan(value):
        return "-"
    return str(value) if isinstance(value, int) else f"{value:.{0 if abs(value) >= 100 else 1}f}"


def built_from_pipes(gates: list[list[float]]) -> np.ndarray | None:
    """The pipes of the real track that has these gates, for Lines."""
    for name in names():
        circuit = load([name])
        count = int(circuit.gates[0])
        if alike(gates, circuit.middle[0, :count].tolist()):
            return pipe_lines(circuit.pipes[0].numpy(), circuit.joints[0].numpy())
    return None


class Flown(Scene):
    """The window."""

    def __init__(self, pair: Pair) -> None:
        super().__init__()
        self.pair, self.sides = pair, pair.sides
        self.numbers = [debrief.numbers(side.flight) for side in self.sides]
        self.lost, self.apart_m = pair.lost(), pair.apart_m()
        self.at, self.speed, self.paused, self.winding = pair.begin, 1.0, False, False
        self.followed = 0
        self.hint_s = 3 * HINT_S
        self.glow, self.swarm = Glow(), Swarm(len(self.sides), 2)
        self.routes, self.trails = ([Lines(MOST_LINES) for _ in self.sides] for _ in range(2))
        for side, lines in zip(self.sides, self.routes, strict=True):
            places = side.place[:: len(side.place) // MOST_LINES + 1]
            lines.place(route_lines(places, np.full(len(places), 0.16)))
        self.gates, self.piped = Lines(), False
        self._put_up_gates()
        spots = np.concatenate([side.place for side in self.sides])
        gates = np.array([g[:3] for g in self.sides[0].gates]).reshape(-1, 3)
        self.eye.look_at(np.concatenate((spots, gates)))
        self.top_mps = max(float(side.speed.max()) for side in self.sides)

    def _put_up_gates(self) -> None:
        first, room = self.sides[0], self.sides[0].flight.start["room"]
        pipes = built_from_pipes(first.gates)
        self.piped = pipes is not None
        if pipes is not None:
            self.gates.place(pipes)
            return
        gates = [(g[:3], g[3]) for g in first.gates]
        self.gates.place(gate_lines(gates, room["gate_opening_m"], room["gate_board_m"]))

    @property
    def side(self) -> Side:
        """The followed one."""
        return self.sides[self.followed]

    # What the keys and the mouse do.

    def go_to(self, t: float) -> None:
        self.at = min(max(t, self.pair.begin), self.pair.end)

    def step(self, seconds: float) -> None:
        self.paused = True
        self.go_to(self.at + seconds)

    def pause(self) -> None:
        if self.at >= self.pair.end:
            self.paused = False
            self.go_to(self.pair.begin)
        else:
            self.paused = not self.paused

    def follow(self, side: int) -> None:
        self.followed = side % len(self.sides)

    def change_speed(self, step: int) -> None:
        place = SPEEDS.index(self.speed) + step
        self.speed = SPEEDS[min(max(place, 0), len(SPEEDS) - 1)]

    def next_event(self, way: int) -> None:
        """Goes to the event after or before this moment, and a little ahead of it."""
        ahead = 0.4
        times = [t - self.side.zero - ahead for t, _ in self.side.events]
        there = [t for t in times if way * (t - self.at) > 0.05]
        if there:
            self.go_to(min(there) if way > 0 else max(there))

    def handle_keys(self, dt: float) -> None:
        key, pressed = rl.KeyboardKey, rl.is_key_pressed
        for name, action in (
            (key.KEY_SPACE, self.pause),
            (key.KEY_N, lambda: self.follow(self.followed + 1)),
            (key.KEY_C, self.eye.next),
            (key.KEY_EQUAL, lambda: self.change_speed(1)),
            (key.KEY_KP_ADD, lambda: self.change_speed(1)),
            (key.KEY_MINUS, lambda: self.change_speed(-1)),
            (key.KEY_KP_SUBTRACT, lambda: self.change_speed(-1)),
            (key.KEY_HOME, lambda: self.go_to(self.pair.begin)),
            (key.KEY_END, lambda: self.go_to(self.pair.end)),
            (key.KEY_H, self.hide_panels),
            (key.KEY_F11, rl.toggle_borderless_windowed),
        ):
            if pressed(name):
                action()
        for name, action in (  # these go on while they are held
            (key.KEY_LEFT, lambda: self.go_to(self.at - SKIP_S)),
            (key.KEY_RIGHT, lambda: self.go_to(self.at + SKIP_S)),
            (key.KEY_COMMA, lambda: self.step(-STEP_S)),
            (key.KEY_PERIOD, lambda: self.step(STEP_S)),
            (key.KEY_LEFT_BRACKET, lambda: self.next_event(-1)),
            (key.KEY_RIGHT_BRACKET, lambda: self.next_event(1)),
        ):
            if pressed(name) or rl.is_key_pressed_repeat(name):
                action()
        self.walk(dt)

    def handle_mouse(self) -> None:
        ui, (left, _, wide, _) = self.panels, insight.film_area(self.panels)
        bottom = ui.height - insight.ROWS - 10
        if self.panelled and ui.clicked(left, bottom, wide, ui.height - bottom):
            self.winding = True
        if self.winding:
            self.go_to(self._time(min(max((ui.mouse.x - left) / wide, 0.0), 1.0)))
            self.winding = rl.is_mouse_button_down(rl.MouseButton.MOUSE_BUTTON_LEFT)
            return
        self.eye.handle_mouse(on_panel=not ui.over(*self._stage_area()))

    def advance(self, dt: float) -> None:
        if not self.paused and not self.winding:
            self.go_to(self.at + dt * self.speed)
            self.paused = self.at >= self.pair.end

    # Drawing.

    @override
    def _stage_area(self) -> tuple[float, float, float, float]:
        if not self.panelled:
            return super()._stage_area()
        return insight.stage_area(self.panels)

    def _time(self, share: float) -> float:
        return self.pair.begin + share * (self.pair.end - self.pair.begin)

    def _across(self, t: float) -> float:
        """Where this time is on the film, and in the charts above it."""
        left, _, wide, _ = insight.film_area(self.panels)
        return left + wide * (t - self.pair.begin) / max(self.pair.end - self.pair.begin, 1e-6)

    def _place_drones(self) -> None:
        poses = np.zeros((len(self.sides), 3, 4), dtype=np.float32)
        for i, side in enumerate(self.sides):
            poses[i, 0, :3], poses[i, 1] = side.at(self.at)
            poses[i, 0, 3] = min(side.speed[side.frame(self.at)] / FASTEST_MPS, 0.99)
            poses[i, 2, 3] = side.ends_badly and self.at >= side.end
            first, last = side.frame(self.at - TRAIL_S), side.frame(self.at)
            places = np.concatenate((side.place[first : last + 1], poses[i, :1, :3]))
            self.trails[i].place(route_lines(places, np.linspace(0.0, 2.6, len(places))))
        self.swarm.place(poses)

    def draw(self, dt: float) -> None:
        self._place_drones()
        close = self.eye.way == "behind"
        now, _ = self.side.at(self.at)
        was, _ = self.side.at(self.at - BEHIND_S)
        self.camera = self.eye.camera(now, was, dt, self.camera)
        self.glow.begin()
        rl.begin_mode_3d(self.camera)
        self._aim()
        self.swarm.draw_bodies(size=1.0 if close else SMALL)
        self.gates.draw(PIPE_WHITE)
        for lines in (self.routes, self.trails):
            for one, light in zip(lines, LIGHTS, strict=False):
                one.draw(light, joined=True)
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
        if not close:
            self._labels()
        if self.panelled:
            self._table()
            self._eyes()
            self._charts()
            self._film()
        self.panels.end()
        rl.end_drawing()

    def _captions(self) -> None:
        ui, first = self.panels, self.sides[0]
        ui.words("FLIGHT LOG", MARGIN, 62, 20, QUIET, gap=2.6)
        ui.words(f"{first.name} flight", MARGIN - 2, 132, 48, INK)
        written = first.written
        below = f"{written.day} {written:%B, %H:%M}, flown by {first.flight.start.get('policy')}"
        if len(self.sides) > 1:
            below += f", beside a {self.sides[1].name.lower()} one"
        ui.words(below, MARGIN, 160, 19, FAINT)

    def _notice(self, dt: float) -> None:
        """What has just happened, or else the keys."""
        ui, right, y = self.panels, self.panels.width - MARGIN, 62
        moved = rl.get_mouse_delta()
        self.hint_s = HINT_S if moved.x or moved.y else self.hint_s - dt
        event = self.side.happened(self.at - TOLD_S, self.at)
        if event:
            words = f"{self.pair.names[self.followed]}: {debrief.describe(event)}"
            ui.words(words, right, y, 20, SLOW, 1.0)
        elif not self.pair.same_gates:
            ui.words("These two flew on different tracks", right, y, 20, SLOW, 1.0)
        elif self.hint_s > 0:
            keys = (
                "Space  pause    Left, Right  wind    [ ]  events    N  drone    C  view    H  hide"
            )
            ui.words(keys, right, y, 18, (*FAINT[:3], round(170 * min(self.hint_s, 1.0))), 1.0)

    def _labels(self) -> None:
        ui, above = self.panels, self.sides[0].flight.start["room"]["gate_board_m"] / 2 + 0.2
        labels: dict[tuple[float, ...], list[str]] = {}
        for i, (north, east, down, _) in enumerate(self.sides[0].gates, 1):
            spot = (north, east, down - (0.0 if self.piped else above))
            labels.setdefault(tuple(round(v, 2) for v in spot), []).append(str(i))
        for (north, east, down), numbers in labels.items():
            if at := self._on_screen(north, -down, east):
                ui.note(", ".join(numbers), at[0], at[1] + 7, 20, QUIET, 0.5)
        for i, side in enumerate(self.sides):
            place, _ = side.at(self.at)
            if at := self._on_screen(place[0], -place[2], place[1]):
                rl.draw_ring(at, 15, 16.4, 0, 360, 40, COLOURS[i])
                side_of = 1 - 2 * i  # one name to the right of its drone, the other to the left
                x = at[0] + 25 * side_of
                ui.note(self.pair.names[i], x, at[1] + 6, 18, COLOURS[i], float(i))

    def _table(self) -> None:
        """The two flights in numbers. Clicking a name follows that drone."""
        ui, right = self.panels, self.panels.width - MARGIN
        left, y = right - COLUMN, 128
        columns = (right - 92, right) if len(self.sides) > 1 else (right,)
        for i, x in enumerate(columns):
            ui.words(self.pair.names[i], x, y, 21, COLOURS[i], 1.0)
            if ui.clicked(x - 86, y - 22, 90, 30):
                self.follow(i)
        for name, key in ROWS:
            y += 26
            ui.words(name, left, y, 18, FAINT)
            for x, numbers in zip(columns, self.numbers, strict=True):
                bad = key == "Ended" and self.sides[columns.index(x)].ends_badly
                ui.words(cell(numbers[key]), x, y, 18, BAD if bad else INK, 1.0)
        if len(self.sides) > 1:
            y += 26
            ui.words("Between their routes, cm", left, y, 18, FAINT)
            ui.words(cell(100 * self.apart_m), right, y, 18, INK, 1.0)

    def _eyes(self) -> None:
        """What the detector found in the followed drone's last picture, its sticks, and how it
        is doing."""
        ui, side, name = self.panels, self.side, self.pair.names[self.followed]
        right, wide, high = ui.width - MARGIN, 212, 212 * HEIGHT / WIDTH
        left, top = right - COLUMN, 534
        ui.fill(left, top - 34, COLUMN, 1, LINE)
        ui.words(f"What it sees: {name.lower()}", left, top - 9, 18, COLOURS[self.followed])
        ui.fill(left, top, wide, high, (22, 22, 25, 255))
        picture = side.picture(self.at)
        late_s = self.at + side.zero - picture["t"] if picture else math.inf
        if late_s > 0.1:
            ui.words("no video", left + wide / 2, top + high / 2 + 6, 18, SLOW, 0.5)
        for x, y, *_ in picture["corners"] if picture and late_s <= 0.1 else []:
            at = left + (x + 0.5) * wide / WIDTH, top + (y + 0.5) * wide / WIDTH
            if left < at[0] < left + wide and top < at[1] < top + high:
                rl.draw_ring(at, 2.6, 4.2, 0, 360, 16, COLOURS[self.followed])

        i = side.frame(self.at)
        frame, x = side.frames[i], left + wide + 18
        y = top + 11
        for words, value in (
            ("Speed", f"{side.speed[i]:.1f} m/s"),
            ("Height", f"{max(-side.place[i][2], 0.0):.2f} m"),
            ("Battery", f"{frame['volts']:.2f} V"),
            ("Unsure by", f"{100 * frame['doubt']:.0f} cm"),
        ):
            ui.words(words, x, y, 17, FAINT)
            ui.words(value, right, y, 17, INK, 1.0)
            y += 22
        self._sticks(x, top + high - 66, right - x, 66, side.sticks[i])

    def _sticks(self, x: float, y: float, wide: float, size: float, sticks: np.ndarray) -> None:
        """As on a radio: throttle and yaw on the left, pitch and roll on the right."""
        ui, (roll, pitch, yaw, throttle) = self.panels, sticks
        for left, across, up in (
            (x, yaw, 2 * throttle - 1),
            (x + wide - size, roll, -pitch),  # nose down is stick forward
        ):
            ui.fill(left, y, size, size, (22, 22, 25, 255))
            ui.fill(left + size / 2, y, 1, size, LINE)
            ui.fill(left, y + size / 2, size, 1, LINE)
            at = left + size / 2 * (1 + 0.86 * across), y + size / 2 * (1 - 0.86 * up)
            rl.draw_circle_v(at, 5, COLOURS[self.followed])

    def _charts(self) -> None:
        """Speed, and the time lost at each gate, over the film."""
        ui, height = self.panels, self.panels.height
        left, _, wide, _ = insight.film_area(ui)
        base, tall = height - 126, 58
        ui.words("Speed", MARGIN, base - 26, 18, QUIET)
        ui.words(f"up to {self.top_mps:.0f} m/s", MARGIN, base - 6, 16, FAINT)
        ui.fill(left, base, wide, 1, LINE)
        for side, colour in zip(self.sides, COLOURS, strict=False):
            every = max(len(side.speed) // 700, 1)
            heights = base - tall * side.speed[::every] / max(self.top_mps, 0.1)
            spots = [
                rl.Vector2(self._across(t), y)
                for t, y in zip(side.times[::every], heights, strict=True)
            ]
            rl.draw_line_strip(spots, len(spots), colour)
        if self.lost:
            self._lost_time(left, wide, height - 86)
        now = self._across(self.at)
        ui.fill(now - 0.5, base - tall - 8, 1, height - insight.FILM - base + tall + 8, AXIS)

    def _lost_time(self, left: float, wide: float, middle: float) -> None:
        ui, most = self.panels, max(0.05, *(abs(late) for _, _, late in self.lost))
        ui.words("Seconds lost at each gate", MARGIN, middle - 5, 16, GOOD)
        ui.words("or gained", MARGIN, middle + 14, 16, FASTEST)
        ui.fill(left, middle, wide, 1, LINE)
        bar = min(max(0.5 * wide / len(self.lost), 3), 22)
        for t, gate, late in self.lost:
            x, tall = self._across(t), 24 * abs(late) / most
            top = middle - tall if late > 0 else middle
            ui.fill(x - bar / 2, top, bar, tall, GOOD if late > 0 else FASTEST)
            if ui.over(x - bar / 2 - 2, middle - 26, bar + 4, 52):
                words = f"gate {gate + 1}: {late:+.2f} s"
                ui.note(words, x, middle - 30, 16, INK, 0.5)

    def _film(self) -> None:
        ui, side = self.panels, self.side
        share = (self.at - self.pair.begin) / max(self.pair.end - self.pair.begin, 1e-6)
        words = f"{self.speed:g}x speed"

        def tell(share: float) -> str:
            return f"{self._time(share):.2f} s"

        clicked = insight.film(ui, share, words, tell(share), not self.paused, tell)
        y = ui.height - insight.FILM
        for since, until in side.without_video():
            start = self._across(since)
            ui.fill(start, y - 1.5, max(self._across(until) - start, 2), 3, SLOW)
        if side.ends_badly:
            rl.draw_circle_v((self._across(side.end), y), 4.5, BAD)
        if clicked:
            self.pause()

    def run(self) -> None:
        while not rl.window_should_close():
            dt = min(rl.get_frame_time(), 0.1)
            self.panels.measure()
            self.handle_keys(dt)
            self.handle_mouse()
            self.advance(dt)
            self.draw(dt)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument(
        "logs", type=Path, nargs="*", help="one or two; else the newest in --folder"
    )
    parser.add_argument("--folder", type=Path, default=LOGS)
    args = parser.parse_args()
    if len(args.logs) > 2:
        parser.error("it shows two flights at most")
    torch.set_num_threads(4)
    try:
        pair = Pair([read(path) for path in args.logs or newest(args.folder)])
    except (OSError, ValueError) as error:
        parser.exit(1, f"{error}\n")
    open_window("Flight log")
    Flown(pair).run()
    rl.close_window()


if __name__ == "__main__":
    main()
