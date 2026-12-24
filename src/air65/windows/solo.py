"""Watch a few drones race by camera, live, in a window drawn with Raylib.

    uv run --group live air65 solo

It shows the first drone's video and the map it makes, and every drone's laps. The look is that of
live.py.
"""

import argparse
import threading
import time
from collections import deque
from collections.abc import Callable
from dataclasses import dataclass
from typing import Self, override

import numpy as np
import pyray as rl
import torch

from air65.paths import DETECTOR
from air65.tracks.course import Room
from air65.vision.camera import HEIGHT, WIDTH

from .crowd import FASTEST_MPS, Moment
from .feed import Feed, Video
from .glow import Glow, Lines, gate_lines
from .panels import BAD, FAINT, GOOD, HALL, INK, QUIET, SLOW
from .swarm import MAGENTA, Swarm
from .viewer import (
    BY_CAMERA,
    CRASHED,
    LANDED,
    PHASES,
    POLICIES,
    SPEEDS,
    Flight,
    Picture,
    Setup,
    Want,
    add_options,
    can_fly,
    flight_from,
)
from .window import BEHIND_S, HINT_S, NUMBERS_EVERY_S, Scene, open_window

AHEAD = 10  # pictures flown before they are shown, so that a busy graphics card is not noticed
VIDEO_EVERY, VIDEO_SELDOM = 2, 50  # pictures: 25 a second, or one if the graphics card is busy
VIDEO_S = 0.003  # that the video may take of each picture's 20 ms
ROUTE_S = 1.2
FOUND = (0.55, 0.8, 1.0)  # the light of the gates on the drone's own map
PILOTS = {
    "finding": "By camera, finds the gates itself",
    "seeing": "By camera, told where the gates are",
    "real": "Told where it is",
    "first": "The first policy",
    "script": "A script, not a policy",
}
EXACTLY = "No delays, errors or differences"
DOING = dict(
    zip(
        PHASES,
        ("Looking round", "Slow first lap", "Racing", "Landing", "Landed", "Crashed"),
        strict=True,
    )
)


@dataclass(frozen=True)
class Shot:
    """One moment of the flight, with all that is shown about it."""

    flight: int  # another one for each choice of track, pilot and conditions
    moment: Moment
    picture: Picture
    setup: Setup
    video: Video | None  # the first drone's


class Poses:
    """Turns a Flight's pictures into Moments: numbers the flights, and notes who is down."""

    def __init__(self, drones: int) -> None:
        self.flights, self.times, self.down_s = np.zeros((3, drones), dtype=np.float32)

    def moment(self, picture: Picture, dt: float) -> Moment:
        times, down = picture.column("time"), picture.column("phase") == CRASHED
        self.flights = (self.flights + (times < self.times)) % 1024
        self.times = times
        self.down_s = np.where(down, self.down_s + dt, 0.0)
        poses = np.zeros((len(times), 3, 4), dtype=np.float32)
        poses[:, 0, :3], poses[:, 1] = picture.poses[:, :3], picture.poses[:, 3:]
        speed = picture.column("speed") / FASTEST_MPS
        poses[:, 0, 3] = self.flights + speed.clip(0.0, 0.99)
        poses[:, 2, 3] = self.down_s
        return Moment(poses)


class Pilots(threading.Thread):
    """Flies a little ahead of what is shown. Only this thread asks anything of the simulator. It
    only ever adds to `shots`, and only the window takes from them.

    It flies for as long as a `with` lasts.
    """

    def __init__(self, make: Callable[[], Flight]) -> None:
        super().__init__(daemon=True)
        self.make, self.flight = make, None
        self.shots: deque[Shot] = deque()
        self.changes: deque[Callable[[Flight], None]] = deque()
        self.settling = True  # getting a pilot ready, which takes a while
        self.failed = self.stopped = False

    def __enter__(self) -> Self:
        self.start()
        return self

    def __exit__(self, *_: object) -> None:
        """Waits until it has stopped, however long that takes. Getting a pilot ready takes some
        seconds and can't be broken off, and a program that ended in the meantime crashed."""
        self.stopped = True
        self.join()

    @override
    def run(self) -> None:
        try:
            self._fly()
        except Exception:
            self.failed = True  # the window says so, or its picture would just stand still
            raise  # and Python prints why in the terminal

    def _fly(self) -> None:
        torch.set_grad_enabled(False)
        flight = self.flight = self.make()
        if self.stopped:  # while its pilot was got ready: then there is nothing left to do
            return
        feed = None
        if DETECTOR.exists() and torch.cuda.is_available():
            feed = Feed(DETECTOR)
        poses, wait, number = Poses(flight.drones), 0, 0
        while not self.stopped:
            while self.changes:
                self.changes.popleft()(flight)
            changed = flight.want != flight.now
            if len(self.shots) >= AHEAD and not changed:
                time.sleep(0.002)
                continue
            self.settling = self.settling or changed
            flight.advance()
            video, wait = None, wait - 1
            if feed and wait <= 0:
                began = time.perf_counter()
                video = self._look(flight, feed)
                # A busy graphics card must not hold up the flight for the sake of the video.
                wait = round((time.perf_counter() - began) / VIDEO_S)
                wait = min(max(wait, VIDEO_EVERY), VIDEO_SELDOM)
            picture = flight.picture()
            if changed:
                poses, number = Poses(flight.drones), number + 1
            moment = poses.moment(picture, flight.picture_s)
            self.shots.append(Shot(number, moment, picture, flight.setup(), video))
            self.settling = False

    @staticmethod
    def _look(flight: Flight, feed: Feed) -> Video:
        seeing = flight.seeing
        if seeing and (latest := seeing.sight.eyes.latest):  # the very picture it is flying on
            return Video.of(*latest)
        return feed.picture(flight.race, flight.track)


class Solo(Scene):
    """The window."""

    def __init__(self, pilots: Pilots, room: Room, drones: int) -> None:
        super().__init__()
        self.pilots, self.room, self.drones = pilots, room, drones
        self.shot: Shot | None = None  # what is shown is `share` of the way from here to the next
        self.share, self.paused, self.followed = 0.0, False, 0
        self.now_s, self.numbers_s = 0.0, 0.0
        self.numbers: dict[str, float] = {}
        self.slow_s = 0.0  # how long the simulator has been too slow
        self.glow, self.gates, self.map = Glow(), Lines(), Lines()
        self._swarm: Swarm | None = None
        self.trail: deque[np.ndarray] = deque()
        self.hint_s = 3 * HINT_S
        blank = rl.gen_image_color(WIDTH, HEIGHT, rl.BLACK)
        self.video = rl.load_texture_from_image(blank)
        rl.unload_image(blank)
        rl.set_texture_filter(self.video, rl.TextureFilter.TEXTURE_FILTER_BILINEAR)
        self.corners: list[list[float]] | None = None

    @property
    def swarm(self) -> Swarm:
        """The drones, as the graphics card draws them. The first shot makes it: only that says how
        many pictures a route is long."""
        if self._swarm is None:
            raise ValueError("no flight is shown yet: _begin() comes first")
        return self._swarm

    # What the keys do.

    def _want(self, change: Callable[[Want], Want]) -> None:
        def ask(flight: Flight) -> None:
            flight.want = change(flight.want)

        self.pilots.changes.append(ask)

    def change_track(self) -> None:
        def ask(flight: Flight) -> None:
            following = (flight.want.track + 1) % len(flight.tracks)
            flight.want = flight.want._replace(track=following)

        self.pilots.changes.append(ask)

    def change_pilot(self) -> None:
        ways = [who for who in PILOTS if who == "script" or (who in POLICIES and can_fly(who))]
        self._want(
            lambda want: want._replace(who=ways[(ways.index(want.who) + 1) % len(ways)]),
        )

    def change_conditions(self) -> None:
        self._want(lambda want: want._replace(real=not want.real))

    def change_pace(self, step: float) -> None:
        def ask(flight: Flight) -> None:
            flight.speed = min(max(flight.speed + step, SPEEDS[0]), SPEEDS[1])

        self.pilots.changes.append(ask)

    def follow(self, drone: int) -> None:
        self.followed, self.numbers_s = drone % self.drones, 0.0

    def handle_keys(self) -> None:
        key = rl.KeyboardKey
        for name, action in (
            (key.KEY_SPACE, self.pause),
            (key.KEY_C, self.eye.next),
            (key.KEY_N, lambda: self.follow(self.followed + 1)),
            (key.KEY_T, self.change_track),
            (key.KEY_P, self.change_pilot),
            (key.KEY_R, self.change_conditions),
            (key.KEY_EQUAL, lambda: self.change_pace(0.5)),
            (key.KEY_MINUS, lambda: self.change_pace(-0.5)),
            (key.KEY_H, self.hide_panels),
            (key.KEY_F11, rl.toggle_borderless_windowed),
        ):
            if rl.is_key_pressed(name):
                action()

    def pause(self) -> None:
        self.paused = not self.paused

    # Flying on.

    def advance(self, dt: float) -> None:
        shots = self.pilots.shots
        if shots and (self.shot is None or shots[-1].flight != self.shot.flight):
            newest = shots[-1].flight
            while shots[0].flight != newest:  # flown ahead before the change, and not wanted now
                shots.popleft()
            self._begin(shots.popleft())
            return
        if self.paused or self.shot is None:
            return
        picture_s = self.shot.setup.picture_s
        self.share += dt / picture_s
        while self.share >= 1.0 and len(shots) > 1 and shots[0].flight == self.shot.flight:
            self.share -= 1.0
            self.now_s += picture_s
            self._pass(shots.popleft())
        self.slow_s = self.slow_s + dt if self.share > 1.0 else max(self.slow_s - dt / 4, 0.0)
        self.share = min(self.share, 1.0)

    def _begin(self, shot: Shot) -> None:
        """Another track or pilot."""
        picture_s = shot.setup.picture_s
        self._swarm = self._swarm or Swarm(self.drones, round(ROUTE_S / picture_s) + 2)
        self.swarm.forget()
        self.eye.look_at(np.array([middle for middle, _ in shot.setup.gates]))
        self.trail = deque(maxlen=round(BEHIND_S / picture_s))
        self.share, self.corners = 0.0, None
        self._pass(shot)

    def _pass(self, shot: Shot) -> None:
        self.shot = shot
        self.swarm.pass_moment(shot.moment, self.now_s)
        self.trail.append(shot.moment.poses[:, 0, :3])
        setup = shot.setup
        due = int(shot.picture.of(self.followed)["next"])
        parts = [
            gate_lines([gate], setup.opening_m, setup.board_m) * (1, 1, 1, 2.2 if i == due else 0.8)
            for i, gate in enumerate(setup.gates)
        ]
        self.gates.place(np.concatenate(parts))
        # Only the hole, and a little smaller, or it can't be told from the gate itself.
        size = 0.8 * setup.opening_m
        self.map.place(gate_lines(shot.picture.own_map, size, size))
        if shot.video:
            pixels = rl.ffi.from_buffer(shot.video.pixels)
            rl.update_texture(self.video, rl.ffi.cast("void *", pixels))
            self.corners = shot.video.corners

    # Drawing.

    @override
    def _stage_area(self) -> tuple[float, float, float, float]:
        if self.panelled and self.eye.way != "behind":  # between the numbers and the laps
            return 300, 50, self.panels.width - 760, self.panels.height - 250
        return super()._stage_area()

    def draw(self, dt: float) -> None:
        shot = self.shot
        if shot is None:
            self._wait()
            return
        shots = self.pilots.shots
        poses = shot.moment.poses
        if shots and shots[0].flight == shot.flight:
            poses = shot.moment.towards(shots[0].moment, self.share)
        self.swarm.place(poses)
        now, was = poses[self.followed, 0, :3], self.trail[0][self.followed]
        self.camera = self.eye.camera(now, was, dt, self.camera)
        self.glow.begin()
        rl.begin_mode_3d(self.camera)
        self._aim()
        shown = round(ROUTE_S / shot.setup.picture_s)
        self.swarm.draw(self.now_s, shown, 0.8, 1.5, self.followed, bodies=True)
        self.gates.draw(MAGENTA)
        self.map.draw(FOUND)
        rl.end_mode_3d()
        self.glow.end()
        rl.begin_drawing()
        rl.clear_background(HALL)
        self.glow.show()
        self.panels.begin()
        self._read_numbers(shot.picture, dt)
        self._labels(shot.setup, now)
        self._captions(shot, dt)
        if self.panelled:
            self._details(shot.picture)
            self._laps(shot.picture)
        self._eyes()
        self.panels.end()
        rl.end_drawing()

    def _wait(self) -> None:
        rl.begin_drawing()
        rl.clear_background(HALL)
        self.panels.begin()
        self.panels.words("SIMULATION", 80, 100, 21, QUIET, gap=2.6)
        words = "The simulator stopped. The terminal says why." if self.pilots.failed else ""
        words = words or "Getting the pilot ready. This can take a minute."
        self.panels.words(words, 80, self.panels.height - 64, 36, QUIET)
        self.panels.end()
        rl.end_drawing()

    def _read_numbers(self, picture: Picture, dt: float) -> None:
        self.numbers_s -= dt
        if self.numbers_s <= 0 or not self.numbers:
            self.numbers_s = NUMBERS_EVERY_S
            self.numbers = picture.of(self.followed)

    def _labels(self, setup: Setup, now: np.ndarray) -> None:
        if self.eye.way == "behind":
            return
        for number, ((north, east, down), _) in enumerate(setup.gates, 1):
            if at := self._on_screen(north, -down + setup.board_m / 2 + 0.12, east):
                self.panels.words(str(number), at[0], at[1], 24, QUIET, 0.5)
        if at := self._on_screen(now[0], -now[2], now[1]):
            rl.draw_ring(at, 17, 18.2, 0, 360, 48, INK)

    def _captions(self, shot: Shot, dt: float) -> None:
        ui, now = self.panels, self.numbers
        left, base = 80, ui.height - 64
        ui.words("SIMULATION", left, 100, 21, QUIET, gap=2.6)
        _, who, real = shot.setup.now
        ui.words(PILOTS[who], left, 132, 22, FAINT)
        if not real:
            words = "No delays, and all drones alike" if who in BY_CAMERA else EXACTLY
            ui.words(words, left, 160, 22, FAINT)
        laps, best = shot.picture.laps[self.followed], shot.picture.best[self.followed]
        if laps:
            x = left + ui.words(f"{laps[-1]:.2f} s", left - 3, base - 38, 80, INK) + 16
            ui.words("last lap", x, base - 38, 36, QUIET)
        else:
            ui.words(DOING[PHASES[int(now["phase"])]], left - 3, base - 38, 80, INK)
        words = f"Drone {self.followed + 1}"
        if laps:
            goal = f" of {shot.setup.laps}" if shot.setup.laps else ""
            words += f", {int(now['laps'])}{goal} laps, best {best:.2f} s"
        ui.words(words, left, base, 26, QUIET)

        middle = ui.width / 2
        if self.pilots.failed:
            ui.words("The simulator stopped. The terminal says why.", middle, 100, 26, BAD, 0.5)
        elif self.pilots.settling:
            ui.words("Getting the next pilot ready", middle, 100, 26, INK, 0.5)
        elif self.paused:
            ui.words("Paused", middle, 100, 26, INK, 0.5)
        elif self.slow_s > 1.0:
            words = "Slower than real time: the graphics card is busy"
            ui.words(words, middle, 100, 26, SLOW, 0.5)
        elif self.hint_s > 0:
            shade = round(170 * min(self.hint_s, 1.0))
            keys = (
                "P  pilot",
                "T  track",
                "C  view",
                "N  drone",
                "R  real-life errors",
                "H  numbers",
            )
            ui.words("     ".join(keys), middle, base, 21, (*FAINT[:3], shade), 0.5)
        self.hint_s -= dt
        moved = rl.get_mouse_delta()
        if moved.x or moved.y:
            self.hint_s = HINT_S

    def _details(self, picture: Picture) -> None:
        """The followed drone's numbers, down the left side."""
        ui, now, left = self.panels, self.numbers, 80
        rows = [
            ("Doing", DOING[PHASES[int(now["phase"])]]),
            ("Speed", f"{now['speed']:.1f} m/s"),
            ("Height", f"{max(now['height'], 0.0):.2f} m"),
            ("Flight time", f"{now['time']:.0f} s"),
            ("Battery", f"{100 * now['charge']:.0f} %, {now['volts']:.2f} V"),
        ]
        off_cm = picture.off_cm
        if self.followed == 0 and off_cm is not None:
            rows.append(("Position error", f"{off_cm:.0f} cm"))
        y = 216
        for name, value in rows:
            ui.words(name, left, y, 21, FAINT)
            colour = BAD if value == "Crashed" else INK
            ui.words(value, left + 130, y, 21, colour)
            y += 29
        ui.words("Motors", left, y, 21, FAINT)
        # Seen from above, nose up.
        for name, across, down in (
            ("front left", 0, 0),
            ("front right", 1, 0),
            ("rear left", 0, 1),
            ("rear right", 1, 1),
        ):
            x, top = left + 130 + 62 * across, y - 11 + 20 * down
            ui.fill(x, top, 54, 5, (50, 50, 54, 255))
            ui.fill(x, top, 54 * min(max(now[name], 0.0), 1.0), 5, GOOD)

    def _laps(self, picture: Picture) -> None:
        """Every drone's last and best lap, down the right side. Clicking one follows it."""
        ui, right, y = self.panels, self.panels.width - 80, 100
        ui.words("Laps", right - 292, y, 21, QUIET)
        for x, name in ((right - 152, "done"), (right - 76, "last"), (right, "best")):
            ui.words(name, x, y, 19, FAINT, 1.0)
        high = min(26.0, (ui.height - 500) / self.drones)
        bests = [best for best in picture.best if best]
        for drone in range(self.drones):
            y += high
            state = picture.of(drone)
            laps, best = picture.laps[drone], picture.best[drone]
            colour = INK if drone == self.followed else FAINT
            ui.words(f"Drone {drone + 1}", right - 292, y, 20, colour)
            phase = int(state["phase"])
            if phase in (CRASHED, LANDED) or not laps:
                shade = BAD if phase == CRASHED else FAINT
                ui.words(DOING[PHASES[phase]], right, y, 20, shade, 1.0)
            else:
                ui.words(str(int(state["laps"])), right - 152, y, 20, colour, 1.0)
                ui.words(f"{laps[-1]:.2f}", right - 76, y, 20, colour, 1.0)
                quickest = best == min(bests)
                ui.words(f"{best:.2f}", right, y, 20, GOOD if quickest else colour, 1.0)
            if ui.clicked(right - 300, y - 0.75 * high, 300, high):
                self.follow(drone)

    def _eyes(self) -> None:
        """The first drone's video, and what the detector finds in it."""
        if self.corners is None:
            return
        ui, wide = self.panels, 372
        high = wide * HEIGHT / WIDTH
        x, y = ui.width - 80 - wide, ui.height - 64 - high
        whole = (0, 0, WIDTH, HEIGHT)
        rl.draw_texture_pro(self.video, whole, (x, y, wide, high), (0, 0), 0.0, rl.WHITE)
        size = wide / WIDTH
        for across, down, _, _ in self.corners:
            at = x + (across + 0.5) * size, y + (down + 0.5) * size
            rl.draw_ring(at, 4.0, 5.6, 0, 360, 20, GOOD)
        ui.words("What drone 1 sees", x, y - 12, 22, QUIET)
        found = len(self.corners)
        words = f"{found} gate corner{'' if found == 1 else 's'} found"
        ui.words(words, x + wide, y - 12, 19, FAINT, 1.0)

    def run(self) -> None:
        while not rl.window_should_close():
            dt = min(rl.get_frame_time(), 0.1)
            self.panels.measure()
            self.handle_keys()
            self.eye.handle_mouse(on_panel=False)
            self.advance(dt)
            self.draw(dt)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    add_options(parser)
    args = parser.parse_args()
    torch.set_num_threads(1)
    torch.set_grad_enabled(False)
    room = Room(*args.room, clearance_m=0.0) if args.room else Room()
    open_window("One drone racing by camera")
    with Pilots(lambda: flight_from(args)) as pilots:
        try:
            Solo(pilots, room, args.drones).run()
        finally:
            rl.close_window()  # at once, though the pilots may take a while to stop


if __name__ == "__main__":
    main()
