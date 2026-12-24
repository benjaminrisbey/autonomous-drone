"""How the solo window follows the thread that flies ahead of it."""

import threading
import time
from collections import deque
from types import SimpleNamespace
from typing import override

import numpy as np
import pytest

from air65.windows.crowd import FASTEST_MPS, Moment
from air65.windows.viewer import CRASHED, RACE, STATE, Flight, Picture, Setup, Want

solo = pytest.importorskip(
    "air65.windows.solo", reason="needs the live group", exc_type=ImportError
)

PICTURE_S = 0.02


def picture(time_s: float = 0.0, phase: int = RACE) -> Picture:
    """Of one drone."""
    state = dict.fromkeys(STATE, 0.0) | {"time": time_s, "phase": phase, "speed": 3.2}
    rows = np.array([[1.0, 2.0, -1.0, 1.0, 0.0, 0.0, 0.0]]), np.array([list(state.values())])
    return Picture(*rows, laps=[[]], best=[None], off_cm=None, own_map=[])


def shot(flight: int, number: int):
    """One that can be told from the others: its drone's pose is this number all over."""
    setup = Setup(Want(0, "script", True), [], 0.4, 0.6, PICTURE_S, None)
    moment = Moment(np.full((1, 3, 4), number, dtype=np.float32))
    return solo.Shot(flight, moment, picture(), setup, None)


def test_a_new_start_is_a_new_flight():
    poses = solo.Poses(1)
    flying = poses.moment(picture(1.0, RACE), 0.02).poses[0]
    down = [poses.moment(picture(1.02, CRASHED), 0.02).poses[0] for _ in range(2)]
    again = poses.moment(picture(0.02, RACE), 0.02).poses[0]
    np.testing.assert_allclose(flying[0], [1.0, 2.0, -1.0, 3.2 / FASTEST_MPS])
    assert [p[2, 3] for p in (flying, *down, again)] == pytest.approx([0.0, 0.02, 0.04, 0.0])
    assert [int(p[0, 3]) for p in (flying, *down, again)] == [0, 0, 0, 1]


def test_a_window_closed_early_waits_for_its_pilot():
    """Getting a pilot ready takes seconds and can't be broken off. A program that ended in the
    meantime crashed, so the end of the pilots waits for it. Nothing is flown after that."""
    ready = threading.Event()

    class Grounded(Flight):
        """It can't fly, and isn't asked to."""

        def __init__(self):
            pass

    def make() -> Flight:
        while not pilots.stopped:  # the window is closed while the pilot is being got ready
            time.sleep(0.001)
        time.sleep(0.05)  # which takes a while longer
        ready.set()
        return Grounded()

    pilots = solo.Pilots(make)
    with pilots:
        pass
    assert ready.is_set()
    assert not pilots.is_alive()
    assert not pilots.failed


def test_a_pilot_that_cannot_be_got_ready_is_not_passed_over(monkeypatch):
    """The window then says that the simulator stopped, and Python says why in the terminal."""
    told = []
    monkeypatch.setattr(threading, "excepthook", told.append)

    def make() -> Flight:
        raise RuntimeError("no such pilot")

    pilots = solo.Pilots(make)
    with pilots:
        pass
    assert pilots.failed
    assert [(one.exc_type, str(one.exc_value)) for one in told] == [(RuntimeError, "no such pilot")]


class Window(solo.Solo):
    """Without a window: it only notes what it would show."""

    def __init__(self):
        self.pilots = SimpleNamespace(shots=deque())
        self.shot, self.share, self.paused = None, 0.0, False
        self.now_s = self.slow_s = 0.0
        self.begun, self.shown = [], []

    @override
    def _begin(self, shot) -> None:
        self.begun.append(shot.flight)
        self.share = 0.0
        self._pass(shot)

    @override
    def _pass(self, shot) -> None:
        self.shot = shot
        self.shown.append((shot.flight, int(shot.moment.poses[0, 0, 0])))


@pytest.fixture
def window():
    return Window()


def test_nothing_happens_before_the_first_picture(window):
    window.advance(PICTURE_S)
    assert window.shot is None and not window.shown


def test_pictures_are_shown_in_order_and_on_time(window):
    window.pilots.shots.extend(shot(0, i) for i in range(6))
    for _ in range(4):
        window.advance(PICTURE_S)
    assert window.begun == [0]
    assert window.shown == [(0, 0), (0, 1), (0, 2), (0, 3)]


def test_a_change_skips_what_was_flown_ahead(window):
    window.pilots.shots.extend(shot(0, i) for i in range(6))
    window.advance(PICTURE_S)
    window.pilots.shots.extend((shot(1, 0), shot(1, 1)))
    window.advance(PICTURE_S)
    assert window.begun == [0, 1]
    assert window.shown == [(0, 0), (1, 0)]


def test_a_change_there_and_back_starts_afresh(window):
    """The pilot is the same as before, but the drones have started again."""
    window.pilots.shots.extend(shot(0, i) for i in range(3))
    window.advance(PICTURE_S)
    window.pilots.shots.extend((shot(1, 0), shot(2, 0)))
    window.advance(PICTURE_S)
    assert window.shown == [(0, 0), (2, 0)]


def test_a_change_shows_even_when_paused(window):
    window.pilots.shots.extend(shot(0, i) for i in range(3))
    window.advance(PICTURE_S)
    window.paused = True
    window.advance(PICTURE_S)
    window.pilots.shots.append(shot(1, 0))
    window.advance(PICTURE_S)
    assert window.shown == [(0, 0), (1, 0)]
