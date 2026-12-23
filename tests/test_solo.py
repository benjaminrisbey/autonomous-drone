"""How the solo window follows the thread that flies ahead of it."""

from collections import deque
from types import SimpleNamespace

import pytest

solo = pytest.importorskip("air65.solo", reason="needs the live group", exc_type=ImportError)

PICTURE_S = 0.02


def shot(flight: int, number: int):
    return solo.Shot(flight, number, {}, {"dt": PICTURE_S}, None)  # a number instead of the moment


class Window(solo.Solo):
    """Without a window: it only notes what it would show."""

    def __init__(self):
        self.pilots = SimpleNamespace(shots=deque())
        self.shot, self.share, self.paused = None, 0.0, False
        self.now_s = self.slow_s = 0.0
        self.begun, self.shown = [], []

    def _begin(self, new) -> None:
        self.begun.append(new.flight)
        self.share = 0.0
        self._pass(new)

    def _pass(self, new) -> None:
        self.shot = new
        self.shown.append((new.flight, new.moment))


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
