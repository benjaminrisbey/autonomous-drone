"""When pictures were filmed, by when they came."""

import io
import queue

import numpy as np
import pytest

from air65.hardware.receiver import PICTURE_BYTES, Beat, Picture, Receiver, Source


class Played(Receiver):
    """Frames that come at moments of our choosing, without ffmpeg."""

    def __init__(self, source: Source, arrivals: np.ndarray) -> None:
        in_frame = 2 if source.fields else 1
        self.source, self._clock = source, iter(arrivals.tolist()).__next__
        self._waiting = queue.Queue()  # that never fills up
        self.count = self.missed = 0
        self._pixels = io.BytesIO(bytes(len(arrivals) * in_frame * PICTURE_BYTES))
        self._receive()

    def off_ms(self, filmed: np.ndarray) -> np.ndarray:
        """How much newer than they are the pictures are said to be."""
        pictures: list[Picture] = self.new()
        times = np.array([picture.taken for picture in pictures])
        assert (np.diff(times) >= 0).all()
        return 1000 * (times - filmed)


LATE_S = 0.03
WHOLE = Source("", frames_hz=60.0, fields="", late_s=LATE_S)
WOVEN = Source("", frames_hz=30.0, fields="bff", late_s=LATE_S)


def held_up(filmed: np.ndarray, number: int, seconds: float) -> np.ndarray:
    """When the frames come if this one is held up, and those behind it have to wait for it."""
    arrivals = filmed + LATE_S
    return np.maximum(arrivals, np.where(filmed < filmed[number], 0.0, arrivals[number] + seconds))


@pytest.mark.parametrize("source", [WHOLE, WOVEN])
@pytest.mark.parametrize("seconds", [0.03, 0.12, 0.25])
def test_pictures_that_were_held_up_are_as_old_as_they_are(source, seconds):
    frames = np.arange(60) / source.frames_hz
    filmed = frames
    if source.fields:  # the older field of each frame was filmed half a frame before the other
        filmed = np.stack((frames - 1 / source.pictures_hz, frames), -1).reshape(-1)
    played = Played(source, held_up(frames, 30, seconds))
    assert abs(played.off_ms(filmed)).max() < 2


def test_a_frame_that_comes_late_now_and_then_is_never_dated_before_it_was_filmed():
    filmed = np.arange(600) / 60
    jitter = np.random.default_rng(0).exponential(0.004, len(filmed))
    arrivals = np.maximum.accumulate(filmed + LATE_S + jitter)
    off = Played(WHOLE, arrivals).off_ms(filmed)
    assert off.min() > -1e-6
    assert (off <= 1000 * (arrivals - LATE_S - filmed) + 1e-6).all()


def test_after_lost_frames_only_the_first_is_dated_wrong():
    number = np.array([k for k in range(60) if not 30 <= k < 35])
    off = Played(WHOLE, number / 60 + LATE_S).off_ms(number / 60)
    assert off[30] == pytest.approx(-5000 / 60)  # as if it had waited, so the pilot leaves it out
    assert abs(np.delete(off, 30)).max() < 1e-6


@pytest.mark.parametrize("hz", [30.0, 45.0, 59.9])
def test_a_source_with_fewer_frames_than_it_says_doesnt_drift(hz):
    filmed = np.arange(300) / hz
    assert abs(Played(WHOLE, filmed + LATE_S).off_ms(filmed)).max() < 1e-6


def test_frames_that_always_come_in_twos_dont_drift():
    beat, real_s = Beat(1 / 60, LATE_S), 1.001 / 60  # it is a little slower than it says
    off = [
        beat.filmed_at((k // 2 * 2 + 1) * real_s + LATE_S)
        - k * real_s  # a pair comes with its last
        for k in range(20_000)
    ]
    assert min(off) > -0.002
    assert max(off) < real_s + 1e-6
    assert np.mean(np.array(off[2:]) > 0.002) < 0.02
