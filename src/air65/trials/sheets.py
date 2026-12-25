"""The pictures that the network got in a flight, for the page that plays it: many on a sheet, one
row after the other, so that a browser can show any of them at once and in either direction.

Those of a run that `air65 best-run` kept are beside it. Those of a logged flight are in the video
that was saved beside the log, if there is one, and are taken from that once.
"""

import subprocess
import threading
from collections.abc import Iterator
from pathlib import Path
from typing import Any

import numpy as np

from air65.hardware.receiver import exactly, piped
from air65.records.flightlog import FILM_ENDING, read
from air65.records.footage import RAW, ffmpeg_with
from air65.vision.camera import HEIGHT, WIDTH

from .backdrop import jpeg
from .best_run import SEEN
from .playable import Playable

ACROSS, DOWN = 6, 6
EACH = ACROSS * DOWN  # pictures on a sheet, but for the last one
QUALITY = "5"


def sheet(pictures: np.ndarray) -> bytes:
    """Up to EACH of them, (k, HEIGHT, WIDTH, 3), as one JPEG."""
    whole = np.zeros((EACH, HEIGHT, WIDTH, 3), np.uint8)
    whole[: len(pictures)] = pictures
    rows = whole.reshape(DOWN, ACROSS, HEIGHT, WIDTH, 3).swapaxes(1, 2)
    return jpeg(rows.reshape(DOWN * HEIGHT, ACROSS * WIDTH, 3), QUALITY)


def _video(path: Path) -> Path:
    return path.with_suffix(FILM_ENDING)


def _from_video(path: Path) -> Iterator[np.ndarray]:
    """For each picture that the network got, that of the video that was taken last by then."""
    flight = read(path)
    taken = np.array([film["taken"] for film in flight.films])
    wanted = [picture.get("taken", picture["t"]) for picture in flight.pictures]
    numbers = np.searchsorted(taken, np.array(wanted) + 1e-4, side="right") - 1
    command = ffmpeg_with("-i", str(_video(path)), *RAW, "-fps_mode", "passthrough", "pipe:1")
    picture, so_far = np.zeros((HEIGHT, WIDTH, 3), np.uint8), -1
    with subprocess.Popen(command, stdout=subprocess.PIPE) as decoder:
        frames = piped(decoder.stdout)
        for number in numbers.tolist():
            while so_far < number and (raw := exactly(frames, picture.size)):
                picture, so_far = np.frombuffer(raw, np.uint8).reshape(picture.shape), so_far + 1
            yield picture
        decoder.kill()  # what comes after the last picture that was wanted is not needed


class Sheets:
    """The sheets of every flight. What is made of a video is kept in a folder of its own."""

    def __init__(self, kept: Path) -> None:
        self._kept, self._making = kept, threading.Lock()

    def layout(self, run: Playable, count: int, *, may_make: bool) -> dict[str, Any] | None:
        """How many pictures there are of a flight and how they lie on a sheet, or None if they
        were not kept. Only with `may_make` are those of a video made ready."""
        if run.kind == "run":
            there = (run.path / SEEN).is_file()
        elif run.kind == "log" and count and _video(run.path).is_file():
            there = self._folder(run, may_make=may_make) is not None
        else:
            there = False
        return {"count": count, "across": ACROSS, "down": DOWN} if there else None

    def one(self, run: Playable, number: int) -> bytes:
        """The sheet of that number, from 0. FileNotFoundError if there is none."""
        if run.kind == "run":
            seen = np.load(run.path / SEEN, mmap_mode="r")
            if 0 <= number * EACH < len(seen):
                return sheet(seen[number * EACH : (number + 1) * EACH])
        elif run.kind == "log" and (folder := self._folder(run, may_make=False)):
            return (folder / f"{number}.jpg").read_bytes()
        raise FileNotFoundError(f"there is no sheet {number}")

    def _folder(self, run: Playable, *, may_make: bool) -> Path | None:
        video = _video(run.path)
        out = self._kept / f"sheets-{run.key}-{video.stat().st_mtime_ns}"
        if out.is_dir() or not may_make:
            return out if out.is_dir() else None
        with self._making:
            if not out.is_dir():
                unfinished = out.with_suffix(".unfinished")
                unfinished.mkdir(parents=True, exist_ok=True)
                some: list[np.ndarray] = []
                made = 0
                for picture in _from_video(run.path):
                    some.append(picture)
                    if len(some) == EACH:
                        (unfinished / f"{made}.jpg").write_bytes(sheet(np.stack(some)))
                        some, made = [], made + 1
                if some:
                    (unfinished / f"{made}.jpg").write_bytes(sheet(np.stack(some)))
                unfinished.replace(out)
        return out
