"""The flight log: one file per flight, the same for simulated and real ones.

A log is text, with one JSON object on each line, so that anything can read it and a flight that
ends badly still leaves everything up to its last moments. The first line, "start", says what is
needed to make sense of the rest. After that come, in the order they happened:

    picture  a camera picture has arrived: the joints found in it, which are called corners there
    frame    100 times a second: what the computer believed, and the sticks it sent
    said     what the drone has said about itself since: its voltage, link, tilt or mode
    map      where it thinks the gates are, whenever that changes
    event    a gate, a lap, lost video, a crash, ...
    film     a picture is in the video next to the log: which one, and when it was taken

Times are seconds on the caller's clock. The time of a frame is when its sticks were due, and `late`
says how much later they left. Nothing here needs torch, or knows whether the drone is
real.
"""

import atexit
import json
import math
import re
import sys
import threading
from collections.abc import Callable
from contextlib import suppress
from dataclasses import dataclass, field
from datetime import datetime
from itertools import count, pairwise
from pathlib import Path
from queue import Empty, SimpleQueue
from typing import Any, Self

FORMAT = 1
LOST_VIDEO_S = 0.1  # six pictures in a row
LOST_GATES_S = 0.5  # pictures arrive, but nothing in them fits any gate it knows
DIGITS = 5
FILM_ENDING = ".mkv"  # of the video next to a log. One that is cut off can still be played.
# How FlightLog.new() names them: no two flights share one, wherever they are.
NAMED = re.compile(r"\d{4}-\d\d-\d\d_\d{6}_\d{3}_")
FILED = "*/*/*"  # by its track and by how it went, as trials/filing.py files them

type Record = dict[str, Any]  # one line of a log


def _tidy(value: Any) -> Any:
    """Rounded, and without the infinities and nans that JSON can't hold."""
    return _with(value, lambda v: round(v, DIGITS) if math.isfinite(v) else None)


def _exact(value: Any) -> Any:
    """The same for the first line, where some numbers are smaller than what the rest are rounded
    to, such as a drone's inertia."""
    return _with(value, lambda v: float(f"{v:.7g}") if math.isfinite(v) else None)


def _with(value: Any, number: Callable[[float], float | None]) -> Any:
    if isinstance(value, float):
        return number(value)
    if isinstance(value, dict):
        return {k: _with(v, number) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [_with(v, number) for v in value]
    return value


def _numbers(value: Any) -> Any:
    """What _tidy() wrote of a frame or a picture, with nan again for a number that was none."""
    if isinstance(value, list):
        return [_numbers(v) for v in value]
    return math.nan if value is None else value


class FlightLog:
    """Writes one flight. The disk has a thread of its own, so a slow one can't hold up the drone.
    If writing fails, the flight goes on, and close() raises what went wrong."""

    def __init__(self, path: Path, **start: Any) -> None:
        path.parent.mkdir(parents=True, exist_ok=True)
        self.path = path
        self._file = path.open("x", encoding="utf-8")  # never over an older flight
        self._waiting: SimpleQueue[Record | None] = SimpleQueue()
        self._failed: Exception | None = None
        self._closed = False
        self._pictures = 0
        self._last_picture: float | None = None
        self._first_frame: float | None = None
        self._last_fit: float | None = None  # when a picture last showed a gate it knows
        # Since when no picture has come, and none with a gate it knows. None while they do.
        self._no_video_since: float | None = None
        self._no_gates_since: float | None = None
        self._phase: str | None = None
        self._passed = 0
        self._thread = threading.Thread(target=self._write, name="flight log", daemon=True)
        self._thread.start()
        atexit.register(self.close)
        now = datetime.now().astimezone().isoformat(timespec="milliseconds")
        self._put("start", format=FORMAT, written=now, **start)

    @classmethod
    def new(cls, folder: Path, label: str, filmed: bool = False, **start: Any) -> Self:
        """One with a name of its own, even if several flights start at the same moment. If it is
        to have a video, the log says what that is called."""
        written = datetime.now().astimezone().strftime("%Y-%m-%d_%H%M%S_%f")[:-3]
        folder.mkdir(parents=True, exist_ok=True)  # if that is a file, no other name helps
        for i in count(1):
            path = folder / f"{written}_{label}{f'_{i}' if i > 1 else ''}.jsonl"
            film = {"film": path.with_suffix(FILM_ENDING).name} if filmed else {}
            with suppress(FileExistsError):
                return cls(path, **start, **film)
        raise AssertionError  # there is no last number

    def __enter__(self) -> Self:
        return self

    def __exit__(self, *_: object) -> None:
        self.close()

    def _put(self, kind: str, **values: Any) -> None:
        if not self._closed:
            self._waiting.put({"kind": kind, **values})

    def _write(self) -> None:
        while True:
            try:
                record = self._waiting.get_nowait()
            except Empty:  # nothing to do for a moment: hand over what there is
                self._try(self._file.flush)
                record = self._waiting.get()
            if record is None:
                self._try(self._file.close)
                return
            self._try(self._write_line, record)

    def _write_line(self, record: Record) -> None:
        tidy = _exact if record["kind"] == "start" else _tidy
        self._file.write(json.dumps(tidy(record), separators=(",", ":")) + "\n")

    def _try[**P](self, do: Callable[P, object], *args: P.args, **more: P.kwargs) -> None:
        if self._failed:
            return
        try:
            do(*args, **more)
        except (OSError, TypeError, ValueError) as error:  # full disks, and what JSON can't hold
            self._failed = error
            print(f"The flight log {self.path} has stopped: {error}", file=sys.stderr, flush=True)

    def picture(self, t: float, corners: list[list[float]], fitted: int, **more: Any) -> None:
        """A picture arrived at `t`. Each corner is a joint: x, y, two numbers that nothing uses,
        all in pixels, and how sure the detector is. `fitted` of them are where it expects one."""
        self._put("picture", t=t, number=self._pictures, corners=corners, fitted=fitted, **more)
        self._pictures += 1
        if (since := self._no_video_since) is not None:
            self.event(t, "video back", after_s=t - since)
        self._last_picture, self._no_video_since = t, None
        if fitted:
            if (since := self._no_gates_since) is not None:
                never = self._last_fit is None
                self.event(t, "gates seen" if never else "gates seen again", after_s=t - since)
            self._last_fit, self._no_gates_since = t, None

    def frame(self, t: float, phase: str, passed: int, **values: Any) -> None:
        """New sticks were sent at `t`. It believes it has flown through `passed` gates."""
        self._put("frame", t=t, phase=phase, passed=passed, **values)
        if phase != self._phase:
            self.event(t, "phase", to=phase)
        if passed > self._passed:
            self.event(t, "gate", passed=passed)
        self._phase, self._passed = phase, passed
        if self._first_frame is None:
            self._first_frame = t
        if self._last_picture is None:
            self._last_picture = t
        if self._no_video_since is None and t - self._last_picture > LOST_VIDEO_S:
            self._no_video_since = self._last_picture
            self.event(t, "video lost")
        fit = self._first_frame if self._last_fit is None else self._last_fit
        seeing = self._no_gates_since is None and self._no_video_since is None
        if seeing and t - fit > LOST_GATES_S:
            self._no_gates_since = fit
            self.event(t, "no gates seen")

    def said(self, t: float, **values: Any) -> None:
        """What the drone has said about itself, as it was known at `t`."""
        self._put("said", t=t, **values)

    def map(self, t: float, gates: list[list[float]]) -> None:
        """Where it thinks the gates are: x, y, z and heading of each."""
        self._put("map", t=t, gates=gates)

    def event(self, t: float, what: str, **more: Any) -> None:
        self._put("event", t=t, what=what, **more)

    def filmed(self, number: int, taken: float) -> None:
        """Picture `number` in the video, from 0, was taken at `taken`."""
        self._put("film", number=number, taken=taken)

    def close(self) -> None:
        """Waits until all is on the disk."""
        if self._closed:
            return
        self._closed = True
        atexit.unregister(self.close)
        self._waiting.put(None)
        self._thread.join()
        if self._failed:
            raise self._failed


# Events that don't end a flight. If one of these is the last, nobody wrote down how it ended.
GOING_ON = (
    "phase",
    "gate",
    "video lost",
    "video back",
    "no gates seen",
    "gates seen",
    "gates seen again",
    "home",
    "end of recording",
)


@dataclass
class Flight:
    """A log that has been read back."""

    path: Path
    start: Record
    records: list[Record] = field(repr=False)  # all but the start, in order

    def _of(self, kind: str) -> list[Record]:
        return [r for r in self.records if r["kind"] == kind]

    @property
    def frames(self) -> list[Record]:
        return self._of("frame")

    @property
    def pictures(self) -> list[Record]:
        return self._of("picture")

    @property
    def longest_wait(self) -> float:
        """The longest time without a picture, s. The one at the end counts as well: a flight that
        ends for want of video ends in the longest of all."""
        frames = self.frames
        if not frames:
            return 0.0
        marks = [frames[0]["t"], *(p["t"] for p in self.pictures), frames[-1]["t"]]
        return max(b - a for a, b in pairwise(marks))

    @property
    def films(self) -> list[Record]:
        return self._of("film")

    @property
    def maps(self) -> list[Record]:
        return self._of("map")

    @property
    def events(self) -> list[Record]:
        return self._of("event")

    @property
    def ended(self) -> Record | None:
        """The event that ended it, or None if the log just stops."""
        last = self.events[-1:]
        return last[0] if last and last[0]["what"] not in GOING_ON else None


def logs_in(folder: Path, *endings: str) -> list[Path]:
    """The logs in a folder, and those that were filed in folders of it, by their names. Without
    `endings` they are our own."""
    found = (path for way in ("*", FILED) for path in folder.glob(way))
    wanted = endings or (".jsonl",)
    return sorted((p for p in found if p.suffix.lower() in wanted), key=lambda path: path.name)


def read(path: Path) -> Flight:
    lines = path.read_text(encoding="utf-8").splitlines()
    records = []
    for i, line in enumerate(lines):
        try:
            record = json.loads(line)
        except json.JSONDecodeError as error:
            if i == len(lines) - 1:  # cut off in the middle of writing it
                break
            raise ValueError(f"{path}, line {i + 1} is not a log record") from error
        if record.get("kind") in ("frame", "picture"):
            record = {k: _numbers(v) for k, v in record.items()}
        records.append(record)
    if not records or records[0].get("kind") != "start":
        raise ValueError(f"{path} is not a flight log")
    if records[0]["format"] != FORMAT:
        raise ValueError(f"{path} has format {records[0]['format']}, and this reads {FORMAT}")
    return Flight(path, records[0], records[1:])
