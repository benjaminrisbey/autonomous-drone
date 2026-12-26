"""The flights that the page of flights can play: the runs that `air65 best-run` kept, in the folder
`best` of a folder of runs, and what is in the folder `logs` beside one: our flight logs, and the
blackbox files of the drone's own flight controller."""

import hashlib
import json
import re
import threading
import time
from collections.abc import Iterable, Sequence
from dataclasses import dataclass, field
from functools import lru_cache
from pathlib import Path
from typing import Any

from air65.records import blackbox
from air65.records.flightlog import NAMED, logs_in

from . import blackbox_run, logged_run
from .moving import moving
from .noted import noted
from .score import Part, Verdict, judge

KEPT = "best"  # in a folder of runs: where its best runs are, each in a folder of its own
LOGS = "logs"  # beside a folder of runs: where flights are logged
NO_LOG = "it is neither a blackbox file of Betaflight nor a flight log of ours round pipes"
OURS = ".jsonl"  # how a flight log of our own ends
PLAYED = (OURS, *blackbox.ENDINGS)
BOX_FORMAT = 2  # raise it when blackbox_run.py tells other things
RUN = "run.json"
NO_TRACK = "No track"  # what a blackbox file has instead of one


@dataclass(frozen=True)
class Playable:
    """A run or a flight that can be played."""

    path: Path  # of its folder, or of its log
    listed: dict[str, Any] = field(hash=False)  # what a list says of it

    @property
    def key(self) -> str:
        """A name for it that no other has, and that fits in the name of a file. A log keeps it
        when it is filed in another folder, and a copy of it has the same."""
        same = self.kind == "log" and NAMED.match(self.path.name)
        which = f"{self.path.name if same else self.path}#{self.listed.get('number', '')}"
        return hashlib.sha256(which.encode()).hexdigest()[:16]

    @property
    def kind(self) -> str:
        """ "run", "log" or "blackbox"."""
        return self.listed["kind"]

    @property
    def file(self) -> Path:
        """What is read of it."""
        return self.path / RUN if self.kind == "run" else self.path

    @property
    def track(self) -> str:
        return self.listed.get("track", NO_TRACK)

    def told(self) -> dict[str, Any]:
        """As a list says it, with when it was written in words."""
        at = self.listed["written"]
        written = time.strftime("%d %b, %H:%M", time.localtime(at))
        return self.listed | {"track": self.track, "key": self.key, "at": at, "written": written}


def _mark(path: Path) -> int | None:
    try:
        return path.stat().st_mtime_ns
    except OSError:
        return None


@lru_cache(maxsize=512)
def _run(folder: Path, _changed: int) -> Playable | None:
    """Each is read once, and again only if it changed: it is a megabyte of flight."""
    try:
        told = json.loads((folder / RUN).read_text(encoding="utf-8"))
        listed = {name: told[name] for name in ("pilot", "best_s", "drones", "finished", "written")}
        listed |= {"kind": "run", "track": told["track"]["title"], "laps": len(told["laps"])}
        return Playable(folder, listed)
    except (OSError, ValueError, KeyError, TypeError):  # it is just being written
        return None


@lru_cache(maxsize=2048)
def _log(path: Path, changed: int) -> Playable | None:
    def summary() -> dict[str, Any] | None:
        try:
            return logged_run.summary(path)
        except (ValueError, KeyError, TypeError, IndexError):  # no flight that can be played
            return None

    try:
        listed = noted("log", path, changed, summary)
    except OSError:
        return None
    return Playable(path, {"kind": "log"} | listed) if listed else None


def log_of(path: Path) -> Playable | None:
    """The flight in that log, or None if it is none that can be played."""
    return _log(path, mark) if (mark := _mark(path)) else None


@lru_cache(maxsize=512)
def _boxes(path: Path, changed: int) -> tuple[Playable, ...]:
    try:
        return tuple(
            Playable(
                path, {"kind": "blackbox", "written": changed / 1e9} | blackbox_run.summary(log)
            )
            for log in blackbox.read(path)
        )
    except OSError:
        return ()


@lru_cache(maxsize=4096)
def _verdict(run: Playable, changed: int) -> Verdict:
    if run.kind == "blackbox":
        return judge(run.listed)
    found = noted("score", run.file, changed, lambda: judge(_told(run)).told())
    parts = tuple(Part(**part) for part in found["parts"])
    return Verdict(found["passed"], found["reason"], parts)


def _told(run: Playable) -> dict[str, Any]:
    """What is written down of a run or a logged flight."""
    if run.kind == "log":
        return logged_run.told(run.path)
    return json.loads(run.file.read_text(encoding="utf-8")) | {"kind": "run"}


def verdict(run: Playable) -> Verdict:
    """How well it went. The first time this reads the whole flight, which takes a moment."""
    return _verdict(run, _mark(run.file) or 0)


@dataclass(frozen=True)
class Order:
    """What a list of flights shows, and what comes first."""

    track: str | None = None  # None is every one
    passed: bool | None = None
    pilot: str | None = None
    by: str = "score"  # or "time" or "date"
    turned: bool = False  # the worst, slowest or oldest first


def sorted_out(runs: Iterable[Playable], order: Order) -> list[Playable]:
    """Those that are asked for, in order. What has no score or no time comes last either way."""

    def value(run: Playable) -> float | None:
        if order.by == "date":
            return run.listed["written"]
        if order.by == "time":
            best = run.listed.get("best_s")
            return -best if best else None
        found = verdict(run)
        return found.points if found.most else None

    there = [
        run
        for run in runs
        if order.track in (None, run.track)
        and order.pilot in (None, run.listed.get("pilot"))
        and (order.passed is None or verdict(run).passed == order.passed)
    ]
    known = sorted(
        ((v, run) for run in there if (v := value(run)) is not None),
        key=lambda pair: (pair[0], pair[1].listed["written"], pair[1].key),
        reverse=not order.turned,
    )
    return [run for _, run in known] + [run for run in there if value(run) is None]


def standing(runs: Iterable[Playable]) -> list[Playable]:
    """The newest flight on each track and the one with the best score there, as order.js of the
    page has them: of equal scores the later one."""
    by_track: dict[str, list[Playable]] = {}
    for run in runs:
        if run.track != NO_TRACK:
            by_track.setdefault(run.track, []).append(run)
    found: dict[str, Playable] = {}
    for those in by_track.values():
        last = max(those, key=lambda run: run.listed["written"])
        judged = [(verdict(run), run) for run in those]
        scored = [(v.points, run.listed["written"], run.key, run) for v, run in judged if v.most]
        for run in (last, *(max(scored)[3:] if scored else ())):
            found[run.key] = run
    return list(found.values())


def counted(runs: Iterable[Playable]) -> dict[str, tuple[int, int]]:
    """For each track how many passed and failed, by name, and at the end what has no track."""
    out: dict[str, tuple[int, int]] = {}
    for run in sorted(runs, key=lambda run: (run.track == NO_TRACK, run.track)):
        good, bad = out.get(run.track, (0, 0))
        passed = verdict(run).passed
        out[run.track] = good + (passed is True), bad + (passed is False)
    return out


def best_runs(folders: Sequence[Path]) -> list[Playable]:
    """Every kept run beside the runs in these folders, the quickest first."""
    paths = [path for folder in folders for path in folder.glob(f"{KEPT}/*/{RUN}")]
    found = (_run(path.parent, mark) for path in paths if (mark := _mark(path)))
    return sorted((run for run in found if run), key=lambda run: (run.listed["best_s"], run.key))


def _logs(folders: Sequence[Path], *endings: str) -> Iterable[Path]:
    """The logs beside these folders of runs."""
    places = dict.fromkeys(folder.resolve().parent / LOGS for folder in folders)
    return (path for place in places for path in logs_in(place, *endings))


def flights(folders: Sequence[Path]) -> list[Playable]:
    """Every logged flight round pipes, the newest first. Of copies of one, only that beside the
    first of the folders."""
    found: dict[str, Playable] = {}
    for path in _logs(folders, OURS):
        if run := log_of(path):
            found.setdefault(run.key, run)
    return sorted(found.values(), key=lambda run: -run.listed["written"])


def boxes(folders: Sequence[Path]) -> list[Playable]:
    """Every flight in a blackbox file, those of the newest file first."""
    paths = _logs(folders, *blackbox.ENDINGS)
    found = [run for path in paths if (mark := _mark(path)) for run in _boxes(path, mark)]
    return sorted(found, key=lambda run: (-run.listed["written"], run.listed["number"]))


def newest(folders: Sequence[Path]) -> Playable | None:
    """The run or flight that was written last. The files are tried from the newest on, so that it
    needn't read all there are."""
    runs = [path for folder in folders for path in folder.glob(f"{KEPT}/*/{RUN}")]
    marks = {path: _mark(path) for path in [*runs, *_logs(folders, OURS, *blackbox.ENDINGS)]}
    there = {path: mark for path, mark in marks.items() if mark}
    for path in sorted(there, key=lambda path: there[path], reverse=True):
        if path.name == RUN:
            found = _run(path.parent, there[path])
        elif path.suffix.lower() == OURS:
            found = _log(path, there[path])
        else:
            found = next(iter(_boxes(path, there[path])), None)
        if found:
            return found
    return None


def _whole(logs: list[blackbox.Blackbox]) -> None:
    """Whether the longest flight of a file has all that is needed. ValueError if not."""
    longest = max(logs, key=lambda log: len(log.packed))
    if min(len(rows) for rows in (longest.rates, longest.asked, longest.throttle)) < 2:
        raise ValueError("there is no flight in it")
    if longest.motors is None:
        raise ValueError("it doesn't tell of four motors")


class Made:
    """What the simulator makes of the sticks of a blackbox flight, which takes a while, and the
    logs that were opened from elsewhere. Both are kept in a folder of their own, and nothing is
    written beside the logs."""

    def __init__(self, kept: Path) -> None:
        self._kept, self._making = kept, threading.Lock()

    def _made(self, run: Playable) -> Path:
        return self._kept / f"flight-{run.key}-{_mark(run.path)}-{BOX_FORMAT}.json"

    @property
    def opened(self) -> Path:
        """Beside this folder are the logs that were opened from elsewhere."""
        return self._kept / "opened" / "runs"

    @property
    def fetched(self) -> Path:
        """Beside this folder are those that were brought from Google Drive."""
        return self._kept / "drive" / "runs"

    def open(self, name: str, data: bytes, beside: Path | None = None) -> str:
        """Keeps a copy of a log from elsewhere beside that folder, or else beside `opened`, and
        says by which key it plays. ValueError with the reason if it can't be played."""
        beside = beside or self.opened
        stem = re.sub(r"[^\w. -]", "_", Path(name.replace("\\", "/")).stem)[:80].strip(" .")
        box = blackbox.FIRST_LINE in data
        place = beside.parent / LOGS
        place.mkdir(parents=True, exist_ok=True)
        path = place / f"{stem or 'log'}{blackbox.ENDINGS[0] if box else OURS}"
        with self._making:
            coming = path.with_suffix(".coming")
            coming.write_bytes(data)
            try:
                if box:
                    _whole(blackbox.read(coming))
                else:
                    logged_run.told(coming)
            except (ValueError, KeyError, TypeError, IndexError) as error:
                coming.unlink()
                why = str(error) if box else NO_LOG
                raise ValueError(why.replace(coming.name, "it")) from error
            coming.replace(path)
        found = boxes([beside]) if box else flights([beside])
        mine = [run for run in found if run.path == path]
        if box:  # of several flights, the longest is the one to look at first
            logs = blackbox.read(path)
            return max(mine, key=lambda run: len(logs[run.listed["number"] - 1].packed)).key
        return mine[0].key

    def told(self, run: Playable) -> dict[str, Any]:
        """All that is known of a flight. ValueError or OSError if it can't be read."""
        if run.kind == "blackbox":
            return json.loads(self._box(run))
        path = run.file
        changed, told = _mark(path) or 0, _told(run)
        rows = told["rows"]
        return told | {
            "rows": rows | noted("motors", path, changed, lambda: moving(rows, told["dt"]))
        }

    def _box(self, run: Playable) -> bytes:
        """What was made of a blackbox flight, as JSON."""
        out = self._made(run)
        with self._making:
            if not out.is_file():
                log = blackbox.read(run.path)[run.listed["number"] - 1]
                told = json.dumps(run.listed | blackbox_run.told(log), separators=(",", ":"))
                out.parent.mkdir(parents=True, exist_ok=True)
                unfinished = out.with_suffix(".unfinished")
                unfinished.write_text(told, encoding="utf-8")
                unfinished.replace(out)
        return out.read_bytes()
