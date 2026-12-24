"""The runs that the page of the best run can play: those that `air65 best-run` kept, in the folder
`best` of a folder of runs, and the flight logs in the folder `logs` beside one."""

import hashlib
import json
import threading
import time
from collections.abc import Iterable, Sequence
from dataclasses import dataclass, field
from functools import lru_cache
from pathlib import Path
from typing import Any

from air65.trials import logged_run

KEPT = "best"  # in a folder of runs: where its best runs are, each in a folder of its own
LOGS = "logs"  # beside a folder of runs: where flights are logged
RUN, FILM = "run.json", "run.mp4"


@dataclass(frozen=True)
class Playable:
    """A run or a flight that can be played."""

    path: Path  # of its folder, or of its log
    listed: dict[str, Any] = field(hash=False)  # what the page lists of it

    @property
    def key(self) -> str:
        """What the page asks for it by: it tells nothing of where the run is."""
        return hashlib.sha256(str(self.path).encode()).hexdigest()[:16]

    @property
    def logged(self) -> bool:
        return self.listed["kind"] == "log"

    def told(self) -> dict[str, Any]:
        """As the page lists it."""
        written = time.strftime("%d %b, %H:%M", time.localtime(self.listed["written"]))
        return self.listed | {"key": self.key, "written": written}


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
def _log(path: Path, _changed: int) -> Playable | None:
    try:
        return Playable(path, {"kind": "log"} | logged_run.summary(path))
    except (OSError, ValueError, KeyError, TypeError, IndexError):  # no flight that can be played
        return None


def best_runs(folders: Sequence[Path]) -> list[Playable]:
    """Every kept run beside the runs in these folders, the quickest first."""
    paths = [path for folder in folders for path in folder.glob(f"{KEPT}/*/{RUN}")]
    found = (_run(path.parent, mark) for path in paths if (mark := _mark(path)))
    return sorted((run for run in found if run), key=lambda run: (run.listed["best_s"], run.key))


def _logs(folders: Sequence[Path]) -> Iterable[Path]:
    places = dict.fromkeys(folder.resolve().parent / LOGS for folder in folders)
    return (path for place in places for path in place.glob("*.jsonl"))


def flights(folders: Sequence[Path]) -> list[Playable]:
    """Every logged flight round pipes, the newest first."""
    found = (_log(path, mark) for path in _logs(folders) if (mark := _mark(path)))
    return sorted((run for run in found if run), key=lambda run: -run.listed["written"])


def any_to_play(folders: Sequence[Path]) -> bool:
    """Whether the page has anything to show, without reading the logs."""
    return bool(best_runs(folders)) or any(True for _ in _logs(folders))


class Films:
    """The films of the runs. That of a logged flight is made from its video when it is first
    asked for, and kept in a folder of the dashboard's own: nothing is written beside the log."""

    def __init__(self, kept: Path) -> None:
        self._kept, self._making = kept, threading.Lock()

    def _made(self, run: Playable) -> Path:
        return self._kept / f"flight-{run.key}-{_mark(run.path)}.mp4"

    def shape(self, run: Playable, *, may_make: bool) -> dict[str, int] | None:
        """How the film of a logged flight is laid out, or None if there is none to be had."""
        there = self._made(run).is_file()
        if there or (may_make and logged_run.film_of(run.path)):
            return logged_run.shape()
        return None

    def film(self, run: Playable, *, may_make: bool) -> Path:
        """The file. FileNotFoundError if there is none, and none may be made."""
        if not run.logged:
            return run.path / FILM
        out = self._made(run)
        with self._making:
            if not out.is_file() and may_make:
                logged_run.make_film(run.path, out)
        return out
