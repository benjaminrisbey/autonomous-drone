"""The runs that the page of the best run can play: those that `air65 best-run` kept, in the folder
`best` of a folder of runs, and what is in the folder `logs` beside one: our flight logs, and the
blackbox files of the drone's own flight controller."""

import hashlib
import json
import threading
import time
from collections.abc import Iterable, Sequence
from dataclasses import dataclass, field
from functools import lru_cache
from pathlib import Path
from typing import Any

from air65.records import blackbox
from air65.trials import blackbox_run, logged_run

KEPT = "best"  # in a folder of runs: where its best runs are, each in a folder of its own
LOGS = "logs"  # beside a folder of runs: where flights are logged
OURS = ".jsonl"  # how a flight log of our own ends
BOX_FORMAT = 1  # raise it when blackbox_run.py tells other things
RUN, FILM = "run.json", "run.mp4"


@dataclass(frozen=True)
class Playable:
    """A run or a flight that can be played."""

    path: Path  # of its folder, or of its log
    listed: dict[str, Any] = field(hash=False)  # what the page lists of it

    @property
    def key(self) -> str:
        """What the page asks for it by: it tells nothing of where the run is."""
        which = f"{self.path}#{self.listed.get('number', '')}"
        return hashlib.sha256(which.encode()).hexdigest()[:16]

    @property
    def kind(self) -> str:
        """ "run", "log" or "blackbox"."""
        return self.listed["kind"]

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


def best_runs(folders: Sequence[Path]) -> list[Playable]:
    """Every kept run beside the runs in these folders, the quickest first."""
    paths = [path for folder in folders for path in folder.glob(f"{KEPT}/*/{RUN}")]
    found = (_run(path.parent, mark) for path in paths if (mark := _mark(path)))
    return sorted((run for run in found if run), key=lambda run: (run.listed["best_s"], run.key))


def _logs(folders: Sequence[Path], *endings: str) -> Iterable[Path]:
    places = dict.fromkeys(folder.resolve().parent / LOGS for folder in folders)
    files = (path for place in places if place.is_dir() for path in place.iterdir())
    return (path for path in files if path.suffix.lower() in endings)


def flights(folders: Sequence[Path]) -> list[Playable]:
    """Every logged flight round pipes, the newest first."""
    found = (_log(path, mark) for path in _logs(folders, OURS) if (mark := _mark(path)))
    return sorted((run for run in found if run), key=lambda run: -run.listed["written"])


def boxes(folders: Sequence[Path]) -> list[Playable]:
    """Every flight in a blackbox file, those of the newest file first."""
    paths = _logs(folders, *blackbox.ENDINGS)
    found = [run for path in paths if (mark := _mark(path)) for run in _boxes(path, mark)]
    return sorted(found, key=lambda run: (-run.listed["written"], run.listed["number"]))


def any_to_play(folders: Sequence[Path]) -> bool:
    """Whether the page has anything to show, without reading the logs."""
    return bool(best_runs(folders)) or any(True for _ in _logs(folders, OURS, *blackbox.ENDINGS))


class Made:
    """What takes a while to make for the page, when it is first asked for: the film of a logged
    flight from its video, and the same sticks in the simulator for a blackbox flight. It is kept in
    a folder of the dashboard's own, and nothing is written beside the logs."""

    def __init__(self, kept: Path) -> None:
        self._kept, self._making = kept, threading.Lock()

    def _made(self, run: Playable, ending: str = ".mp4") -> Path:
        return self._kept / f"flight-{run.key}-{_mark(run.path)}{ending}"

    def told(self, run: Playable) -> bytes:
        """All that the page is told of a blackbox flight. ValueError if it can't be read."""
        out = self._made(run, f"-{BOX_FORMAT}.json")
        with self._making:
            if not out.is_file():
                log = blackbox.read(run.path)[run.listed["number"] - 1]
                told = json.dumps(run.listed | blackbox_run.told(log), separators=(",", ":"))
                out.parent.mkdir(parents=True, exist_ok=True)
                unfinished = out.with_suffix(".unfinished")
                unfinished.write_text(told, encoding="utf-8")
                unfinished.replace(out)
        return out.read_bytes()

    def shape(self, run: Playable, *, may_make: bool) -> dict[str, int] | None:
        """How the film of a logged flight is laid out, or None if there is none to be had."""
        there = self._made(run).is_file()
        if there or (may_make and logged_run.film_of(run.path)):
            return logged_run.shape()
        return None

    def film(self, run: Playable, *, may_make: bool) -> Path:
        """The file. FileNotFoundError if there is none, and none may be made."""
        if run.kind == "blackbox":
            raise FileNotFoundError(f"{run.path.name} has no pictures in it")
        if run.kind == "run":
            return run.path / FILM
        out = self._made(run)
        with self._making:
            if not out.is_file() and may_make:
                logged_run.make_film(run.path, out)
        return out
