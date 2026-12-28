"""The flights that the page of flights can play, worked out on this computer: the runs that `air65
best-run` kept, the logged flights and those from blackbox files. It needs torch. The site on the
internet has none, and reads what make_ready() wrote here (ready.py)."""

import contextlib
import gzip
import json
import threading
from collections.abc import Callable, Sequence
from pathlib import Path
from typing import Any

from air65.records.drive import Drive, DriveError, SignedOutError
from air65.trials import logged_run, noted
from air65.trials.backdrop import backdrop, room_in
from air65.trials.playable import (
    PLAYED,
    Made,
    Playable,
    best_runs,
    boxes,
    flights,
    newest,
    standing,
    verdict,
)
from air65.trials.ready import LIST, MOST_LOG, Backdrop, body_of, sheet_of
from air65.trials.sheets import EACH, Sheets

from .answers import Answers
from .ways import NOTED, way, way_of
from .words import as_json

MARKS = "marks"  # beside what is ready: of which file each was made, and by which code
KEY = 16  # letters, with which the name of each file begins


class Played:
    """The flights beside some folders of runs. What is made of them is kept in `kept`."""

    def __init__(self, folders: Sequence[Path], kept: Path, drive: Drive) -> None:
        self._folders, self.drive = folders, drive
        self.made, self._sheets = Made(kept), Sheets(kept)
        self._answers, self._listing = Answers(), threading.Lock()
        noted.keep_in(kept)

    def playable(self) -> list[Playable]:
        """What the page of flights can play: the kept runs, the logged flights and
        those from blackbox files."""
        folders = list(self._folders)
        logs = [*folders, self.made.opened, self.made.fetched]
        return best_runs(folders) + flights(logs) + boxes(logs)

    def _here(self) -> dict[tuple[str, int], str]:
        """By which key each log plays that is on this machine, by its name and size."""
        there: dict[tuple[str, int], str] = {}
        for run in self.playable():
            if run.kind != "run":
                with contextlib.suppress(FileNotFoundError):  # it is just being filed
                    there.setdefault((run.path.name, run.path.stat().st_size), run.key)
        return there

    def in_drive(self) -> dict[str, Any]:
        """The logs in Google Drive, or why they can't be told. Those that are on this machine
        too have the key by which they play."""
        try:
            kept = self.drive.files()
        except DriveError as error:
            return {"why": str(error), "signed_in": not isinstance(error, SignedOutError)}
        here = self._here()
        return {
            "flights": [
                {
                    "id": one.id,
                    "name": one.name,
                    "folders": one.folders,
                    "about": one.about,
                    "key": here.get((one.name, one.size)),
                }
                for one in kept
                if Path(one.name).suffix.lower() in PLAYED
            ]
        }

    def fetch(self, id_: str) -> str:
        """Has a log from Drive here, and says by which key it plays. DriveError or ValueError if
        it can't be had or played."""
        one = next((one for one in self.drive.files() if one.id == id_), None)
        if one is None:
            raise DriveError("it is no longer in Google Drive")
        if key := self._here().get((one.name, one.size)):
            return key
        if one.size > MOST_LOG:
            raise ValueError(f"it has more than {MOST_LOG >> 20} MB")
        return self.made.open(one.name, self.drive.get(id_), self.made.fetched)

    def listed(self) -> list[dict[str, Any]]:
        """What the list of flights says of each. The first time it reads every log, which takes
        a few seconds, and after that only the new ones. Who asks meanwhile waits for that,
        instead of reading them all as well."""
        with self._listing:
            return [run.told() | verdict(run).summary() for run in self.playable()]

    def latest(self) -> dict[str, Any] | None:
        """What the menu says of the flight that was written last on this machine, if any was."""
        last = newest(self._folders)
        if last is None:
            return None
        return {name: last.listed.get(name) for name in ("pilot", "track", "best_s")}

    def _of(self, key: str) -> Playable:
        found = next((run for run in self.playable() if run.key == key), None)
        if found is None:
            raise FileNotFoundError(f"there is no flight {key}")
        return found

    def told(self, run: Playable, *, may_make: bool) -> dict[str, Any]:
        """All that the page asks for of a flight, with its score. OSError or ValueError if it
        can't be read. Only with `may_make` are the pictures of its video made ready."""
        told = self.made.told(run)
        sheets = self._sheets.layout(run, len(told.get("pictures", [])), may_make=may_make)
        return told | {"sheets": sheets, "verdict": verdict(run).told()}

    def flight(self, key: str, may_make: bool, gone: Callable[[], bool]) -> bytes | None:
        """The same as packed JSON, or None if whoever asked has gone meanwhile."""
        run = self._of(key)
        return self._answers.one(
            (key, may_make), lambda: _packed(self.told(run, may_make=may_make), 1), gone
        )

    def way(self, key: str, gone: Callable[[], bool]) -> bytes | None:
        """The way that a flight took, as JSON, or None if whoever asked has gone meanwhile."""
        run = self._of(key)
        return self._answers.one(("way", key), lambda: as_json(_way(run)), gone)

    def sheet(self, key: str, number: int) -> bytes:
        """Some of the pictures that the network got in a flight."""
        return self._sheets.one(self._of(key), number)

    def room(self) -> Backdrop:
        return backdrop(self._folders)

    def undrawn(self) -> list[Playable]:
        """The simulated flights whose pictures are still to be drawn: of each track only the best
        one and the newest, as it takes a while. None without a room to draw them in."""
        if room_in(self._folders) is None:
            return []
        return [run for run in standing(self.playable()) if self._sheets.lacks(run)]

    def draw(self, run: Playable) -> None:
        """Draws what the network saw in that flight."""
        if room := room_in(self._folders):
            self._sheets.draw(run, room)

    def open(self, name: str, data: bytes) -> str:
        """Takes a log that was chosen on the page, and says by which key it plays."""
        return self.made.open(name, data)

    def make_ready(self, to: Path) -> int:
        """Writes all that the page of flights can ask for into this folder, where Ready reads it,
        and says how many flights that are. A flight is worked out again only if it, or the code
        that does so, has changed. One that can't be read is left out. Pictures are large, so only
        the best flight of each track and the newest have theirs there."""
        to.mkdir(parents=True, exist_ok=True)
        marks = to / MARKS
        try:
            known = json.loads(marks.read_text(encoding="utf-8"))
        except (FileNotFoundError, ValueError):
            known = {}
        now, there = {}, []
        runs = self.playable()
        seen = {run.key for run in standing(runs) if self._sheets.layout(run, 1, may_make=False)}
        for run in runs:
            try:
                changed = run.file.stat().st_mtime_ns
                now[run.key] = f"{noted.version()} {changed} {run.key in seen}"
                changes, its_way = known.get(run.key) != now[run.key], to / way_of(run.key)
                if changes:
                    self._write(run, to, seen=run.key in seen)
                if run.kind != "blackbox" and (changes or not its_way.is_file()):
                    _put(its_way, as_json(_way(run)))
                there.append(run.told() | verdict(run).summary())
            except (OSError, ValueError, KeyError, TypeError, IndexError):
                now.pop(run.key, None)
        for path in to.iterdir():
            if path in (marks, to / LIST):
                continue
            if (key := path.name[:KEY]) not in now or (path.suffix == ".jpg" and key not in seen):
                path.unlink()
        _put(to / LIST, as_json({"flights": there, "latest": self.latest()}))
        _put(marks, as_json(now))
        return len(there)

    def _write(self, run: Playable, to: Path, *, seen: bool) -> None:
        told = self.told(run, may_make=False)
        if not seen:
            told["sheets"] = None
        if sheets := told["sheets"]:
            for number in range(-(-sheets["count"] // EACH)):
                _put(to / sheet_of(run.key, number), self._sheets.one(run, number))
        _put(to / body_of(run.key), _packed(told, 9))


def _way(run: Playable) -> dict[str, Any]:
    """It is worked out once for each log. ValueError for a blackbox file, which knows no place."""

    def worked_out() -> dict[str, Any]:
        if run.kind == "log":
            return way(logged_run.told(run.path))
        return way(json.loads(run.file.read_text(encoding="utf-8")))

    if run.kind == "blackbox":
        raise ValueError(f"{run.path} doesn't tell where it was")
    return noted.noted(NOTED, run.file, run.file.stat().st_mtime_ns, worked_out)


def _packed(told: dict[str, Any], hard: int) -> bytes:
    return gzip.compress(as_json(told), compresslevel=hard, mtime=0)


def _put(path: Path, body: bytes) -> None:
    """Writes a file at once and only if it is to change, so that it is not sent again."""
    with contextlib.suppress(FileNotFoundError):
        if path.read_bytes() == body:
            return
    coming = path.with_suffix(".coming")
    coming.write_bytes(body)
    coming.replace(path)
