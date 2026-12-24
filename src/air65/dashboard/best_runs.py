"""The best runs that `air65 best-run` kept, in the folder `best` of a folder of runs, for the page
that plays them: best.html."""

import hashlib
import json
import time
from collections.abc import Sequence
from dataclasses import dataclass
from functools import lru_cache
from pathlib import Path
from typing import Any

KEPT = "best"  # in a folder of runs: where its best runs are, each in a folder of its own
RUN, FILM = "run.json", "run.mp4"


@dataclass(frozen=True)
class BestRun:
    """A run that can be played."""

    folder: Path
    pilot: str
    track: str  # its title
    best_s: float  # the best three laps in a row
    laps: int
    drones: int  # of which it was the best
    finished: int
    written: float

    @property
    def key(self) -> str:
        """What the page asks for it by: it tells nothing of where the run is."""
        return hashlib.sha256(str(self.folder).encode()).hexdigest()[:16]

    @property
    def film(self) -> Path:
        return self.folder / FILM

    def told(self) -> dict[str, Any]:
        """As the page lists it."""
        return {
            "key": self.key,
            "pilot": self.pilot,
            "track": self.track,
            "best_s": self.best_s,
            "laps": self.laps,
            "drones": self.drones,
            "finished": self.finished,
            "written": time.strftime("%d %b, %H:%M", time.localtime(self.written)),
        }


def read(folder: Path) -> BestRun | None:
    """The run in a folder, or None if there is none, or not all of it yet."""
    try:
        return _read(folder, (folder / RUN).stat().st_mtime_ns)
    except OSError:
        return None


@lru_cache(maxsize=512)
def _read(folder: Path, _changed: int) -> BestRun | None:
    """Each is read once, and again only if it changed: it is a megabyte of flight."""
    try:
        told = json.loads((folder / RUN).read_text(encoding="utf-8"))
        return BestRun(
            folder,
            pilot=told["pilot"],
            track=told["track"]["title"],
            best_s=told["best_s"],
            laps=len(told["laps"]),
            drones=told["drones"],
            finished=told["finished"],
            written=told["written"],
        )
    except (ValueError, KeyError, TypeError):  # it is just being written
        return None


def best_runs(folders: Sequence[Path]) -> list[BestRun]:
    """Every kept run beside the runs in these folders, the quickest first."""
    found = (read(path.parent) for folder in folders for path in folder.glob(f"{KEPT}/*/{RUN}"))
    return sorted((run for run in found if run), key=lambda run: (run.best_s, run.key))
