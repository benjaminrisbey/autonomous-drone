"""The replays there are: the pages that `air65 replay` wrote into the folder `show` of a folder
of runs, and the ones the dashboard made itself. Each flies some pilots round one track, and is
shown as it is."""

import hashlib
import re
from collections.abc import Collection, Sequence
from dataclasses import dataclass
from functools import lru_cache
from pathlib import Path
from typing import Any

SHOWN = "show"  # in a folder of runs: where its replays are kept
# What replay.py writes into a page: the title of its track, and each pilot before its flight.
_TRACK = re.compile(r'"title":"([^"]*)"')
_PILOT = re.compile(r'\{"name":"([^"]*)","poses"')


@dataclass(frozen=True)
class Replay:
    """A page that replays a race."""

    path: Path
    track: str  # the title of the track it is flown on
    pilots: tuple[str, ...]  # the names of the pilots that fly in it
    written: float

    @property
    def key(self) -> str:
        """What a screen asks for it by: it tells nothing of where the page is."""
        return hashlib.sha256(str(self.path).encode()).hexdigest()[:16]


def read(path: Path) -> Replay | None:
    """What a page replays, or None if it is not there or not a replay."""
    try:
        return _read(path, path.stat().st_mtime_ns)
    except OSError:
        return None


@lru_cache(maxsize=512)
def _read(path: Path, changed: int) -> Replay | None:
    """A page is some megabytes of flight, so each is read once, and again only if it changed."""
    text = path.read_text(encoding="utf-8", errors="replace")
    track, pilots = _TRACK.search(text), tuple(_PILOT.findall(text))
    return Replay(path, track[1], pilots, changed / 1e9) if track and pilots else None


def replays(folders: Sequence[Path], kept: Path) -> list[Replay]:
    """Every replay beside the runs in these folders or made by the dashboard into `kept`, the
    newest first."""
    places = [*(folder / SHOWN for folder in folders), kept]
    pages = (read(page) for place in places for page in place.glob("*.html"))
    return sorted((page for page in pages if page), key=lambda page: -page.written)


def of(
    name: str, folders: Collection[Path], own: Collection[Path], pages: Sequence[Replay]
) -> list[Replay]:
    """The replays of the pilot of that name out of some that are sorted as by replays(): the
    newest for each track. They are the ones beside its run in `folders`, and `own`: the ones the
    dashboard made of its file."""
    newest: dict[str, Replay] = {}
    for page in pages:
        if name in page.pilots and (page.path.parent.parent in folders or page.path in own):
            newest.setdefault(page.track, page)
    return list(newest.values())


def linked(pages: Sequence[Replay]) -> list[dict[str, Any]]:
    """Replays as the screens link to them."""
    return [{"track": page.track, "page": page.key} for page in pages]


def keyed(key: str, pages: Sequence[Replay]) -> Path | None:
    """The page that a screen asks for by that key, if it is one of these."""
    return next((page.path for page in pages if page.key == key), None)
