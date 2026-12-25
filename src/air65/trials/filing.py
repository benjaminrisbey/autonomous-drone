"""Files the logs of flights that are over in folders: by track, and in each what passed, what
failed and what has no score."""

import glob
import re
import time
from pathlib import Path

from air65.records.flightlog import FILED, NAMED

from .playable import OURS, Playable, log_of, verdict

RESULTS = {True: "Passed", False: "Failed", None: "Without a score"}
SETTLED_S = 60.0  # a flight that is still written is written to all the time


def settled(path: Path) -> bool:
    """Whether nothing has been written there for a while."""
    return time.time() - path.stat().st_mtime > SETTLED_S


def folders(run: Playable) -> tuple[str, str]:
    """Where a flight belongs: the folder of its track, and in that one the one for its result."""
    return re.sub(r'[\\/:*?"<>|]', "_", run.track), RESULTS[verdict(run).passed]


def file_away(logs: Path) -> list[Path]:
    """Moves every log right in this folder, with the files that belong to it, to where it belongs.
    One that is still being written stays, and so does one that isn't of a flight round pipes."""
    moved = []
    for path in sorted(logs.glob(f"*{OURS}")):
        if not NAMED.match(path.name):
            continue
        try:
            beside = sorted(logs.glob(f"{glob.escape(path.stem)}.*"), key=lambda one: one == path)
            if not all(settled(one) for one in beside) or not (run := log_of(path)):
                continue
            into = logs.joinpath(*folders(run))
        except (OSError, ValueError, KeyError, TypeError, IndexError):  # no flight to be judged
            continue
        if any((into / one.name).exists() for one in beside):
            continue
        into.mkdir(parents=True, exist_ok=True)
        for one in beside:  # the log last: while it is here, all of it is tried again
            one.rename(into / one.name)
        moved.append(into / path.name)
    return moved


def put_back(logs: Path) -> int:
    """Moves everything that was filed back to where it was, and says how many files that were."""
    count = 0
    for path in sorted(logs.glob(FILED)):
        if path.parent.name in RESULTS.values() and NAMED.match(path.name):
            back = logs / path.name
            if not back.exists():
                path.rename(back)
                count += 1
    return count
