"""Keeps what was worked out of a log, so that a dashboard that starts again needn't read all logs
again: what a list says of it, its score, and what its motors did.

Nothing is written beside the logs. It lies in a folder that `keep_in` names, and until then nothing
is kept. What another version of the code worked out counts for nothing.
"""

import contextlib
import hashlib
import json
import os
import shutil
import threading
import time
from collections.abc import Callable
from functools import cache
from pathlib import Path
from typing import Any

SOURCES = ("trials", "records", "tracks", "physics", "vision")  # what a score can come from
OLD_S = 14 * 86400.0  # nothing new for so long from another version: it goes

_places: list[Path] = []  # the last one counts
_working = threading.Lock()  # one thing at a time: whoever asks for the same then finds it


@cache
def _version() -> str:
    """Another one as soon as any of the code that works these things out is changed."""
    mark, here = hashlib.sha256(), Path(__file__).parents[1]
    for path in sorted(path for name in SOURCES for path in (here / name).rglob("*")):
        if path.is_file() and path.suffix != ".pyc":
            mark.update(f"{path.relative_to(here)}\n".encode() + path.read_bytes())
    return mark.hexdigest()[:16]


def keep_in(folder: Path) -> None:
    """From now on what is worked out is kept there, and found there again."""
    place = folder / "noted" / _version()
    _places[:] = [place]
    with contextlib.suppress(OSError):
        for other in place.parent.iterdir():
            if other != place and time.time() - other.stat().st_mtime > OLD_S:
                shutil.rmtree(other, ignore_errors=True)


def noted(what: str, path: Path, changed: int, make: Callable[[], Any]) -> Any:
    """What `make` works out of the file at `path`, as JSON has it. It is worked out once for each
    file and for each time that one was `changed`."""
    if not _places:
        return make()
    which = hashlib.sha256(f"{path}\n{changed}".encode()).hexdigest()[:24]
    kept = _places[0] / f"{what}-{which}.json"
    with contextlib.suppress(OSError, ValueError):
        return json.loads(kept.read_text(encoding="utf-8"))
    with _working:
        with contextlib.suppress(OSError, ValueError):  # another may just have done it
            return json.loads(kept.read_text(encoding="utf-8"))
        told = make()
        with contextlib.suppress(OSError):  # a full disk only makes it slower
            kept.parent.mkdir(parents=True, exist_ok=True)
            unfinished = kept.with_suffix(f".{os.getpid()}")
            unfinished.write_text(json.dumps(told, separators=(",", ":")), encoding="utf-8")
            unfinished.replace(kept)
        return told
