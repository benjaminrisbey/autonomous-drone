"""The way that a flight took, in few points: what its picture among the others is drawn from.

All that is told of a flight is some megabytes, so a page that shows many side by side asks for this
of each instead. Nothing here needs torch: the site on the internet sends what another computer
worked out.
"""

import re
from itertools import pairwise
from pathlib import Path
from typing import Any

NOTED = "way-1"  # another number as soon as it tells of other things
APART_S = 0.05  # from one point to the next: at 8 m/s that is 40 cm
MOST = 900  # points: of a long flight they lie further apart
_KEY = re.compile(r"[0-9a-f]{16}")


def way_of(key: str) -> str:
    """The name of the file with the way of a flight."""
    return f"{key}-way.json"


def sent(folder: Path, key: str) -> bytes:
    """The way of a flight that was sent to this computer. FileNotFoundError if it wasn't."""
    if not _KEY.fullmatch(key):  # no key can lead out of the folder
        raise FileNotFoundError(key)
    return (folder / way_of(key)).read_bytes()


def way(told: dict[str, Any]) -> dict[str, Any]:
    """Where a flight was from moment to moment, in m, and how fast, with its laps."""
    places, dt = told["rows"]["position"], told["dt"]
    every = max(1, round(APART_S / dt), -(-len(places) // MOST))
    at = [*range(0, len(places) - 1, every), len(places) - 1]
    speeds = [sum(v * v for v in one) ** 0.5 for one in told["rows"]["velocity"]]
    # Of each stretch the quickest moment, so that no peak falls between two points.
    top = [max(speeds[i:j]) for i, j in pairwise([*at, len(places)])]
    return {
        "way": [[round(x, 2) for x in places[i]] for i in at],
        "speeds": [round(v, 1) for v in top],
        "seconds": round((len(places) - 1) * dt, 2),
        "crossings": told["crossings"],
        "laps": told["laps"],
        "passed": told.get("passed"),
    }
