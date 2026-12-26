"""A run as `air65 best-run` keeps it."""

from typing import Any

from air65.tracks.circuit import load
from air65.trials.best_run import track_of
from air65.vision.camera import Lens


def a_run(best_s: float | None = 8.1, **changed) -> dict[str, Any]:
    """Two laps of two gates, a second each, along a line."""
    k = 260
    gate = [0 if i < 10 or 60 <= i < 110 or i >= 160 else 1 for i in range(k)]
    return {
        "pilot": "swift",
        "track": track_of(load(["track1"]), "track1") | {"gates": 2},
        "best_s": best_s,
        "laps": [1.0, 0.5],
        "drones": 1000,
        "finished": 900,
        "written": 1_800_000_000.0,
        "crossings": [0.1, 1.1, 1.6],
        "dt": 0.01,
        "lens": vars(Lens()),
        "rows": {
            "position": [[i / 100, 0, -1] for i in range(k)],
            "attitude": [[1, 0, 0, 0] if i % 2 else [-1, 0, 0, 0] for i in range(k)],
            "velocity": [[1, 0, 0]] * k,
            "rate": [[0, 0, 1]] * k,
            "sticks": [[0, 0, 0, 0.5]] * k,
            "volts": [4.0] * k,
            "air": [0.2] * k,
            "gate": gate,
            "picture": [-1 if i < 5 else 0 for i in range(k)],
        },
        "pictures": [{"at": 1, "came": 5, "marks": [[1, 2, 0], [3, 4, 1], [5, 6, 2]]}],
    } | changed
