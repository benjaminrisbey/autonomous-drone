"""What the screens show of where a pilot's drones crash, on each track it was tested on."""

import json
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from air65.tracks.layouts import names

from .jobs import Jobs
from .runs import Run
from .words import lasting


def pilot_of(run: Run) -> Path:
    """Where a training saves its pilot."""
    return run.folder / f"{run.name}.pt"


@dataclass(frozen=True)
class Flights:
    """The flights there are at one moment."""

    jobs: Jobs  # which the dashboard makes itself
    now: float

    def of(self, run: Run) -> dict[str, dict[str, Any]]:
        """Where its drones crash on each named track a run's pilot was tested on, with how far
        that flight is made. One in the air says for how long it has flown."""
        if not pilot_of(run).exists():
            return {}
        tested = dict.fromkeys(test.circuit for test in run.tests())
        return {circuit: self._places(run, circuit) for circuit in tested if circuit in names()}

    def _places(self, run: Run, circuit: str) -> dict[str, Any]:
        told = self.jobs.state(pilot_of(run), circuit)
        if began := told.pop("began", None):
            told["for"] = lasting(self.now - began)
        kept: Path | None = told.pop("file", None)
        if not kept:
            return told
        try:
            flown = json.loads(kept.read_text(encoding="utf-8"))
            return {
                "state": "made",
                "drones": int(flown["drones"]),
                "finished": int(flown["finished"]),
                "crashed": int(flown["crashed"]),
                "gave_up": int(flown["gave_up"]),
                "gates": [int(count) for count in flown["gates"]],
                "took": lasting(float(flown["took_s"])),
            }
        except (OSError, ValueError, KeyError, TypeError) as error:
            return {"state": "failed", "error": f"what was kept of it cannot be read: {error}"}
