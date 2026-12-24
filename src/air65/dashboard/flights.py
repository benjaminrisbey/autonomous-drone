"""What the screens show of the flights there are of a pilot: its replays, and where its drones
crash on each track it was tested on."""

import json
from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from air65.tracks.circuit import about, names

from . import replays
from .jobs import Jobs
from .replays import Replay
from .runs import Run
from .words import lasting


def pilot_of(run: Run) -> Path:
    """Where a training saves its pilot."""
    return run.folder / f"{run.name}.pt"


@dataclass(frozen=True)
class Flights:
    """The flights there are at one moment."""

    jobs: Jobs  # which the dashboard makes itself
    pages: Sequence[Replay]  # every replay, as replays.replays() gives them
    now: float

    def replays(self, run: Run) -> list[dict[str, Any]]:
        """The replays of a run's pilot, the newest for each track, as the screens link to them."""
        return replays.linked(self._replays(run))

    def _replays(self, run: Run) -> list[Replay]:
        own = self.jobs.made("replay", pilot_of(run))
        return replays.of(run.name, [run.folder, *run.copies], own, self.pages)

    def of(self, run: Run) -> dict[str, dict[str, Any]]:
        """For each named track a run's pilot was tested on: its replay and where its drones
        crash, each with how far it is made. One in the air says for how long it has flown."""
        if not pilot_of(run).exists():
            return {}
        shown = {page.track: page for page in self._replays(run)}
        found = {}
        for circuit in dict.fromkeys(test.circuit for test in run.tests()):
            if circuit in names():
                replay = self._replay(run, circuit, shown.get(about(circuit)["title"]))
                found[circuit] = {"replay": replay, "places": self._places(run, circuit)}
        return found

    def _state(self, kind: str, run: Run, circuit: str) -> tuple[dict[str, Any], Path | None]:
        """How far a flight is, as the screens are told, and its file once it is made."""
        told = self.jobs.state(kind, pilot_of(run), circuit)
        if began := told.pop("began", None):
            told["for"] = lasting(self.now - began)
        return told, told.pop("file", None)

    def _replay(self, run: Run, circuit: str, page: Replay | None) -> dict[str, Any]:
        if page:
            return {"state": "made", "page": page.key}
        told, kept = self._state("replay", run, circuit)
        if kept:  # made, and yet not among the replays
            return {"state": "failed", "error": "what was kept of it is not a replay"}
        return told

    def _places(self, run: Run, circuit: str) -> dict[str, Any]:
        """Where its drones crashed on a track, once that flight is made."""
        told, kept = self._state("places", run, circuit)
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
