"""Trainings on other machines, as `air65 cluster fetch` brings them here.

Each such machine has a folder in runs/machines. In it is what its trainings wrote, as in any folder
of runs, and machine.json: what the machine's queue knew of each of them when it was last asked.
A computer that sends its trainings to a site on the internet leaves the same file there, with its
own numbers in it (publish.py). So does a training that tells the site of itself, in a folder of its
own within that of its machine (clusters/telling.py). All are shown as they were at that moment. The
machine's own clock says how long a training had been silent then, and this computer's clock only
how long ago that was.
"""

import json
import shlex
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from air65.clusters.fetch import STATE

from .machine import Card, read_card

CLOCKS_S = 60.0  # clocks no further apart than this say the same, as a fetch takes a while itself
MISSED = 2  # fetches that may fail before a machine is out of touch
SLOW_S = 120.0  # and how much longer the next one may take
TAIL = 500  # bytes: enough for the last lines of a NAME.card


@dataclass(frozen=True)
class Job:
    """What the queue there knew of a training. Its times are by this computer's clock."""

    state: str  # one of STATES in clusters/record.py
    why: str = ""  # it is in that state
    asked: float | None = None  # when it was sent
    began: float | None = None  # when it last started
    saved: float | None = None  # when it last saved its pilot
    until: float | None = None  # when its time there is up, and it goes on in another job
    node: str | None = None  # which of the machines there it is on
    tries: int = 0  # how often it was started
    command: str = ""  # what it was sent with, as on a command line


@dataclass(frozen=True)
class Fetched:
    """Another machine, as it was when it was last asked. Its times are by this computer's clock."""

    name: str
    folder: Path  # here, with what its trainings wrote
    at: float  # when it was asked: the moment that its files speak of
    came: float  # when they were all here
    ahead_s: float = 0.0  # by how much this computer's clock is ahead of the one there
    every_s: float | None = None  # between two fetches, if they go on by themselves
    jobs: Mapping[str, Job] = field(default_factory=dict)  # by the names of the trainings
    itself: bool = False  # it sends what is here by itself, and nobody fetches it
    chips: Sequence[dict[str, Any]] = ()  # its numbers as gauges.told() words them, if it sent any
    sent_card: Card | None = None  # and its graphics card, on which all of its trainings are

    def lost(self, now: float) -> bool:
        """Whether word from it is overdue. A machine that is only asked by hand never is."""
        return self.every_s is not None and now - self.came > MISSED * self.every_s + SLOW_S

    def card(self, name: str) -> Card | None:
        """The graphics card that a training has there, or None if nothing is known of it."""
        try:
            with (self.folder / f"{name}.card").open("rb") as file:
                file.seek(max(file.seek(0, 2) - TAIL, 0))
                *lines, _ = file.read().decode(errors="replace").split("\n")  # each a whole one
        except OSError:
            return self.sent_card
        return read_card(lines[-1]) if lines else None


def fetched(folder: Path) -> Fetched | None:
    """The machine whose trainings are fetched into this folder, or None if it is not such a
    folder, or if what is said there can't be read."""
    try:
        came = (folder / STATE).stat().st_mtime
        told = json.loads((folder / STATE).read_text(encoding="utf-8"))
        at, every = float(told["at"]), told.get("every_s")
        ahead = came - at if abs(came - at) > CLOCKS_S else 0.0
        jobs = {name: _job(said, ahead) for name, said in told["runs"].items()}
        every_s = None if every is None else float(every)
        itself = bool(told.get("itself"))
        chips, card = told.get("chips", []), told.get("card")
        sent = Card(**card) if card else None
        name = str(told["name"])
        return Fetched(name, folder, at + ahead, came, ahead, every_s, jobs, itself, chips, sent)
    except (OSError, ValueError, KeyError, TypeError, AttributeError):
        return None


def _job(said: Mapping[str, Any], ahead_s: float) -> Job:
    def at(name: str) -> float | None:
        told = said.get(name)
        return None if told is None else float(told) + ahead_s

    return Job(
        str(said["state"]),
        str(said.get("why") or ""),
        at("asked"),
        at("began"),
        at("saved"),
        at("until"),
        said.get("node"),
        int(said.get("tries") or 0),
        shlex.join(said.get("command") or []),
    )
