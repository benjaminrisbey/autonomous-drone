"""Looks at the trainings on a cluster and brings what they wrote into runs/machines/NAME here, for
the dashboard: the files that a training here leaves in runs/, and machine.json, which says what the
cluster knows of each.
"""

import json
from collections.abc import Mapping
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from air65.paths import write_whole

from .far import Far
from .record import ENDING, GONE, OVER, RUNNING, RUNS, WAITING, Record
from .slurm import ID, LIST, QUEUE, SENT, Queued, place_of, queued

MACHINES = Path(RUNS) / "machines"  # a folder here for each cluster
STATE = "machine.json"
GROWING = (".log", ".journal", ".card")  # small, and added to: brought every time
# Rewritten whole every few seconds while a training learns, and large: brought once at the start,
# for the settings in it, and again when it has been left alone for a while.
SAVED = (".pt", ".progress")
SETTLED_S = 60.0

# Prints all there is to know. The queue first: a training that ends meanwhile has then written so.
_LOOK = f"""
{QUEUE}
echo "now $(date +%s)"
for id in {SENT}/*/{ID}; do
    [ -e "$id" ] || continue
    place=$(dirname "$id")
    echo "sent $(cat "$id") $(cut -d' ' -f1 "$place/{LIST}" | tr '\\n' ' ')"
    for out in "$place"/*.out; do
        [ -s "$out" ] || continue
        echo "said $(cat "$id")_$(basename "$out" .out) $(tail -n 1 "$out")"
    done
done
[ -d {RUNS} ] || exit 0
find {RUNS} -maxdepth 1 -type f -printf 'file %T@ %s %f\\n'
for record in {RUNS}/*{ENDING}; do
    [ -e "$record" ] || continue
    printf 'record '; cat "$record"
done
"""


@dataclass(frozen=True)
class File:
    changed: float
    size: int


@dataclass
class Seen:
    """What a look at a cluster showed. Times are the cluster's own."""

    now: float = 0.0
    queue: dict[str, Queued] = field(default_factory=dict)  # by the training's name
    records: dict[str, Record] = field(default_factory=dict)
    files: dict[str, File] = field(default_factory=dict)
    said: dict[str, str] = field(default_factory=dict)  # the last words of a training's job

    def state(self, name: str) -> tuple[str, str]:
        """The state of a training, and why it is in it."""
        record, job = self.records[name], self.queue.get(name)
        if job and not job.going:  # also one that the cluster ended to make room
            return WAITING, job.why or record.why
        if record.state in OVER:
            return record.state, record.why
        if job:
            return RUNNING, ""
        what = "it was running" if record.state == RUNNING else "it was waiting"
        said = f' Its job\'s last words: "{self.said[name]}".' if name in self.said else ""
        return GONE, f"{what}, and the cluster no longer knows it.{said} Send the batch again"

    def told(self, name: str, every_s: float | None) -> dict[str, Any]:
        """What machine.json says. `name` is the machine's, as the dashboard shows it."""
        return {
            "name": name,
            "at": self.now,
            "every_s": every_s,
            "runs": {name: self._run(name) for name in sorted(self.records)},
        }

    def _run(self, name: str) -> dict[str, Any]:
        record, job, pilot = self.records[name], self.queue.get(name), self.files.get(f"{name}.pt")
        state, why = self.state(name)
        left = job.left_s if job and state == RUNNING else None
        return {
            "state": state,
            "why": why,
            "asked": record.asked,
            "began": record.began,
            "saved": pilot.changed if pilot else None,
            "until": None if left is None else self.now + left,
            "node": record.node,
            "tries": record.tries,
            "job": job.job if job else record.job,
            "command": record.command,
            "code": record.code,
        }

    def wanted(self, here: Path) -> list[str]:
        """The files to bring: those that are not here as they are there, and worth it now."""
        return [
            name
            for name, file in sorted(self.files.items())
            if Path(name).stem in self.records and not _same(here / name, file)
            if name.endswith(GROWING) or (name.endswith(SAVED) and self._worth_it(here, name))
        ]

    def _worth_it(self, here: Path, name: str) -> bool:
        settled = self.now - self.files[name].changed >= SETTLED_S
        return settled or not (here / name).exists() or self.state(Path(name).stem)[0] != RUNNING


def _same(here: Path, there: File) -> bool:
    try:
        told = here.stat()
    except FileNotFoundError:
        return False
    return told.st_size == there.size and abs(told.st_mtime - there.changed) < 1.0


def look(far: Far) -> Seen:
    """Asks the cluster."""
    return understood(far.run(_LOOK))


def understood(answer: str) -> Seen:
    """What the lines say that _LOOK printed."""
    seen, jobs = Seen(), list[Queued]()
    sent: dict[str, list[str]] = {}
    said: dict[str, str] = {}
    for line in answer.splitlines():
        kind, _, told = line.partition(" ")
        if kind == "now":
            seen.now = float(told)
        elif kind == "queue":
            jobs.append(queued(told))
        elif kind == "sent":
            job, *names = told.split()
            sent[job] = names
        elif kind == "said":
            job, _, words = told.partition(" ")
            said[job] = words
        elif kind == "file":
            changed, size, name = told.split(" ", 2)
            seen.files[name] = File(float(changed), int(size))
        elif kind == "record":
            record = Record.read(told)
            seen.records[record.name] = record
    for job in jobs:
        if name := _name(job.place, sent):
            seen.queue[name] = job
    for job, words in said.items():
        if name := _name(place_of(job), sent):
            seen.said[name] = words
    return seen


def _name(place: tuple[str, int] | None, sent: Mapping[str, list[str]]) -> str | None:
    if not place:
        return None
    together, number = place
    names = sent.get(together, [])
    return names[number] if number < len(names) else None


def fetch(far: Far, folder: str, machines: Path = MACHINES, every_s: float | None = None) -> Seen:
    """Brings what is new. `folder` is the site's in full."""
    here = machines / far.site.slug
    seen = look(far)
    far.bring(seen.wanted(here), f"{folder}/{RUNS}", here)
    # Last, so that whoever reads it finds the files that it speaks of.
    write_whole(json.dumps(seen.told(far.site.name, every_s), indent=1) + "\n", here / STATE)
    return seen
