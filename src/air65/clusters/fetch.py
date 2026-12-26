"""Looks at the trainings on a cluster and brings what they wrote into runs/machines/NAME here, for
the dashboard: the files that a training here leaves in runs/, and machine.json, which says what the
cluster knows of each.
"""

import hashlib
import json
import sys
from dataclasses import dataclass, field
from pathlib import Path, PurePath
from typing import Any

from air65.paths import write_whole

from .far import Far
from .record import ENDING, GONE, OVER, RUNNING, RUNS, WAITING, Record
from .site import RefusedError
from .slurm import LIST, QUEUE, SENT, Queued, queued

MACHINES = Path(RUNS) / "machines"  # a folder here for each cluster
STATE = "machine.json"
GROWING = (".log", ".journal", ".card")  # small, and added to: brought every time
# Rewritten whole every few seconds while a training learns, and large: brought once at the start,
# for the settings in it, and again when it has been left alone for a while.
SAVED = (".pt", ".progress")
SETTLED_S = 60.0
SENDING_S = 120.0  # its record is there a moment before its job is

# Prints all there is to know. The queue first: a training that ends meanwhile has then written so.
# Files may vanish while they are listed, as each is first written under another name.
_LOOK = f"""
{QUEUE}
echo "now $(date +%s)"
[ -d {SENT} ] && [ -d {RUNS} ] || exit 0
cd {SENT}
find . -name {LIST} -exec awk '{{ print "sent", FILENAME, FNR - 1, $1 }}' {{}} +
find . -name '*.out' -size +0 -exec awk '
    FNR == 1 {{ tell(); file = FILENAME }}
    {{ last = $0 }}
    END {{ tell() }}
    function tell() {{ if (file) print "said", file, last }}' {{}} +
cd ../{RUNS}
find . -ignore_readdir_race -maxdepth 1 -type f -printf 'file %T@ %s %f\\n'
find . -maxdepth 1 -name '*{ENDING}' -exec awk '{{ print "record", $0 }}' {{}} +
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
    sending_s: float = 0.0  # how long a record may be there before its job is

    def state(self, name: str) -> tuple[str, str]:
        """The state of a training, and why it is in it."""
        record, job = self.records[name], self.queue.get(name)
        if job and not job.going:  # also one that the cluster ended to make room
            return WAITING, job.why or record.why
        if record.state in OVER:
            return record.state, record.why
        if job:
            return RUNNING, ""
        asked_s = self.now - record.asked
        if record.state == WAITING and asked_s < self.sending_s and name not in self.said:
            return WAITING, "it is being sent"
        what = "it was running" if record.state == RUNNING else "it was waiting"
        said = f' Its job\'s last words: "{self.said[name]}".' if name in self.said else ""
        return GONE, f"{what}, and the cluster no longer knows it.{said} Send the batch again"

    def told(self, name: str, every_s: float | None, whence: str = "") -> dict[str, Any]:
        """What machine.json says. `name` is the machine's, as the dashboard shows it, and `whence`
        tells it from others that have the same."""
        return {
            "name": name,
            "from": whence,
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


def _from(state: Path) -> str | None:
    """The mark of the cluster and folder that were last fetched there, if anything says so."""
    try:
        return json.loads(state.read_text(encoding="utf-8")).get("from")
    except (OSError, ValueError):
        return None


def look(far: Far) -> Seen:
    """Asks the cluster."""
    return understood(far.run(_LOOK))


def understood(answer: str) -> Seen:
    """What the lines say that _LOOK printed."""
    seen, jobs = Seen(sending_s=SENDING_S), list[Queued]()
    sent: dict[str, str] = {}  # which training has which place, such as SENT/5
    said: dict[str, str] = {}
    for line in answer.split("\n"):  # a job's last words may have any other end of a line in them
        kind, _, told = line.partition(" ")
        if kind == "now":
            seen.now = float(told)
        elif kind == "queue":
            jobs.append(queued(told))
        elif kind == "sent":
            file, number, name = told.split(" ")
            sent[f"{PurePath(file).parent}/{number}"] = name
        elif kind == "said":
            file, _, words = told.partition(" ")
            said[str(PurePath(file).with_suffix(""))] = words
        elif kind == "file":
            changed, size, name = told.split(" ", 2)
            seen.files[name] = File(float(changed), int(size))
        elif kind == "record":
            try:
                record = Record.read(told)
            except ValueError as error:
                print(f"left out, as it can't be read: {told[:80]!r} ({error})", file=sys.stderr)
                continue
            seen.records[record.name] = record
    seen.queue = {sent[job.place]: job for job in jobs if job.place in sent}
    # By the time that is in the names of the folders, so that the last words are the newest.
    seen.said = {sent[place]: words for place, words in sorted(said.items()) if place in sent}
    return seen


def fetch(far: Far, folder: str, machines: Path = MACHINES, every_s: float | None = None) -> Seen:
    """Brings what is new. `folder` is the site's in full."""
    here = machines / far.site.slug
    # Not as it is: the dashboard passes on what this file says.
    whence = hashlib.sha256(f"{far.site.ssh}:{folder}".encode()).hexdigest()[:12]
    if _from(here / STATE) not in (None, whence):
        raise RefusedError(
            f"{here} has the trainings of another machine or folder: give one of the two another "
            "name"
        )
    seen = look(far)
    far.bring(seen.wanted(here), f"{folder}/{RUNS}", here)
    # Last, so that whoever reads it finds the files that it speaks of.
    told = seen.told(far.site.name, every_s, whence)
    write_whole(json.dumps(told, indent=1) + "\n", here / STATE)
    return seen
