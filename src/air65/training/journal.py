"""What a training writes of itself as it goes, for the dashboard: where it came from, and with
every line it prints the numbers that say how its learning is going. A line of JSON for each, in
NAME.journal beside the policy NAME.pt:

    {"kind": "start", "at": 1798070000.5, "update": 0, "command": ["air65", ...], "code": "0abc123"}
    {"kind": "step", "update": 1362, "change": 0.012, "foreseen": 0.83, "held": 0.08, ...}

A training that cannot write its journal says so once and goes on without it. Nothing here needs
torch.
"""

import json
import math
import os
import subprocess
import sys
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, TypeGuard

ENDING = ".journal"
# The numbers of a step, each the average over the updates since the step before. Of an update
# they say how its last batch left it, but for FORESEEN, which is of all its frames.
CHANGE = "change"  # how far an update moved the policy's choices (KL)
FORESEEN = "foreseen"  # the share of what came that the judge had expected (explained variance)
HELD = "held"  # the share of actions whose chance an update moved by more than ppo.CLIP
MISS = "miss"  # the judge's error, squared
PULL = "pull"  # the size of the gradient, before it is cut
NUMBERS = (CHANGE, FORESEEN, HELD, MISS, PULL)
# Where code runs that was sent there without its repository, whoever sent it says here which commit
# that was.
SENT_CODE = "AIR65_CODE"
_PACKAGE = Path(__file__).resolve().parents[1]


def beside(out: Path) -> Path:
    """The journal of the training that saves its policy to `out`."""
    return out.with_suffix(ENDING)


def _git(*asked: str) -> str | None:
    """What git says of this code, or None where there is no git or no repository."""
    try:
        said = subprocess.run(
            ["git", *asked], cwd=_PACKAGE, capture_output=True, text=True, check=False, timeout=10
        )
    except (OSError, subprocess.TimeoutExpired):
        return None
    return said.stdout.strip() if said.returncode == 0 else None


def version() -> dict[str, Any]:
    """The version of this code: the commit, and whether the code differs from it. None for what
    cannot be told."""
    if code := os.environ.get(SENT_CODE):
        return {"code": code, "changed": False}
    # A copy without a repository may lie in somebody else's, whose commits say nothing of it.
    ours = _git("rev-parse", "--show-toplevel")
    here = ours is not None and Path(ours).resolve() == _PACKAGE.parents[1]
    code = _git("rev-parse", "--short", "HEAD") if here else None
    # Asked without the locks it can do without: for as long as git held one to write down what
    # it found, nobody who commits there at that moment could.
    differs = _git("--no-optional-locks", "status", "--porcelain", "--", ".") if code else None
    return {"code": code, "changed": None if differs is None else bool(differs)}


def where_from() -> dict[str, Any]:
    """What this program was started with, and the version of its code."""
    return {"command": list(sys.argv), **version()}


class Journal:
    """Adds lines to the journal of the training that saves its policy to `out`."""

    def __init__(self, out: Path) -> None:
        self.path: Path | None = beside(out)

    def begin(self, update: int, **told: Any) -> None:
        """Says where the training starts from. One that starts from its first update starts its
        journal anew; one that goes on after a stop adds to what it had."""
        if update == 0:
            self._write("", "w")
        self.add("start", at=time.time(), update=update, **told)

    def add(self, kind: str, **told: Any) -> None:
        """One more line. A number that is not one is written as null."""
        line = {"kind": kind} | {name: _plain(value) for name, value in told.items()}
        self._write(json.dumps(line, allow_nan=False) + "\n", "a")

    def _write(self, text: str, how: str) -> None:
        if self.path is None:
            return
        try:
            self.path.parent.mkdir(parents=True, exist_ok=True)
            with self.path.open(how, encoding="utf-8") as file:
                file.write(text)
        except OSError as error:
            print(f"going on without {self.path}: {error}", file=sys.stderr, flush=True)
            self.path = None


def _plain(value: Any) -> Any:
    return None if isinstance(value, float) and not math.isfinite(value) else value


@dataclass(frozen=True)
class Start:
    """One time that a training began, or went on after a stop."""

    update: int  # the one it started from
    at: float | None = None  # when, as time.time() has it
    command: tuple[str, ...] = ()
    code: str | None = None  # the commit of its code
    changed: bool | None = None  # whether its code differed from that commit
    more: dict[str, Any] = field(default_factory=dict)  # whatever else it said of itself

    @property
    def said(self) -> str:
        """The command as it would be typed: the program by its name alone."""
        return " ".join((Path(self.command[0]).name, *self.command[1:])) if self.command else ""


@dataclass
class Told:
    """What a journal says so far."""

    starts: list[Start] = field(default_factory=list)
    steps: dict[int, dict[str, float]] = field(default_factory=dict)  # its numbers, by update

    def take(self, line: str) -> None:
        """Adds the next line. One that is not a line of a journal is passed over: the file may
        be cut short where a training was stopped."""
        try:
            said = json.loads(line)
        except ValueError:
            return
        if not isinstance(said, dict) or not _counts(said.get("update")):
            return
        update, kind = said["update"], said.get("kind")
        if kind == "start":
            # Whatever it wrote after the progress it goes on from was lost with the stop.
            self.steps = {at: step for at, step in self.steps.items() if at <= update}
            self.starts.append(_start(said))
        elif kind == "step":
            # Every number it gives, so that a training can add one without this being told.
            self.steps[update] = {
                name: math.nan if value is None else float(value)
                for name, value in said.items()
                if name != "update" and (value is None or _number(value))
            }

    @property
    def now(self) -> dict[str, float]:
        """The numbers of its last step."""
        return next(reversed(self.steps.values()), {})


def _number(value: Any) -> TypeGuard[float]:
    return isinstance(value, int | float) and not isinstance(value, bool)


def _counts(value: Any) -> bool:
    return isinstance(value, int) and not isinstance(value, bool)


def _start(said: dict[str, Any]) -> Start:
    known = ("kind", "update", "at", "command", "code", "changed")
    command, at, code, changed = (said.get(name) for name in ("command", "at", "code", "changed"))
    return Start(
        update=said["update"],
        at=float(at) if _number(at) else None,
        command=tuple(str(word) for word in command) if isinstance(command, list) else (),
        code=code if isinstance(code, str) else None,
        changed=changed if isinstance(changed, bool) else None,
        more={name: value for name, value in said.items() if name not in known},
    )
