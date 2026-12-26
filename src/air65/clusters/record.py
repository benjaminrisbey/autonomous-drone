"""What is written down on a cluster about each training there: NAME.job beside NAME.pt, a line of
JSON. It is made when the training is sent, and its job keeps it up to date."""

import json
import shlex
from dataclasses import asdict, dataclass, fields
from pathlib import Path

from air65.paths import write_whole

RUNS = "runs"  # the folder there for what trainings write
GIVEN = "given"  # and for the files that trainings start from
ENDING = ".job"

WAITING = "waiting"  # in the queue, for its first start or for going on
RUNNING = "running"
FINISHED = "finished"
FAILED = "failed"  # the program ended with an error
STOPPED = "stopped"  # before it was through, and it isn't going on by itself
GONE = "gone"  # it was running or waiting, and the queue no longer knows it
STATES = (WAITING, RUNNING, FINISHED, FAILED, STOPPED, GONE)
OVER = (FINISHED, FAILED, STOPPED)


@dataclass
class Record:
    """One training on a cluster. Times are the cluster's own, in seconds since 1970."""

    name: str
    command: list[str]  # what comes after `air65`, without --out and --resume
    code: str  # the commit it runs
    env: str  # the environment it runs in
    asked: float  # when it was sent
    state: str = WAITING
    why: str = ""  # it is in that state
    tries: int = 0  # how often it was started
    job: str | None = None  # the scheduler's name for it
    node: str | None = None
    began: float | None = None  # when it last started
    trained_s: float = 0.0  # in all of its starts since it was sent
    card: str = ""  # the kind it was sent to, where there is a choice

    @classmethod
    def read(cls, line: str) -> "Record":
        """Raises ValueError if this is not one."""
        told = json.loads(line)
        if not isinstance(told, dict):
            raise ValueError("a record is a JSON object")
        known = {each.name for each in fields(cls)}
        try:
            # Whatever else it says is from a newer version of this.
            return cls(**{name: value for name, value in told.items() if name in known})
        except TypeError as error:
            raise ValueError(f"not a record: {error}") from error

    def save(self, runs: Path) -> None:
        """Whole or not at all, so that nobody reads half of it."""
        write_whole(self._line() + "\n", runs / f"{self.name}{ENDING}")

    def saving(self) -> str:
        """The same as lines of bash, for the cluster's folder."""
        path = f"{RUNS}/{self.name}{ENDING}"
        return f"printf '%s\\n' {shlex.quote(self._line())} > {path}.part\nmv {path}.part {path}"

    def _line(self) -> str:
        return json.dumps(asdict(self))
