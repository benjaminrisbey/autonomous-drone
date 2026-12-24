"""What a settings file says about one cluster. See cluster.example.toml.

All that differs from one cluster to the next is in that file, so that another cluster is another
file and no other code. How to log in there is not in it: that is for ~/.ssh/config.
"""

import re
import tomllib
from collections.abc import Mapping
from dataclasses import dataclass, fields
from pathlib import Path
from typing import Any

type Value = str | int | float | bool

# Of sbatch's options, those that air65 cluster gives itself, because it depends on them.
OURS = ("array", "chdir", "job-name", "open-mode", "output", "requeue", "signal")
_NAME = re.compile(r"[A-Za-z0-9][A-Za-z0-9 _-]*")
_TORCH = re.compile(r"(\d+(?:\.\d+)+)\+(cu\d+)")


class RefusedError(ValueError):
    """Something in a settings file, a batch or a request that can't be done, and why."""


@dataclass(frozen=True)
class Site:
    """A cluster: how it is reached, where things go there, and what a job asks for."""

    name: str  # as the dashboard shows it
    ssh: str  # what ~/.ssh/config calls it
    folder: str  # for everything there; its own shell fills in $USER and the like
    job: Mapping[str, Value]  # what each training asks of the queue, by sbatch's names
    before: tuple[str, ...] = ()  # lines of bash that come first, such as `module load slurm`
    at_once: int = 4  # trainings that may run at the same time
    most_starts: int = 20  # of one training, each going on where the last was cut off
    warn_s: int = 120  # how long before its time is up a job is told
    torch: str = ""  # such as "2.14.1+cu126", if the card's driver is too old for ours

    def __post_init__(self) -> None:
        if not _NAME.fullmatch(self.name):
            raise RefusedError(f"name = {self.name!r}: only letters, digits, spaces, - and _")
        for name in ("ssh", "folder"):
            told = getattr(self, name)
            if not told or told.startswith("-") or re.search(r"[\s'\"`;&|<>()\\]", told):
                raise RefusedError(f"{name} = {told!r}: one plain word is needed")
        if self.folder.startswith("~"):
            raise RefusedError("folder: write $HOME instead of ~")
        for name in ("at_once", "most_starts", "warn_s"):
            if getattr(self, name) < 1:
                raise RefusedError(f"{name} has to be 1 or more")
        if self.torch and not _TORCH.fullmatch(self.torch):
            raise RefusedError(f"torch = {self.torch!r}: something like 2.14.1+cu126 is needed")
        for name, value in self.job.items():
            if name in OURS:
                raise RefusedError(f"[job] {name}: air65 cluster gives that one itself")
            if not re.fullmatch(r"[a-z][a-z-]*", name) or "\n" in str(value):
                raise RefusedError(f"[job] {name} = {value!r} is no option of sbatch")
        if "time" not in self.job:
            raise RefusedError(
                '[job] has to say how long a job may take, such as time = "04:00:00"'
            )

    @property
    def slug(self) -> str:
        """Its name as a folder."""
        return self.name.lower().replace(" ", "-")

    @property
    def own_torch(self) -> tuple[str, str] | None:
        """The version of torch it needs and for which CUDA, if not the project's."""
        found = _TORCH.fullmatch(self.torch)
        return (found[1], found[2]) if found else None

    @classmethod
    def read(cls, path: Path) -> "Site":
        told = read_toml(path)
        known = {each.name for each in fields(cls)}
        if unknown := sorted(set(told) - known):
            raise RefusedError(f"{path} says {', '.join(unknown)}, which means nothing here")
        if missing := [name for name in ("name", "ssh", "folder", "job") if name not in told]:
            raise RefusedError(f"{path} does not say {', '.join(missing)}")
        for name, value in told.items():
            kind = _KINDS.get(name, str)
            if type(value) is not kind:
                raise RefusedError(f"{path}: {name} = {value!r} should be a {kind.__name__}")
        told["before"] = tuple(map(str, told.get("before", ())))
        return cls(**told)


# What a settings file has to give for each that is not text.
_KINDS: Mapping[str, type] = {
    "job": dict,
    "before": list,
    "at_once": int,
    "most_starts": int,
    "warn_s": int,
}


def read_toml(path: Path) -> dict[str, Any]:
    try:
        return tomllib.loads(path.read_text(encoding="utf-8"))
    except (OSError, ValueError) as error:
        raise RefusedError(f"{path} can't be read: {error}") from error
