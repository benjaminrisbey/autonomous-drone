"""Reads a batch: a list of trainings that differ in a setting or two, each with several seeds.

A batch is a file such as first-batch.toml. It names a training program and the options that all
of its runs share, and then what each run has of its own. The options are those of the program
itself, and it is the program that says whether they are right, before anything is sent.
"""

import argparse
import hashlib
import importlib
import re
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any, NoReturn
from unittest.mock import patch

from air65.physics.params import TUNES

from .site import RefusedError, read_toml

PROGRAMS = ("train", "train-circuit", "train-detector", "train-joints")
# Of their options, those that the cluster's side gives itself, or that make no sense there.
OURS = ("keep-history", "out", "resume", "test")
GIVEN = "given"  # the folder there for the files that trainings start from
_NAME = re.compile(r"[A-Za-z0-9][A-Za-z0-9_-]*")


@dataclass(frozen=True)
class Given:
    """A file that a training starts from or is told with, and after it any that it names itself.

    It goes to a folder called after what is in it. So a file that changed here since is another
    file there, and a training that goes on still finds the one it began with."""

    files: tuple[Path, ...]

    @property
    def folder(self) -> str:
        told = hashlib.sha256()
        for file in self.files:
            told.update(f"{file.name}\0{file.stat().st_size}\0".encode() + file.read_bytes())
        return f"{GIVEN}/{told.hexdigest()[:12]}"

    @property
    def there(self) -> str:
        return f"{self.folder}/{self.files[0].name}"


@dataclass(frozen=True)
class Wanted:
    """One training that a batch asks for."""

    name: str
    command: tuple[str, ...]  # what comes after `air65`, with the files where they are there
    given: tuple[Given, ...] = ()


def read(path: Path) -> list[Wanted]:
    """The trainings in this batch. Files in it are named as on a command line here."""
    told = read_toml(path)
    if unknown := sorted(set(told) - {"program", "seeds", "options", "runs"}):
        raise RefusedError(f"{path} says {', '.join(unknown)}, which means nothing in a batch")
    program, shared = told.get("program"), told.get("options", {})
    if program not in PROGRAMS:
        raise RefusedError(f"{path}: program has to be one of {', '.join(PROGRAMS)}")
    runs, seeds = told.get("runs", [{}]), told.get("seeds", [])
    if not isinstance(shared, dict) or not _are(runs, dict) or not _are(seeds, int):
        raise RefusedError(
            f"{path}: [options] and [[runs]] are tables, and seeds is a list of numbers"
        )
    wanted: list[Wanted] = []
    for run in runs:
        own = dict(run)
        named = own.pop("name", None)
        if named is None and len(runs) > 1:
            raise RefusedError(f"{path}: each of the [[runs]] needs a name")
        name = "-".join(str(part) for part in (path.stem, named) if part is not None)
        if not _NAME.fullmatch(name):
            raise RefusedError(f"{name!r} can't be a run's name: only letters, digits, - and _")
        options = shared | own
        if seeds and "seed" in options:
            raise RefusedError(f"{path}: {name} has a seed of its own, and the batch has seeds")
        if seeds:
            wanted += [_one(f"{name}-s{s}", program, options | {"seed": s}) for s in seeds]
        else:
            wanted.append(_one(name, program, options))
    names = [each.name for each in wanted]
    if twice := sorted({name for name in names if names.count(name) > 1}):
        raise RefusedError(f"{path} has more than one run called {', '.join(twice)}")
    if not wanted:
        raise RefusedError(f"{path} has no runs")
    return wanted


def _are(value: object, kind: type) -> bool:
    return isinstance(value, list) and all(type(each) is kind for each in value)


def _one(name: str, program: str, options: Mapping[str, Any]) -> Wanted:
    if ours := [option for option in options if option in OURS]:
        raise RefusedError(f"{name}: leave out {', '.join(ours)}, which air65 cluster sees to")
    try:
        files = files_in(program, words(options))
    except RefusedError as error:
        raise RefusedError(f"{name}: {error}") from error
    there = {str(path): given.there for path, given in files.items()}
    return Wanted(name, (program, *words(options, there)), tuple(files.values()))


def words(options: Mapping[str, Any], there: Mapping[str, str] | None = None) -> list[str]:
    """These options as on a command line. `there` says where files are on the cluster."""

    def said(value: object) -> str:
        return (there or {}).get(str(Path(value)), value) if isinstance(value, str) else str(value)

    line = []
    for name, value in options.items():
        if value is True:
            line.append(f"--{name}")
        elif isinstance(value, list):
            line += [f"--{name}", *map(said, value)]
        elif value is not False:
            line.append(f"--{name}={said(value)}")
    return line


class _Read(BaseException):
    """Thrown out of a program once it has read its options."""

    def __init__(self, told: argparse.Namespace) -> None:
        super().__init__()
        self.told = told


def read_by(program: str, line: Sequence[str]) -> argparse.Namespace:
    """What a training program makes of these options. It is stopped as soon as it has read them,
    so a misspelt option is found here, and not after a night in a queue."""
    usual = argparse.ArgumentParser.parse_args

    def only_read(parser: argparse.ArgumentParser, *_: object) -> NoReturn:
        raise _Read(usual(parser, line))

    def refuse(_: argparse.ArgumentParser, message: str) -> NoReturn:
        raise RefusedError(f"air65 {program}: {message}")

    module = importlib.import_module(f"air65.training.{program.replace('-', '_')}")
    with patch.multiple(argparse.ArgumentParser, parse_args=only_read, error=refuse):
        try:
            module.main()
        except _Read as done:
            return done.told
    raise RuntimeError(f"air65 {program} did not read its options")


def files_in(program: str, line: Sequence[str]) -> dict[Path, Given]:
    """The files that these options name, by the name they have there."""
    told = vars(read_by(program, line))
    named = [
        path
        for option, value in told.items()
        if option.replace("_", "-") not in OURS
        for path in (value if isinstance(value, list | tuple) else (value,))
        if isinstance(path, Path)
    ]
    tune = told.get("tune")  # a name or a file, and the program has made sure that it is one
    if isinstance(tune, str) and tune not in TUNES:
        named.append(Path(tune))
    files = {}
    for path in named:
        beside = _named_in(path) if path.suffix == ".toml" else ()
        for file in (path, *beside):
            if not file.is_file():
                raise RefusedError(f"there is no file {file}")
        files[path] = Given((path, *beside))
    return files


def _named_in(setup: Path) -> tuple[Path, ...]:
    """The file with a drone's own settings that a setup file names, as hardware/setup.py has it."""
    settings = read_toml(setup).get("settings")
    if settings is None:
        return ()
    if not isinstance(settings, str) or Path(settings).name != settings:
        raise RefusedError(f"{setup}: settings has to name a file beside it to be sent")
    return (setup.with_name(settings),)
