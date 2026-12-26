"""Sends the site on the internet what it shows: trainings and flight logs of this computer.

    air65 publish          once, now
    air65 publish --list   only says what would be sent

`air65 logbook` does it by itself: every half minute what changes while trainings run, and every
five minutes all that is new. ~/.config/air65/site.toml says where to, such as
`to = "air65-files@drone.example.com:"`, which rsync reaches over SSH, and with `name = "Laptop"`
what to call this computer there. That server never gets a
way back: its key only lets files in, and only into one folder. "On the internet" in the README sets
it up.

The site stands on a small server, so what takes torch or time is worked out here: all that the page
of flights shows, and the room round them (ready.py). What only this computer needs stays here: the
logs of flights and their videos, the saved states, but for the settings in them, and the rooms that
detectors are trained in. Flights that are no longer shown are deleted there, and nothing else is.
"""

import argparse
import contextlib
import json
import os
import subprocess
import sys
import tempfile
import time
import tomllib
from collections.abc import Iterable, Iterator, Sequence
from dataclasses import asdict, dataclass, replace
from functools import lru_cache
from pathlib import Path
from typing import Any

import torch

from air65.clusters.fetch import GROWING, MACHINES, STATE
from air65.clusters.record import RUNNING
from air65.paths import write_whole
from air65.records.drive import Drive
from air65.records.store import ELSEWHERE, RUNS, trainings
from air65.trials.backdrop import BACKDROP
from air65.trials.ready import READY, ROOM

from . import gauges
from .dashboard import kept
from .machine import Machine, Seen
from .pilots import STANDARD
from .played import MARKS, Played
from .saved import Progress, progress
from .words import clean

LARGE = 50 << 20  # bytes: a larger file isn't one that the site needs
KB_A_SECOND = 4000
PATIENCE_S = 1800.0
SITE_EVERY_S = 30.0  # between two times that the logbook sends what changes while trainings run
# And all that is new. The server then looks at every file it has, and what its disk does is paid.
WHOLE_EVERY_S = 300.0
CHANGED_MEANWHILE = (23, 24)  # rsync's codes for files that were moved or cut while it read them
NAME = "Desktop"  # what the site calls this computer, unless site.toml has another name
BESIDE = (".log", ".journal", ".card", ".pt")  # what the site reads of a training, as it is


class PublishError(Exception):
    """Why nothing could be sent, in words."""


@dataclass(frozen=True)
class Site:
    """Where the site's files go, as rsync names it, and the SSH key for it if it isn't the usual
    one."""

    to: str
    key: str = ""
    name: str = NAME


def site(path: Path | None = None) -> Site | None:
    """What site.toml says, or None if there is none."""
    config = os.environ.get("XDG_CONFIG_HOME") or Path.home() / ".config"
    path = path or Path(config) / "air65" / "site.toml"
    try:
        return Site(**tomllib.loads(path.read_text(encoding="utf-8")))
    except FileNotFoundError:
        return None
    except (tomllib.TOMLDecodeError, TypeError) as error:
        raise PublishError(f"{path} can't be read: {error}") from error


def _of_runs(folder: Path) -> Iterator[Path]:
    """What the site shows of a folder of runs."""
    for log in folder.glob("*.log"):
        yield from (path for ending in BESIDE if (path := log.with_suffix(ending)).is_file())
    yield from (folder / STANDARD).parent.glob("*")


def _write_state(folder: Path, seen: Seen, name: str, to: Path) -> None:
    """Writes what this computer is doing, as a cluster's machine.json says it: which of the
    trainings in that folder run, and the computer's own numbers."""
    trains: dict[str, dict[str, Any]] = {}
    for training in seen.trainings:
        path = training.log or training.pilot
        if path and path.resolve().parent == folder.resolve():
            trains[path.stem] = {"state": RUNNING, "began": training.began}
            if training.pilot:
                with contextlib.suppress(FileNotFoundError):  # it has saved none yet
                    trains[path.stem]["saved"] = training.pilot.stat().st_mtime
    names = sorted(path.stem for one in seen.trainings if (path := one.log or one.pilot))
    told = {
        "name": name,
        "at": seen.at,
        "every_s": SITE_EVERY_S,
        "itself": True,
        "runs": trains,
        # What this program costs is no news there.
        "chips": gauges.told(replace(seen, own=None), names),
        "card": seen.card and asdict(seen.card),
    }
    write_whole(json.dumps(clean(told)), to)
    os.utime(to, (seen.at, seen.at))


def _is_news(path: Path) -> bool:
    """Whether a file is one that changes while trainings run, and did since all was last sent."""
    if path.name == STATE:
        return True
    with contextlib.suppress(FileNotFoundError):
        return path.suffix in GROWING and time.time() - path.stat().st_mtime < 2 * WHOLE_EVERY_S
    return False


def gathered(
    folders: Sequence[Path],
    into: Path,
    notes: Path,
    seen: Seen,
    name: str = NAME,
    *,
    whole: bool = True,
) -> int:
    """Lays out in `into` all that the site shows of these folders of runs, as it is to lie there:
    links to what goes as it is, and what is made for it. The flights are made ready in `notes`,
    where each is worked out only once. `seen` is what this computer is doing. Unless it is to be
    the `whole`, only what changes while trainings run. Says how many files that are."""
    count = 0

    def add(path: Path, to: Path) -> bool:
        nonlocal count
        with contextlib.suppress(FileNotFoundError):  # it was moved just now
            if path.is_file() and path.stat().st_size <= LARGE and not to.is_symlink():
                to.parent.mkdir(parents=True, exist_ok=True)
                to.symlink_to(path.resolve())
                count += 1
                return True
        return False

    for i, folder in enumerate(folders):
        # Those of worktrees lie where `air65 store` has them on a computer without the worktree.
        at = (
            Path(RUNS)
            if i == 0
            else ELSEWHERE / (folder.parent.name if folder.name == RUNS else folder.name)
        )
        if folder.is_dir():
            _write_state(folder, seen, name, into / at / STATE)
            count += 1
        clusters = folder / MACHINES.name
        for part in (folder, *sorted(clusters.glob("*"))):
            state = [part / STATE] if part != folder else []  # that of this one is written above
            for path in (*_of_runs(part), *state):
                if whole or _is_news(path):
                    add(path, into / at / path.relative_to(folder))
            for log in part.glob("*.log"):
                if whole or _is_news(log):
                    there = into / at / log.relative_to(folder).with_suffix(".progress")
                    count += _settings(log.with_suffix(".progress"), there)
    if not whole:
        return count
    played, ready = Played(folders, notes, Drive()), notes / READY
    played.make_ready(ready)
    for path in ready.iterdir():
        if path.name != MARKS:
            add(path, into / RUNS / READY / path.name)
    room = ready.with_name(ROOM)
    _furnish(played, folders, room)
    add(room, into / RUNS / ROOM)
    return count


def _furnish(played: Played, folders: Iterable[Path], to: Path) -> None:
    """Writes the room that the flights are shown in, unless it is there and as new as its file."""
    kept_in = (path for folder in folders if (path := folder / BACKDROP).is_file())
    changed = next((path.stat().st_mtime_ns for path in kept_in), 0)
    if not to.is_file() or to.stat().st_mtime_ns != changed:
        played.room().save(to)
        os.utime(to, ns=(changed, changed))


@lru_cache(maxsize=2000)
def _read(saved: Path, _changed: int) -> Progress | None:
    """What a saved state says. It can be large, so it is read again only once it has changed."""
    return progress(saved)


def _settings(saved: Path, to: Path) -> bool:
    """Writes a saved state without its large part. True if there was one."""
    with contextlib.suppress(FileNotFoundError):
        told = _read(saved, saved.stat().st_mtime_ns)
        if told is None:
            return False
        to.parent.mkdir(parents=True, exist_ok=True)
        kept = {"settings": told.told, "updates": told.updates, "elapsed_s": told.elapsed_s}
        torch.save(kept, to)
        _as_old_as(saved, to)
        return True
    return False


def _as_old_as(one: Path, other: Path) -> None:
    changed = one.stat().st_mtime_ns
    os.utime(other, ns=(changed, changed))


def command(there: Site, folder: Path, *, whole: bool = True) -> list[str]:
    ssh = ["ssh", "-o", "BatchMode=yes", "-o", "ConnectTimeout=20"]
    ssh += (
        ["-i", str(Path(there.key).expanduser()), "-o", "IdentitiesOnly=yes"] if there.key else []
    )
    # Whole files under their own names once they arrived, readable there, older ones left alone.
    how = ["-rtLz", "--update", "--omit-dir-times", "--chmod=D755,F644", "--stats"]
    # Not at full speed, as that server has other programs to run.
    how += [f"--bwlimit={KB_A_SECOND}"]
    # Of what is only there, the flights go, once the new list is there, and the rest is protected.
    if whole:
        flights = f"/{RUNS}/{READY}"
        how += ["--delete-after", f"--filter=risk {flights}/*", "--filter=protect *"]
    return ["rsync", *how, "-e", " ".join(ssh), f"{folder}/", there.to]


def publish(
    there: Site, folders: Sequence[Path], notes: Path, seen: Seen, *, whole: bool = True
) -> int:
    """Sends what is new, or of it only what changes while trainings run. Says how many files that
    were."""
    with tempfile.TemporaryDirectory(prefix="air65-site-") as made:
        gathered(folders, Path(made), notes, seen, there.name, whole=whole)
        try:
            done = subprocess.run(
                command(there, Path(made), whole=whole),
                env=os.environ | {"LC_ALL": "C"},
                capture_output=True,
                text=True,
                timeout=PATIENCE_S,
                check=False,
            )
        except FileNotFoundError as error:
            raise PublishError("rsync isn't installed") from error
        except subprocess.TimeoutExpired as error:
            raise PublishError("the site's server took too long") from error
    if done.returncode and done.returncode not in CHANGED_MEANWHILE:
        said = done.stderr.strip().splitlines()
        raise PublishError(f"the site's server can't be reached: {said[0] if said else 'no word'}")
    sent = [line for line in done.stdout.splitlines() if "regular files transferred" in line]
    return int(sent[0].rsplit(":", 1)[1].replace(",", "")) if sent else 0


def main() -> None:
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument("--list", action="store_true", help="only say what would be sent")
    parser.add_argument("--kept", type=Path, default=kept(), help="where it notes what it made")
    args = parser.parse_args()
    torch.set_num_threads(1)  # the trainings come first
    folders, machine = trainings(), Machine(Path.cwd())
    machine.look()
    time.sleep(1.0)  # how busy the processor is only shows between two looks
    seen = machine.look()
    if args.list:
        with tempfile.TemporaryDirectory(prefix="air65-site-") as made:
            gathered(folders, Path(made), args.kept, seen)
            files = sorted(path for path in Path(made).rglob("*") if path.is_file())
            for path in files:
                print(f"{path.stat().st_size:12,}  {path.relative_to(made)}")
            print(f"{sum(path.stat().st_size for path in files) / 1e6:,.0f} MB, {len(files)} files")
        return
    try:
        there = site()
        if there is None:
            sys.exit("~/.config/air65/site.toml doesn't say where the site is: see --help")
        print(f"Sent {publish(there, folders, args.kept, seen)} files")
    except PublishError as error:
        sys.exit(str(error))


if __name__ == "__main__":
    main()
