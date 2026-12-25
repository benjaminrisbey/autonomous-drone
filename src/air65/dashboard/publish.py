"""Sends the site on the internet what it shows: trainings and flight logs of this computer.

    air65 publish          once, now
    air65 publish --list   only says what would be sent

`air65 logbook` does it every few minutes by itself. ~/.config/air65/site.toml says where to, such
as `to = "air65-files@drone.example.com:"`, which rsync reaches over SSH. That server never gets a
way back: its key only lets files in, and only into one folder. "On the internet" in the README sets
it up.

What only this computer needs stays here: the saved states, but for the settings in them, the rooms
that detectors are trained in, and the videos of flights. Nothing is ever deleted there.
"""

import argparse
import contextlib
import os
import subprocess
import sys
import tempfile
import tomllib
from collections.abc import Iterable, Iterator, Sequence
from dataclasses import dataclass
from functools import lru_cache
from pathlib import Path

import torch

from air65.clusters.fetch import MACHINES, STATE
from air65.records import blackbox
from air65.records.flightlog import logs_in
from air65.records.store import ELSEWHERE, RUNS, trainings
from air65.trials.backdrop import BACKDROP, READY, keep
from air65.trials.playable import KEPT, LOGS, OURS

from .pilots import RACE_WINDOW
from .replays import SHOWN
from .saved import Progress, progress

LARGE = 50 << 20  # bytes: a larger file isn't one that the site needs
PATIENCE_S = 1800.0
CHANGED_MEANWHILE = (23, 24)  # rsync's codes for files that were moved or cut while it read them
BESIDE = (".log", ".journal", ".card", ".pt")  # what the site reads of a training, as it is


class PublishError(Exception):
    """Why nothing could be sent, in words."""


@dataclass(frozen=True)
class Site:
    """Where the site's files go, as rsync names it, and the SSH key for it if it isn't the usual
    one."""

    to: str
    key: str = ""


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
    yield from folder.glob(f"{KEPT}/*/*")
    yield from folder.glob(f"{SHOWN}/*.html")
    yield from (folder / RACE_WINDOW).parent.glob("*")
    yield from folder.glob(STATE)


def _of_logs(folder: Path) -> Iterator[Path]:
    yield from logs_in(folder, OURS, ".toml", *blackbox.ENDINGS)


def gathered(folders: Iterable[Path], into: Path) -> int:
    """Lays out in `into` all that the site shows of these folders of runs, as it is to lie there:
    links to what goes as it is, and the few files that are made for it. Says how many."""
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
        clusters = folder / MACHINES.name
        for part in (folder, *sorted(clusters.glob("*"))):
            for path in _of_runs(part):
                add(path, into / at / path.relative_to(folder))
            for log in part.glob("*.log"):
                there = into / at / log.relative_to(folder).with_suffix(".progress")
                count += _settings(log.with_suffix(".progress"), there)
        for path in _of_logs(folder.parent / LOGS):
            add(path, into / LOGS / path.relative_to(folder.parent / LOGS))
        room = folder / BACKDROP
        if room.is_file() and not (into / RUNS / READY).exists():
            (into / RUNS).mkdir(parents=True, exist_ok=True)
            keep(folder, into / RUNS / READY)
            _as_old_as(room, into / RUNS / READY)
            count += 1
    return count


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


def command(there: Site, folder: Path) -> list[str]:
    ssh = ["ssh", "-o", "BatchMode=yes", "-o", "ConnectTimeout=20"]
    ssh += (
        ["-i", str(Path(there.key).expanduser()), "-o", "IdentitiesOnly=yes"] if there.key else []
    )
    # Whole files under their own names once they arrived, readable there, older ones left alone.
    how = ["-rtLz", "--update", "--omit-dir-times", "--chmod=D755,F644", "--stats"]
    return ["rsync", *how, "-e", " ".join(ssh), f"{folder}/", there.to]


def publish(there: Site, folders: Sequence[Path]) -> int:
    """Sends what is new, and says how many files that were."""
    with tempfile.TemporaryDirectory(prefix="air65-site-") as made:
        gathered(folders, Path(made))
        try:
            done = subprocess.run(
                command(there, Path(made)),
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
    args = parser.parse_args()
    folders = trainings()
    if args.list:
        with tempfile.TemporaryDirectory(prefix="air65-site-") as made:
            gathered(folders, Path(made))
            files = sorted(path for path in Path(made).rglob("*") if path.is_file())
            for path in files:
                print(f"{path.stat().st_size:12,}  {path.relative_to(made)}")
            print(f"{sum(path.stat().st_size for path in files) / 1e6:,.0f} MB, {len(files)} files")
        return
    try:
        there = site()
        if there is None:
            sys.exit("~/.config/air65/site.toml doesn't say where the site is: see --help")
        print(f"Sent {publish(there, folders)} files")
    except PublishError as error:
        sys.exit(str(error))


if __name__ == "__main__":
    main()
