"""Keeps the project's files in Google Drive, so that any computer can go on with them.

    air65 store                        what is here, what is in Drive, and what differs
    air65 store --send                 copies to Drive what is new here
    air65 store --fetch                brings what is new there, but for files over 50 MB
    air65 store --fetch 'runs/rooms/*' brings those, however large they are

These are the files that git doesn't have: the trainings with their pilots, logs and saved states in
`runs`, those of other worktrees, and whatever other folders ~/.config/air65/places.toml names, such
as `"real rooms" = "~/real-places"`. In Drive each is a folder in "Air65", and the files in it are
where they are here. The flight logs are in Drive too, but the logbook looks after those.

Programs work with the files on this computer, never with those in Drive. A file that differs goes
the way of the newer one, and nothing is ever deleted, here or there. `air65 logbook` sends what is
new by itself. Sign in once with `air65 logbook --sign-in`, see "Flight logs" in the README.
"""

import argparse
import contextlib
import hashlib
import json
import os
import shutil
import subprocess
import sys
import tempfile
import threading
import time
import tomllib
from collections.abc import Callable, Iterator, Sequence
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass, field
from fnmatch import fnmatch
from pathlib import Path

try:
    import fcntl
except ImportError:  # on Windows
    fcntl = None

from .drive import HOME, LOGS, Drive, DriveError, Kept, md5_of, secrets

MARK = "files"  # tells these files in Drive from the flight logs
RUNS = "runs"
OF = "runs of "  # and then the worktree whose they are
ELSEWHERE = Path(RUNS, "elsewhere")  # where those are on a computer without that worktree
BESIDE = "air65-files"  # in the home folder: the other places, where places.toml doesn't name them
SKIPPED = {"__pycache__", ".git", ".venv", ".ipynb_checkpoints"}
UNFINISHED = {".lock", ".part", ".pyc"}
SETTLED_S = 120.0  # a file that was written to since is perhaps still being written
LIVE_S = (
    1800.0  # what a running training leaves is sent this often
)
LARGE = 50 << 20  # bytes: above it, a file is brought only when it is asked for by name
AT_ONCE = 8
FIRST = {".pt", ".progress", ".journal", ".log"}  # what a training leaves goes before the rest
TRIES = 3

type Way = tuple[str, ...]  # a place, the folders in it and the file


def places(root: Path, told: Path | None = None) -> dict[str, Path]:
    """The folders whose files are kept, by the names that they have in Drive."""
    found = {RUNS: root / RUNS}
    for folder in sorted((root / ELSEWHERE).glob("*")):
        found[OF + folder.name] = folder
    for folder in sorted(root.glob(f".worktrees/*/{RUNS}")):
        found[OF + folder.parent.name] = folder
    beside = {folder.name: folder for folder in sorted((Path.home() / BESIDE).glob("*"))}
    told = told or secrets().with_name("places.toml")
    with contextlib.suppress(FileNotFoundError):
        for name, folder in tomllib.loads(told.read_text(encoding="utf-8")).items():
            if name in (found.keys() | {LOGS[-1]}) or not _plain((name,)):
                raise ValueError(f"{told}: {name} can't be the name of a place")
            found[name] = Path(folder).expanduser()
    return beside | found


def trainings(root: Path = Path()) -> list[Path]:
    """The folders of runs, for programs that aren't told any."""
    there = [root / RUNS, *sorted((root / ELSEWHERE).glob("*"))]
    return there + sorted(root.glob(f".worktrees/*/{RUNS}"))


def _plain(way: Way) -> bool:
    """Whether these are names only, so that no file from Drive can land outside its place."""
    return all(name not in ("", ".", "..") and not set(name) & {"/", "\\", "\0"} for name in way)


def in_git(root: Path) -> set[str]:
    """What GitHub has: the name that git gives the contents of each file there."""
    asked = ["git", "rev-list", "--objects", "--remotes"]
    try:
        done = subprocess.run(asked, cwd=root, capture_output=True, text=True, check=True)
    except (OSError, subprocess.CalledProcessError):
        return set()
    return {line.split(" ", 1)[0] for line in done.stdout.splitlines()}


def _git_name(path: Path) -> str:
    held = path.read_bytes()
    return hashlib.sha1(b"blob %d\0" % len(held) + held, usedforsecurity=False).hexdigest()


class Notes:
    """What is known of each file here, so that only new ones are read again: its size, when it was
    written, and what it was found to be: its md5 once it is in Drive as well, or why it needn't
    be."""

    def __init__(self, path: Path) -> None:
        self.path, self._lock = path, threading.Lock()
        self._known: dict[str, list[str | int]] = {}
        with contextlib.suppress(FileNotFoundError, ValueError):
            self._known = json.loads(path.read_text(encoding="utf-8"))

    def of(self, way: Way, stat: os.stat_result) -> str:
        """What it was found to be, or nothing if it is new or was written to since."""
        known = self._known.get("/".join(way))
        fresh = known and known[:2] == [stat.st_size, stat.st_mtime_ns]
        return str(known[2]) if known and fresh else ""

    def last(self, way: Way) -> str:
        """The same, also if it was written to since."""
        known = self._known.get("/".join(way))
        return str(known[2]) if known else ""

    def add(self, way: Way, stat: os.stat_result, found: str) -> None:
        with self._lock:
            self._known["/".join(way)] = [stat.st_size, stat.st_mtime_ns, found]

    def keep(self) -> None:
        with self._lock:
            self.path.parent.mkdir(parents=True, exist_ok=True)
            part = self.path.with_suffix(".part")
            part.write_text(json.dumps(self._known), encoding="utf-8")
            part.replace(self.path)


@dataclass
class Done:
    """What came of sending or fetching."""

    files: int = 0
    size: int = 0
    failed: list[str] = field(default_factory=list)
    older: list[str] = field(default_factory=list)  # left as they are: the other side's is newer

    def told(self) -> str:
        words = f"{self.files} files, {self.size / 1e6:,.1f} MB"
        if self.failed:
            words += f"; {len(self.failed)} not: {self.failed[0]}"
        return words


IN_GIT, IN_RUNS = "in git", "in runs"


class Store:
    """The files here and those in Drive."""

    def __init__(self, root: Path, kept: Path, drive: Drive, told: Path | None = None) -> None:
        self.root, self.drive = root, drive
        self.places, self.notes = places(root, told), Notes(kept / "files.json")
        self._told = told
        self._git: set[str] | None = None
        self._live: dict[Way, float] = {}  # when each file of a running training was last sent

    def here(self) -> Iterator[tuple[Way, Path]]:
        """Every file in the places, but for what programs make again by themselves."""
        apart = {self.root / ELSEWHERE}
        for name, place in self.places.items():
            for folder, inside, files in os.walk(place):
                inside[:] = sorted(
                    one
                    for one in inside
                    if one not in SKIPPED
                    and Path(folder, one) not in apart
                    and not Path(folder, one, "pyvenv.cfg").exists()  # installed programs
                )
                for file in sorted(files):
                    path = Path(folder, file)
                    if path.suffix not in UNFINISHED and not path.is_symlink() and path.is_file():
                        yield (name, *path.relative_to(place).parts), path

    def new(self) -> list[tuple[Way, Path]]:
        """What isn't known to be in Drive, the pilots and logs first, the large files last."""
        found = []
        for way, path in self.here():
            with contextlib.suppress(FileNotFoundError):
                stat = path.stat()
                due = _settled(stat) or (
                    path.suffix in FIRST and time.time() - self._live.get(way, 0.0) > LIVE_S
                )
                if due and not self.notes.of(way, stat):
                    found.append((stat.st_size, way, path))
        found.sort(
            key=lambda one: (one[0] > LARGE, _rank(one[1]), one[2].suffix not in FIRST, one[0])
        )
        return [(way, path) for _, way, path in found]

    def _needless(self, way: Way, path: Path, md5: str) -> str:
        """Why a file needn't be in Drive, if there is a reason: it is part of a copy of the code
        that git has too, or `runs` has the same file in the same place."""
        if way[0].startswith(OF):
            twin = self.places[RUNS].joinpath(*way[1:])
            with contextlib.suppress(FileNotFoundError):
                if twin.stat().st_size == path.stat().st_size and md5_of(twin) == md5:
                    return IN_RUNS
        place = self.places[way[0]]
        for folder in path.parents:
            if folder == place:
                return ""
            if (folder / "src" / "air65").is_dir():
                if self._git is None:
                    self._git = in_git(self.root)
                return IN_GIT if _git_name(path) in self._git else ""
        return ""

    def send(self, say: Callable[[str], None] = lambda _: None) -> Done:
        """Copies to Drive what is new here, unless another program is at it: two would each make
        a file of the same name there. DriveError if it can't be reached at all."""
        self.notes.path.parent.mkdir(parents=True, exist_ok=True)
        with self.notes.path.with_suffix(".lock").open("w") as mine:
            try:
                if fcntl:
                    fcntl.flock(mine, fcntl.LOCK_EX | fcntl.LOCK_NB)
            except BlockingIOError:
                return Done()
            return self._send_new(say)

    def _send_new(self, say: Callable[[str], None]) -> Done:
        self.places = places(self.root, self._told)
        new, done, lock = self.new(), Done(), threading.Lock()
        if not new:
            return done
        there = _by_way(self.drive.files())

        def one(item: tuple[Way, Path]) -> None:
            way, path = item
            try:
                if _settled(path.stat()):
                    sent = self._send(way, path, there.get(way))
                else:
                    self._live[way] = time.time()
                    with tempfile.TemporaryDirectory() as still:  # a copy, which stays as it is
                        copy = Path(shutil.copy2(path, still))
                        sent = self._send(way, copy, there.get(way))
            except (DriveError, OSError) as error:
                with lock:
                    done.failed.append(f"{'/'.join(way)}: {error}")
                return
            with lock:
                if sent is None:
                    done.older.append("/".join(way))
                elif sent:
                    done.files, done.size = done.files + 1, done.size + sent
                    if done.files % 100 == 0 or sent > LARGE:
                        say(f"sent {done.files} files, {done.size / 1e6:,.0f} MB")
                        self.notes.keep()

        with ThreadPoolExecutor(AT_ONCE) as pool:
            list(pool.map(one, new))
        self.notes.keep()
        return done

    def _send(self, way: Way, path: Path, there: Kept | None) -> int | None:
        """How many bytes were sent; None if Drive has a newer one."""
        stat = path.stat()
        md5 = md5_of(path)
        if there and there.md5 == md5:
            self.notes.add(way, stat, md5)
            return 0
        if why := self._needless(way, path, md5):
            self.notes.add(way, stat, why)
            return 0
        if there and there.changed > stat.st_mtime + 1:
            return None
        for left in reversed(range(TRIES)):
            try:
                arrived = self.drive.put(path, way[:-1], instead=there.id if there else None)
            except DriveError:
                if not left:
                    raise
                continue
            if arrived != md5:  # it was written to meanwhile: the next look sends it again
                raise DriveError("it changed while it was sent")
            break
        self.notes.add(way, stat, md5)
        return max(stat.st_size, 1)

    def path_of(self, way: Way) -> Path | None:
        """Where a file from Drive belongs here."""
        if len(way) < 2 or not _plain(way):
            return None
        name = way[0]
        if name in self.places:
            return self.places[name].joinpath(*way[1:])
        if name.startswith(OF):
            return self.root.joinpath(ELSEWHERE, name.removeprefix(OF), *way[1:])
        return Path.home().joinpath(BESIDE, *way)

    def missing(self, wanted: Sequence[str] = ()) -> list[tuple[Way, Kept, Path]]:
        """What Drive has and this computer hasn't, or only an older one: those that `wanted` names,
        or without it all but the large ones."""
        found = []
        for way, one in _by_way(self.drive.files()).items():
            name, path = "/".join(way), self.path_of(way)
            asked = any(fnmatch(name, ask) for ask in wanted) if wanted else one.size <= LARGE
            if path is None or not asked:
                continue
            with contextlib.suppress(FileNotFoundError):
                stat = path.stat()
                if self.notes.of(way, stat) == one.md5 or md5_of(path) == one.md5:
                    continue
                if stat.st_mtime >= one.changed:
                    continue
            found.append((way, one, path))
        found.sort(key=lambda item: (_rank(item[0]), item[1].size))
        return found

    def fetch(
        self, wanted: Sequence[str] = (), say: Callable[[str], None] = lambda _: None
    ) -> Done:
        """Brings those files here."""
        self.places = places(self.root, self._told)
        done, lock = Done(), threading.Lock()

        def one(item: tuple[Way, Kept, Path]) -> None:
            way, kept, path = item
            try:
                self.drive.fetch(kept, path)
            except (DriveError, OSError) as error:
                with lock:
                    done.failed.append(f"{'/'.join(way)}: {error}")
                return
            self.notes.add(way, path.stat(), kept.md5)
            with lock:
                done.files, done.size = done.files + 1, done.size + kept.size
                if done.files % 100 == 0:
                    say(f"brought {done.files} files, {done.size / 1e6:,.0f} MB")
                    self.notes.keep()

        with ThreadPoolExecutor(AT_ONCE) as pool:
            list(pool.map(one, self.missing(wanted)))
        self.notes.keep()
        return done


def _settled(stat: os.stat_result) -> bool:
    return time.time() - stat.st_mtime > SETTLED_S


def _rank(way: Way) -> int:
    return 0 if way[0] == RUNS else 1 if way[0].startswith(OF) else 2


def _by_way(files: list[Kept]) -> dict[Way, Kept]:
    """The files in Drive by where they belong. Of two in one place, the newer."""
    return {(*one.folders, one.name): one for one in sorted(files, key=lambda one: one.changed)}


def store(root: Path, kept: Path) -> Store:
    return Store(root, kept, Drive(top=(HOME,), mark=MARK))


def kept() -> Path:
    """Where it notes what it did."""
    return Path(os.environ.get("XDG_CACHE_HOME") or Path.home() / ".cache") / "air65-files"


def _say(words: str) -> None:
    print(words, flush=True)


def main() -> None:
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    way = parser.add_mutually_exclusive_group()
    way.add_argument("--send", action="store_true", help="copy to Drive what is new here")
    way.add_argument(
        "--fetch", nargs="*", metavar="NAME", help="bring what is new there, or what is named"
    )
    parser.add_argument("--root", type=Path, default=Path(), help="the folder of the repository")
    args = parser.parse_args()
    files = store(args.root.resolve(), kept())
    try:
        if args.send:
            done = files.send(_say)
            _say(f"Sent {done.told()}")
        elif args.fetch is not None:
            done = files.fetch(args.fetch, _say)
            _say(f"Brought {done.told()}")
        else:
            _list(files)
            return
    except (DriveError, ValueError) as error:
        sys.exit(str(error))
    if done.failed:
        sys.exit(1)


def _list(files: Store) -> None:
    """Says of each place how much of it is here and in Drive."""
    here, there = dict(files.here()), _by_way(files.drive.files())
    for name in dict.fromkeys(way[0] for way in (*here, *there)):
        mine = [path.stat().st_size for way, path in here.items() if way[0] == name]
        kept = [one.size for way, one in there.items() if way[0] == name]
        _say(
            f"{name}: {len(mine)} files here ({sum(mine) / 1e9:.2f} GB), "
            f"{len(kept)} in Drive ({sum(kept) / 1e9:.2f} GB)"
        )
    _say(f"{len(files.new())} files are new here, {len(files.missing(['*']))} are new in Drive")


if __name__ == "__main__":
    main()
