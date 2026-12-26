"""Keeps the flight logs: makes some of each new pilot, files them, copies them to Drive.

    air65 logbook                               goes on until Ctrl-C
    air65 logbook --sign-in client_secret.json  connects Google Drive, once

It looks every minute. When a training that flies by camera is finished, its pilot flies each track
it was tested on once more, from the floor to the landing, on the processor and at low priority. The
logs of all flights that are over go into folders by track, passed and failed, and a copy of each
goes to the same folders in Google Drive, once somebody has signed in there, with its video. So does
what is new of the other files that git doesn't have, such as trainings: see store.py. A site on the
internet is sent what the trainings do every half minute, and all it shows every five: see
publish.py. When there is nothing else to do, it draws what the network saw in the best and the
newest simulated flight of each track.

Nothing is ever deleted, here or in Drive. What was copied once isn't copied again, also if somebody
deleted it there. Without a network the copies wait.
"""

import argparse
import contextlib
import os
import signal
import subprocess
import sys
import threading
import time
import traceback
from collections.abc import Iterable, Sequence
from pathlib import Path

import torch

from air65.records import blackbox
from air65.records.drive import Drive, DriveError, client_of, sign_in
from air65.records.flightlog import logs_in
from air65.records.store import Store, store, trainings
from air65.records.store import kept as noted
from air65.tracks.layouts import names
from air65.trials.filing import file_away, put_back, settled
from air65.trials.playable import OURS, log_of, verdict

from .dashboard import kept
from .flights import pilot_of
from .machine import Machine
from .played import Played
from .publish import SITE_EVERY_S, WHOLE_EVERY_S, PublishError, publish, site
from .runs import Run, Runs
from .saved import fingerprint

COPIED = (OURS, ".toml", ".mkv", *blackbox.ENDINGS)  # of what is in the folder of logs
OTHERS = "Other flights"  # the folder in Drive for what isn't filed by track here
REMOTE = (sys.executable, "-m", "air65", "remote")  # the program that flies one
NICE = 15  # of 19: it gives way to everything else on the machine
LOOKS_EVERY_S = 10.0  # at this computer, for that site
LONGEST_S = 900.0  # a flight takes under a minute


class Noted:
    """What was done already, a line for each, in a file."""

    def __init__(self, path: Path) -> None:
        self.path, self.new = path, not path.exists()
        self._lines = set() if self.new else set(path.read_text(encoding="utf-8").splitlines())

    def __contains__(self, line: str) -> bool:
        return line in self._lines

    def add(self, *lines: str) -> None:
        self._lines.update(lines)
        self.path.parent.mkdir(parents=True, exist_ok=True)
        with self.path.open("a", encoding="utf-8") as to:
            to.writelines(f"{line}\n" for line in lines)


def _say(words: str) -> None:
    print(f"{time.strftime('%Y-%m-%d %H:%M:%S')}  {words}", flush=True)


def _mark(run: Run, circuit: str) -> str:
    return f"{fingerprint(pilot_of(run))} {circuit}"


class Flying:
    """Flies the pilots of finished trainings. The first time, only the newest of them."""

    def __init__(self, logs: Path, kept: Path, program: Sequence[str] = REMOTE) -> None:
        self.logs, self.program = logs, tuple(program)
        self.flown, self.apart = Noted(kept / "flown.txt"), kept / "in-the-air"

    def due(self, runs: Iterable[Run], now: float) -> list[tuple[Run, str]]:
        """The flights that are still to be made, those of the newest pilot first."""
        there = [
            run
            for run in sorted(runs, key=lambda run: -run.written)
            if run.state(now) == "finished"
            and run.settings.get("by_camera")
            and pilot_of(run).is_file()
        ]
        tested = {run.key: {test.circuit: 0 for test in run.tests()}.keys() for run in there}
        flights = [(run, name) for run in there for name in tested[run.key] if name in names()]
        if self.flown.new and flights:
            newest = flights[0][0]
            self.flown.add(*(_mark(run, name) for run, name in flights if run is not newest))
            self.flown.new = False
        return [(run, name) for run, name in flights if _mark(run, name) not in self.flown]

    def fly(self, run: Run, circuit: str) -> None:
        """One flight. Its log is written elsewhere until it is whole."""
        settings, pilot = run.settings, pilot_of(run)
        asked = [*self.program, str(pilot), "--simulate", "--circuit", circuit, "--device", "cpu"]
        asked += ["--log", str(self.apart), "--tune", str(settings.get("tune", "simulator"))]
        if (tilt := settings.get("conditions.camera_deg")) is not None:
            asked += ["--camera-deg", str(tilt)]
        self.apart.mkdir(parents=True, exist_ok=True)
        for old in self.apart.iterdir():  # of a flight that was cut short
            old.unlink()
        hidden = os.environ | {"CUDA_VISIBLE_DEVICES": ""}  # it cannot see the graphics card
        try:
            done = subprocess.run(
                asked, env=hidden, capture_output=True, text=True, timeout=LONGEST_S, check=False
            )
            said, code = (done.stdout + done.stderr).strip().splitlines(), done.returncode
        except subprocess.TimeoutExpired:
            said, code = ["it took too long"], 1
        self.flown.add(_mark(run, circuit))
        if code:
            _say(f"{run.name} could not fly {circuit}: {said[-1] if said else code}")
            return
        self.logs.mkdir(parents=True, exist_ok=True)
        for one in sorted(self.apart.iterdir()):
            os.utime(one)  # it is new there
            (self.logs / one.name).write_bytes(one.read_bytes())
        _say(f"{run.name} flew {circuit}")


def about(path: Path) -> str:
    """What stands beside a log in Drive."""
    run = log_of(path) if path.suffix == OURS else None
    if not run:
        return ""
    found, listed = verdict(run), run.listed
    points = f"{found.points} of {found.most} points" if found.most else ""
    best = f"three laps in {listed['best_s']:.2f} s" if listed["best_s"] else ""
    said = (points, listed["pilot"], best, listed["ended"], listed["source"].lower())
    return ", ".join(part for part in said if part)


class Copying:
    """Copies the logs in a folder to Drive."""

    def __init__(self, logs: Path, kept: Path, drive: Drive) -> None:
        self.logs, self.drive = logs, drive
        self.copied = Noted(kept / "in-drive.txt")

    def copy(self) -> int:
        """Copies what is new, and says how many that were. Raises DriveError if it can't."""
        new = [
            (path, f"{path.stat().st_size} {path.name}")
            for path in logs_in(self.logs, *COPIED)
            if settled(path)
        ]
        new = [(path, mark) for path, mark in new if mark not in self.copied]
        if not new or not self.drive.signed_in:
            return 0
        there, count = {f"{one.size} {one.name}" for one in self.drive.files()}, 0
        for path, mark in new:
            if mark not in there:
                try:
                    words = about(path)
                except (ValueError, KeyError, TypeError, IndexError):  # a log that can't be judged
                    words = ""
                self.drive.put(path, path.parent.relative_to(self.logs).parts or (OTHERS,), words)
                count += 1
            self.copied.add(mark)
        return count


class Publishing:
    """Keeps the site on the internet up to date, if there is one. It has a thread of its own: a
    flight or a large file for Drive takes minutes, and until then the site would call this computer
    out of touch."""

    def __init__(self, kept: Path) -> None:
        self._kept, self._trouble = kept, ""
        self._whole_due = 0.0  # by the monotonic clock
        self.machine = Machine(Path.cwd(), LOOKS_EVERY_S)

    def start(self) -> None:
        self.machine.start()
        threading.Thread(target=self._keep_on, name="site", daemon=True).start()

    def _keep_on(self) -> None:
        while True:
            began = time.monotonic()
            try:
                self.look()
            except Exception:  # noqa: BLE001 (one file that can't be read must not end this for good)
                traceback.print_exc()
            time.sleep(max(SITE_EVERY_S - (time.monotonic() - began), 1.0))

    def look(self) -> None:
        """Sends what is new, once: all of it if that is due, or else what the trainings did."""
        now, began = "", time.monotonic()
        whole = began >= self._whole_due
        try:
            if there := site():
                seen = self.machine.seen
                count = publish(there, trainings(), self._kept, seen, whole=whole)
                if whole:
                    self._whole_due = began + WHOLE_EVERY_S
                    if count:
                        _say(f"sent {count} files to the site")
        except (PublishError, OSError) as error:
            now = str(error)
        if now != self._trouble:
            _say(now or "the site gets its files again")
            self._trouble = now


class Drawing:
    """Draws the pictures of the best and the newest simulated flight of each track."""

    def __init__(self, played: Played) -> None:
        self._played, self._failed = played, set[Path]()

    def look(self) -> bool:
        """Draws those of one flight, if any are still to be drawn. True if it tried."""
        run = next((run for run in self._played.undrawn() if run.path not in self._failed), None)
        if run is None:
            return False
        began = time.monotonic()
        try:
            self._played.draw(run)
            _say(f"drew the pictures of {run.path.name} in {time.monotonic() - began:.0f} s")
        except (OSError, ValueError, KeyError, RuntimeError, subprocess.SubprocessError) as error:
            self._failed.add(run.path)  # once is enough until it is started again
            _say(f"can't draw the pictures of {run.path.name}: {error}")
        return True


def keep_on(
    runs: Runs,
    logs: Path,
    flying: Flying | None,
    drawing: Drawing,
    copying: Copying,
    files: Store,
    every: float,
) -> None:
    """Looks after the logs until the program is ended."""
    trouble = ""
    while True:
        for path in file_away(logs):
            _say(f"filed {path.relative_to(logs)}")
        try:
            if count := copying.copy():
                _say(f"copied {count} to Google Drive")
            if files.drive.signed_in and ((done := files.send()).files or done.failed):
                _say(f"stored {done.told()}")
            now = ""
        except (DriveError, OSError, ValueError) as error:
            now = str(error)
        if now != trouble:
            _say(now or "Google Drive works again")
            trouble = now
        due = flying.due(runs.look(time.time()), time.time()) if flying else []
        if flying and due:
            flying.fly(*due[0])
        elif not drawing.look():
            time.sleep(every)


def _connect(path: Path) -> None:
    def show(address: str, code: str) -> None:
        print(f"Open {address} on any device, and type this code:\n\n    {code}\n", flush=True)

    try:
        sign_in(client_of(path), show)
    except (OSError, ValueError, DriveError) as error:
        sys.exit(f"Google Drive isn't connected: {error}")
    print("Google Drive is connected.")


def _asked_to_go(_signal: int, _frame: object) -> None:
    raise KeyboardInterrupt


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("--runs", type=Path, nargs="+", metavar="FOLDER")
    parser.add_argument("--logs", type=Path, default=Path("logs"), help="where flight logs are")
    parser.add_argument("--every", type=float, default=60.0, metavar="SECONDS")
    parser.add_argument("--kept", type=Path, default=kept(), help="where it notes what was done")
    parser.add_argument("--no-flights", action="store_true", help="only file and copy")
    parser.add_argument(
        "--sign-in", type=Path, metavar="FILE", help="the client's file from Google Cloud Console"
    )
    parser.add_argument(
        "--put-back", action="store_true", help="only move all filed logs back out of the folders"
    )
    args = parser.parse_args()
    if args.put_back:
        print(f"{put_back(args.logs)} files are back in {args.logs}")
        return
    if args.sign_in:
        _connect(args.sign_in)
        return
    os.environ["CUDA_VISIBLE_DEVICES"] = ""  # the card belongs to the trainings
    with contextlib.suppress(AttributeError):  # Windows has no nice()
        os.nice(NICE)
    torch.set_num_threads(1)  # the trainings come first
    signal.signal(signal.SIGTERM, _asked_to_go)  # so that kill ends it as Ctrl-C does
    logs = args.logs.resolve()
    flying = None if args.no_flights else Flying(logs, args.kept)
    copying = Copying(logs, args.kept, Drive())
    _say(f"looking after {logs}")
    with contextlib.suppress(KeyboardInterrupt):
        files = store(Path.cwd(), noted())
        Publishing(args.kept).start()
        keep_on(
            Runs(args.runs or trainings()),
            logs,
            flying,
            Drawing(Played(trainings(), args.kept, copying.drive)),
            copying,
            files,
            args.every,
        )


if __name__ == "__main__":
    main()
