"""What the dashboard's tests share: runs left in a folder as trainings leave them, replay pages
as they are written, a stand-in for the program that flies a pilot again, and a dashboard of all
of them."""

import contextlib
import hashlib
import json
import os
import shutil
import socket
import sys
import time
from collections.abc import Callable, Iterable, Iterator, Mapping, Sequence
from pathlib import Path
from typing import Any
from urllib.error import URLError
from urllib.request import urlopen

import numpy as np
import pytest
import torch

from air65.clusters.fetch import STATE, File, Seen
from air65.clusters.record import GONE, RUNNING, WAITING, Record
from air65.clusters.site import Site
from air65.clusters.slurm import Queued
from air65.dashboard.dashboard import Dashboard
from air65.dashboard.flying import Station
from air65.dashboard.jobs import Jobs
from air65.dashboard.machine import Machine
from air65.dashboard.runs import Run, Runs
from air65.pilots.circuit_link import CIRCUIT_LOOK
from air65.pilots.policy import Policy
from air65.records.pages import filled
from air65.training.journal import NUMBERS, Journal
from air65.training.ppo import FRAMES, Progress, line_of_progress, save_policy, save_progress
from air65.training.train_circuit import Lesson
from air65.trials.racers import Raced
from air65.trials.replay import PAGE as REPLAY_PAGE

DRONES = 32768
PRINTS_EVERY = 5  # updates, at two seconds each: a line every ten seconds
PATIENCE_S = 20.0  # for what another thread or program is about to do
# What a training that learns well notes of its learning, in the order of the journal's NUMBERS.
LEARNS_WELL = dict(zip(NUMBERS, (0.018, 0.8, 0.1, 0.15, 1.2), strict=True))
STARTED_WITH = ["/somewhere/bin/air65", "train-circuit", "--out", "runs/p.pt", "--updates", "3000"]
Each = float | Callable[[int], float]  # a number of every line, or one asked for each update
CLUSTER = Site("Cluster", "somewhere", "/scratch/air65", {"time": "04:00:00"})
FETCH_TAKES_S = 2.0
SENT_WITH = ["train-circuit", "--seed=1", "--tune", "my own.txt"]


class Left:
    """Leaves runs in a folder as trainings do."""

    def __init__(self, folder: Path):
        self.folder = folder
        folder.mkdir(parents=True)

    def elsewhere(self, place: str) -> "Left":
        """Another folder of runs, in a place of that name beside this one's."""
        return Left(self.folder.parent.parent / place / "runs")

    def within(self, name: str) -> "Left":
        """A folder of runs inside this one, as a batch of trainings is kept together."""
        return Left(self.folder / name)

    def copied(self, place: str) -> "Left":
        """A copy of this folder as it is now, in a place of that name beside its own."""
        copy = self.elsewhere(place)
        shutil.copytree(self.folder, copy.folder, dirs_exist_ok=True)
        return copy

    @staticmethod
    def line(
        update: int, elapsed_s: float | None = None, took_s: float = 10.0, **each_second: float
    ) -> str:
        """A line of progress as ppo.py itself writes it, after two seconds for each update
        unless it is told how long. `took_s` is how long its last few updates took."""
        told = {"reward": 5.0, "gates": 3.0, "crashes": 0.05, "gave_up": 0.001} | each_second
        elapsed = 2.0 * update if elapsed_s is None else elapsed_s
        frames = PRINTS_EVERY * FRAMES * DRONES  # flown since the last line
        return line_of_progress(elapsed, update, frames / took_s, list(told.values()), 0.3, 1e-4)

    @staticmethod
    def test(circuit: str, finished: int, run_s: float = 9.5, drones: int = 1000) -> str:
        """How a test went, as racers.py says it."""
        return str(Raced(circuit, drones, 10, finished, run_s, run_s - 1.0, run_s / 3.4, 13.5))

    def log(self, name: str, lines: Iterable[str]) -> Path:
        path = self.folder / f"{name}.log"
        path.write_text("".join(f"{line}\n" for line in lines), encoding="utf-8")
        return path

    def saved(
        self, name: str, lesson: Lesson, updates: int, elapsed_s: float | None = None
    ) -> Path:
        """What a training saves beside its log: its pilot, and what it goes on from."""
        pilot = self.folder / f"{name}.pt"
        policy = Policy(look=CIRCUIT_LOOK)
        save_policy(policy, pilot)
        adam = torch.optim.Adam(policy.parameters())
        for table in policy.parameters():
            table.grad = torch.zeros_like(table)
        adam.step()  # so that it has something to go on from
        took = 2.0 * updates if elapsed_s is None else elapsed_s
        learned = policy.state_dict(), adam.state_dict()
        save_progress(pilot, Progress(repr(lesson), *learned, 1e-4, updates, took))
        return pilot

    def journal(
        self,
        name: str,
        updates: Iterable[int],
        start: int = 0,
        code: str = "0abc123",
        changed: bool = False,
        noted: Mapping[str, Each] | None = None,
    ) -> Path:
        """What a training that starts from update `start` adds to its journal: where it came
        from, and at each of `updates` the numbers of its learning, which are those of one that
        learns well but for the ones that `noted` gives. The journal."""
        kept = Journal(self.folder / f"{name}.pt")
        kept.begin(start, command=STARTED_WITH, code=code, changed=changed, torch="2.9.1")
        numbers: dict[str, Each] = {**LEARNS_WELL, **(noted or {})}
        for update in updates:
            now = {k: v(update) if callable(v) else v for k, v in numbers.items()}
            kept.add("step", update=update, **now)
        assert kept.path
        return kept.path

    def run(
        self,
        name: str,
        lesson: Lesson,
        upto: int | None = None,
        then: Sequence[str] = (),
        noted: Mapping[str, Each] | None = None,
        **each_second: Each,
    ) -> Path:
        """A whole run as far as update `upto`, or through all its updates: its lines, the last
        one a few updates before where it saved, and `then` what it printed after them, such as
        its tests. A number that is given as a function is asked for each line's update. With
        `noted` it kept a journal, with those numbers of its learning in place of the ones of a
        training that learns well. Its pilot's file."""
        upto = lesson.updates if upto is None else upto
        lines = []
        for update in range(PRINTS_EVERY, upto, PRINTS_EVERY):
            now = {
                k: v if isinstance(v, (int, float)) else v(update) for k, v in each_second.items()
            }
            lines.append(self.line(update, **now))
        self.log(name, [*lines, *then])
        if noted is not None:
            self.journal(name, range(PRINTS_EVERY, upto, PRINTS_EVERY), noted=noted)
        return self.saved(name, lesson, upto)

    def fetched(
        self,
        trainings: Mapping[str, str | tuple[str, str]],
        site: Site = CLUSTER,
        every_s: float | None = 60.0,
        ago_s: float = 0.0,
        ahead_s: float = 0.0,
        began_s_ago: float = 3600.0,
        tries: int = 1,
        queued: Queued | None = None,
    ) -> float:
        """Leaves in this folder what `air65 cluster fetch` does beside the files of a cluster's
        trainings: what the queue there knew of each when it was asked, which is its state, or that
        and why. The fetch was over `ago_s` seconds ago, and was told to go on every `every_s`.
        This computer's clock is `ahead_s` ahead of the cluster's, on which all of its times are,
        those of the files here too: each was last written a second before the queue was asked.
        `queued` is the job of each one that runs, in place of one with an hour left. The time that
        the fetch was over, by this computer's clock."""
        came = time.time() - ago_s
        at = came - ahead_s - FETCH_TAKES_S
        for file in self.folder.iterdir():
            os.utime(file, (at - 1.0, at - 1.0))
        seen = Seen(at)
        for name, told in trainings.items():
            state, why = (told, "") if isinstance(told, str) else told
            left_as = RUNNING if state == GONE else state  # by a job that could say no more
            record = Record(name, SENT_WITH, "0abc123", "e", at - 7200.0, left_as, why)
            if state != WAITING or (self.folder / f"{name}.log").exists():
                record.tries, record.began, record.node = tries, at - began_s_ago, "gpu04"
            if state in (RUNNING, WAITING):
                going = state == RUNNING
                job = Queued("77_0", going, 3600.0 if going else None, "gpu04" if going else None)
                seen.queue[name] = queued if going and queued else job
            seen.records[name] = record
            if (self.folder / f"{name}.pt").exists():
                seen.files[f"{name}.pt"] = File(at - 1.0, 100)
        path = self.folder / STATE
        path.write_text(json.dumps(seen.told(site.name, every_s)), encoding="utf-8")
        os.utime(path, (came, came))
        return came

    def race_window(self, pilot: Path, **changed: object) -> None:
        """Leaves a pilot beside the runs for the race window, as a training that did well does:
        what is said of that file there, where it is called cam9. Every condition of its tests
        is said, and all but its delays are what a training has that is not told otherwise."""
        usual = vars(Lesson(("track1",)).conditions)
        told = {
            "name": "cam9",
            "by_camera": True,
            "conditions": usual | {"video_frames": [4, 8], "stick_frames": [1, 3]},
            "tested": {"track1": self.test("track1", 872, run_s=9.26).removeprefix("track1: ")},
            "policy_sha256": hashlib.sha256(pilot.read_bytes()).hexdigest(),
            "written": "2026-12-23T23:13:29+00:00",
        }
        folder = self.folder / "latest"
        folder.mkdir(exist_ok=True)
        (folder / "pipes.json").write_text(json.dumps(told | changed), encoding="utf-8")

    def look(self, alive: Sequence[str] = (), quiet_s: float = 5.0) -> tuple[list[Run], float]:
        """Every run in the folder as the dashboard reads it, `quiet_s` after the newest log last
        grew, with the time it is then. A program is still writing the ones named in `alive`."""
        now = max(log.stat().st_mtime for log in self.folder.glob("*.log")) + quiet_s
        writing = {self.folder / f"{name}.log": now - 3600.0 for name in alive}
        return Runs([self.folder]).look(now, writing), now

    def one(self, name: str, alive: bool = False, quiet_s: float = 5.0) -> tuple[Run, float]:
        """That run out of look()."""
        runs, now = self.look([name] if alive else [], quiet_s)
        return next(run for run in runs if run.name == name), now


@pytest.fixture
def left(tmp_path: Path) -> Left:
    """Leaves runs in a folder of their own."""
    return Left(tmp_path / "here" / "runs")


class StandIn:
    """The stand-in for the program that flies a pilot again: stand_in.py, with its notes."""

    def __init__(self, notes: Path):
        self.notes = notes
        notes.mkdir()
        self.program = (sys.executable, str(Path(__file__).with_name("stand_in.py")), str(notes))
        self.will("fly")

    def will(self, to_do: str) -> None:
        """What it does from now on: "fly", "crash" or "wait"."""
        (self.notes / "to_do").write_text(to_do, encoding="utf-8")

    def go(self) -> None:
        """Lets the ones that wait fly."""
        (self.notes / "go").write_text("", encoding="utf-8")

    @property
    def asked(self) -> list[str]:
        """Each flight it was started for, as "kind pilot track"."""
        asked = self.notes / "asked"
        return asked.read_text(encoding="utf-8").splitlines() if asked.exists() else []


@pytest.fixture
def stand_in(tmp_path: Path) -> StandIn:
    return StandIn(tmp_path / "stand-in")


@pytest.fixture
def jobs(stand_in: StandIn, tmp_path: Path) -> Iterator[Jobs]:
    """Has flights made by the stand-in, and kept in a folder of their own."""
    jobs = Jobs(tmp_path / "kept", stand_in.program)
    yield jobs
    jobs.close()


@pytest.fixture
def station(tmp_path: Path) -> Iterator[Station]:
    """The ground station of a dashboard, at a port that nothing listens at, until a test starts
    the stand-in for its program."""
    with socket.socket() as ours:
        # Bound and not listened at until the test is over. The stand-in can take it, for both say
        # that they share, and the system gives it to nobody else: to no other test's server, and
        # to no connection from here, which would then reach itself.
        ours.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
        ours.bind(("127.0.0.1", 0))
        port = ours.getsockname()[1]
        program = (sys.executable, str(Path(__file__).with_name("stand_in_station.py")))
        station = Station(
            tmp_path / "kept", port, env=os.environ | {"SAID_BY": "test"}, program=program
        )
        yield station
        with contextlib.suppress(URLError):  # nothing was started
            urlopen(f"http://127.0.0.1:{port}/end", timeout=PATIENCE_S).close()


@pytest.fixture
def board(left: Left, jobs: Jobs, station: Station) -> Dashboard:
    """A dashboard of the runs that `left` leaves. It does not look at the machine: a test says
    what is seen of it."""
    return Dashboard([left.folder], Machine(disk=left.folder), jobs, station)


@pytest.fixture
def replay_page() -> Callable[..., Path]:
    """Writes a page as replay.py fills it in: of a track by its title and of pilots by their
    names, with nothing flown in it, last written `age_s` ago."""

    def write(path: Path, track: str, pilots: Sequence[str], age_s: float = 0.0) -> Path:
        teams = [{"name": name, "poses": "", "laps": [], "ended": []} for name in pilots]
        path.parent.mkdir(parents=True, exist_ok=True)
        race = {"title": track, "records": {}, "teams": teams}
        path.write_text(filled(REPLAY_PAGE, MODEL="", RACE=race), encoding="utf-8")
        then = time.time() - age_s
        os.utime(path, (then, then))
        return path

    return write


@pytest.fixture
def until() -> Callable[..., None]:
    """Waits for what another thread or program is about to do."""

    def wait(done: Callable[[], object], what: str, within_s: float = PATIENCE_S) -> None:
        end = time.monotonic() + within_s
        while not done():
            assert time.monotonic() < end, f"still waiting for {what}"
            time.sleep(0.01)

    return wait


@pytest.fixture
def keep(left: Left) -> Callable[..., Path]:
    """Keeps a run as `air65 best-run` does."""

    def kept(name: str, told: dict[str, Any], seen: np.ndarray | None = None) -> Path:
        folder = left.folder / "best" / name
        folder.mkdir(parents=True)
        (folder / "run.json").write_text(json.dumps(told), encoding="utf-8")
        if seen is not None:
            np.save(folder / "seen.npy", seen)
        return folder

    return kept
