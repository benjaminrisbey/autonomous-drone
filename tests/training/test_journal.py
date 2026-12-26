"""The journal that a training keeps of itself, and that a training keeps it."""

import json
import math
import os
import subprocess
import sys
import time
from pathlib import Path

import pytest
import torch

from air65 import version
from air65.physics.sim import Sim
from air65.training import journal, ppo, train_circuit
from air65.training.journal import Journal, Told
from air65.training.ppo import load_progress, save_progress
from air65.training.train_circuit import Lesson, train
from shared import there


def read(out: Path) -> Told:
    """What the journal beside a policy says."""
    told = Told()
    for line in journal.beside(out).read_text(encoding="utf-8").splitlines():
        told.take(line)
    return told


def git(folder: Path, *asked: str) -> str:
    """What git answers in a folder, as someone who may commit there."""
    me = ("-c", "user.name=A test", "-c", "user.email=test@example.com", "-c", "commit.gpgsign=no")
    done = subprocess.run(
        ["git", *me, *asked], cwd=folder, capture_output=True, text=True, check=True
    )
    return done.stdout.strip()


def test_a_start_says_where_a_training_came_from(tmp_path):
    out = tmp_path / "p.pt"
    command = ["/somewhere/bin/air65", "train-circuit", "--out", "runs/p.pt"]
    Journal(out).begin(0, command=command, code="0abc123", changed=True, torch="2.9")
    [start] = read(out).starts
    assert (start.update, start.code, start.changed) == (0, "0abc123", True)
    assert start.command == tuple(command)
    assert start.said == "air65 train-circuit --out runs/p.pt"
    assert start.more == {"torch": "2.9"}
    assert time.time() - 60 < there(start.at) <= time.time()


def test_a_step_keeps_its_numbers_by_its_update(tmp_path):
    out = tmp_path / "p.pt"
    kept = Journal(out)
    kept.begin(0)
    kept.add("step", update=5, change=0.012, held=0.25)
    kept.add("step", update=10, change=0.02, held=0.5, one_more=3)
    told = read(out)
    last = {"change": 0.02, "held": 0.5, "one_more": 3.0}  # one it was never told of is kept too
    assert told.steps == {5: {"change": 0.012, "held": 0.25}, 10: last}
    assert told.now == last
    assert Told().now == {}


def test_a_training_that_starts_from_its_first_update_starts_its_journal_anew(tmp_path):
    out = tmp_path / "p.pt"
    kept = Journal(out)
    kept.begin(0, code="0abc123")
    kept.add("step", update=5, change=0.1)
    Journal(out).begin(0, code="1def456")
    told = read(out)
    assert ([start.code for start in told.starts], told.steps) == (["1def456"], {})


def test_a_training_that_goes_on_drops_what_it_wrote_after_it_last_saved(tmp_path):
    out = tmp_path / "p.pt"
    kept = Journal(out)
    kept.begin(0)
    for update in (5, 10, 15):
        kept.add("step", update=update, change=update / 1000)
    again = Journal(out)
    again.begin(10)
    for update in (15, 20):
        again.add("step", update=update, change=update / 100)
    told = read(out)
    assert [start.update for start in told.starts] == [0, 10]
    steps = {5: {"change": 0.005}, 10: {"change": 0.01}, 15: {"change": 0.15}, 20: {"change": 0.2}}
    assert told.steps == steps


def test_a_number_that_has_run_away_is_written_as_nothing_and_read_as_no_number(tmp_path):
    out = tmp_path / "p.pt"
    Journal(out).add("step", update=5, change=math.nan, pull=math.inf, held=0.5)
    [line] = journal.beside(out).read_text(encoding="utf-8").splitlines()
    written = {"kind": "step", "update": 5, "change": None, "pull": None, "held": 0.5}
    assert json.loads(line) == written
    numbers = read(out).steps[5]
    assert math.isnan(numbers["change"])
    assert math.isnan(numbers["pull"])
    assert numbers["held"] == 0.5


@pytest.mark.parametrize(
    "line",
    [
        '{"kind": "step", "update": 5, "chan',  # cut short where a training was stopped
        "[1, 2]",
        '{"kind": "step"}',
        '{"kind": "step", "update": true}',
        '{"kind": "of a later day", "update": 5}',
        "",
    ],
)
def test_what_is_no_line_of_a_journal_is_passed_over(line):
    told = Told()
    told.take(line)
    assert (told.starts, told.steps) == ([], {})


def test_a_journal_that_cannot_be_written_is_given_up_and_nothing_else(tmp_path, capsys):
    (tmp_path / "taken").touch()
    kept = Journal(tmp_path / "taken" / "p.pt")
    kept.begin(0)
    kept.add("step", update=5, change=0.1)
    assert kept.path is None
    [said] = capsys.readouterr().err.splitlines()
    assert said.startswith("going on without ")


def test_a_journal_makes_the_folder_it_goes_into(tmp_path):
    out = tmp_path / "new" / "p.pt"
    Journal(out).begin(0)
    assert len(read(out).starts) == 1


def test_where_a_training_came_from_is_its_command_and_the_commit_of_its_code(
    tmp_path, monkeypatch
):
    code, command = tmp_path / "src" / "air65", ["air65", "train-circuit", "--updates", "3"]
    code.mkdir(parents=True)
    (code / "ppo.py").write_text("FRAMES = 32\n", encoding="utf-8")
    git(tmp_path, "init", "--quiet")
    git(tmp_path, "add", ".")
    git(tmp_path, "commit", "--quiet", "--message", "first")
    monkeypatch.setattr(version, "_PACKAGE", code)
    monkeypatch.setattr(sys, "argv", command)
    commit = git(tmp_path, "rev-parse", "--short", "HEAD")
    assert journal.where_from() == {"command": command, "code": commit, "changed": False}

    (tmp_path / "notes.txt").write_text("not the code\n", encoding="utf-8")
    assert journal.where_from()["changed"] is False
    (code / "ppo.py").write_text("FRAMES = 64\n", encoding="utf-8")
    assert journal.where_from()["changed"] is True


def test_where_a_training_came_from_is_asked_without_writing_to_its_repository(
    tmp_path, monkeypatch
):
    code = tmp_path / "src" / "air65"
    code.mkdir(parents=True)
    (code / "ppo.py").write_text("FRAMES = 32\n", encoding="utf-8")
    git(tmp_path, "init", "--quiet")
    git(tmp_path, "add", ".")
    git(tmp_path, "commit", "--quiet", "--message", "first")
    monkeypatch.setattr(version, "_PACKAGE", code)
    # A file with a new time and what it held before: git would write that time into its index
    # for whoever asks next, and while it writes, nobody who commits there can.
    earlier = time.time() - 60
    os.utime(code / "ppo.py", (earlier, earlier))
    index = tmp_path / ".git" / "index"
    before = index.read_bytes()
    assert journal.where_from()["changed"] is False
    assert index.read_bytes() == before


def test_a_copy_in_somebody_elses_repository_is_not_known_by_its_commits(tmp_path, monkeypatch):
    code = tmp_path / "versions" / "0abc123" / "src" / "air65"
    code.mkdir(parents=True)
    (tmp_path / "notes.txt").write_text("mine\n", encoding="utf-8")
    git(tmp_path, "init", "--quiet")
    git(tmp_path, "add", ".")
    git(tmp_path, "commit", "--quiet", "--message", "first")
    monkeypatch.setattr(version, "_PACKAGE", code)
    assert version.version() == {"code": None, "changed": None}
    monkeypatch.setenv(version.SENT_CODE, "0abc123")  # as whoever sent it there says
    assert version.version() == {"code": "0abc123", "changed": False}


def test_where_there_is_no_repository_or_no_git_the_code_is_not_known(tmp_path, monkeypatch):
    monkeypatch.setattr(version, "_PACKAGE", tmp_path)
    monkeypatch.setattr(sys, "argv", ["air65"])
    unknown = {"command": ["air65"], "code": None, "changed": None}
    assert journal.where_from() == unknown
    monkeypatch.setenv("PATH", "")
    assert journal.where_from() == unknown


@pytest.fixture
def on_the_processor(monkeypatch):
    """Lets a training run without a graphics card: with the simulator that needs none, nothing
    compiled, and a line after every update."""
    monkeypatch.setattr(train_circuit, "FastSim", Sim)
    monkeypatch.setattr(torch, "compile", lambda function: function)
    monkeypatch.setattr(ppo, "SHOW_EVERY_S", 0.0)


@pytest.mark.usefixtures("on_the_processor")
def test_a_training_keeps_a_journal_and_goes_on_with_it(tmp_path, capsys):
    out, lesson = tmp_path / "p.pt", Lesson(("track1",), updates=3, drones=8)
    train(lesson, out)
    told = read(out)
    [start] = told.starts
    assert (start.update, start.more) == (0, {"torch": torch.__version__})
    assert list(told.steps) == [1, 2, 3]
    for numbers in told.steps.values():
        assert tuple(numbers) == journal.NUMBERS
        assert all(math.isfinite(value) for value in numbers.values())
        assert numbers[journal.CHANGE] > -1e-6
        assert numbers[journal.FORESEEN] <= 1.0
        assert 0.0 <= numbers[journal.HELD] <= 1.0
        assert numbers[journal.MISS] >= 0.0
        assert numbers[journal.PULL] > 0.0
    # A step goes with each line it prints, and those are as they were.
    printed = [line for line in capsys.readouterr().out.splitlines() if " update " in line]
    assert len(printed) == 3

    progress = there(load_progress(out, repr(lesson)))
    progress.updates = 2
    save_progress(out, progress)
    train(lesson, out, resume=True)
    again = read(out)
    assert [start.update for start in again.starts] == [0, 2]
    assert list(again.steps) == [1, 2, 3]
    assert (again.steps[1], again.steps[2]) == (told.steps[1], told.steps[2])
