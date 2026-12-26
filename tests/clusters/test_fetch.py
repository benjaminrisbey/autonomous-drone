"""What is known of the trainings on a cluster, and which of their files are brought when."""

import os

import pytest

from air65.clusters.fetch import File, Seen, understood
from air65.clusters.record import (
    FINISHED,
    GONE,
    RUNNING,
    STATES,
    STOPPED,
    WAITING,
    Record,
    write_whole,
)
from air65.clusters.site import Site
from air65.clusters.slurm import Queued

NOW = 1_798_000_000.0
RUNS, WAITS = Queued("7_0", True, 600.0, "gpu03"), Queued("7_0", False, why="no card is free")


def seen(state: str, job: Queued | None = None, **files: File) -> Seen:
    record = Record("a", ["train", "--seed=1"], "c0de", "e", NOW - 900, state, why="so it said")
    named = {name.replace("_", "."): file for name, file in files.items()}
    return Seen(NOW, {"a": job} if job else {}, {"a": record}, named)


@pytest.mark.parametrize(
    ("said", "job", "state"),
    [
        (WAITING, WAITS, WAITING),
        (WAITING, RUNS, RUNNING),  # it is just starting
        (RUNNING, RUNS, RUNNING),
        (RUNNING, WAITS, WAITING),  # the machine broke down, and Slurm queued it again
        (STOPPED, WAITS, WAITING),  # the cluster needed the machine, and queued it again
        (FINISHED, RUNS, FINISHED),  # its job is just ending
        (FINISHED, None, FINISHED),
        (RUNNING, None, GONE),
        (WAITING, None, GONE),
    ],
)
def test_what_the_queue_and_the_training_say_together(said, job, state):
    assert seen(said, job).state("a")[0] == state
    assert state in STATES


def test_a_training_that_is_just_being_sent_is_not_gone():
    sending = seen(WAITING)
    sending.sending_s = 1000.0
    assert sending.state("a")[0] == WAITING
    sending.now += 200.0
    assert sending.state("a")[0] == GONE


def test_why_it_waits():
    assert seen(WAITING, WAITS).state("a")[1] == "no card is free"
    assert seen(WAITING, Queued("7_0", False)).state("a")[1] == "so it said"


def test_what_the_dashboard_is_told():
    site = Site("Cluster", "n", "/x", {"time": "1:00:00"})
    told = seen(RUNNING, RUNS, a_pt=File(NOW - 5, 10)).told(site.name, 60.0)
    assert (told["name"], told["at"], told["every_s"]) == ("Cluster", NOW, 60.0)
    assert told["runs"]["a"] == {
        "state": RUNNING,
        "why": "",
        "asked": NOW - 900,
        "began": None,
        "saved": NOW - 5,
        "until": NOW + 600,
        "node": None,
        "tries": 0,
        "job": "7_0",
        "command": ["train", "--seed=1"],
        "code": "c0de",
    }
    assert seen(WAITING, WAITS).told(site.name, None)["runs"]["a"]["until"] is None


def test_small_files_come_every_time_and_large_ones_when_they_are_left_alone(tmp_path):
    fresh, settled = File(NOW - 5, 10), File(NOW - 61, 10)
    learning = seen(RUNNING, RUNS, a_log=fresh, a_pt=fresh, a_progress=fresh, a_job=fresh)
    assert learning.wanted(tmp_path) == ["a.log", "a.progress", "a.pt"]  # none is here yet
    for name in ("a.log", "a.pt", "a.progress"):
        (tmp_path / name).write_bytes(b"older")
    assert learning.wanted(tmp_path) == ["a.log"]
    testing = seen(RUNNING, RUNS, a_log=fresh, a_pt=settled, a_progress=settled)
    assert testing.wanted(tmp_path) == ["a.log", "a.progress", "a.pt"]
    ended = seen(FINISHED, None, a_pt=fresh, a_progress=fresh)
    assert ended.wanted(tmp_path) == ["a.progress", "a.pt"]
    for name in ("a.pt", "a.progress"):
        (tmp_path / name).write_bytes(b"0123456789")
        os.utime(tmp_path / name, (NOW - 5, NOW - 5))
    assert ended.wanted(tmp_path) == []


def test_a_job_is_matched_to_its_training_by_its_place_in_the_list():
    record = Record("b", ["train"], "c", "e", NOW)
    told = understood(
        "queue 7_1|PENDING|1:00||Priority|air65-later\nqueue 7_5|RUNNING|1:00|n|None|air65-later\n"
        "queue 88|RUNNING|1:00|n|None|mine\nnow 1798000000\nsent ./first/list 0 x\n"
        "sent ./first/list 1 y\nsent ./later/list 0 a\nsent ./later/list 1 b\n"
        "said ./later/1.out half done\rfile not \xa3 found\n"
        "file 1797999999.25 12 b.log\n"
        'record {"name": "b", "command": ["train"], "code": "c", "env": "e", '
        '"asked": 1798000000.0, "from_a_newer_version": 1}\n'
    )
    assert told.now == NOW
    assert list(told.queue) == ["b"]
    assert told.records == {"b": record}
    assert told.files == {"b.log": File(1797999999.25, 12)}
    assert told.said == {"b": "half done\rfile not \xa3 found"}


def test_who_reads_a_file_while_it_is_written_reads_the_old_one(tmp_path):
    path = tmp_path / "try-a.job"
    write_whole("the old one", path)
    with path.open(encoding="utf-8") as reading:
        write_whole("the new one", path)
        assert reading.read() == "the old one"
    assert path.read_text(encoding="utf-8") == "the new one"
