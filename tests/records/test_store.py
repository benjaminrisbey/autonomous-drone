"""The project's files in Google Drive and back, with a stand-in for Google."""

import fcntl
import os
import subprocess
import time

import pytest

from air65.records import drive as drives
from air65.records.drive import LOGS, Drive
from air65.records.store import HOME, MARK, Store, trainings
from google_drive import Google


@pytest.fixture
def google():
    return Google(page=3)


@pytest.fixture
def computer(tmp_path, google, monkeypatch):
    """A computer with this name, which has its own folders and is signed in to the one Drive."""

    def made(name: str) -> Store:
        root = tmp_path / name
        (root / "home" / "photos").mkdir(parents=True, exist_ok=True)
        monkeypatch.setenv("HOME", str(root / "home"))
        told = root / "places.toml"
        told.write_text(f'"real rooms" = "{root / "home" / "photos"}"', encoding="utf-8")
        drive = Drive(google.signed_in(root), google.send, (HOME,), MARK, lambda _: None)
        return Store(root, root / "kept", drive, told)

    return made


def leave(path, held: bytes, age_s: float = 1000):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(held)
    os.utime(path, (time.time() - age_s, time.time() - age_s))
    return path


def names(store):
    return sorted("/".join((*one.folders, one.name)) for one in store.drive.files())


def test_another_computer_gets_what_the_first_one_had(computer):
    first = computer("first")
    leave(first.root / "runs/wild.pt", b"pilot")
    leave(first.root / "runs/best/wild/seen.npy", b"")
    leave(first.root / ".worktrees/gates/runs/own.log", b"log")
    leave(first.root / "home/photos/hall.hdr", b"hall")
    leave(first.root / "runs/now.txt", b"still written", age_s=1)
    leave(first.root / "runs/__pycache__/x.py", b"made again")
    leave(first.root / "home/photos/tools/pyvenv.cfg", b"installed")
    assert first.send().files == 4
    there = ["real rooms/hall.hdr", "runs of gates/own.log", "runs/best/wild/seen.npy"]
    assert names(first) == [*there, "runs/wild.pt"]
    assert first.send().files == 0

    second = computer("second")
    assert second.fetch().files == 4
    assert (second.root / "runs/wild.pt").read_bytes() == b"pilot"
    assert (second.root / "runs/elsewhere/gates/own.log").read_bytes() == b"log"
    assert (second.root / "home/photos/hall.hdr").read_bytes() == b"hall"
    age = time.time() - (second.root / "runs/wild.pt").stat().st_mtime
    assert age == pytest.approx(1000, abs=5)
    assert [str(one.relative_to(second.root)) for one in trainings(second.root)] == [
        "runs",
        "runs/elsewhere/gates",
    ]
    # What it was brought isn't new, and a computer that notes nothing finds that out too.
    assert second.send().files == second.fetch().files == 0
    assert (
        Store(second.root, second.root / "lost", second.drive, second.root / "places.toml")
        .send()
        .files
        == 0
    )
    assert names(second) == [*there, "runs/wild.pt"]


def test_places_that_a_computer_does_not_know_are_beside_it_in_the_home_folder(computer):
    first = computer("first")
    leave(first.root / "home/photos/hall.hdr", b"hall")
    first.send()
    second = computer("second")
    (second.root / "places.toml").unlink()
    second.fetch()
    hall = second.root / "home/air65-files/real rooms/hall.hdr"
    assert hall.read_bytes() == b"hall"
    leave(hall, b"brighter", age_s=300)
    assert second.send().files == 1
    assert names(first) == ["real rooms/hall.hdr"]


def test_the_state_of_a_running_training_is_sent_now_and_then(computer, monkeypatch):
    store = computer("first")
    state = store.root / "runs/wild.progress"
    leave(state, b"one", age_s=0)
    leave(store.root / "runs/notes.txt", b"half a line", age_s=0)
    assert store.send().files == 1
    assert names(store) == ["runs/wild.progress"]
    leave(state, b"two", age_s=0)
    assert store.send().files == 0
    monkeypatch.setattr("air65.records.store.LIVE_S", 0)
    assert store.send().files == 1
    assert names(store) == ["runs/wild.progress"]
    (there,) = store.drive.files()
    assert store.drive.get(there.id) == b"two"


def test_the_newer_file_wins_and_nothing_is_there_twice(computer):
    first, second = computer("first"), computer("second")
    leave(first.root / "runs/a.pt", b"one")
    first.send()
    second.fetch()
    leave(second.root / "runs/a.pt", b"two", age_s=500)
    assert second.send().files == 1
    assert names(first) == ["runs/a.pt"]
    first = computer("first")
    assert first.fetch().files == 1
    assert (first.root / "runs/a.pt").read_bytes() == b"two"
    old = leave(first.root / "runs/a.pt", b"older", age_s=2000)
    assert first.send().older == ["runs/a.pt"]
    leave(old, b"newest", age_s=200)
    assert first.fetch().files == 0
    assert old.read_bytes() == b"newest"


def test_copies_of_the_code_and_of_runs_are_left_out(computer):
    store = computer("first")
    root = store.root
    leave(root / "src.py", b"code")
    for asked in (
        ["init", "-q"],
        ["add", "src.py"],
        ["-c", "user.name=a", "-c", "user.email=b", "commit", "-qm", "c"],
        ["update-ref", "refs/remotes/origin/main", "HEAD"],
    ):
        subprocess.run(["git", *asked], cwd=root, check=True)
    leave(root / "runs/x-src/src/air65/ppo.py", b"code")
    leave(root / "runs/x-src/src/air65/new.py", b"changed")
    leave(root / "runs/plain.py", b"code")
    leave(root / "runs/a.pt", b"same")
    leave(root / ".worktrees/w/runs/a.pt", b"same")
    leave(root / ".worktrees/w/runs/b.pt", b"other")
    store.send()
    sent = ["runs of w/b.pt", "runs/a.pt", "runs/plain.py", "runs/x-src/src/air65/new.py"]
    assert names(store) == sent
    assert store.send().files == 0


def test_large_files_go_in_parts_and_come_only_when_they_are_named(computer, google, monkeypatch):
    monkeypatch.setattr(drives, "PART", 10)
    monkeypatch.setattr("air65.records.store.LARGE", 30)
    first, held = computer("first"), bytes(range(35))
    leave(first.root / "runs/rooms/all.pt", held)
    google.busy = google.cut = 2
    assert not first.send().failed
    second = computer("second")
    assert second.fetch().files == 0
    assert second.fetch(["runs/rooms/*"]).files == 1
    assert (second.root / "runs/rooms/all.pt").read_bytes() == held


def test_a_file_that_does_not_arrive_whole_is_not_taken(computer, google):
    first, second = computer("first"), computer("second")
    leave(first.root / "runs/a.pt", b"whole")
    first.send()
    for id_ in google.held:
        google.held[id_] = google.held[id_].replace(b"whole", b"wrong")
    assert "whole" in second.fetch().failed[0]
    assert not [path for path in (second.root / "runs").rglob("*") if path.is_file()]


def test_no_name_in_drive_leads_out_of_its_place(computer):
    store = computer("first")
    assert store.path_of(("runs", "..", "x")) is None
    assert store.path_of(("runs", "a/../../x")) is None
    assert store.path_of(("x",)) is None


def test_flight_logs_and_files_share_a_folder_and_are_told_apart(computer, google, tmp_path):
    store = computer("first")
    logs = Drive(google.signed_in(tmp_path), google.send)
    logs.files()
    logs.put(leave(tmp_path / "one.jsonl", b"flown"), ("Track 1",))
    leave(store.root / "runs/a.pt", b"pilot")
    store.send()
    assert names(store) == ["runs/a.pt"]
    assert [(one.name, one.folders) for one in logs.files()] == [("one.jsonl", ("Track 1",))]
    tops = [one["name"] for one in google.files.values() if "parents" not in one]
    assert tops == [HOME]
    # Somebody moves the logs out of it: they are found, and new ones go to the same folder.
    folder = next(one for one in google.files.values() if one["name"] == LOGS[-1])
    del folder["parents"]
    logs.files()
    logs.put(leave(tmp_path / "two.jsonl", b"flown"), ("Track 1",))
    assert [one.folders for one in logs.files()] == [("Track 1",)] * 2
    assert sum(one["name"] == LOGS[-1] for one in google.files.values()) == 1


def test_two_programs_do_not_send_the_same_file_twice(computer):
    store = computer("first")
    leave(store.root / "runs/a.pt", b"pilot")
    store.notes.path.parent.mkdir()
    with store.notes.path.with_suffix(".lock").open("w") as other:
        fcntl.flock(other, fcntl.LOCK_EX)
        assert store.send().files == 0
    assert store.send().files == 1
