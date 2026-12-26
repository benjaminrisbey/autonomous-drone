"""What the site on the internet is sent."""

import os
import shutil
import time
from dataclasses import replace

import numpy as np
import pytest
import torch

from air65.dashboard import shown
from air65.dashboard.machine import Card, Seen, Training
from air65.dashboard.publish import SITE_EVERY_S, PublishError, Site, gathered, publish, site
from air65.dashboard.runs import Runs
from air65.training.train_circuit import Lesson
from air65.trials.backdrop import backdrop
from air65.trials.ready import Backdrop

LESSON = Lesson(("track1",), updates=100)
SEEN = Seen(
    at=1e9,
    card=Card("A Card", busy=0.97, used_mb=9216.0, total_mb=24576.0, heat_c=66.0, watts=300.0),
    memory_gb=(20.0, 48.0),
    disk_gb=(700.0, 2000.0),
)


@pytest.fixture
def home(left):
    """What a computer at home has beside its runs."""
    left.run("wild", LESSON, upto=60)
    gates = left.elsewhere("gates")
    gates.run("own", LESSON, upto=40)
    for name in ("rooms/hall.pt", "notes.txt", "alone.pt", "show/a.html"):
        path = left.folder / name
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text("{}", encoding="utf-8")
    logs = left.folder.parent / "logs" / "Box" / "Passed"
    logs.mkdir(parents=True)
    for name in ("one.jsonl", "one.mkv"):
        (logs / name).write_text("{}\n", encoding="utf-8")
    return [left.folder, gates.folder]


def files(folder):
    return {str(path.relative_to(folder)) for path in folder.rglob("*") if path.is_file()}


def test_it_is_what_the_site_shows_and_nothing_else(home, tmp_path):
    assert gathered(home, tmp_path / "out", tmp_path / "notes", SEEN) == len(
        files(tmp_path / "out")
    )
    out = files(tmp_path / "out")
    beside = {f"runs/wild{ending}" for ending in (".log", ".progress")}
    assert beside <= out
    assert {"runs/elsewhere/gates/own.log"} <= out
    assert {"runs/backdrop.npz", "runs/flights/flights.json"} <= out
    assert not any(
        word in name for name in out for word in ("rooms", "notes", "alone", "show", "marks", "one")
    )


@pytest.fixture
def running(left):
    """A computer on which one training runs and another is through. What it is doing now."""
    left.run("new", LESSON, upto=60, noted={})
    left.run("through", LESSON, then=[left.test("track1", 982)])
    now = time.time()
    os.utime(left.folder / "new.log", (now - 4.0, now - 4.0))
    log, pilot = (left.folder / f"new.{ending}" for ending in ("log", "pt"))
    return replace(SEEN, at=now, trainings=[Training(7, now - 900.0, log, pilot)])


def on_the_site(folder, now):
    book = Runs([folder / "runs"], copies=True)
    runs = {run.name: run for run in book.look(now)}
    return book, runs, {name: run.state(now) for name, run in runs.items()}


def test_the_site_shows_a_training_as_its_computer_knows_it(left, running, tmp_path):
    gathered([left.folder], tmp_path / "out", tmp_path / "notes", running)
    now = running.at + 60.0
    book, runs, states = on_the_site(tmp_path / "out", now)
    assert states == {"new": "learning", "through": "finished"}
    told, over = (shown.summary(runs[name], now) for name in ("new", "through"))
    assert told["machine"] == "Desktop" and told["left"] and over["machine"] is None
    names = ["Card", "Card memory", "Card heat", "Memory", "Disk"]
    assert [chip["name"] for chip in told["chips"]] == names and over["chips"] is None
    checks = {check["name"]: check for check in shown.checks(runs["new"], now)}
    assert checks["Still writing"]["ok"]
    (machine,) = shown.machines(book.machines, list(runs.values()), now)
    assert machine["heard"] == "1 min ago" and not machine["lost"]
    says = [event["says"] for event in shown.events(list(runs.values()), now)]
    assert "new began on Desktop" in says and "through finished: 982 of 1,000 flew clean" in says


def test_the_site_counts_nothing_on_once_the_computer_is_silent(left, running, tmp_path):
    gathered([left.folder], tmp_path / "out", tmp_path / "notes", running, "Laptop")
    now = running.at + 10 * SITE_EVERY_S
    _, runs, states = on_the_site(tmp_path / "out", now)
    assert states == {"new": "out of touch", "through": "finished"}
    told = shown.summary(runs["new"], now)
    assert told["left"] is None and told["chips"] is None
    assert "Laptop is off, or has no network" in told["why"]


def test_a_training_that_ended_since_is_over_on_the_site_too(left, running, tmp_path):
    gathered([left.folder], tmp_path / "out", tmp_path / "notes", replace(running, trainings=[]))
    assert on_the_site(tmp_path / "out", running.at)[2] == {"new": "stopped", "through": "finished"}


def test_a_computer_with_several_folders_of_runs_is_one_machine(left, running, tmp_path):
    other = left.elsewhere("gates")
    other.run("own", LESSON, upto=40)
    gathered([left.folder, other.folder], tmp_path / "out", tmp_path / "notes", running)
    folders = [tmp_path / "out/runs", tmp_path / "out/runs/elsewhere/gates"]
    book = Runs(folders, copies=True)
    runs = book.look(running.at)
    (machine,) = shown.machines(book.machines, runs, running.at)
    assert machine["value"].startswith("1 running, ")


def test_the_settings_are_sent_without_the_state_and_say_the_same(home, tmp_path):
    saved = home[0] / "wild.progress"
    large = torch.load(saved, weights_only=True) | {"more": torch.zeros(1 << 20)}
    torch.save(large, saved)
    gathered(home, tmp_path / "out", tmp_path / "notes", SEEN)
    sent = tmp_path / "out/runs/wild.progress"
    assert sent.stat().st_size < 20_000 < saved.stat().st_size
    now = saved.stat().st_mtime + 100
    (here,), (there,) = (
        [run for run in Runs([folder]).look(now) if run.name == "wild"]
        for folder in (home[0], sent.parent)
    )
    assert there.settings == here.settings != {}
    assert (there.update, there.share) == (here.update, here.share)


@pytest.mark.skipif(not shutil.which("rsync"), reason="rsync isn't installed")
def test_only_what_is_new_is_sent(home, tmp_path):
    there = Site(f"{tmp_path / 'server'}/")
    first = publish(there, home, tmp_path / "notes", SEEN)
    assert first == len(files(tmp_path / "server")) > 5
    assert publish(there, home, tmp_path / "notes", SEEN) == 0
    with (home[0] / "wild.log").open("a", encoding="utf-8") as log:
        log.write("more\n")
    assert publish(there, home, tmp_path / "notes", SEEN) == 1
    (home[1] / "own.log").unlink()
    assert publish(there, home, tmp_path / "notes", SEEN) == 0
    assert "runs/elsewhere/gates/own.log" in files(tmp_path / "server")
    # But a flight goes when it is no longer among those that are shown.
    (tmp_path / "server/runs/flights/0123456789abcdef-0.jpg").write_bytes(b"x")
    (tmp_path / "server/other.txt").write_bytes(b"x")
    assert publish(there, home, tmp_path / "notes", SEEN) == 0
    assert files(tmp_path / "server") >= {"runs/flights/flights.json", "other.txt"}
    assert not any(name.endswith("-0.jpg") for name in files(tmp_path / "server"))


@pytest.mark.skipif(not shutil.which("rsync"), reason="rsync isn't installed")
def test_between_two_times_only_what_the_trainings_do_is_sent(left, running, tmp_path):
    """The site still shows all of it, and nothing that lies there goes."""
    there, notes, old = Site(f"{tmp_path / 'server'}/"), tmp_path / "notes", left.folder / "old.log"
    old.write_text("long ago\n", encoding="utf-8")
    os.utime(old, (running.at - 1e5, running.at - 1e5))
    publish(there, [left.folder], notes, running)
    before = files(tmp_path / "server")
    later = replace(running, at=running.at + 30.0)
    laid = tmp_path / "laid"
    gathered([left.folder], laid, notes, later, whole=False)
    ours = {f"runs/{name}" for name in ("new.log", "new.progress", "machine.json")}
    assert ours <= files(laid)
    assert not any(name.startswith("runs/old") or name.endswith(".pt") for name in files(laid))
    assert not any("flights" in name for name in files(laid))
    assert publish(there, [left.folder], notes, later, whole=False) == 1  # machine.json
    assert files(tmp_path / "server") == before
    _, runs, states = on_the_site(tmp_path / "server", later.at)
    assert states == {"new": "learning", "through": "finished"}
    assert shown.summary(runs["new"], later.at)["left"]


def test_the_site_knows_when_a_training_last_saved_before_the_pilot_is_there(
    left, running, tmp_path
):
    gathered([left.folder], tmp_path / "out", tmp_path / "notes", running, whole=False)
    _, runs, _ = on_the_site(tmp_path / "out", running.at)
    assert not (tmp_path / "out/runs/new.pt").exists()
    assert runs["new"].saved_at == (left.folder / "new.pt").stat().st_mtime


@pytest.mark.skipif(not shutil.which("rsync"), reason="rsync isn't installed")
def test_it_says_why_nothing_was_sent(home, tmp_path):
    (tmp_path / "file").write_text("no folder", encoding="utf-8")
    with pytest.raises(PublishError, match="can't be reached"):
        publish(Site(f"{tmp_path / 'file'}/below/"), home, tmp_path / "notes", SEEN)


def test_the_address_is_read_from_a_file(tmp_path):
    path = tmp_path / "site.toml"
    assert site(path) is None
    path.write_text('to = "a@b:"\nkey = "~/k"\n', encoding="utf-8")
    assert site(path) == Site("a@b:", "~/k")
    for wrong in ("to = ", 'other = "x"'):
        path.write_text(wrong, encoding="utf-8")
        with pytest.raises(PublishError, match="can't be read"):
            site(path)


def test_a_room_that_is_worked_out_is_the_same_room(tmp_path):
    backdrop([tmp_path]).save(tmp_path / "room")
    ready = Backdrop.read(tmp_path / "room")
    assert ready == backdrop([tmp_path])
    assert np.frombuffer(ready.numbers, np.uint8).size
