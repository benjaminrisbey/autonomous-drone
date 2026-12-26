"""What the site on the internet is sent."""

import shutil

import numpy as np
import pytest
import torch

from air65.dashboard.publish import PublishError, Site, gathered, publish, site
from air65.dashboard.runs import Runs
from air65.training.train_circuit import Lesson
from air65.trials.backdrop import backdrop
from air65.trials.ready import Backdrop

LESSON = Lesson(("track1",), updates=100)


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
    assert gathered(home, tmp_path / "out", tmp_path / "notes") == len(files(tmp_path / "out"))
    out = files(tmp_path / "out")
    beside = {f"runs/wild{ending}" for ending in (".log", ".progress")}
    assert beside <= out
    assert {"runs/elsewhere/gates/own.log", "runs/show/a.html"} <= out
    assert {"runs/backdrop.npz", "runs/flights/flights.json"} <= out
    assert not any(
        word in name for name in out for word in ("rooms", "notes", "alone", "marks", "one")
    )


def test_the_settings_are_sent_without_the_state_and_say_the_same(home, tmp_path):
    saved = home[0] / "wild.progress"
    large = torch.load(saved, weights_only=True) | {"more": torch.zeros(1 << 20)}
    torch.save(large, saved)
    gathered(home, tmp_path / "out", tmp_path / "notes")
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
    first = publish(there, home, tmp_path / "notes")
    assert first == len(files(tmp_path / "server")) > 5
    assert publish(there, home, tmp_path / "notes") == 0
    with (home[0] / "wild.log").open("a", encoding="utf-8") as log:
        log.write("more\n")
    assert publish(there, home, tmp_path / "notes") == 1
    (home[0] / "show/a.html").unlink()
    assert publish(there, home, tmp_path / "notes") == 0
    assert "runs/show/a.html" in files(tmp_path / "server")


@pytest.mark.skipif(not shutil.which("rsync"), reason="rsync isn't installed")
def test_it_says_why_nothing_was_sent(home, tmp_path):
    (tmp_path / "file").write_text("no folder", encoding="utf-8")
    with pytest.raises(PublishError, match="can't be reached"):
        publish(Site(f"{tmp_path / 'file'}/below/"), home, tmp_path / "notes")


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
