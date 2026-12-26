"""Which trainings a batch asks for, and that a mistake in it is found before anything is sent."""

import argparse

import pytest

from air65.clusters import batch
from air65.clusters.site import RefusedError
from shared import DIFF, ROOT


@pytest.fixture
def read(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)

    def from_text(text: str) -> list[batch.Wanted]:
        path = tmp_path / "try.toml"
        path.write_text(text, encoding="utf-8")
        return batch.read(path)

    return from_text


def test_the_example_can_be_read(monkeypatch):
    monkeypatch.chdir(ROOT)
    wanted = batch.read(ROOT / "first-batch.toml")
    assert len(wanted) == len({each.name for each in wanted}) > 1


def test_every_run_with_every_seed(read):
    wanted = read("""
        program = "train-circuit"
        seeds = [0, 7]
        [options]
        circuits = ["track1", "track2"]
        entropy = 0.01
        by-camera = true
        hard = false
        [[runs]]
        name = "calm"
        entropy = 1e-5
        [[runs]]
        name = "dear"
        crash = -20.0
        """)
    assert [each.name for each in wanted] == [
        "try-calm-s0", "try-calm-s7", "try-dear-s0", "try-dear-s7",
    ]  # fmt: skip
    assert wanted[1].command == (
        *("train-circuit", "--by-camera", "--circuits", "track1", "track2"),
        *("--entropy=1e-05", "--seed=7"),
    )
    assert wanted[2].command[-3:] == ("--crash=-20.0", "--entropy=0.01", "--seed=0")


def test_one_run_needs_no_name(read):
    (only,) = read('program = "train-joints"\noptions = { minutes = 3 }')
    assert (only.name, only.command) == ("try", ("train-joints", "--minutes=3"))


@pytest.mark.parametrize("program", batch.PROGRAMS)
def test_a_program_is_only_asked_to_read_its_options(program):
    usual = argparse.ArgumentParser.parse_args
    assert batch.read_by(program, ["--seed=5"]).seed == 5
    assert argparse.ArgumentParser.parse_args is usual


@pytest.mark.parametrize(
    ("text", "why"),
    [
        ('program = "live"', "has to be one of"),
        ('program = "train-joints"\nseed = 3', "says seed, which means nothing"),
        ('program = "train-joints"\nseeds = [1.5]', "a list of numbers"),
        (
            'program = "train-joints"\noptions = { minuets = 3 }',
            "air65 train-joints: unrecognized",
        ),
        ('program = "train-joints"\noptions = { minutes = "x" }', "invalid float"),
        ('program = "train-circuit"\noptions = { circuits = ["track9"] }', "invalid choice"),
        ('program = "train-circuit"\noptions = { guarded = true }', "needs --by-camera"),
        ('program = "train-joints"\noptions = { minute = 3 }', "unrecognized"),
        ('program = "train-joints"\noptions = { help = true }', "leave out help"),
        ('program = "train-circuit"\noptions = { tune = "nobody" }', "no name or settings file"),
        ('program = "train-joints"\noptions = { out = "x.pt" }', "leave out out"),
        ('program = "train-joints"\nseeds = [1]\noptions = { seed = 3 }', "a seed of its own"),
        ('program = "train-joints"\nseeds = [1, 1]', "more than one run called try-s1"),
        ('program = "train-joints"\nruns = [{ seed = 1 }, { seed = 2 }]', "needs a name"),
        ('program = "train-joints"\nruns = [{ name = "a/b" }]', "can't be a run's name"),
        ('program = "train-joints"\nruns = []', "has no runs"),
        (
            'program = "train-joints"\noptions = { carry-on = "none.pt" }',
            "no file none.pt",
        ),
    ],
)
def test_what_is_refused(read, text, why):
    with pytest.raises(RefusedError, match=why):
        read(text)


def test_a_file_goes_along_under_the_fingerprint_of_what_is_in_it(read, tmp_path):
    (tmp_path / "runs").mkdir()
    pilot = tmp_path / "runs" / "told.pt"
    text = """
        program = "train-circuit"
        seeds = [0, 1]
        options = { carry-on = "runs/told.pt" }
        """
    pilot.write_bytes(b"one")
    before = read(text)
    (given,) = before[0].given
    assert given.files == (("told.pt", b"one"),)
    assert before[0].command[1] == f"--carry-on={given.there}"
    assert given.there == f"{given.folder}/told.pt"
    assert before[1].given == before[0].given
    assert read(text) == before
    pilot.write_bytes(b"two")
    assert read(text)[0].command != before[0].command


def test_a_drone_goes_along_with_its_settings(read, tmp_path):
    (tmp_path / "my-drone.txt").write_text(DIFF)
    (tmp_path / "my-drone.toml").write_text('settings = "my-drone.txt"')
    (one,) = read('program = "train-circuit"\noptions = { tune = "my-drone.toml" }')
    assert [name for name, _ in one.given[0].files] == ["my-drone.toml", "my-drone.txt"]
    (other,) = read('program = "train-circuit"\noptions = { tune = "my-drone.txt" }')
    assert [name for name, _ in other.given[0].files] == ["my-drone.txt"]
    (named,) = read('program = "train-circuit"\noptions = { tune = "air65-ii-racing" }')
    assert (named.given, named.command[1]) == ((), "--tune=air65-ii-racing")
