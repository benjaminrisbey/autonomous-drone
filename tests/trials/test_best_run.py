"""Finding the best run of many, and keeping what its drone saw."""

import json
import math
import shutil

import pytest
import torch

from air65.pilots.circuit_link import CIRCUIT_LOOK
from air65.pilots.policy import Policy
from air65.pilots.real import REAL
from air65.tracks.circuit import load
from air65.trials import best_film, best_run
from air65.trials.best_run import COLUMNS, FOUND, MISSED, MISTAKEN, Book, by_pictures, matched
from air65.trials.racers import Given, Racers
from air65.vision.camera import HEIGHT, WIDTH


class Flown:
    """A race of three drones, as a Book looks at it."""

    def __init__(self):
        self.time = torch.zeros(3)
        self.laps = torch.zeros(3, dtype=torch.long)
        self.run_time = torch.full((3,), math.inf)
        self.starts_of_laps = torch.full((3, 4), math.nan)


def test_a_joint_and_an_answer_count_once_the_nearest_first():
    found = torch.tensor([[10.0, 10.0], [12.0, 10.0], [90.0, 90.0]])
    there = torch.tensor([[11.8, 10.0], [50.0, 50.0]])
    assert matched(found, there, torch.tensor([4.0, 4.0])) == [
        [12.0, 10.0, FOUND],
        [50.0, 50.0, MISSED],
        [10.0, 10.0, MISTAKEN],
        [90.0, 90.0, MISTAKEN],
    ]
    # A joint that fills the picture may be found further from its middle.
    assert matched(found[2:], torch.tensor([[70.0, 90.0]]), torch.tensor([50.0]))[0][2] == FOUND
    assert matched(found[:0], there[:0], torch.zeros(0)) == []


def test_only_those_that_made_no_mistake_can_be_the_best(monkeypatch):
    monkeypatch.setattr(best_run, "LAPS", 4)
    race = Flown()
    book = Book(race)  # ty: ignore[invalid-argument-type]
    crashed = torch.zeros(3, dtype=torch.bool)
    for lap in range(5):
        before = race.starts_of_laps[:, 0].clone()
        race.starts_of_laps[:, 0] = lap + torch.tensor([0.0, 0.1, 0.2])
        race.laps[:] = lap
        if lap >= 3:
            race.run_time = torch.tensor([3.0, 2.0, 2.5]) + (0.5 if lap == 4 else 0)
        book.note(float(lap), before, crashed | torch.tensor([False, lap == 4, False]))
    assert book.clean() == [2, 0]  # the quickest of all touched a pipe in its last lap
    assert book.ended_at.tolist() == [3, 3, 3]
    assert book.crossings[0] == [0.0, 1.0, 2.0, 3.0, 4.0]
    assert not book.going.any()


@pytest.fixture
def flown(tmp_path, monkeypatch):
    """What is kept of a tenth of a second of an untrained pilot, in a made-up room."""
    monkeypatch.setattr(best_run, "LONGEST_S", 0.12)
    torch.manual_seed(0)
    torch.save(Policy(look=CIRCUIT_LOOK).state_dict(), tmp_path / "pipes.pt")
    given = Given(REAL, link=by_pictures, device="cpu")
    racers = Racers(tmp_path / "pipes.pt", load(["track1"]), 3, given)
    _, tapes = best_run.final(racers, [2], None, tmp_path, 1)
    return racers, tapes[2], tmp_path


def test_every_picture_that_the_detector_was_given_is_kept(flown):
    _, tape, folder = flown
    assert len(tape.rows) == 12
    assert len(tape.rows[0]) == sum(COLUMNS.values())
    assert len(tape.pictures) >= 5
    kept = (folder / "film-2.raw").stat().st_size
    assert kept == len(tape.pictures) * HEIGHT * WIDTH * 3
    told = best_run.told_of(tape)
    for number, picture in enumerate(tape.pictures):
        assert told["picture"][picture["came"]] == number  # it is the newest from then on
        assert picture["at"] < picture["came"]
    json.dumps(told, allow_nan=False)


@pytest.mark.skipif(shutil.which("ffmpeg") is None, reason="needs ffmpeg")
def test_its_film_has_a_picture_for_every_moment(flown):
    racers, tape, folder = flown
    eyes, two = racers.pilot.link.eyes, torch.tensor([2])
    best_film.keep(folder, eyes.scene.pick(two), eyes.work.pick(two), eyes.lens.pick(two))
    raw = torch.frombuffer(bytearray((folder / "film-2.raw").read_bytes()), dtype=torch.uint8)
    best_run.np.save(folder / "seen.npy", raw.view(-1, HEIGHT, WIDTH, 3).numpy())
    told = {"rows": best_run.told_of(tape), "dt": 0.01}
    look = best_film.Look(hz=60, wide=WIDTH, high=WIDTH // 2, samples=1)
    times = torch.arange(3) / 60
    film = best_film.draw(folder, best_run.poses(told, times), told, look, "cpu")
    assert film == {"hz": 60, "wide": WIDTH, "high": WIDTH // 2, "lines": 180, "pictures": 3}
    assert (folder / best_film.FILM).stat().st_size > 1000


def test_between_two_frames_a_drone_is_between_them():
    told = {
        "dt": 0.01,
        "rows": {
            "position": [[0, 0, 0], [1, 0, 0]],
            "attitude": [[1, 0, 0, 0], [-1, 0, 0, 0]],
            "velocity": [[0, 0, 0], [2, 0, 0]],
            "rate": [[0, 0, 0], [0, 4, 0]],
        },
    }
    position, attitude, velocity, rate = best_run.poses(told, torch.tensor([0.0, 0.0025, 9.0]))
    assert position[:, 0].tolist() == pytest.approx([0, 0.25, 1])
    assert attitude[:, 0].abs().tolist() == pytest.approx([1, 1, 1])
    assert velocity[1].tolist() == pytest.approx([0.5, 0, 0])
    assert rate[1].tolist() == pytest.approx([0, 1, 0])
