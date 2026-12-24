"""Flying a finished pilot again as its own test flew it."""

import json
import subprocess
from dataclasses import replace
from functools import partial
from typing import Any

import pytest
import torch

from air65.dashboard import lessons, replays
from air65.dashboard.flights import Flights, pilot_of
from air65.dashboard.fly_again import flight_of, like_its_test, places, replayed
from air65.dashboard.jobs import FLY_AGAIN, Jobs
from air65.navigation.eyes import Draw
from air65.navigation.joint_sight import JointSight
from air65.physics.params import AIR65
from air65.pilots.circuit_link import CircuitLink
from air65.pilots.options import tuned
from air65.pilots.real import REAL, Conditions
from air65.tracks.circuit import about
from air65.training.ppo import Progress, save_progress
from air65.training.train_circuit import Lesson
from air65.trials.racers import Given
from shared import there

LESSON = Lesson(("track1",), updates=100)
DRONES = 16  # as many as tests/trials/test_places.py flies, and in its process: see there
A_FLIGHT_S = 180.0  # the longest that one flight by the real program may take to be made


def saved_by(lesson: Lesson) -> dict[str, Any]:
    """A lesson's settings as a training saves them and the dashboard reads them back."""
    return lessons.flat(lessons.read(repr(lesson)))


def test_a_pilot_is_flown_in_the_conditions_of_its_training():
    late = Conditions(video_frames=(3, 6), stick_frames=(1, 3), camera_deg=35.0, measured_to=1.0)
    flight = like_its_test(saved_by(replace(LESSON, conditions=late, tune="air65-ii-racing")))
    assert flight == Given(late, drone=tuned("air65-ii-racing"))
    assert like_its_test(saved_by(LESSON)) == Given(REAL, drone=AIR65, link=CircuitLink)


def test_a_pilot_that_learnt_by_its_camera_is_flown_by_its_camera():
    link = like_its_test(saved_by(replace(LESSON, by_camera=True))).link
    assert isinstance(link, partial)
    assert (link.func, link.args, link.keywords) == (JointSight, (), {"draw": Draw.NONE})


def test_it_is_flown_on_the_processor(left):
    pilot = left.saved("p", LESSON, updates=5)
    assert flight_of(pilot) == Given(REAL, drone=AIR65, device="cpu")


def test_a_pilot_without_the_settings_of_a_race_beside_it_is_not_flown(left):
    alone = left.saved("alone", LESSON, updates=5)
    alone.with_suffix(".progress").unlink()
    with pytest.raises(ValueError, match="alone has no saved settings of a race round pipes"):
        flight_of(alone)
    detector = {"settings": [30.0, 256, 0, "Pictures", None], "updates": 3, "elapsed_s": 1.0}
    torch.save(detector, left.folder / "eyes.progress")
    with pytest.raises(ValueError, match="eyes has no saved settings of a race round pipes"):
        flight_of(left.folder / "eyes.pt")


@pytest.mark.parametrize(
    ("saved", "why"),
    [
        (repr(LESSON).replace("gate_off_m=", "rain_mm="), "rain_mm"),
        (repr(replace(LESSON, tune="a-tune-of-tomorrow")), "a-tune-of-tomorrow"),
    ],
    ids=["a condition", "a drone"],
)
def test_settings_that_this_simulator_does_not_know_are_not_flown(left, saved, why):
    pilot = left.saved("p", LESSON, updates=5)
    save_progress(pilot, Progress(saved, {}, {}, 1e-4, 5, 10.0))
    with pytest.raises(ValueError, match=f"the settings of p cannot be flown here: .*{why}"):
        flight_of(pilot)


@pytest.mark.xdist_group("cpu")
def test_its_test_flown_again_says_where_every_drone_ended(left, capsys):
    pilot = left.saved("p", LESSON, updates=5)  # it has learnt nothing: no flight is long
    told = places(pilot, "track1", drones=DRONES, laps=2)
    assert (told["circuit"], told["drones"], told["laps"]) == ("track1", DRONES, 2)
    assert told["finished"] + told["crashed"] + told["gave_up"] == DRONES
    assert len(told["endings"]) == told["crashed"] + told["gave_up"]
    assert len(told["gates"]) == about("track1")["gates"]
    assert sum(told["gates"]) == told["crashed"]
    assert json.loads(json.dumps(told))["finished"] == 0  # and it can be kept as it is
    shares = [float(line) for line in capsys.readouterr().out.split()]
    assert shares  # how far it is, a line at a time
    assert all(0.0 <= share <= 1.0 for share in shares)


@pytest.mark.xdist_group("cpu")
def test_a_replay_of_it_is_a_page_that_the_dashboard_knows_for_that_pilots(left, tmp_path):
    pilot = left.saved("p", LESSON, updates=5)
    page = tmp_path / "replay.html"
    page.write_text(replayed(pilot, "track1", drones=DRONES, seconds=1.0), encoding="utf-8")
    replay = there(replays.read(page))
    assert (replay.track, replay.pilots) == (about("track1")["title"], ("p",))


def test_the_program_makes_what_the_screens_show(left, tmp_path, until):
    left.run("p", LESSON, then=[left.test("track1", 0)])
    run, now = left.one("p")
    jobs = Jobs(tmp_path / "kept", [*FLY_AGAIN, "--drones", str(DRONES), "--threads", "1"])

    def over() -> bool:
        return jobs.state("places", pilot_of(run), "track1")["state"] in ("made", "failed")

    try:
        jobs.ask("places", pilot_of(run), "track1")
        until(over, "the flight", within_s=A_FLIGHT_S)
        told = Flights(jobs, [], now).of(run)["track1"]["places"]
    finally:
        jobs.close()
    assert told["state"] == "made", told
    assert (told["drones"], told["finished"]) == (DRONES, 0)
    assert told["crashed"] + told["gave_up"] == DRONES
    assert sum(told["gates"]) == told["crashed"]
    assert [file.suffix for file in jobs.kept.iterdir()] == [".json"]  # and nothing half made


def test_a_pilot_that_cannot_be_flown_says_why_in_one_line(left, tmp_path):
    alone = left.saved("alone", LESSON, updates=5)
    alone.with_suffix(".progress").unlink()
    out = tmp_path / "places.json"
    ended = subprocess.run(
        [*FLY_AGAIN, "places", str(alone), "track1", str(out)],
        capture_output=True,
        text=True,
        check=False,
    )
    assert ended.returncode == 1
    assert ended.stderr.strip().splitlines()[-1] == (
        "alone has no saved settings of a race round pipes beside it"
    )
    assert "Traceback" not in ended.stderr
    assert list(tmp_path.glob("places.json*")) == []
