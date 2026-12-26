"""How long the simulated drones have flown: those of a run, and of all runs together."""

import time
from dataclasses import replace

import pytest

from air65.dashboard.airtime import Airtime, flown, flying, together
from air65.dashboard.runs import Runs
from air65.physics.sim import STICK_HZ
from air65.training.ppo import FRAMES
from air65.training.train_circuit import Lesson
from shared import there

LESSON = Lesson(("track1",), updates=100)  # of two seconds each, as `left` leaves them
AN_UPDATE_S = FRAMES * LESSON.drones / STICK_HZ  # flown in one, by all its drones together


def test_a_run_has_flown_for_as_long_as_its_drones_would_one_after_the_other(left):
    left.run("over", LESSON)
    left.run("cut", LESSON, upto=50)
    assert flown(*left.one("over")) == Airtime(100 * AN_UPDATE_S)
    assert flown(*left.one("cut")) == Airtime(45 * AN_UPDATE_S)  # as far as its last line says


def test_between_two_lines_a_training_is_taken_to_fly_on_at_its_pace(left):
    left.run("p", LESSON, upto=50)
    told = there(flown(*left.one("p", alive=True, quiet_s=6.0)))
    assert told.a_second == pytest.approx(AN_UPDATE_S / 2)
    assert told.s == pytest.approx((45 + 3) * AN_UPDATE_S)


def test_a_training_flies_no_further_than_it_was_told_to(left):
    left.run("p", LESSON, upto=99)  # ten seconds after its last line it is due to be through
    told = there(flown(*left.one("p", alive=True, quiet_s=30.0)))
    assert (told.s, told.a_second) == (pytest.approx(100 * AN_UPDATE_S), 0.0)


def test_one_that_is_silent_or_tests_its_pilot_adds_nothing(left):
    left.run("p", LESSON, upto=50)
    run, now = left.one("p", alive=True, quiet_s=70.0)
    assert (run.state(now), flown(run, now)) == ("stalled", Airtime(45 * AN_UPDATE_S))
    left.run("p", LESSON)
    run, now = left.one("p", alive=True)
    assert (run.state(now), flown(run, now)) == ("testing", Airtime(100 * AN_UPDATE_S))


def test_the_drones_that_fly_now_are_as_many_as_that_training_was_given(left):
    left.run("p", replace(LESSON, drones=4096), upto=50)
    run, now = left.one("p", alive=True)
    assert flying(run, now) == 4096
    assert flying(run, now + 3600) is None  # it is silent
    left.run("p", LESSON)
    assert flying(*left.one("p", alive=True)) is None  # its pilot is tested, with others


def test_a_run_without_drones_or_that_does_not_say_how_many_is_left_out(left):
    left.log("old", [left.line(5), left.line(10)])  # and nothing saved beside it
    left.log("fresh", [])
    left.log("finds", ["   20 s  update     20   2150 pictures/s  loss 0.050"])
    runs, now = left.look(["fresh"])
    assert sorted((run.name, run.kind) for run in runs) == [
        ("finds", "detector"),
        ("fresh", "pilot"),
        ("old", "pilot"),
    ]
    assert [flown(run, now) for run in runs] == [None] * 3
    assert together(runs, now) is None


def test_a_run_that_lies_in_two_folders_has_flown_once(left):
    left.run("over", LESSON)
    folders, now = [left.folder, left.copied("copy").folder], time.time()
    told = there(together(Runs(folders).look(now), now))
    assert told["s"] == pytest.approx(100 * AN_UPDATE_S)


def test_all_runs_together_say_what_flies_now_and_how_long_they_trained(left):
    left.run("over", LESSON)
    left.run("p", LESSON, upto=50)
    runs, now = left.look(["p"], quiet_s=6.0)
    told = there(together(runs, now))
    assert told == {
        "s": pytest.approx((100 + 48) * AN_UPDATE_S),
        "a_second": pytest.approx(AN_UPDATE_S / 2),
        "adds": "44 min",
        "drones": LESSON.drones,
        "trained": "4 min 40 s",
    }
    runs, now = left.look()
    told = there(together(runs, now))
    assert (told["a_second"], told["adds"], told["drones"]) == (0.0, None, 0)
