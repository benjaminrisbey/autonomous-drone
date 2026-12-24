"""Flights that the screens ask for, each made by a program of its own, one at a time."""

import hashlib
import json
import sys
import time

import pytest

from air65 import cli
from air65.dashboard.jobs import FLY_AGAIN, SAID, Jobs
from air65.training.train_circuit import Lesson

LESSON = Lesson(("track1",))


@pytest.fixture
def flown_by(tmp_path):
    """Gives jobs whose flights are flown by some lines of Python, and ends them afterwards."""
    made = []

    def jobs(code: str) -> Jobs:
        made.append(Jobs(tmp_path / "kept apart", [sys.executable, "-c", code]))
        return made[-1]

    yield jobs
    for jobs_made in made:
        jobs_made.close()


def test_a_flight_that_is_asked_for_is_made_and_kept_by_the_fingerprint_of_its_pilot(
    left, jobs, until
):
    pilot = left.saved("p", LESSON, updates=5)
    assert jobs.state("places", pilot, "track1") == {"state": "none"}
    assert jobs.ask("places", pilot, "track1")
    until(lambda: jobs.state("places", pilot, "track1")["state"] == "made", "the flight")
    kept = jobs.state("places", pilot, "track1")["file"]
    mark = hashlib.sha256(pilot.read_bytes()).hexdigest()[:16]
    assert kept == jobs.kept / f"{mark}-track1.json"
    assert json.loads(kept.read_text(encoding="utf-8"))["circuit"] == "track1"
    assert jobs.made("places", pilot) == [kept]
    assert jobs.made("replay", pilot) == []
    assert jobs.state("places", pilot, "track2") == {"state": "none"}


def test_the_program_that_flies_cannot_see_the_graphics_card(left, jobs, until, monkeypatch):
    monkeypatch.setenv("CUDA_VISIBLE_DEVICES", "0")
    pilot = left.saved("p", LESSON, updates=5)
    jobs.ask("places", pilot, "track1")
    until(lambda: jobs.state("places", pilot, "track1")["state"] == "made", "the flight")
    (kept,) = jobs.made("places", pilot)
    assert json.loads(kept.read_text(encoding="utf-8"))["card"] == ""


def test_a_flight_is_flown_once_however_often_it_is_asked_for(left, jobs, stand_in, until):
    pilot = left.saved("p", LESSON, updates=5)
    stand_in.will("wait")
    assert jobs.ask("replay", pilot, "track1")
    assert jobs.ask("replay", pilot, "track1")  # while it waits its turn, or is in the air
    until(lambda: jobs.state("replay", pilot, "track1").get("share") == 0.25, "its first word")
    assert jobs.ask("replay", pilot, "track1")
    stand_in.go()
    until(lambda: jobs.state("replay", pilot, "track1")["state"] == "made", "the flight")
    assert jobs.ask("replay", pilot, "track1")  # and once it is made
    assert jobs.state("replay", pilot, "track1")["state"] == "made"
    assert stand_in.asked == ["replay p track1"]


def test_flights_are_flown_one_at_a_time_in_the_order_they_were_asked_for(
    left, jobs, stand_in, until
):
    pilot = left.saved("p", LESSON, updates=5)
    stand_in.will("wait")
    asked = time.time()
    for circuit in ("track1", "track2"):
        jobs.ask("places", pilot, circuit)
    until(lambda: jobs.state("places", pilot, "track1").get("share") == 0.25, "its first word")
    first = jobs.state("places", pilot, "track1")
    assert first["state"] == "making"
    assert asked <= first["began"] <= time.time()
    assert jobs.state("places", pilot, "track2") == {"state": "waiting"}
    assert jobs.making().circuit == "track1"
    assert stand_in.asked == ["places p track1"]

    stand_in.go()
    until(lambda: len(jobs.made("places", pilot)) == 2 and not jobs.making(), "both flights")
    assert stand_in.asked == ["places p track1", "places p track2"]


def test_a_flight_that_failed_says_why_and_can_be_asked_for_again(left, jobs, stand_in, until):
    pilot = left.saved("p", LESSON, updates=5)
    stand_in.will("crash")
    jobs.ask("places", pilot, "track1")
    until(lambda: jobs.state("places", pilot, "track1")["state"] == "failed", "it to fail")
    assert jobs.state("places", pilot, "track1") == {
        "state": "failed",
        "error": "the pilot would not fly",
    }
    stand_in.will("fly")
    jobs.ask("places", pilot, "track1")
    until(lambda: jobs.state("places", pilot, "track1")["state"] == "made", "the flight")
    assert stand_in.asked == ["places p track1"] * 2


@pytest.mark.parametrize(
    ("code", "error"),
    [
        ("import sys; sys.exit(3)", "it ended without a word"),
        ("import sys; print('0.5'); print('no such track'); sys.exit(1)", "no such track"),
        (
            "import sys\nfor i in range(20): print('line', i)\nsys.exit(1)",
            "\n".join(f"line {i}" for i in range(20 - SAID, 20)),  # its last lines
        ),
    ],
)
def test_why_a_flight_failed_is_what_its_program_printed_last(left, flown_by, until, code, error):
    pilot, jobs = left.saved("p", LESSON, updates=5), flown_by(code)
    jobs.ask("places", pilot, "track1")
    until(lambda: jobs.state("places", pilot, "track1")["state"] == "failed", "it to fail")
    assert jobs.state("places", pilot, "track1") == {"state": "failed", "error": error}


def test_a_program_that_is_not_there_is_a_flight_that_failed(left, tmp_path, until):
    pilot, jobs = left.saved("p", LESSON, updates=5), Jobs(tmp_path / "kept", ["/no/such/program"])
    try:
        jobs.ask("places", pilot, "track1")
        until(lambda: jobs.state("places", pilot, "track1")["state"] == "failed", "it to fail")
        assert "/no/such/program" in jobs.state("places", pilot, "track1")["error"]
    finally:
        jobs.close()


def test_a_folder_that_cannot_be_made_fails_that_flight_and_not_the_next(
    left, stand_in, tmp_path, until
):
    in_the_way = tmp_path / "in-the-way"
    in_the_way.write_text("a file, where the folder to keep flights in should be", encoding="utf-8")
    pilot, jobs = left.saved("p", LESSON, updates=5), Jobs(in_the_way / "kept", stand_in.program)
    try:
        jobs.ask("places", pilot, "track1")
        until(lambda: jobs.state("places", pilot, "track1")["state"] == "failed", "it to fail")
        assert "in-the-way" in jobs.state("places", pilot, "track1")["error"]
        assert stand_in.asked == []

        in_the_way.unlink()
        jobs.ask("places", pilot, "track1")
        until(lambda: jobs.state("places", pilot, "track1")["state"] == "made", "the flight")
    finally:
        jobs.close()


def test_no_flight_is_made_of_a_pilot_that_is_not_there(left, jobs, stand_in):
    missing = left.folder / "missing.pt"
    assert not jobs.ask("places", missing, "track1")
    assert jobs.state("places", missing, "track1") == {"state": "none"}
    assert jobs.out("places", missing, "track1") is None
    assert jobs.made("places", missing) == []
    assert stand_in.asked == []


def test_closing_ends_the_flight_in_the_air_and_flies_no_more(left, jobs, stand_in, until):
    pilot = left.saved("p", LESSON, updates=5)
    stand_in.will("wait")
    for circuit in ("track1", "track2"):
        jobs.ask("places", pilot, circuit)
    until(lambda: jobs.state("places", pilot, "track1").get("share") == 0.25, "its first word")
    jobs.close()  # comes back once the program has ended
    assert jobs.making() is None
    assert jobs.made("places", pilot) == []
    assert jobs.state("places", pilot, "track1") == {"state": "none"}  # ended, not failed
    jobs.ask("places", pilot, "track2")
    assert jobs.state("places", pilot, "track2") == {"state": "none"}
    assert stand_in.asked == ["places p track1"]


def test_unless_it_is_told_otherwise_it_flies_with_the_projects_own_command():
    assert list(FLY_AGAIN) == [sys.executable, "-m", "air65", "fly-again"]
    assert FLY_AGAIN[-1] in cli.COMMANDS
