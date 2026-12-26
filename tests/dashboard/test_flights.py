"""What the screens show of the flights there are of a pilot."""

from air65.dashboard.flights import Flights, pilot_of
from air65.dashboard.runs import Run
from air65.training.train_circuit import Lesson

LESSON = Lesson(("track1", "track2"), made_up=500, updates=100)
NONE = {"state": "none"}


def run_with_tests(left) -> tuple[Run, float]:
    """A run whose pilot was tested on both tracks and on made-up ones, and the time it is."""
    tests = [left.test("track1", 870), left.test("track2", 850), left.test("unseen", 610)]
    left.run("p", LESSON, then=tests)
    return left.one("p")


def test_there_is_a_flight_to_ask_for_on_each_named_track_a_pilot_was_tested_on(left, jobs):
    run, now = run_with_tests(left)
    flights = Flights(jobs, now)
    assert flights.of(run) == {"track1": NONE, "track2": NONE}


def test_a_run_whose_pilot_is_gone_has_no_flights(left, jobs):
    run, now = run_with_tests(left)
    assert pilot_of(run) == left.folder / "p.pt"
    pilot_of(run).unlink()
    assert Flights(jobs, now).of(run) == {}


def test_where_the_drones_crashed_is_read_from_what_the_flight_kept(left, jobs, until):
    run, now = run_with_tests(left)
    jobs.ask(pilot_of(run), "track1")
    until(lambda: jobs.state(pilot_of(run), "track1")["state"] == "made", "the flight")
    told = Flights(jobs, now).of(run)
    assert told["track1"] == {
        "state": "made",
        "drones": 400,
        "finished": 344,
        "crashed": 53,
        "gave_up": 3,
        "gates": [4, 14, 3, 1, 1, 3, 10, 7, 0, 3, 6, 1],
        "took": "4 min 45 s",
    }
    assert told["track2"] == NONE


def test_a_flight_in_the_air_says_how_far_it_is_and_for_how_long(left, jobs, stand_in, until):
    run, _ = run_with_tests(left)
    stand_in.will("wait")
    for circuit in ("track1", "track2"):
        jobs.ask(pilot_of(run), circuit)
    until(lambda: jobs.making() and jobs.making().share == 0.25, "its first word")
    told = Flights(jobs, jobs.making().began + 75.0).of(run)
    assert told["track1"] == {"state": "making", "share": 0.25, "for": "1 min 15 s"}
    assert told["track2"] == {"state": "waiting"}


def test_a_flight_that_failed_says_why(left, jobs, stand_in, until):
    run, now = run_with_tests(left)
    stand_in.will("crash")
    jobs.ask(pilot_of(run), "track2")
    until(lambda: jobs.state(pilot_of(run), "track2")["state"] == "failed", "the end")
    failed = {"state": "failed", "error": "the pilot would not fly"}
    assert Flights(jobs, now).of(run)["track2"] == failed


def test_what_was_kept_and_cannot_be_read_counts_as_a_flight_that_failed(left, jobs):
    run, now = run_with_tests(left)
    jobs.kept.mkdir()
    jobs.out(pilot_of(run), "track1").write_text('{"drones": 400}', encoding="utf-8")
    jobs.out(pilot_of(run), "track2").write_text("cut sho", encoding="utf-8")
    told = Flights(jobs, now).of(run)
    for circuit in ("track1", "track2"):
        places = told[circuit]
        assert places["state"] == "failed"
        assert places["error"].startswith("what was kept of it cannot be read: ")
