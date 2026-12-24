"""What the screens show of the flights there are of a pilot."""

import time

from air65.dashboard import replays
from air65.dashboard.flights import Flights, pilot_of
from air65.dashboard.runs import Run, Runs
from air65.training.train_circuit import Lesson

LESSON = Lesson(("track1", "track2"), made_up=500, updates=100)
TRACK1 = "RaceGOW 6, Track 1"
NONE = {"replay": {"state": "none"}, "places": {"state": "none"}}


def run_with_tests(left) -> tuple[Run, float]:
    """A run whose pilot was tested on both tracks and on made-up ones, and the time it is."""
    tests = [left.test("track1", 870), left.test("track2", 850), left.test("unseen", 610)]
    left.run("p", LESSON, then=tests)
    return left.one("p")


def test_there_is_a_flight_to_ask_for_on_each_named_track_a_pilot_was_tested_on(left, jobs):
    run, now = run_with_tests(left)
    flights = Flights(jobs, [], now)
    assert flights.of(run) == {"track1": NONE, "track2": NONE}
    assert flights.replays(run) == []


def test_a_run_whose_pilot_is_gone_has_no_flights(left, jobs):
    run, now = run_with_tests(left)
    assert pilot_of(run) == left.folder / "p.pt"
    pilot_of(run).unlink()
    assert Flights(jobs, [], now).of(run) == {}


def test_where_the_drones_crashed_is_read_from_what_the_flight_kept(left, jobs, until):
    run, now = run_with_tests(left)
    jobs.ask("places", pilot_of(run), "track1")
    until(lambda: jobs.state("places", pilot_of(run), "track1")["state"] == "made", "the flight")
    told = Flights(jobs, [], now).of(run)
    assert told["track1"]["places"] == {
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
        jobs.ask("places", pilot_of(run), circuit)
    until(lambda: jobs.making() and jobs.making().share == 0.25, "its first word")
    told = Flights(jobs, [], jobs.making().began + 75.0).of(run)
    assert told["track1"]["places"] == {"state": "making", "share": 0.25, "for": "1 min 15 s"}
    assert told["track2"]["places"] == {"state": "waiting"}
    assert told["track1"]["replay"] == {"state": "none"}


def test_a_flight_that_failed_says_why(left, jobs, stand_in, until):
    run, now = run_with_tests(left)
    stand_in.will("crash")
    jobs.ask("replay", pilot_of(run), "track2")
    until(lambda: jobs.state("replay", pilot_of(run), "track2")["state"] == "failed", "the end")
    failed = {"state": "failed", "error": "the pilot would not fly"}
    assert Flights(jobs, [], now).of(run)["track2"] == {"replay": failed, "places": NONE["places"]}


def test_a_replay_that_the_dashboard_made_is_linked(left, jobs, until):
    run, now = run_with_tests(left)
    jobs.ask("replay", pilot_of(run), "track1")
    until(lambda: jobs.state("replay", pilot_of(run), "track1")["state"] == "made", "the flight")
    (page,) = replays.replays([left.folder], jobs.kept)
    flights = Flights(jobs, [page], now)
    assert flights.of(run)["track1"]["replay"] == {"state": "made", "page": page.key}
    assert flights.of(run)["track2"]["replay"] == {"state": "none"}
    assert flights.replays(run) == [{"track": TRACK1, "page": page.key}]


def test_a_replay_beside_the_runs_is_linked_without_being_asked_for(left, jobs, replay_page):
    run, now = run_with_tests(left)
    replay_page(left.folder / "show" / "race.html", TRACK1, ["sure3", "p"])
    replay_page(left.folder / "show" / "others.html", TRACK1, ["sure3"])
    pages = replays.replays([left.folder], jobs.kept)
    (mine,) = (page for page in pages if "p" in page.pilots)
    flights = Flights(jobs, pages, now)
    assert flights.of(run)["track1"]["replay"] == {"state": "made", "page": mine.key}
    assert flights.replays(run) == [{"track": TRACK1, "page": mine.key}]


def test_a_replay_beside_a_copy_of_the_run_is_linked_as_well(left, jobs, replay_page):
    run_with_tests(left)
    folders = [left.folder, left.copied("copy").folder]
    replay_page(folders[1] / "show" / "race.html", TRACK1, ["p"])
    (page,) = replays.replays(folders, jobs.kept)
    now = time.time()
    (run,) = Runs(folders).look(now)
    assert run.folder == left.folder
    assert Flights(jobs, [page], now).replays(run) == [{"track": TRACK1, "page": page.key}]


def test_what_was_kept_and_cannot_be_read_counts_as_a_flight_that_failed(left, jobs):
    run, now = run_with_tests(left)
    jobs.kept.mkdir()
    jobs.out("replay", pilot_of(run), "track1").write_text("<html>no replay", encoding="utf-8")
    jobs.out("places", pilot_of(run), "track1").write_text('{"drones": 400}', encoding="utf-8")
    jobs.out("places", pilot_of(run), "track2").write_text("cut sho", encoding="utf-8")
    told = Flights(jobs, replays.replays([left.folder], jobs.kept), now).of(run)
    assert told["track1"]["replay"] == {
        "state": "failed",
        "error": "what was kept of it is not a replay",
    }
    for circuit in ("track1", "track2"):
        places = told[circuit]["places"]
        assert places["state"] == "failed"
        assert places["error"].startswith("what was kept of it cannot be read: ")
