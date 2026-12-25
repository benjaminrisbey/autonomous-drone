"""What the screens show of a training."""

import math
import os
import time
from collections.abc import Callable
from dataclasses import replace
from pathlib import Path

import pytest

from air65.dashboard import pilots, shown, words
from air65.dashboard.flights import Flights
from air65.dashboard.runs import RECENT_LINES, Runs
from air65.tracks.circuit import about
from air65.training.ppo import FADES_FROM, Crashes
from air65.training.train_circuit import Lesson
from shared import there

LESSON = Lesson(("track1",), updates=3000, drones=16384, last_crash=-5.0)
SHORT = replace(LESSON, updates=100)
WENT_ON = replace(SHORT, carry_on=Path("runs/base.pt"))
ERROR = ["Traceback (most recent call last):", "torch.OutOfMemoryError: CUDA out of memory."]


def lately(now: float, before: float) -> Callable[[int], float]:
    """A number of a training's learning that changed a little more than a minute before the
    last line of a run left at update 1,000."""
    return lambda update: now if update > 960 else before


def test_a_learning_training_in_a_few_words(left):
    left.run("p", LESSON, upto=1000)
    run, now = left.one("p", alive=True)
    told = shown.summary(run, now)
    assert (told["state"], told["banner"], told["look"]) == ("learning", "Learning", "y")
    assert told["tag"] == "Update 995 of 3,000"
    assert told["line"] == "Update 995 of 3,000, about 1 h 7 min left"
    assert told["why"].startswith("16,384 simulated drones fly at once. After every 0.32 s of")
    assert (told["key"], told["update"], told["of"], told["alive"]) == ("p", 995, 3000, True)
    assert told["share"] == pytest.approx(995 / 3000)
    assert (told["left"], told["left_s"]) == ("1 h 7 min", pytest.approx(4010))
    assert (told["now"]["reward"], told["now"]["speed"]) == (5.0, 0.5)
    assert (told["tests"], told["parent"], told["tries"]) == ([], None, [])


def test_a_training_that_is_over_in_a_few_words(left):
    left.run("through", LESSON, then=[left.test("track1", 870)])
    left.run("untested", LESSON)
    left.run("cut_short", LESSON, upto=500)
    left.run("broke", LESSON, upto=500, then=ERROR)
    runs, now = left.look()
    told = {run.name: shown.summary(run, now) for run in runs}
    assert told["through"]["tag"] == "3,000 updates, tested"
    assert told["through"]["line"].endswith(": 870 of 1,000 flew clean")
    assert told["through"]["tests"][0]["title"] == "Track 1"
    assert (told["through"]["left"], told["through"]["left_s"]) == (None, None)
    assert told["untested"]["tag"] == "3,000 updates, not tested"
    assert told["untested"]["why"] == "It did all it was asked to. Its log has no tests."
    assert (told["cut_short"]["banner"], told["cut_short"]["look"]) == ("Stopped early", "w")
    assert told["cut_short"]["line"].startswith("Stopped early ")
    assert told["cut_short"]["line"].endswith(" at update 495 of 3,000")
    assert told["broke"]["why"].endswith("an error: torch.OutOfMemoryError: CUDA out of memory.")


def test_a_running_training_says_which_test_it_is_in_and_how_long_it_has_been_silent(left):
    both = replace(SHORT, circuits=("track1", "track2"), made_up=500)
    left.run("p", both, then=[left.test("track1", 870)])
    run, now = left.one("p", alive=True)
    assert shown.summary(run, now)["tag"] == "Test 2 of 3"
    assert shown.summary(run, now + 3600)["tag"] == "Silent for 1 h"
    left.log("q", ["building 16384 drones"])
    run, now = left.one("q", alive=True)
    told = shown.summary(run, now)
    assert (told["tag"], told["line"]) == ("No numbers yet", "Starting, no numbers yet")
    assert (told["now"], told["share"], told["update"]) == ({}, None, 0)


def test_how_far_a_training_is_and_how_long_it_has_left(left):
    left.run("p", LESSON, upto=1000)
    run, now = left.one("p", alive=True)
    rows = {row["name"]: row["value"] for row in shown.progress(run, "learning", now)}
    assert list(rows) == [
        "Training for",
        "Time left",
        "Ends at about",
        "Flown so far",
        "Speed",
        "After that",
    ]
    assert rows["Training for"] == "33 min"
    assert rows["Time left"] == "about 1 h 7 min"
    assert rows["Ends at about"].startswith(words.clock(now + 4010))
    assert rows["Flown so far"] == "61 days of flying, 523 million frames"  # by now
    assert rows["Speed"] == "0.5 million frames a second"
    over = [row["name"] for row in shown.progress(left.one("p")[0], "stopped", now)]
    assert over == ["Training for", "Last heard from", "Flown so far", "Speed"]


def test_the_curves_are_as_long_as_each_other_and_end_at_the_last_line(left):
    left.run("p", LESSON)
    steps = left.one("p")[0].log.steps
    curves = shown.series(steps)
    printed = ["reward", "gates", "crashes", "gave_up", "spread", "step"]
    assert list(curves) == ["update", "hours", "speed", *printed]
    assert {len(curve) for curve in curves.values()} == {300}
    assert (curves["update"][-1], curves["hours"][-1]) == (2995, round(5990 / 3600, 4))
    assert len(shown.series(steps, 200)["update"]) == 200
    assert shown.series([]) == {"update": [], "hours": [], "speed": []}


def test_a_long_curve_is_thinned_evenly_and_keeps_its_last_point():
    assert shown.thinned(list(range(7)), 10) == list(range(7))
    picked = shown.thinned(list(range(1200)), 500)
    assert (len(picked), picked[-1], picked[1] - picked[0]) == (400, 1199, 3)


def test_each_number_says_which_way_it_is_going_and_whether_that_is_good(left):
    rising = {"reward": lambda update: update / 100, "crashes": lambda update: update / 10000}
    left.run("p", LESSON, upto=500, **rising)
    run, _ = left.one("p", alive=True)
    cells = {cell["key"]: cell for cell in shown.cells(run)}
    assert list(cells) == ["reward", "gates", "crashes", "gave_up", "spread", "step", "speed"]
    assert (cells["reward"]["trend"], cells["reward"]["good"]) == ("up", True)
    assert (cells["crashes"]["trend"], cells["crashes"]["good"]) == ("up", False)
    assert (cells["gates"]["trend"], cells["gates"]["good"]) == ("level", None)
    assert (cells["spread"]["trend"], cells["spread"]["good"]) == ("level", None)
    assert [cells[key]["value"] for key in ("reward", "step", "speed")] == ["4.95", "1e-04", "0.5"]
    assert cells["speed"]["unit"] == "M frames a second"
    told = shown.measures(run)
    names = [measure["name"] for measure in told]
    assert names[:2] + names[4:] == ["Reward", "Gates", "Trying things out", "Step size", "Speed"]
    # Only the speed is drawn from nothing up: a little slower is then drawn a little lower.
    assert [measure["name"] for measure in told if measure["whole"]] == ["Speed"]


def test_a_number_is_shown_as_the_training_prints_it():
    assert shown.number(4.949, 2) == "4.95"
    assert shown.number(1e-5, None) == "1e-05"
    assert shown.number(math.nan, 2) == shown.number(None, 2) == words.NONE


def test_the_last_minute_as_a_sentence_about_one_drone(left):
    left.run("named", SHORT, gates=3.0, crashes=0.05)
    left.run("made_up", replace(SHORT, made_up=500), gates=3.0, crashes=0.0)
    left.run("lost", SHORT, gates=0.0, crashes=0.5)
    by = {run.name: run for run in left.look()[0]}
    lap = about("track1")["gates"] / 3.0
    assert shown.plain(by["named"]) == (
        f"A drone flies a lap about every {lap:.1f} s, and crashes about once in 20 s of flying."
    )
    assert shown.plain(by["made_up"]) == (
        "A drone flies through a gate about every 0.33 s, and none crashed in the last minute."
    )
    assert shown.plain(by["lost"]) == (
        "A drone does not reach a gate yet, and crashes about once in 2 s of flying."
    )


def test_where_the_rules_of_a_training_change(left):
    left.run("from_scratch", SHORT, upto=50)
    left.run("went_on", WENT_ON, upto=50)
    left.run("sooner", replace(WENT_ON, fades_from=0.2), upto=50)
    by = {run.name: run for run in left.look()[0]}
    grows, full = Crashes().grows, shown.marks(by["from_scratch"])[-1]
    assert [mark["share"] for mark in shown.marks(by["from_scratch"])] == sorted(
        [*grows, FADES_FROM]
    )
    assert full == {"share": max(grows), "says": "A crash costs the full 5 points"}
    assert [mark["share"] for mark in shown.marks(by["went_on"])] == [FADES_FROM]
    assert [mark["share"] for mark in shown.marks(by["sooner"])] == [0.2]


def test_a_healthy_training_passes_every_check(left):
    left.run("p", LESSON, upto=1000)
    run, now = left.one("p", alive=True)
    checks = {check["name"]: check for check in shown.checks(run, now, card_full=0.5)}
    assert list(checks) == [
        "Still writing",
        "Numbers are sound",
        "Reward holding",
        "Speed steady",
        "Saved lately",
        "Card has room",
    ]
    assert all(check["ok"] for check in checks.values())
    assert checks["Still writing"]["says"] == "last line 5 s ago"
    assert checks["Reward holding"]["says"] == "5.00 now, 5.00 at its best"
    assert checks["Speed steady"]["says"] == "0.5 M frames a second"
    assert checks["Card has room"]["says"] == "50 % of the card's memory in use"
    assert "Card has room" not in [check["name"] for check in shown.checks(run, now)]


def test_what_is_wrong_with_a_training_is_said(left):
    lines = [left.line(update) for update in range(5, 400, 5)]
    lines += [left.line(update, took_s=30.0, reward=4.0) for update in range(400, 430, 5)]
    now = left.log("p", lines).stat().st_mtime + 90.0
    pilot = left.saved("p", LESSON, updates=425)
    os.utime(pilot, (now - 600.0, now - 600.0))
    run, now = left.one("p", alive=True, quiet_s=90.0)
    checks = {check["name"]: check for check in shown.checks(run, now, card_full=0.97)}
    assert not any(check["ok"] for name, check in checks.items() if name != "Numbers are sound")
    assert checks["Still writing"]["says"] == "nothing for 1 min 30 s; it prints every 10 s"
    assert checks["Reward holding"]["says"] == "4.00 now, but 5.00 at its best"
    assert checks["Speed steady"]["says"] == "0.2 M frames a second, usually 0.5"
    assert checks["Saved lately"]["says"] == "pilot file written 10 min ago"
    assert checks["Card has room"]["says"].endswith(
        "97 % of the card's memory in use: little is left"
    )


def test_a_number_that_has_run_away_fails_its_check(left):
    left.log(
        "p", [*(left.line(update) for update in range(5, 100, 5)), left.line(100, reward=math.nan)]
    )
    run, now = left.one("p", alive=True)
    sound = next(c for c in shown.checks(run, now) if c["name"] == "Numbers are sound")
    assert sound == {"name": "Numbers are sound", "ok": False, "says": "Reward is not a number"}


def test_a_training_that_keeps_a_journal_has_the_numbers_of_its_learning_too(left):
    left.run("p", LESSON, upto=1000, noted={"change": lambda update: update / 1e5})
    run, now = left.one("p", alive=True)
    told = shown.measures(run)
    assert [(measure["key"], measure["name"]) for measure in told if measure["inner"]] == [
        ("change", "Change"),
        ("foreseen", "Foreseen"),
        ("held", "Held back"),
        ("miss", "Judge's error"),
        ("pull", "Pull"),
    ]
    assert [measure["key"] for measure in told if not measure["inner"]][-1] == "speed"
    assert all(measure["says"] for measure in told)
    # Its numbers of this moment are still the ones it prints.
    assert [cell["key"] for cell in shown.cells(run)][-2:] == ["step", "speed"]
    last = shown.summary(run, now)["now"]
    assert (last["reward"], last["foreseen"], last["change"]) == (5.0, 0.8, 995 / 1e5)

    curves = shown.series(run.log.steps, 500, run.journal)
    assert {len(curve) for curve in curves.values()} == {199}
    assert (curves["held"][0], curves["change"][-1]) == (0.1, 995 / 1e5)
    thinned = shown.series(run.log.steps, 100, run.journal)
    assert thinned["change"] == [update / 1e5 for update in thinned["update"]]


def test_a_curve_of_the_learning_has_a_gap_where_its_journal_has_no_line(left):
    left.run("p", SHORT, upto=50)
    left.journal("p", [20, 25, 45])
    run, _ = left.one("p")
    pull = shown.series(run.log.steps, kept=run.journal)["pull"]
    there = [None if math.isnan(value) else value for value in pull]
    assert there == [None, None, None, 1.2, 1.2, None, None, None, 1.2]  # of its lines 5 to 45


def test_a_training_that_keeps_a_journal_is_checked_on_its_learning_too(left):
    left.run("p", LESSON, upto=1000, noted={})
    run, now = left.one("p", alive=True)
    checks = {check["name"]: check for check in shown.checks(run, now, card_full=0.5)}
    assert list(checks) == [
        "Still writing",
        "Numbers are sound",
        "Reward holding",
        "Updates are gentle",
        "The judge foresees",
        "Speed steady",
        "Saved lately",
        "Card has room",
    ]
    assert all(check["ok"] for check in checks.values())
    assert checks["Updates are gentle"]["says"] == "its choices moved 0.018; up to 0.04 is fine"
    assert checks["The judge foresees"]["says"] == (
        "it foresees 80 % of the swings in points to come"
    )


def test_a_training_whose_learning_goes_wrong_fails_those_checks(left):
    noted = {
        "change": lately(0.061, before=0.018),
        "foreseen": lately(-0.2, before=0.8),
        "pull": lambda update: math.nan if update == 995 else 1.2,
    }
    left.run("p", LESSON, upto=1000, noted=noted)
    run, now = left.one("p", alive=True)
    checks = {check["name"]: check for check in shown.checks(run, now)}
    assert [name for name, check in checks.items() if not check["ok"]] == [
        "Numbers are sound",
        "Updates are gentle",
        "The judge foresees",
    ]
    assert checks["Numbers are sound"]["says"] == "Pull is not a number"
    assert checks["Updates are gentle"]["says"] == "its choices moved 0.061; over 0.04 is a lurch"
    assert checks["The judge foresees"]["says"] == "its guesses are no better than an average"


def test_the_learning_is_not_judged_before_its_journal_holds_a_minute_of_it(left):
    left.run("p", LESSON, upto=30, noted={})
    run, now = left.one("p", alive=True)
    assert len(run.journal.steps) == RECENT_LINES - 1
    assert [check["name"] for check in shown.checks(run, now)] == [
        "Still writing",
        "Numbers are sound",
        "Reward holding",
        "Speed steady",
        "Saved lately",
    ]


def test_where_a_training_came_from_is_told_from_its_journal(left):
    left.run("p", SHORT, upto=50, noted={})
    left.run("none", SHORT, upto=50)
    run, now = left.one("p")
    told = there(shown.origin(run, now))
    assert told["command"] == "air65 train-circuit --out runs/p.pt --updates 3000"
    assert told["rows"] == [
        {"name": "Its code", "value": "commit 0abc123"},
        {"name": "Began", "value": words.when(run.journal.starts[0].at, now)},
        {"name": "Torch", "value": "2.9.1"},
    ]
    assert shown.origin(left.one("none")[0], now) is None

    left.journal("p", [50, 55], start=45, code="1def456")
    left.journal("p", [60], start=55, code="1def456", changed=True)
    run, now = left.one("p")
    rows = {row["name"]: row["value"] for row in there(shown.origin(run, now))["rows"]}
    last = words.when(run.journal.starts[-1].at, now)
    assert list(rows) == ["Its code", "Began", "Went on 2 times, last", "Torch"]
    assert rows["Its code"] == (
        "commit 0abc123, then commit 1def456, then commit 1def456, with changes"
    )
    assert rows["Went on 2 times, last"] == f"from update 55, {last}"


def test_a_journal_that_begins_where_a_training_went_on_says_so(left):
    left.run("p", SHORT, upto=50)
    left.journal("p", [45], start=40)
    run, now = left.one("p")
    rows = there(shown.origin(run, now))["rows"]
    began = words.when(run.journal.starts[0].at, now)
    assert rows[1] == {"name": "Its journal begins", "value": f"at update 40, {began}"}


def test_a_journal_left_by_an_earlier_training_of_its_name_is_not_shown_as_its_own(left):
    pilot = left.run("p", SHORT, upto=50, noted={})
    run, now = left.one("p")
    assert [file["name"] for file in shown.files(run, now)][-1] == "p.journal"
    long_ago = pilot.stat().st_mtime - 3600.0
    os.utime(left.folder / "p.journal", (long_ago, long_ago))
    run, now = left.one("p")
    assert shown.origin(run, now) is None
    assert [file["name"] for file in shown.files(run, now)] == ["p.pt", "p.progress", "p.log"]
    assert not any(measure["inner"] for measure in shown.measures(run))


def test_a_tested_pilot_is_held_against_what_it_went_on_from_and_its_sisters(left):
    left.run("base", SHORT, then=[left.test("track1", 800, run_s=10.0)])
    left.run("a", WENT_ON, then=[left.test("track1", 870, run_s=9.5)])
    left.run("b", replace(WENT_ON, last_crash=-8.0), then=[left.test("track1", 860, run_s=9.5)])
    runs, now = left.look()
    by = {run.name: run for run in runs}
    result = there(shown.result(by["a"], runs))
    assert [(row["name"], row["what"]) for row in result["against"]] == [
        ("base", "what it went on from"),
        ("b", "a crash costs 8 points"),
    ]
    assert [row["judged"]["verdict"] for row in result["against"]] == ["better", "same"]
    assert result["counted"] == ""  # each of them is shown
    assert (result["tracks"][0]["title"], result["tracks"][0]["finished"]) == ("Track 1", 870)
    assert {row["name"] for row in there(shown.result(by["base"], runs))["against"]} == {"a", "b"}

    told = shown.compared([by["a"], by["b"]], now)
    assert told["differs"] == [{"name": "A crash costs", "values": ["5 points", "8 points"]}]
    assert [judged["verdict"] for judged in told["judged"]] == ["same"]
    assert [(run["name"], run["series"]["update"][-1]) for run in told["runs"]] == [
        ("a", 95),
        ("b", 95),
    ]
    assert told["rule"] == pilots.RULE


def test_of_many_sisters_those_most_like_it_are_shown_and_all_are_counted(left, jobs):
    for cost in range(6, 20):
        flew = left.test("track1", 500 if cost < 10 else 870)
        left.run(f"far{cost}", replace(SHORT, last_crash=-float(cost), seed=cost), then=[flew])
    left.run("near", replace(SHORT, seed=99), then=[left.test("track1", 870)])
    left.run("mine", SHORT, then=[left.test("track1", 870)])
    runs, now = left.look()
    mine = next(run for run in runs if run.name == "mine")
    told = shown.detail(mine, runs, now, Flights(jobs, [], now))
    assert (told["sisters"], len(told["beside"])) == (15, 12)
    assert told["beside"][0]["name"] == "near"  # nothing but its seed is another
    against = told["result"]["against"]
    assert (len(against), against[0]["name"]) == (12, "near")
    assert told["result"]["counted"] == (
        "Of its 15 sister runs that were tested it is better than 4 and as good as 11."
    )


def test_a_pilot_that_was_tested_in_other_conditions_is_not_called_better_or_worse(left):
    late = replace(WENT_ON, conditions=replace(WENT_ON.conditions, video_frames=(4, 8)))
    left.run("base", SHORT, then=[left.test("track1", 800, run_s=10.0)])
    left.run("a", WENT_ON, then=[left.test("track1", 870, run_s=9.5)])
    left.run("late", late, then=[left.test("track1", 600, run_s=11.0)])
    runs, now = left.look()
    by = {run.name: run for run in runs}
    result = there(shown.result(by["late"], runs))
    assert [(row["name"], row["what"]) for row in result["against"]] == [
        ("base", "what it went on from"),
        ("a", "video 20 to 40 ms late"),
    ]
    # Fewer of its drones finished, and later. But their video was twice as late.
    assert [row["judged"]["verdict"] for row in result["against"]] == ["unlike", "unlike"]
    assert result["against"][1]["judged"]["why"] == [
        {"title": "late", "says": "video 40 to 80 ms late"},
        {"title": "a", "says": "video 20 to 40 ms late"},
    ]
    assert there(shown.result(by["a"], runs))["against"][0]["judged"]["verdict"] == "better"

    told = shown.compared([by["a"], by["late"]], now)
    assert told["differs"] == [
        {"name": "Video arrives late by", "values": ["20 to 40 ms", "40 to 80 ms"]}
    ]
    assert [(judged["verdict"], judged["tracks"]) for judged in told["judged"]] == [("unlike", [])]


def test_a_training_without_tests_has_no_result(left):
    left.run("p", SHORT, upto=50)
    run, _ = left.one("p")
    assert shown.result(run, [run]) is None


def test_what_happened_lately_is_listed_the_newest_first(left):
    left.run("through", SHORT, then=[left.test("track1", 870)])
    left.run("broke", SHORT, upto=50, then=ERROR)
    for age, name in enumerate(("broke", "through"), start=2):
        then = time.time() - 100 * age
        os.utime(left.folder / f"{name}.log", (then, then))
    left.run("live", replace(SHORT, last_crash=-8.0), upto=50)
    runs, now = left.look(alive=["live"])
    assert [(event["look"], event["says"]) for event in shown.events(runs, now)] == [
        ("r", "broke failed at update 45 of 100"),
        ("g", "through finished: 870 of 1,000 flew clean"),
        ("y", "live began: a crash costs 8 points"),
    ]


def test_a_batch_that_began_together_is_one_event(left):
    batch = ["crash9", "crash10", "crash11", "crash12"]
    for name in batch:
        left.run(name, replace(SHORT, last_crash=-float(name[5:])), upto=50)
    left.run("later", SHORT, upto=50)
    now = left.look()[1]
    began = {left.folder / f"{name}.log": now - 3600.0 + 60 * k for k, name in enumerate(batch)}
    later = {left.folder / "later.log": now - 600.0}

    def told(writing: dict[Path, float]) -> list[str]:
        events = shown.events(Runs([left.folder]).look(now, writing), now)
        return [event["says"] for event in events if "began" in event["says"]]

    assert told(began | later) == [
        "later began: a crash costs 5 points",
        "4 trainings began: crash9, crash10 and 2 more",
    ]
    # A few that began together are told one by one.
    del began[left.folder / "crash12.log"]
    apart = "crash{0} began: a crash costs {0} points"
    assert told(began) == [apart.format(cost) for cost in (11, 10, 9)]


def test_everything_about_one_run(left, jobs):
    left.run("p", SHORT, then=[left.test("track1", 870), left.test("unseen", 610)])
    run, now = left.one("p")
    told = shown.detail(run, [run], now, Flights(jobs, [], now))
    assert (told["state"], told["checks"], told["beside"]) == ("finished", [], [])
    assert [track["circuit"] for track in told["result"]["tracks"]] == ["track1", "unseen"]
    assert told["flights"] == {"track1": {"replay": {"state": "none"}, "places": {"state": "none"}}}
    assert told["replays"] == []
    assert [file["name"] for file in told["files"]] == ["p.pt", "p.progress", "p.log"]
    assert told["origin"] is None  # it kept no journal
    assert told["settings"][0] == {
        "key": "carry_on",
        "name": "Goes on from",
        "value": "nothing: it starts from scratch",
        "tried": False,
    }
    assert [fact["name"] for fact in told["facts"]][:2] == ["Goes on from", "Tracks"]
    assert told["series"]["update"][-1] == 95
    assert (told["error"], told["resumed"]) == ([], [])


def test_a_learning_run_is_shown_with_its_checks_and_its_sisters_behind_it(left, jobs):
    left.run("p", LESSON, upto=500, noted={})
    left.run("q", replace(LESSON, last_crash=-8.0), upto=500, noted={"held": 0.3})
    runs, now = left.look(alive=["p", "q"])
    run = next(run for run in runs if run.name == "p")
    told = shown.detail(run, runs, now, Flights(jobs, [], now), card_full=0.5)
    assert [check["name"] for check in told["checks"]][-1] == "Card has room"
    assert [(other["name"], other["tries"]) for other in told["beside"]] == [
        ("q", ["a crash costs 8 points"])
    ]
    # With their journals, the numbers of their learning are drawn as the ones they print are.
    assert (told["series"]["held"][-1], told["beside"][0]["series"]["held"][-1]) == (0.1, 0.3)
    assert told["origin"]["rows"][0] == {"name": "Its code", "value": "commit 0abc123"}
    assert [file["name"] for file in told["files"]][-1] == "p.journal"
    assert told["tries"] == ["a crash costs 5 points"]
    assert told["flights"] == {}
    assert next(fact for fact in told["facts"] if fact["tried"])["name"] == "A crash costs"
