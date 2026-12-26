"""The state of every training, worked out from the files it writes."""

import math
import os
import shutil
import time
from dataclasses import replace
from pathlib import Path

import pytest
import torch

from air65.dashboard import saved, shown
from air65.dashboard.runs import (
    JOURNAL_BEHIND_S,
    QUIET_S,
    QUIET_STARTING_S,
    QUIET_TESTING_S,
    SETTLED_S,
    Runs,
    apart,
    parent,
    tried,
)
from air65.training.logs import GAVE_UP
from air65.training.train_circuit import Lesson
from shared import there

LESSON = Lesson(("track1",), updates=3000)
WENT_ON = replace(LESSON, carry_on=Path("runs/sure3.pt"))
ERROR = ["Traceback (most recent call last):", "torch.OutOfMemoryError: CUDA out of memory."]


def detector_line(update: int) -> str:
    """A line of progress as train_detector.py prints it, a second after the one before."""
    return f"{update:5.0f} s  update {update:6}  {2150:5.0f} pictures/s  loss {1 / update:.3f}"


def test_a_training_that_is_printing_is_learning(left):
    left.run("p", LESSON, upto=500)
    run, now = left.one("p", alive=True)
    assert run.state(now) == "learning"
    assert (run.update, run.kind, run.trained) == (495, "pilot", False)
    assert run.share == pytest.approx(495 / 3000)


def test_a_reward_that_no_longer_rises_is_levelling_off(left):
    left.run("level", LESSON, upto=700)
    left.run("rising", LESSON, upto=700, reward=lambda update: update / 100)
    runs, now = left.look(alive=["level", "rising"])
    assert {run.name: run.state(now) for run in runs} == {
        "level": "levelling off",
        "rising": "learning",
    }


def test_nothing_is_said_of_the_stretch_in_which_a_crash_costs_more_each_update(left):
    left.run("from_scratch", LESSON, upto=1500)
    left.run("went_on", WENT_ON, upto=1500)
    runs, now = left.look(alive=["from_scratch", "went_on"])
    assert {run.name: run.state(now) for run in runs} == {
        "from_scratch": "learning",
        "went_on": "levelling off",
    }


def test_a_running_training_that_has_gone_silent_has_stalled(left):
    left.run("p", LESSON, upto=500)
    run, now = left.one("p", alive=True, quiet_s=QUIET_S - 1)
    assert run.state(now) == "learning"
    assert run.state(now + 2) == "stalled"


def test_a_training_that_is_through_and_still_running_is_in_its_tests(left):
    left.run("p", LESSON)
    run, now = left.one("p", alive=True)
    assert run.last.update == 2995  # its last line is printed a few updates before the end
    assert (run.trained, run.update, run.share) == (True, 3000, 1.0)
    assert run.state(now) == "testing"
    assert run.state(now + QUIET_TESTING_S) == "stalled"


def test_a_training_without_numbers_yet_is_starting(left):
    left.log("p", ["building 16384 drones"])
    run, now = left.one("p", alive=True)
    assert run.state(now) == "starting"
    assert run.state(now + QUIET_STARTING_S) == "stalled"
    assert left.look()[0] == []  # and with no program writing it, it is no training


def test_the_states_of_a_training_that_is_no_longer_running(left):
    left.run("through", LESSON, then=[left.test("track1", 870)])
    left.run("cut_short", LESSON, upto=500)
    left.run("broke", LESSON, upto=500, then=ERROR)
    left.log("nameless", [left.line(5), left.line(10)])
    left.log("old_tested", [left.line(5), left.test("track1", 700)])
    runs, now = left.look()
    assert {run.name: run.state(now) for run in runs} == {
        "through": "finished",
        "cut_short": "stopped",
        "broke": "failed",
        "nameless": "ended",  # it saved nothing that says how long it was meant to train
        "old_tested": "finished",
    }


def test_a_training_that_was_given_up_says_why_until_it_goes_on(left):
    why = f"{GAVE_UP} 52 % of its updates: it loses 9.1 % of its flights at each gate"
    left.run("p", LESSON, upto=500, then=[why])
    run, now = left.one("p")
    assert (run.state(now), shown.summary(run, now)["why"]) == ("stopped", f"It {why}.")
    went_on = ["resuming after 990 s, update 495", left.line(500)]
    left.run("p", LESSON, upto=500, then=[why, *went_on])
    run, now = left.one("p")
    assert "with --resume to go on" in shown.summary(run, now)["why"]


def test_a_detectors_training_is_through_when_its_minutes_are_used_up(left):
    left.log("d", [detector_line(update) for update in range(20, 320, 20)])
    told = {"settings": [10.0, 256, 0, "Pictures", None], "updates": 300, "elapsed_s": 300.0}
    torch.save(told, left.folder / "d.progress")
    run, now = left.one("d", alive=True)
    assert (run.kind, run.state(now)) == ("detector", "learning")
    assert run.share == pytest.approx(0.5)
    assert run.left_s() == pytest.approx(300.0)
    assert run.tests() == []


def test_the_time_left_is_at_the_pace_of_its_last_lines(left):
    left.run("p", LESSON, upto=1000)
    run, _ = left.one("p", alive=True)
    assert run.left_s() == pytest.approx(2.0 * (3000 - 995))


def test_a_log_that_is_no_trainings_keeps_its_tests_apart(left):
    left.log("checks", ["stand-in: " + left.test("track1", 700)])
    book = Runs([left.folder])
    assert book.look(time.time()) == []
    assert [test.label for test in book.elsewhere["checks"]] == ["stand-in"]


def test_running_trainings_come_first_and_then_the_newest(left):
    for age, name in enumerate(("new", "live", "old"), start=1):
        left.run(name, LESSON, upto=20)
        then = time.time() - 100 * age
        os.utime(left.folder / f"{name}.log", (then, then))
    runs, _ = left.look(alive=["live"])
    assert [run.name for run in runs] == ["live", "new", "old"]
    assert [run.alive for run in runs] == [True, False, False]


def test_running_trainings_keep_their_places_whichever_of_them_printed_last(left):
    names = ["s1", "s2", "s10", "S11"]
    for age, name in enumerate(("s10", "S11", "s1", "s2")):
        left.run(name, LESSON, upto=20)
        then = time.time() - age
        os.utime(left.folder / f"{name}.log", (then, then))
    assert [run.name for run in left.look(alive=names)[0]] == names
    os.utime(left.folder / "s2.log")  # which has printed another line
    assert [run.name for run in left.look(alive=names)[0]] == names


def test_two_runs_of_one_name_are_told_apart_by_their_place(left):
    other = left.elsewhere("elsewhere")
    left.run("p", LESSON, upto=20)
    other.run("p", LESSON, upto=20, reward=6.0)
    left.run("q", LESSON, upto=20)
    book = Runs([left.folder])
    book.add(other.folder)
    book.add(other.folder)  # a folder that is added twice is looked in once
    keys = sorted(run.key for run in book.look(time.time()))
    assert keys == ["p (elsewhere)", "p (here)", "q"]
    assert len(Runs([left.folder, left.folder / ".." / "runs"]).look(time.time())) == 2


def test_runs_of_one_name_are_told_apart_wherever_their_folders_are(left):
    # Two batches of trainings, each kept in a folder inside the folder of runs: the folder above
    # them is the same, and what tells them apart is their own names.
    first, second = left.within("first"), left.within("second")
    for folder, reward in ((first, 5.0), (second, 6.0)):
        folder.run("p", LESSON, upto=20, reward=reward)
        folder.run("q", LESSON, upto=20, reward=reward)
    first.run("only", LESSON, upto=20)
    book = Runs([first.folder, second.folder])
    runs = book.look(time.time())
    assert sorted(run.key for run in runs) == [
        "only",
        "p (first)",
        "p (second)",
        "q (first)",
        "q (second)",
    ]
    assert {run.key: run.folder for run in runs if run.name == "p"} == {
        "p (first)": first.folder,
        "p (second)": second.folder,
    }
    # With one beside them and one elsewhere, each is still told from every other, in as few
    # words as do it.
    for folder, reward in ((left, 7.0), (left.elsewhere("elsewhere"), 8.0)):
        folder.run("p", LESSON, upto=20, reward=reward)
        book.add(folder.folder)
    keys = {run.key: run.folder for run in book.look(time.time()) if run.name == "p"}
    assert keys == {
        "p (first)": first.folder,
        "p (second)": second.folder,
        "p (here/runs)": left.folder,
        "p (elsewhere/runs)": left.folder.parent.parent / "elsewhere" / "runs",
    }


def test_a_run_that_was_copied_into_another_folder_is_one_run(left):
    left.run("p", LESSON, then=[left.test("track1", 870)])
    left.run("ran_away", LESSON, upto=500, reward=math.nan)
    copy = left.copied("copy")
    for first, second in ((left.folder, copy.folder), (copy.folder, left.folder)):
        runs = Runs([first, second]).look(time.time())
        assert sorted(run.key for run in runs) == ["p", "ran_away"]
        assert [(run.folder, run.copies) for run in runs] == [(first, [second])] * 2


def test_of_the_copies_of_a_run_the_one_that_tells_the_most_is_shown(left):
    left.run("p", LESSON, upto=300)
    log, bare, newer = left.folder / "p.log", left.elsewhere("bare"), left.copied("newer")
    shutil.copy2(log, bare.folder)  # without what the training saved
    then = log.stat().st_mtime + 60.0  # as of a copy that does not keep the times
    os.utime(newer.folder / "p.log", (then, then))
    (run,) = Runs([bare.folder, newer.folder, left.folder]).look(time.time())
    assert (run.folder, run.copies) == (left.folder, [newer.folder, bare.folder])


def test_a_training_that_goes_on_after_it_was_copied_is_shown_as_it_goes_on(left):
    left.run("p", LESSON, upto=300)
    copy = left.copied("copy")
    book, log, now = Runs([copy.folder, left.folder]), left.folder / "p.log", time.time()
    (run,) = book.look(now, {log: now - 3600.0})
    assert (run.folder, run.update, run.alive) == (left.folder, 295, True)
    left.run("p", LESSON, upto=500)
    (run,) = book.look(now)
    assert (run.folder, run.update, run.copies) == (left.folder, 495, [copy.folder])


def test_two_trainings_are_two_however_alike_they_began(left):
    left.run("p", LESSON, upto=500)
    early, other = left.elsewhere("early"), left.elsewhere("other")
    early.run("p", LESSON, upto=300)  # a copy of either: it is counted to one of them
    other.run("p", LESSON, upto=500, reward=lambda update: 5.0 if update < 300 else 6.0)
    runs = Runs([early.folder, left.folder, other.folder]).look(time.time())
    assert {run.folder for run in runs} == {left.folder, other.folder}
    assert [folder for run in runs for folder in run.copies] == [early.folder]


def test_no_training_that_is_being_written_is_a_copy_of_another(left):
    left.run("p", LESSON, upto=20)
    other = left.copied("other")
    logs, now = [folder.folder / "p.log" for folder in (left, other)], time.time()
    book = Runs([left.folder, other.folder])
    both = {"p (here)", "p (other)"}
    assert {run.key for run in book.look(now, dict.fromkeys(logs, now - 60.0))} == both
    other.log("p", [])  # it begins anew, and has not printed a line yet
    assert {run.key for run in book.look(now, {logs[1]: now - 60.0})} == both


@pytest.mark.parametrize(
    ("folders", "places"),
    [
        (["/home/a/runs", "/home/b/runs"], ["a", "b"]),
        (["/home/a/runs/first", "/home/a/runs/second"], ["first", "second"]),
        (["/home/a/runs", "/home/a/runs/first"], ["runs", "first"]),
        (["/home/a/runs", "/home/b/runs", "/home/b/runs/first"], ["a/runs", "b/runs", "first"]),
        (["/x/a/runs", "/y/a/runs", "/y/b/runs"], ["x/a", "y/a", "b"]),
        (["/runs", "/home/runs"], ["/", "home"]),
        (["/home/a/runs"], ["/"]),  # alone, nothing has to tell it from another
    ],
)
def test_folders_are_told_apart_by_the_end_of_their_paths_that_no_other_has(folders, places):
    assert apart([Path(folder) for folder in folders]) == places


def test_a_training_under_the_name_of_an_earlier_one_has_its_own_settings(left):
    left.run("p", replace(LESSON, updates=20, seed=1))
    book, log = Runs([left.folder]), left.folder / "p.log"
    now = log.stat().st_mtime
    [earlier] = book.look(now + 5.0, {log: now - 60.0})
    assert earlier.trained
    left.run("p", replace(LESSON, updates=500, seed=2), upto=40)
    now = log.stat().st_mtime
    [later] = book.look(now + 5.0, {log: now - 1.0})  # and it prints all the time
    assert (later.settings["seed"], later.trained) == (2, False)
    assert later.last and later.last.update == 35


def test_sisters_are_one_recipe_with_a_setting_or_two_varied(left):
    left.run("a", WENT_ON, upto=20)
    left.run("b", replace(WENT_ON, last_crash=-8.0), upto=20)
    left.run("c", replace(WENT_ON, last_crash=-8.0, seed=1, entropy=0.5), upto=20)
    left.run("longer", replace(WENT_ON, updates=6000), upto=20)
    left.log("nameless", [left.line(5)])
    runs, _ = left.look()
    by = {run.name: run for run in runs}
    assert [run.name for run in by["a"].sisters] == ["b"]
    assert {run.name for run in by["b"].sisters} == {"a", "c"}
    assert tried(by["a"]) == ["last_crash"]
    assert tried(by["b"]) == ["last_crash", "entropy", "seed"]  # in the order they are shown
    assert by["longer"].sisters == by["nameless"].sisters == []
    assert (parent(by["a"]), parent(by["nameless"])) == ("sure3", None)


def test_a_training_that_keeps_a_journal_is_read_with_it(left):
    left.run("kept", LESSON, upto=500, noted={})
    left.run("none", LESSON, upto=500)
    by = {run.name: run for run in left.look(alive=["kept", "none"])[0]}
    told = by["kept"].journal
    assert [(start.update, start.code) for start in told.starts] == [(0, "0abc123")]
    assert list(told.steps) == list(range(5, 500, 5))  # one for each line it printed
    assert told.now == {"change": 0.018, "foreseen": 0.8, "held": 0.1, "miss": 0.15, "pull": 1.2}
    assert (by["none"].journal.starts, by["none"].journal.steps) == ([], {})


def test_a_journal_is_read_on_as_a_training_that_went_on_adds_to_it(left):
    left.run("p", LESSON, upto=500, noted={})
    book = Runs([left.folder])
    (first,) = book.look(time.time())
    assert list(first.journal.steps)[-1] == 495
    left.journal("p", [495, 500, 505], start=490, code="1def456")
    (second,) = book.look(time.time())
    assert [(start.update, start.code) for start in second.journal.starts] == [
        (0, "0abc123"),
        (490, "1def456"),
    ]
    assert list(second.journal.steps)[-4:] == [490, 495, 500, 505]


def test_a_journal_far_behind_the_pilot_was_left_by_an_earlier_training_of_the_name(left):
    saved_at = left.run("p", LESSON, upto=500, noted={}).stat().st_mtime
    journal = left.folder / "p.journal"
    for behind_s, steps in ((JOURNAL_BEHIND_S + 1.0, 0), (JOURNAL_BEHIND_S - 1.0, 99)):
        os.utime(journal, (saved_at - behind_s, saved_at - behind_s))
        run, _ = left.one("p")
        assert (len(run.journal.steps), len(run.journal.starts)) == (steps, min(steps, 1))


def test_what_a_learning_training_saved_is_read_again_only_once_it_goes_quiet(left, monkeypatch):
    left.run("p", LESSON, upto=500)
    read, real = [], saved.progress
    monkeypatch.setattr(saved, "progress", lambda path: read.append(path) or real(path))
    book, log = Runs([left.folder]), left.folder / "p.log"
    now = log.stat().st_mtime + 5.0
    (first,) = book.look(now, {log: now - 60.0})
    os.utime(left.saved("p", LESSON, updates=510).with_suffix(".progress"), (now, now))
    (second,) = book.look(now + 1.0, {log: now - 60.0})
    assert (len(read), second.progress) == (1, first.progress)
    (third,) = book.look(now + SETTLED_S, {log: now - 60.0})
    assert (len(read), there(third.progress).updates) == (2, 510)
