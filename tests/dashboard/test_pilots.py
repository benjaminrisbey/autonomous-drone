"""The pilots that were tested, side by side."""

import math
import os
import shutil
import time
from dataclasses import fields, replace
from typing import Any

import pytest
import torch

from air65.dashboard import lessons, pilots
from air65.dashboard.flights import Flights
from air65.dashboard.fly_again import places
from air65.dashboard.runs import Runs
from air65.pilots.real import Conditions
from air65.tracks.layouts import about
from air65.training import logs
from air65.training.ppo import Progress, save_progress
from air65.training.train_circuit import Lesson
from shared import there

RADIO = Conditions(video_frames=(4, 8), stick_frames=(1, 3))
BY_CAMERA = Lesson(("track1", "track2"), updates=100, conditions=RADIO, by_camera=True)
TOLD = replace(BY_CAMERA, by_camera=False)
SEEN_LATE = "Flies by its camera, video 40 to 80 ms late, sticks 10 to 30 ms late"
DRONES = 16  # as many as every flight on the processor: see test_fly_again.py


def flew(
    finished: int, run_s: float, circuit: str = "track1", drones: int = 1000
) -> dict[str, logs.Tested]:
    """A pilot's one test, by the name of its circuit."""
    test = logs.Tested("", circuit, finished, drones, 10, 3, run_s, run_s - 1.0, run_s / 3.4, 13.5)
    return {circuit: test}


@pytest.mark.parametrize(
    ("finished", "run_s", "verdict", "says"),
    [
        (870, 9.5, "better", "7 in 100 more finish and 0.50 s faster over three laps"),
        (700, 10.5, "worse", "10 in 100 fewer finish and 0.50 s slower over three laps"),
        (870, 10.5, "mixed", "7 in 100 more finish and 0.50 s slower over three laps"),
        (810, 10.1, "same", "1 in 100 more finish (may be chance) and as fast"),
        (800, 10.0, "same", "as many finish and as fast"),
        (0, math.nan, "worse", "80 in 100 fewer finish and no time to compare"),
    ],
)
def test_one_pilots_test_against_one_of_800_finishers_in_ten_seconds(
    finished, run_s, verdict, says
):
    judged = there(pilots.judged(flew(finished, run_s), flew(800, 10.0)))
    assert (judged["verdict"], judged["tracks"][0]["says"]) == (verdict, says)
    assert (judged["word"], judged["look"], judged["than"]) == pilots.VERDICTS[verdict]


def test_more_finishers_out_of_a_few_drones_may_be_chance():
    judged = there(pilots.judged(flew(15, 9.5, drones=16), flew(12, 9.5, drones=16)))
    assert judged["verdict"] == "same"
    assert judged["tracks"][0]["says"] == "19 in 100 more finish (may be chance) and as fast"


def test_a_pilot_is_better_only_if_it_is_worse_on_no_track():
    both = flew(870, 9.5) | flew(700, 12.0, "track2")
    theirs = flew(800, 10.0) | flew(800, 12.0, "track2")
    judged = there(pilots.judged(both, theirs))
    assert judged["verdict"] == "mixed"
    assert [track["title"] for track in judged["tracks"]] == ["Track 1", "Track 2"]
    assert pilots.judged(flew(870, 9.5), flew(800, 10.0, "track2")) is None  # no track in common


def test_a_test_says_which_times_to_beat_it_beats():
    records = about("track1")["records"]
    quickest, slowest = min(records.values()), max(records.values())
    assert len(pilots.cell(flew(870, quickest - 0.01)["track1"])["beats"]) == len(records)
    assert pilots.cell(flew(870, slowest + 0.01)["track1"])["beats"] == []
    cell = pilots.cell(flew(870, slowest - 0.01)["track1"])
    assert cell["beats"] == [max(records, key=records.get)]
    assert (cell["finished"], cell["drones"], cell["share"]) == (870, 1000, 0.87)
    assert pilots.records("track1")[0] == {"who": min(records, key=records.get), "s": quickest}
    assert pilots.cell(flew(870, 1.0, "unseen")["unseen"])["beats"] == []


def test_what_the_screens_say_of_a_track():
    told, known = pilots.track("track1"), about("track1")
    assert (told["title"], told["full"], told["gates"]) == ("Track 1", known["title"], 12)
    assert pilots.track("unseen") == {
        "circuit": "unseen",
        "title": "New made-up tracks",
        "full": "New made-up tracks",
        "gates": None,
        "records": [],
    }


def test_pilots_compare_only_if_they_were_tested_alike():
    by_camera = pilots.Pilot("a", {}, {"by_camera": True, "conditions.video_frames": [4, 8]})
    as_saved = replace(by_camera, conditions=by_camera.conditions | {"tune": "air65"})
    told = replace(by_camera, conditions=by_camera.conditions | {"by_camera": False})
    unknown = pilots.Pilot("b", {})
    assert by_camera.comparable(as_saved)  # as far as both say
    assert not by_camera.comparable(told)
    assert not by_camera.comparable(unknown)
    assert by_camera.how == "Flies by its camera, video 40 to 80 ms late"
    assert unknown.how == "Conditions not saved"


def test_every_condition_a_training_can_be_told_is_one_its_tests_are_held_to():
    told = {f"conditions.{field.name}" for field in fields(Conditions)}
    assert told <= set(pilots.TESTED_WITH)
    assert len(set(pilots.TESTED_WITH)) == len(pilots.TESTED_WITH)
    assert set(pilots.TESTED_WITH) <= set(lessons.BRIEF)  # each has its words for a heading


def saved_by(lesson: Lesson, without: str = "") -> dict[str, Any]:
    """What a training saved, read back; `without` a setting, as before one could be told it."""
    told = lessons.flat(lessons.read(repr(lesson)))
    return {key: value for key, value in told.items() if key != without}


def test_a_pilot_tested_with_a_camera_known_less_well_does_not_compare():
    off = "conditions.camera_off_deg"
    at_half = replace(BY_CAMERA, conditions=replace(RADIO, camera_off_deg=0.5))
    at_two = replace(BY_CAMERA, conditions=replace(RADIO, camera_off_deg=2.0))
    usual = pilots.Pilot("usual", {}, pilots.conditions(saved_by(at_half)))
    older = pilots.Pilot("older", {}, pilots.conditions(saved_by(at_half, without=off)))
    harder = pilots.Pilot("harder", {}, pilots.conditions(saved_by(at_two)))
    assert older.conditions[off] == 0.5  # what every training did before it could be told
    assert usual.comparable(older) and older.comparable(usual)
    assert not harder.comparable(usual) and not older.comparable(harder)
    assert pilots.unlike(harder.conditions, older.conditions) == [off]

    assert usual.how == harder.how == f"{SEEN_LATE}, simulator settings"
    assert pilots.hows([usual, older]) == [usual.how, usual.how]  # nothing to tell them apart by
    assert pilots.hows([usual, older, harder]) == [
        f"{usual.how}, camera angle known to 0.5°",
        f"{usual.how}, camera angle known to 0.5°",
        f"{usual.how}, camera angle known to 2°",
    ]
    told = replace(usual, conditions=usual.conditions | {"by_camera": False})
    assert pilots.hows([told, harder]) == [told.how, harder.how]  # they are told apart already


def test_the_conditions_of_a_pilot_that_saved_none_are_not_made_up():
    assert pilots.conditions({"circuits": ["track1"], "updates": 100}) == {}
    assert pilots.Pilot("old", {}, pilots.conditions({})).how == "Conditions not saved"


def test_a_setting_is_the_same_however_it_was_written_down():
    from_json = {"conditions.video_frames": [4, 8], "conditions.camera_deg": 35}
    from_repr = {"conditions.video_frames": (4, 8), "conditions.camera_deg": 35.0}
    assert pilots.unlike(from_json, from_repr) == []
    assert pilots.unlike(from_json, from_repr | {"conditions.camera_deg": 35.5}) == [
        "conditions.camera_deg"
    ]


# What is said of the camera of a pilot that is told where it is, as far from the usual as can be.
ODD_CAMERA = replace(
    RADIO, camera_deg=20.0, camera_off_deg=5.0, measured_to=1.0, joint_off_m=0.03, freezes=0.2
)


def test_what_is_said_of_its_camera_is_no_condition_of_a_pilot_that_is_told_where_it_is():
    usual = pilots.conditions(saved_by(TOLD))
    assert pilots.conditions(saved_by(replace(TOLD, conditions=ODD_CAMERA))) == usual
    assert not set(usual) & set(pilots.ONLY_BY_CAMERA)
    assert set(usual) == set(pilots.TESTED_WITH) - set(pilots.ONLY_BY_CAMERA)
    by_camera = pilots.conditions(saved_by(replace(BY_CAMERA, conditions=ODD_CAMERA)))
    assert [by_camera[key] for key in pilots.ONLY_BY_CAMERA] == [20.0, 5.0, 1.0, 0.03, 0.2]


@pytest.mark.xdist_group("cpu")  # with the other flights on the processor: see test_fly_again.py
def test_a_pilot_that_is_told_where_it_is_flies_the_same_whatever_is_said_of_its_camera(left):
    # This is why ONLY_BY_CAMERA are none of the conditions of its tests. The pilot has learnt
    # nothing, so no flight is long, and every drone ends at a place of its own.
    torch.manual_seed(0)  # the same pilot whenever this is run
    untrained = left.saved("untrained", TOLD, updates=5)
    sooner = replace(RADIO, video_frames=(2, 4))
    ended = {}
    for name, told in (("usual", RADIO), ("camera", ODD_CAMERA), ("sooner", sooner)):
        pilot = left.saved(name, replace(TOLD, conditions=told), updates=5)
        shutil.copyfile(untrained, pilot)  # the same pilot, with other settings beside it
        ended[name] = places(pilot, "track1", drones=DRONES, laps=2)["endings"]
    assert len(ended["usual"]) == DRONES
    assert ended["camera"] == ended["usual"]
    assert ended["sooner"] != ended["usual"]  # as it does not when its video comes sooner


def test_two_trainings_whose_pilots_were_tested_differently_get_no_verdict(left):
    harder = replace(BY_CAMERA, conditions=replace(RADIO, camera_off_deg=2.0, measured_to=1.0))
    left.run("sure10", BY_CAMERA, then=[left.test("track1", 872, run_s=9.26)])
    left.run("sure3", BY_CAMERA, then=[left.test("track1", 800, run_s=9.5)])
    left.run("wide1", harder, then=[left.test("track1", 800, run_s=9.5)])
    left.run("lone", harder, then=[left.test("track2", 800)])
    runs = {run.name: run for run in left.look()[0]}

    assert there(pilots.held_against(runs["sure3"], runs["sure10"]))["verdict"] == "worse"
    told = there(pilots.held_against(runs["wide1"], runs["sure10"]))
    assert (told["verdict"], told["word"], told["look"], told["than"]) == (
        "unlike",
        *pilots.VERDICTS["unlike"],
    )
    assert told["tracks"] == []
    known = f"camera angle known to {RADIO.camera_off_deg:g}°"
    assert told["why"] == [
        {"title": "wide1", "says": "camera angle known to 2°, its delay known to 10 ms"},
        {"title": "sure10", "says": f"{known}, its delay not measured"},
    ]
    assert pilots.held_against(runs["lone"], runs["sure10"]) is None  # no track in common


def test_it_cannot_be_told_of_pilots_whose_trainings_saved_no_condition_in_common(left):
    flown = [*(left.line(update) for update in range(5, 100, 5)), left.test("track1", 700)]
    left.run("sure10", BY_CAMERA, then=[left.test("track1", 872, run_s=9.26)])
    left.log("old", flown)  # it saved nothing beside its log
    some = {"tuned": "Lesson(tune='air65')", "late": f"Lesson(conditions={RADIO!r})"}
    for name, saved in some.items():  # these saved some of them, and nothing in common
        left.log(name, flown)
        save_progress(left.folder / f"{name}.pt", Progress(saved, {}, {}, 1e-4, 100, 200.0))
    runs = {run.name: run for run in left.look()[0]}
    assert pilots.conditions(runs["old"].settings) == {}
    # and for the rest, what every training did before it could be told otherwise
    assert set(pilots.conditions(runs["tuned"].settings)) == {"tune", "conditions.weak_motor"}

    # Far fewer of the old one's drones finished. Whether in harder conditions, nobody knows.
    told = there(pilots.held_against(runs["old"], runs["sure10"]))
    assert (told["verdict"], told["word"], told["look"], told["than"]) == (
        "unknown",
        *pilots.VERDICTS["unknown"],
    )
    assert told["tracks"] == []
    assert told["why"] == [{"title": "old", "says": pilots.UNSAVED}]
    assert there(pilots.held_against(runs["sure10"], runs["old"]))["why"] == told["why"]
    assert there(pilots.held_against(runs["tuned"], runs["late"]))["why"] == [
        {"title": "tuned", "says": pilots.NONE_SHARED},
        {"title": "late", "says": pilots.NONE_SHARED},
    ]
    # One that saved its delays, and they are the same, is judged by them: as far as both say.
    assert there(pilots.held_against(runs["late"], runs["sure10"]))["verdict"] == "worse"


def test_the_race_windows_pilot_is_known_by_its_file_whatever_it_is_called_there(left):
    pilot = left.run("sure10", BY_CAMERA, then=[left.test("track1", 872, run_s=9.26)])
    left.run("sure3", BY_CAMERA, then=[left.test("track1", 800)])
    left.race_window(pilot)
    runs, _ = left.look()
    race = there(pilots.race_window([left.folder], runs))
    assert (race.name, there(race.run).name) == ("cam9", "sure10")
    assert (race.tests["track1"].finished, race.tests["track1"].run_s) == (872, 9.26)
    assert race.written == pytest.approx(1798067609.0)
    assert pilots.told_of(race) == {"name": "cam9", "how": SEEN_LATE, "made_by": "sure10"}
    # Tested alike, though one was read from JSON and the other from what a training saved.
    assert all(race.comparable(other) for other in pilots.tested_pilots(runs))


def test_a_test_that_the_race_windows_file_cuts_short_is_read_from_its_trainings_log(left):
    pilot = left.run("sure10", BY_CAMERA, then=[left.test("track1", 872, run_s=9.26)])
    left.race_window(pilot, tested={"track1": "3975 of 4000 flew 10 clean laps"})
    race = there(pilots.race_window([left.folder], left.look()[0]))
    assert (race.tests["track1"].finished, race.tests["track1"].run_s) == (872, 9.26)


def test_a_pilot_for_the_race_window_that_no_training_here_made_stands_alone(left):
    pilot = left.run("sure10", BY_CAMERA, then=[left.test("track1", 872)])
    left.race_window(pilot, policy_sha256="0" * 64)
    race = there(pilots.race_window([left.folder], left.look()[0]))
    assert (race.name, race.run) == ("cam9", None)
    assert pilots.told_of(race)["made_by"] is None


def test_without_a_pilot_for_the_race_window_there_is_none(left):
    assert pilots.race_window([left.folder], []) is None
    (left.folder / "latest").mkdir()
    (left.folder / "latest" / "pipes.json").write_text('{"name": "cam9"}', encoding="utf-8")
    assert pilots.race_window([left.folder], []) is None


def test_the_table_groups_pilots_by_how_they_were_tested_the_race_windows_group_first(left, jobs):
    raced = [left.test("track1", 872, run_s=9.26), left.test("track2", 853, run_s=10.62)]
    aside = "stand-in: " + left.test("track1", 650)
    pilot = left.run("sure10", BY_CAMERA, then=raced)
    left.run("sure3", BY_CAMERA, then=[left.test("track1", 800, run_s=9.5), aside])
    left.run("told1", TOLD, then=[left.test("track1", 950, run_s=8.9)])
    left.log("checks", ["by hand: " + left.test("track2", 700)])
    for age, name in enumerate(("told1", "sure3", "sure10"), start=1):
        then = time.time() - 100 * age
        os.utime(left.folder / f"{name}.log", (then, then))
    left.race_window(pilot)

    book, now = Runs([left.folder]), time.time()
    runs = book.look(now)
    race = pilots.race_window(book.folders, runs)
    table = pilots.table(runs, book.elsewhere, race, now, Flights(jobs, [], now))

    by_camera, told = table["groups"]  # the newest test is in the other group
    late = "video 40 to 80 ms late, sticks 10 to 30 ms late, simulator settings"
    assert by_camera["how"] == f"Flies by its camera, {late}"
    assert told["how"] == f"Is told where it is, {late}"
    rows = {row["name"]: row for group in table["groups"] for row in group["rows"]}
    assert list(rows) == ["sure3", "sure10", "told1"]
    assert [row["racing"] for row in rows.values()] == [False, True, False]
    assert [row["against"] and row["against"]["verdict"] for row in rows.values()] == [
        "worse",
        None,  # it is the pilot in the race window itself
        None,  # and this one was tested in other conditions
    ]
    assert rows["sure10"]["tracks"]["track2"]["finished"] == 853
    assert (table["race"]["name"], table["race"]["key"]) == ("cam9", "sure10")
    assert (table["race"]["made_by"], table["race"]["racing"]) == ("sure10", False)
    assert [track["circuit"] for track in table["tracks"]] == ["track1", "track2"]
    assert [(row["name"], row["log"]) for row in table["others"]] == [
        ("by hand", "checks"),
        ("stand-in", "sure3"),
    ]
    assert table["rule"] == pilots.RULE


def test_a_pilots_line_says_once_which_pilot_it_went_on_from(left, jobs):
    for name, start, seed in (("a", "sure3.pt", 1), ("b", "sure4.pt", 0), ("fresh", None, 0)):
        lesson = replace(BY_CAMERA, carry_on=start, seed=seed)
        left.run(name, lesson, then=[left.test("track1", 800)])
    now = time.time()
    runs = Runs([left.folder]).look(now)
    (group,) = pilots.table(runs, {}, None, now, Flights(jobs, [], now))["groups"]
    assert {row["name"]: (row["parent"], row["tries"]) for row in group["rows"]} == {
        "a": ("sure3", ["seed 1"]),
        "b": ("sure4", ["seed 0"]),
        "fresh": (None, ["starts from scratch", "seed 0"]),  # where its start has no other place
    }


def test_the_table_sets_apart_a_pilot_that_was_tested_with_a_camera_known_less_well(left, jobs):
    harder = replace(BY_CAMERA, conditions=replace(RADIO, camera_off_deg=2.0))
    pilot = left.run("sure10", BY_CAMERA, then=[left.test("track1", 872, run_s=9.26)])
    left.run("wide1", harder, then=[left.test("track1", 900, run_s=9.0)])
    left.race_window(pilot)

    book, now = Runs([left.folder]), time.time()
    runs = book.look(now)
    race = pilots.race_window(book.folders, runs)
    table = pilots.table(runs, book.elsewhere, race, now, Flights(jobs, [], now))

    like_the_race, other = table["groups"]
    known = f"camera angle known to {RADIO.camera_off_deg:g}°"
    assert like_the_race["how"] == f"{SEEN_LATE}, simulator settings, {known}"
    assert other["how"] == f"{SEEN_LATE}, simulator settings, camera angle known to 2°"
    assert [row["name"] for row in like_the_race["rows"]] == ["sure10"]
    assert [(row["name"], row["against"]) for row in other["rows"]] == [("wide1", None)]
    assert table["race"]["how"] == f"{SEEN_LATE}, {known}"
