"""The pilots that were tested, side by side."""

import hashlib
import json
import math
import os
import time
from dataclasses import replace
from pathlib import Path

import pytest

from air65.dashboard import logs, pilots
from air65.dashboard.flights import Flights
from air65.dashboard.runs import Runs
from air65.pilots.real import Conditions
from air65.tracks.circuit import about
from air65.training.train_circuit import Lesson

RADIO = Conditions(video_frames=(4, 8), stick_frames=(1, 3))
BY_CAMERA = Lesson(("track1", "track2"), updates=100, conditions=RADIO, by_camera=True)
TOLD = replace(BY_CAMERA, by_camera=False)
SEEN_LATE = "Flies by its camera, video 40 to 80 ms late, sticks 10 to 30 ms late"


def flew(
    finished: int, run_s: float, circuit: str = "track1", drones: int = 1000
) -> dict[str, logs.Tested]:
    """A pilot's one test, by the name of its circuit."""
    test = logs.Tested("", circuit, finished, drones, 10, 3, run_s, run_s - 1.0, run_s / 3.4, 13.5)
    return {circuit: test}


def leave_for_the_race_window(left, pilot: Path, **changed) -> None:
    """Leaves a pilot beside the runs as a training that did well does, for the race window."""
    told = {
        "name": "cam9",
        "by_camera": True,
        "conditions": {"video_frames": [4, 8], "stick_frames": [1, 3], "gate_off_m": 0.03},
        "tested": {"track1": left.test("track1", 872, run_s=9.26).removeprefix("track1: ")},
        "policy_sha256": hashlib.sha256(pilot.read_bytes()).hexdigest(),
        "written": "2026-12-23T23:13:29+00:00",
    }
    folder = left.folder / "latest"
    folder.mkdir(exist_ok=True)
    (folder / "pipes.json").write_text(json.dumps(told | changed), encoding="utf-8")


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
    judged = pilots.judged(flew(finished, run_s), flew(800, 10.0))
    assert (judged["verdict"], judged["tracks"][0]["says"]) == (verdict, says)
    assert (judged["word"], judged["look"]) == pilots.VERDICTS[verdict]


def test_more_finishers_out_of_a_few_drones_may_be_chance():
    judged = pilots.judged(flew(15, 9.5, drones=16), flew(12, 9.5, drones=16))
    assert judged["verdict"] == "same"
    assert judged["tracks"][0]["says"] == "19 in 100 more finish (may be chance) and as fast"


def test_a_pilot_is_better_only_if_it_is_worse_on_no_track():
    both = flew(870, 9.5) | flew(700, 12.0, "track2")
    theirs = flew(800, 10.0) | flew(800, 12.0, "track2")
    judged = pilots.judged(both, theirs)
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


def test_the_race_windows_pilot_is_known_by_its_file_whatever_it_is_called_there(left):
    pilot = left.run("sure10", BY_CAMERA, then=[left.test("track1", 872, run_s=9.26)])
    left.run("sure3", BY_CAMERA, then=[left.test("track1", 800)])
    leave_for_the_race_window(left, pilot)
    runs, _ = left.look()
    race = pilots.race_window([left.folder], runs)
    assert (race.name, race.run.name) == ("cam9", "sure10")
    assert (race.tests["track1"].finished, race.tests["track1"].run_s) == (872, 9.26)
    assert race.written == pytest.approx(1798067609.0)
    assert pilots.told_of(race) == {"name": "cam9", "how": SEEN_LATE, "made_by": "sure10"}
    # Tested alike, though one was read from JSON and the other from what a training saved.
    assert all(race.comparable(other) for other in pilots.tested_pilots(runs))


def test_a_pilot_for_the_race_window_that_no_training_here_made_stands_alone(left):
    pilot = left.run("sure10", BY_CAMERA, then=[left.test("track1", 872)])
    leave_for_the_race_window(left, pilot, policy_sha256="0" * 64)
    race = pilots.race_window([left.folder], left.look()[0])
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
    leave_for_the_race_window(left, pilot)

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
