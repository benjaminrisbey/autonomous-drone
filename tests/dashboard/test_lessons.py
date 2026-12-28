"""What a training was told, read back from what it saved and said in words."""

from dataclasses import fields, replace
from pathlib import Path
from typing import Any

import pytest

from air65.dashboard import lessons
from air65.dashboard.lessons import learned
from air65.pilots.real import Conditions
from air65.tracks.layouts import about, names, short
from air65.training.ppo import Budget
from air65.training.train_circuit import Lesson

RADIO = Conditions(video_frames=(2, 4), stick_frames=(1, 2), gate_off_m=0.03)


def told_by(lesson: Lesson) -> dict[str, Any]:
    """A lesson as a training saves it, read back."""
    return lessons.flat(lessons.read(repr(lesson)))


def test_what_a_training_saved_is_read_back_by_name():
    lesson = Lesson(
        ("track1", "track2"),
        made_up=500,
        carry_on=Path("runs/sure3.pt"),
        conditions=Conditions(video_frames=(3, 6)),
        by_camera=True,
        last_crash=-8.0,
    )
    told = told_by(lesson)
    assert told["circuits"] == ["track1", "track2"]
    assert told["carry_on"] == "runs/sure3.pt"
    assert told["conditions.video_frames"] == [3, 6]
    assert told["conditions.measured_to"] is None
    assert (told["made_up"], told["by_camera"], told["last_crash"]) == (500, True, -8.0)
    named = {field.name for field in fields(Lesson)} - {"conditions"}
    conditions = {f"conditions.{field.name}" for field in fields(Conditions)}
    assert set(told) == named | conditions - set(lessons.IDLE)
    assert set(lessons.IDLE) < conditions


def test_every_setting_of_a_training_has_its_words_for_the_screen():
    told = told_by(Lesson(("track1",)))
    assert set(told) <= set(lessons.SAID)
    for key, value in told.items():
        name, words = lessons.said(key, value)
        assert name and words, key
        assert lessons.brief(key, value)


@pytest.mark.parametrize(
    "text",
    ["__import__('os').getcwd()", "Lesson(circuits=open('x'))", "[1, 2", "learn fast"],
)
def test_text_that_is_not_settings_is_refused_and_never_run(text):
    with pytest.raises(ValueError, match="not what repr"):
        lessons.read(text)


def test_an_older_training_saved_a_list_without_names():
    # Each program had its settings in an order of its own, and only ever added to its end.
    pipes = [("track1",), Budget(updates=1500), 16384, 3, Path("runs/p.pt"), RADIO, -8.0]
    told = lessons.flat(lessons.read(repr(pipes)))
    assert (told["circuits"], told["updates"]) == (["track1"], 1500)
    assert "minutes" not in told  # no limit is nothing to tell
    assert (told["drones"], told["seed"], told["carry_on"]) == (16384, 3, "runs/p.pt")
    assert (told["conditions.video_frames"], told["last_crash"]) == ([2, 4], -8.0)
    assert "entropy" not in told  # which it could not be told yet

    race = [8.0, 16384, 0, 5.0, None, RADIO, True]
    told = lessons.flat(lessons.read(repr(race)))
    assert (told["minutes"], told["drones"], told["by_camera"]) == (8.0, 16384, True)
    assert told["conditions.video_frames"] == [2, 4]


def test_what_no_known_training_saved_is_listed_without_names():
    assert lessons.flat([16384, "x"]) == {lessons.UNNAMED: [16384, "x"]}
    assert lessons.said(lessons.UNNAMED, [16384, "x"]) == ("Saved without names", "16384, x")


def test_a_detectors_training_saves_a_list_that_starts_with_its_minutes():
    told = lessons.flat([30.0, 256, 0, "Pictures", None, "a.mp4", "b.mp4"])
    assert told == {
        "minutes": 30.0,
        "batch": 256,
        "seed": 0,
        "pictures": "Pictures",
        "carry_on": None,
        "real": ["a.mp4", "b.mp4"],
    }
    assert lessons.said("real", told["real"]) == ("Real pictures as well", "a.mp4 and b.mp4")


def test_many_tracks_are_named_together():
    def tracks(*numbers: int) -> str:
        return lessons.said("circuits", [f"track{number}" for number in numbers])[1]

    assert tracks(1, 2) == "S6 Track 1 and S6 Track 2"
    assert tracks(1, 2, 3, 4, 5) == "S6 Tracks 1 to 5"
    assert tracks(5, 3, 4) == "S6 Tracks 3 to 5"
    assert tracks(1, 2, 3, 3) == "S6 Tracks 1 to 3, and S6 Track 3 more often"
    assert tracks(2, 3, 5) == "S6 Track 2, S6 Track 3 and S6 Track 5"
    mixed = ["track1", "box", "track2", "track3", lessons.UNSEEN, "box"]
    named = "S6 Tracks 1 to 3, Box and New made-up tracks, and Box more often"
    assert lessons.said("circuits", mixed)[1] == named


def test_settings_are_said_in_words():
    lesson = Lesson(("track1", "track2"), made_up=500, drones=16384, conditions=RADIO)
    said = dict(lessons.said(key, value) for key, value in told_by(lesson).items())
    assert said["Tracks"] == "S6 Track 1 and S6 Track 2"
    assert said["Made-up tracks as well"] == "500"
    assert said["Drones flying at once"] == "16,384"
    assert said["Video arrives late by"] == "20 to 40 ms"
    assert said["Sticks act late by"] == "10 to 20 ms"
    assert not any("measured" in name for name in said)  # what has no effect among pipes
    assert said["Goes on from"] == "nothing: it starts from scratch"
    assert lessons.said("last_crash", -5.0) == ("A crash costs", "5 points")
    assert lessons.said("conditions.video_frames", [0, 0])[1] == "not at all"
    assert lessons.said("standing", 0.1) == ("Flights that start from the floor", "10 %")


def test_a_setting_that_is_not_known_here_keeps_its_own_name():
    assert lessons.said("wind_gusts", 0.4) == ("Wind gusts", "0.4")
    assert lessons.said("conditions.rain_mm", 2) == ("Conditions: rain mm", "2")
    assert lessons.brief("wind_gusts", 0.4) == "wind gusts: 0.4"


def test_a_setting_that_was_saved_as_something_else_is_shown_as_it_is():
    assert lessons.said("conditions.video_frames", "soon") == ("Video arrives late by", "soon")
    assert lessons.brief("conditions.video_frames", None) == "video arrives late by: None"


def test_a_setting_in_a_few_words():
    assert lessons.brief("conditions.video_frames", [3, 6]) == "video 30 to 60 ms late"
    assert lessons.brief("conditions.stick_frames", [0, 0]) == "sticks on time"
    assert lessons.brief("carry_on", "runs/sure3.pt") == "goes on from sure3"
    assert lessons.brief("carry_on", None) == "starts from scratch"
    assert lessons.brief("last_crash", -8.0) == "a crash costs 8 points"
    assert lessons.brief("made_up", 2000) == "2,000 made-up tracks"
    assert lessons.brief("standing", 1.0) == "100 % start from the floor"
    assert lessons.brief("conditions.video_jitter", 0.5) == (
        "video a frame later still 50 % of the time"
    )
    assert lessons.brief("conditions.camera_deg", 35.0) == "camera looks up by 35°"
    assert lessons.brief("conditions.camera_off_deg", 2.0) == "camera angle known to 2°"
    assert lessons.brief("conditions.camera_off_deg", 0.0) == "camera angle known exactly"
    assert lessons.brief("conditions.measured_to", 1.0) == "its delay known to 10 ms"
    assert lessons.brief("conditions.measured_to", None) == "its delay not measured"


def test_the_rows_are_in_the_order_of_the_screen_with_what_is_not_known_last():
    rows = lessons.told({"seed": 1, "wind": 2, "circuits": ["track1"], lessons.UNNAMED: [3]})
    assert [row["key"] for row in rows] == ["circuits", "seed", "wind", lessons.UNNAMED]
    assert rows[0] == {"key": "circuits", "name": "Tracks", "value": "S6 Track 1"}


def test_two_trainings_differ_in_what_they_were_told_differently():
    one = told_by(Lesson(("track1",), made_up=500))
    other = told_by(Lesson(("track1",), made_up=500, last_crash=-8.0, seed=1))
    assert lessons.differing(one, other) == ["last_crash", "seed"]
    assert lessons.differing(one, one) == []


def test_a_setting_that_only_one_training_knows_counts_if_it_is_switched_on_there():
    older = {"circuits": ["track1"]}
    assert lessons.differing(older, older | {"look_ahead": False}) == []
    # A file that was sent to a cluster is there in a folder called after what is in it.
    here, sent = {"carry_on": "runs/a.pt"}, {"carry_on": "given/0123456789ab/a.pt"}
    assert lessons.differing(here, sent) == lessons.differing(sent, here) == []
    assert lessons.differing(here, {"carry_on": "given/0123456789ab/b.pt"}) == ["carry_on"]
    assert lessons.differing(sent, {"carry_on": "given/ba9876543210/a.pt"}) == ["carry_on"]
    assert lessons.differing(here, {"carry_on": "older/a.pt"}) == ["carry_on"]
    assert lessons.differing(older, older | {"look_ahead": True}) == ["look_ahead"]
    assert lessons.differing(older | {"wind": 2}, older) == ["wind"]


def test_what_every_training_did_before_it_could_be_told_counts_as_what_it_was_told():
    as_before = Conditions(camera_deg=32.0, camera_off_deg=0.5, measured_to=None)
    newer = told_by(Lesson(("track1",), standing=0.1, conditions=as_before))
    older = {key: value for key, value in newer.items() if key not in lessons.BEFORE}
    assert len(older) == len(newer) - len(lessons.BEFORE)
    assert lessons.differing(older, newer) == lessons.differing(newer, older) == []
    wider = replace(as_before, camera_off_deg=2.0, measured_to=1.0)
    other = told_by(Lesson(("track1",), standing=0.3, conditions=wider))
    apart = ["standing", "conditions.camera_off_deg", "conditions.measured_to"]
    assert lessons.differing(older, other) == lessons.differing(other, older) == apart
    assert lessons.briefly(older, [*apart, "wind"]) == [
        "10 % start from the floor",
        "camera angle known to 0.5°",
        "its delay not measured",
    ]
    assert (lessons.words(older, "standing"), lessons.words(other, "standing")) == ("10 %", "30 %")
    assert lessons.words(older, "wind") is None


def test_a_setting_whose_name_leans_on_the_one_above_it_has_a_name_to_stand_alone_with():
    leaning = [key for key, (name, _) in lessons.SAID.items() if name.startswith("and ")]
    assert "conditions.camera_off_deg" in leaning
    assert set(leaning) == set(lessons.ALONE)
    assert set(leaning) <= set(lessons.BRIEF)  # and few words of its own
    assert lessons.named("conditions.camera_off_deg") == "Camera angle is known to"
    assert lessons.said("conditions.camera_off_deg", 2.0) == ("and that is known to", "2°")
    # Any other is called what it is called everywhere, whether it is known here or not.
    assert lessons.named("last_crash") == "A crash costs"
    assert lessons.named("wind_gusts") == "Wind gusts"
    assert lessons.named(lessons.UNNAMED) == "Saved without names"


def test_a_track_is_called_by_its_season_and_number():
    assert lessons.track("track1") == "S6 Track 1"
    assert lessons.track("box") == "Box"
    assert lessons.track(lessons.UNSEEN) == "New made-up tracks"
    assert lessons.track("somewhere") == "somewhere"


def test_a_list_says_in_few_words_what_a_training_learned_on():
    def said(*circuits: str, made_up: int = 0) -> tuple[str, list[str]]:
        told = learned({"circuits": circuits, "made_up": made_up})
        return told["says"], told["kinds"]

    assert said("track1", "track2") == ("S6 Track 1 and S6 Track 2", ["6"])
    assert said("box", made_up=5) == (f"{short('box')}, made-up ones", ["own", "made-up"])
    assert said(made_up=5) == ("Made-up tracks", ["made-up"])
    assert said("nowhere") == ("", [])  # a track that is gone since
    every = [name for name in names() if about(name)["season"]]
    says, kinds = said(*every)
    assert says == f"{len(every)} tracks, S1 to S6" and kinds == ["6", "5", "3", "2", "1"]
