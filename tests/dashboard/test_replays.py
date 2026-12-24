"""The replays there are, and which pilots each one is of."""

import pytest

from air65.dashboard import replays
from shared import there

TRACK1, TRACK2 = "RaceGOW 6, Track 1", "RaceGOW 6, Track 2"


def test_a_page_says_which_track_and_which_pilots_it_replays(tmp_path, replay_page):
    path = replay_page(tmp_path / "race.html", TRACK1, ["sure10", "sure3"])
    replay = there(replays.read(path))
    assert (replay.path, replay.track, replay.pilots) == (path, TRACK1, ("sure10", "sure3"))
    assert replay.written == pytest.approx(path.stat().st_mtime)
    other = there(replays.read(replay_page(tmp_path / "other.html", TRACK1, ["sure10"])))
    assert (len(replay.key), len(other.key)) == (16, 16)
    assert replay.key != other.key
    assert replay.key == there(replays.read(path)).key


def test_a_page_that_is_no_replay_or_is_not_there_is_none(tmp_path):
    notes = tmp_path / "notes.html"
    notes.write_text("<html><title>Notes</title></html>", encoding="utf-8")
    assert replays.read(notes) is None
    assert replays.read(tmp_path / "missing.html") is None


def test_a_page_that_was_written_again_is_read_again(tmp_path, replay_page):
    path = replay_page(tmp_path / "race.html", TRACK1, ["sure3"], age_s=60.0)
    assert there(replays.read(path)).pilots == ("sure3",)
    replay_page(path, TRACK2, ["sure10"])
    again = there(replays.read(path))
    assert (again.track, again.pilots) == (TRACK2, ("sure10",))


def test_every_replay_beside_the_runs_or_kept_by_the_dashboard_is_found_the_newest_first(
    tmp_path, replay_page
):
    runs, elsewhere, kept = tmp_path / "runs", tmp_path / "elsewhere" / "runs", tmp_path / "kept"
    old = replay_page(runs / "show" / "old.html", TRACK1, ["sure3"], age_s=300.0)
    new = replay_page(elsewhere / "show" / "new.html", TRACK2, ["sure10"], age_s=100.0)
    own = replay_page(kept / "0123-track1.html", TRACK1, ["sure10"], age_s=200.0)
    replay_page(runs / "stray.html", TRACK1, ["sure3"])  # not where a folder keeps its replays
    (runs / "show" / "notes.html").write_text("no replay", encoding="utf-8")
    found = replays.replays([runs, elsewhere, tmp_path / "nowhere"], kept)
    assert [replay.path for replay in found] == [new, own, old]


def test_a_pilots_replays_are_the_newest_of_each_track_beside_its_runs_or_made_of_its_file(
    tmp_path, replay_page
):
    runs, elsewhere, kept = tmp_path / "runs", tmp_path / "elsewhere" / "runs", tmp_path / "kept"
    older = replay_page(runs / "show" / "a.html", TRACK1, ["sure10", "sure3"], age_s=300.0)
    newer = replay_page(runs / "show" / "b.html", TRACK1, ["sure10"], age_s=200.0)
    replay_page(runs / "show" / "c.html", TRACK2, ["sure10"], age_s=250.0)
    # Two of pilots that only share its name: a run elsewhere, and a flight of that run's file.
    replay_page(elsewhere / "show" / "d.html", TRACK1, ["sure10"], age_s=10.0)
    replay_page(kept / "4567-track2.html", TRACK2, ["sure10"], age_s=5.0)
    own = replay_page(kept / "0123-track2.html", TRACK2, ["sure10"], age_s=50.0)
    pages = replays.replays([runs, elsewhere], kept)

    mine = replays.of("sure10", [runs], [own], pages)
    assert [replay.path for replay in mine] == [own, newer]
    assert [replay.path for replay in replays.of("sure3", [runs], [], pages)] == [older]
    assert replays.of("nobody", [runs], [own], pages) == []

    assert replays.linked(mine) == [
        {"track": TRACK2, "page": mine[0].key},
        {"track": TRACK1, "page": mine[1].key},
    ]
    assert replays.keyed(mine[1].key, pages) == newer
    assert replays.keyed("0" * 16, pages) is None
