"""What playback.py is told about a flight."""

import json
import math
from pathlib import Path
from typing import Any

import numpy as np
import pytest

from air65.windows.above import Above, beside
from air65.windows.take import Flyer, Laps, Shelf, listed, looking_back, taken, tilt

ROWS = 101
STILL = [[1.0, 0.0, 0.0, 0.0]] * ROWS


def a_run(**more: Any) -> dict[str, Any]:
    place = [[i / 50, 0.0, -1.0] for i in range(ROWS)]
    rows: dict[str, Any] = {
        "position": place,
        "attitude": STILL,
        "velocity": [[2.0, 0.0, 0.0]] * ROWS,
    }
    rows |= {"sticks": [[0.0, 0.0, 0.0, 0.5]] * ROWS, "volts": [4.0] * ROWS}
    track = {"title": "A track", "pipes": [], "joints": [[3.0, 0.0, 0.0]], "middle": []}
    return {
        "kind": "run",
        "pilot": "swift",
        "drones": 10,
        "finished": 9,
        "best_s": 8.1,
        "written": 1.0,
        "dt": 0.01,
        "track": track,
        "laps": [0.5],
        "crossings": [0.2, 0.7],
        "rows": rows,
    } | more


def test_a_flyer_is_between_two_rows_and_its_attitude_never_jumps():
    turned = [math.cos(0.1), 0.0, 0.0, math.sin(0.1)]
    flyer = Flyer.of("a", [[0, 0, 0], [1, 0, 0]], [[1, 0, 0, 0], [-v for v in turned]])
    place, attitude = flyer.at(0.5)
    assert place.tolist() == [0.5, 0, 0]
    assert attitude == pytest.approx([math.cos(0.05), 0, 0, math.sin(0.05)], abs=1e-4)
    assert flyer.at(-3)[0].tolist() == [0, 0, 0]
    assert flyer.at(99)[0].tolist() == [1, 0, 0]


def test_a_kept_run_says_which_lap_it_is_in():
    take = taken(a_run())
    assert take.seconds == pytest.approx(1.0)
    assert [take.lap(t) for t in (0.1, 0.2, 0.6, 0.9)] == [0, 1, 1, 2]
    assert take.speed[0] == pytest.approx(2.0)
    assert (take.row(-1), take.row(0.5), take.row(9)) == (0, 50, 100)
    assert take.spots()[-1].tolist() == [3.0, 0.0, 0.0]
    assert len(take.flyers) == 1


def test_a_blackbox_flight_has_the_simulated_drone_beside_it():
    told = a_run(kind="blackbox", file="a.bbl", number=2, firmware="Betaflight 4.6.0", cells=6)
    del told["track"]
    told["rows"] |= {"sim_position": told["rows"]["position"], "sim_attitude": STILL, "rpm": None}
    take = taken(told | {"events": [[0.5, "disarmed"]]})
    assert [flyer.name for flyer in take.flyers] == ["Drone", "Simulator"]
    assert (take.track, take.cells, take.events) == (None, 6, [(0.5, "disarmed")])
    assert "rpm" not in take.rows


def test_the_shelf_holds_what_is_beside_the_runs(tmp_path, monkeypatch):
    folder = tmp_path / "runs" / "best" / "one"
    folder.mkdir(parents=True)
    shelf = Shelf([tmp_path / "runs"], tmp_path / "kept")
    assert shelf.newest() is None
    with pytest.raises(ValueError, match="holds no"):
        shelf.open(folder)
    (folder / "run.json").write_text(json.dumps(a_run()), encoding="utf-8")
    run = shelf.open(folder)
    assert shelf.newest() == run
    monkeypatch.chdir(tmp_path)
    assert shelf.open(Path("runs/best/one")) == run
    assert listed(run)[:2] == ("A track, swift", "best three 8.10 s")
    assert shelf.take(run).room is None
    (tmp_path / "photo.jpg").write_bytes(b"no log")
    with pytest.raises(ValueError, match="neither"):
        shelf.open(tmp_path / "photo.jpg")


def test_the_view_from_behind_waits_where_the_drone_stood_still():
    place = np.zeros((300, 3))
    place[:100, 0] = np.linspace(-1, 0, 100)  # northwards, and then it hovers
    assert looking_back(place, 299, 25).tolist() == [-1.0, 0.0]
    assert looking_back(place * [0, 0, 1], 299, 25).tolist() == [-1.0, 0.0]
    assert looking_back(-place, 90, 25) == pytest.approx([1.0, 0.0])


def test_it_says_how_the_laps_stand_and_when_each_gate_was_passed():
    told = a_run(laps=[0.3, 0.2, 0.25], crossings=[0.1, 0.4, 0.6, 0.85])
    told["track"] |= {"middle": [[0, 0, -1], [1, 0, -1]]}
    # Gate 1 begins a lap, and gate 2 is flown through in the middle of it.
    gates = [0] * ROWS
    for begin, end in ((10, 20), (40, 50), (60, 70)):
        gates[begin:end] = [1] * (end - begin)
    told["rows"]["gate"] = gates
    take = taken(told)
    assert take.standing(0.05) == Laps(0, None, None, None, None, False)
    second = take.standing(0.5)
    assert (second.lap, second.last, second.best, second.three) == (2, 0.3, 0.3, None)
    assert second.now == pytest.approx(0.1)
    end = take.standing(0.95)
    assert end.over and end.now == 0.25 and end.three == pytest.approx(0.75)
    assert take.passed(0.05) == [None, None]
    assert take.passed(0.45) == [None, None]
    assert take.passed(0.55) == [None, pytest.approx(0.1)]
    gates[90:] = [1] * (ROWS - 90)  # flown through once more after the last lap
    assert taken(told).passed(0.95) == [None, pytest.approx(0.1)]


def test_it_tells_what_the_network_got_last_and_how_old_it_is():
    told = a_run(pictures=[{"at": 4, "came": 10, "marks": [[1.0, 2.0, 0], [3.0, 4.0, 2]]}])
    told["rows"]["picture"] = [-1] * 10 + [0] * (ROWS - 10)
    take = taken(told)
    assert take.picture(0.05) is None
    picture = take.picture(0.12)
    assert picture is not None
    assert picture.age_s == pytest.approx(0.08)
    assert [picture.count(kind) for kind in range(3)] == [1, 0, 1]


def test_the_edge_of_a_gate_goes_all_round_it():
    told = a_run()
    told["track"] |= {"middle": [[1, 0, -1]], "across": [[0, 0.5, 0]], "upright": [[0, 0, -0.3]]}
    edge = taken(told).outline(0, 2)
    assert len(edge) == 9 and edge[0].tolist() == edge[-1].tolist() == [1.0, -0.5, -0.7]
    assert edge[1].tolist() == pytest.approx([1.0, 0.0, -0.7])


def test_tilt_is_to_the_right_and_up():
    assert tilt(np.array([math.cos(0.1), math.sin(0.1), 0, 0])) == pytest.approx(
        (math.degrees(0.2), 0)
    )
    assert tilt(np.array([math.cos(0.1), 0, math.sin(0.1), 0]))[1] > 0


def test_from_above_everything_is_in_the_room_and_names_do_not_cover_each_other():
    flown = np.array([[0, 0, -1.0], [3, 2, -2.0], [-1, 4, -0.5]])
    track = np.array([[0, 0, 0], [1, 0, -1.0]])
    spots = Above(flown, track, 600, 200).at(np.concatenate((flown, track)))
    assert spots.min() > -1e-6 and (spots < (600 + 1e-6, 200 + 1e-6)).all()

    above = Above(flown, track, 600, 200)
    above.zoom(2.0, (100.0, 50.0))
    assert above.at(flown) == pytest.approx(2 * (spots[:3] - (100, 50)) + (100, 50))
    above.move(10, -5)
    above.turn(0.5, 9.0)  # never beyond straight down
    assert np.isfinite(above.at(flown)).all()
    above.back()
    assert above.at(np.concatenate((flown, track))) == pytest.approx(spots)
    (a, b), (c, d) = beside([(50, 50), (52, 51)], [30, 30])
    assert (a, b) == (50, 50) and (abs(c - a) >= 32 or abs(d - b) >= 24)
