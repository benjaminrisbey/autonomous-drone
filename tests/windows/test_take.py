"""What playback.py is told about a flight."""

import json
import math
from typing import Any

import numpy as np
import pytest

from air65.windows.take import Flyer, Shelf, listed, looking_back, taken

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


def test_the_shelf_holds_what_is_beside_the_runs(tmp_path):
    folder = tmp_path / "runs" / "best" / "one"
    folder.mkdir(parents=True)
    shelf = Shelf([tmp_path / "runs"], tmp_path / "kept")
    assert shelf.newest() is None
    with pytest.raises(ValueError, match="holds no"):
        shelf.open(folder)
    (folder / "run.json").write_text(json.dumps(a_run()), encoding="utf-8")
    run = shelf.open(folder)
    assert shelf.newest() == run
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
