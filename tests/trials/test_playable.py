"""Which flights the playback window is offered, and what it is told of them."""

import json
from typing import Any

import numpy as np
import pytest

from air65.records.flightlog import FlightLog
from air65.tracks.layouts import about
from air65.trials import logged_run
from air65.trials.playable import Made, best_runs, boxes, flights
from betaflight_writer import FIELDS, NAMES, OVER, headers, packed


@pytest.fixture
def runs(tmp_path):
    """A folder of runs, with the one for logs beside it."""
    (tmp_path / "logs").mkdir()
    (tmp_path / "runs").mkdir()
    return tmp_path / "runs"


@pytest.fixture
def log(runs):
    """A log beside the runs of a drone that flies from gate 1 on, and what else is changed."""

    def written(name: str = "one", **changed: Any):
        about = {"source": "real", "circuit": "track1", "policy": "swift", "stick_dt": 0.01}
        told = {"wait": 4, "expected": 5.5}
        with FlightLog(
            runs.parent / "logs" / f"{name}.jsonl", filter=told, **about | changed
        ) as log:
            for i in range(100):
                if i % 2:
                    seen = [[100.0, 90.0, 0, 0, 0.9], [1.0, 2.0, 0, 0, 0.2]]
                    log.picture(i / 100, seen, 1, taken=i / 100 - 0.04)
                log.frame(
                    i / 100,
                    "race",
                    int(i >= 50),
                    position=[i / 100, 0.0, -1.0],
                    velocity=[1.0, 0.0, 0.0],
                    attitude=[1.0, 0.0, 0.0, 0.0],
                    rate=[0.0, 0.0, 1.0],
                    sticks=[0.0, 0.0, 0.0, i / 100],
                    charge=0.9,
                    volts=4.0,
                    doubt=0.02,
                    next_gate=int(i >= 50),
                )
            log.event(1.0, "landed")
        return log.path

    return written


def keep(runs, name: str, told: str) -> None:
    folder = runs / "best" / name
    folder.mkdir(parents=True)
    (folder / "run.json").write_text(told, encoding="utf-8")


def a_run(best_s: float) -> str:
    told = {"pilot": "swift", "track": about("track1"), "best_s": best_s, "laps": [1.0, 0.5]}
    return json.dumps(told | {"drones": 1000, "finished": 900, "written": 1_800_000_000.0})


def a_box(count: int) -> bytes:
    rows = np.zeros((count, len(FIELDS)), dtype=int)
    rows[:, NAMES.index("time")] = np.arange(count) * 2000
    rows[:, NAMES.index("setpoint[3]")] = 400
    rows[:, NAMES.index("vbatLatest")] = 400
    for i in range(4):
        rows[:, NAMES.index(f"motor[{i}]")] = 900
    return headers() + b"".join(packed(rows)) + OVER


def test_the_quickest_run_comes_first_and_half_a_run_not_at_all(runs):
    keep(runs, "slow", a_run(9.0))
    keep(runs, "quick", a_run(8.0))
    keep(runs, "being-written", '{"pilot": "sw')
    keep(runs, "of-another-kind", '{"pilot": "swift"}')
    assert [run.path.name for run in best_runs([runs])] == ["quick", "slow"]


def test_a_logged_flight_is_played_from_where_it_believed_it_was(runs, log):
    log()
    (run,) = flights([runs])
    assert (run.kind, run.listed["source"], run.listed["ended"]) == ("log", "Real", "landed")
    told = logged_run.told(run.path)
    rows = told["rows"]
    # What it believed in a frame was so 40 ms before, and its sticks are those of that moment.
    assert rows["position"][20][0] == pytest.approx(0.24)
    assert rows["sticks"][20][3] == pytest.approx(0.2)
    assert told["crossings"] == [pytest.approx(0.46)]
    assert rows["gate"][45:47] == [0, 1]
    assert "was" not in rows  # nobody knows where a real drone was
    picture = told["pictures"][rows["picture"][20]]
    assert (picture["at"], picture["came"], picture["fitted"]) == (15, 19, 1)
    assert picture["marks"] == [[100.0, 90.0, 0]]


def test_logs_that_cannot_be_played_are_left_out(runs, log):
    log("gates", circuit=None)
    (runs.parent / "logs" / "half.jsonl").write_text('{"kind": "sta', encoding="utf-8")
    assert flights([runs]) == []


def test_the_flights_of_a_blackbox_file_are_played_beside_the_simulator(runs, tmp_path):
    logs = runs.parent / "logs"
    (logs / "LOG00001.BFL").write_bytes(a_box(1000) + a_box(1000))
    first, second = boxes([runs])
    assert (first.kind, first.listed["number"], second.listed["number"]) == ("blackbox", 1, 2)
    told = Made(tmp_path / "kept").told(second)
    assert (told["number"], told["damaged"], told["seconds"]) == (2, 0, 2.0)
    rows = told["rows"]
    assert len(rows["sim_rate"]) == len(rows["rate"]) == len(rows["position"])
    assert [file.name for file in logs.iterdir()] == ["LOG00001.BFL"]


def test_a_blackbox_file_with_nothing_in_it_can_be_listed_but_not_played(runs, tmp_path):
    (runs.parent / "logs" / "LOG00002.BBL").write_bytes(headers())
    (run,) = boxes([runs])
    with pytest.raises(ValueError, match="LOG00002"):
        Made(tmp_path / "kept").told(run)


def test_a_log_from_elsewhere_plays_and_is_kept_apart_from_the_runs(runs, log, tmp_path):
    ours, made = log().read_bytes(), Made(tmp_path / "kept")
    key = made.open("../../my flight.TXT", a_box(90) + a_box(600))
    box = next(run for run in boxes([made.opened]) if run.key == key)
    assert (box.listed["number"], box.path.name) == (2, "my flight.bbl")  # the longer one
    assert box.path.is_relative_to(tmp_path / "kept")
    again = made.open("again.jsonl", ours)
    assert [run.key for run in flights([made.opened])] == [again]
    assert len(list((runs.parent / "logs").iterdir())) == 1


def test_what_is_no_log_is_told_and_not_kept(tmp_path):
    made = Made(tmp_path / "kept")
    with pytest.raises(ValueError, match="neither"):
        made.open("photo.jpg", b"\xff\xd8 nothing of ours")
    with pytest.raises(ValueError, match="no flight"):
        made.open("LOG1.BBL", headers())
    assert flights([made.opened]) == boxes([made.opened]) == []
