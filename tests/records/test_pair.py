"""Two flight logs on one clock."""

import json

import numpy as np
import pytest

from air65.records.debrief import _ended
from air65.records.flightlog import read
from air65.records.pair import Pair, Side, alike, newest

GATES = [[1.0, 0.0, -1.0, 0.0], [0.0, 1.0, -1.0, 1.5], [-1.0, 0.0, -1.0, 3.0]]


def log(folder, name, passes, source="simulated", gates=GATES, began=0.0, ends="finished"):
    """A flight that passes gates at these times and moves north at 2 m/s. It ends 0.2 s later."""
    path, rows = folder / f"{name}.jsonl", []
    rows.append({"kind": "start", "format": 1, "source": source, "written": "2026-01-02T03:04:05"})
    rows.append({"kind": "map", "t": began, "gates": gates})
    for i in range(round((passes[-1] + 0.2) * 100) + 1):
        t = i / 100
        passed = sum(t >= p for p in passes)
        rows.append(
            {
                "kind": "frame",
                "t": began + t,
                "passed": passed,
                "next_gate": passed % len(gates),
                "position": [2.0 * t, 0.0, -1.0],
                "velocity": [2.0, 0.0, 0.0],
                "attitude": [1.0, 0.0, 0.0, 0.0],
                "sticks": [0.0, 0.0, 0.0, 0.5],
            }
        )
    rows.append({"kind": "event", "t": rows[-1]["t"], "what": ends})
    path.write_text("\n".join(json.dumps(row) for row in rows), encoding="utf-8")
    return path


def test_both_clocks_start_at_the_first_gate(tmp_path):
    slow = log(tmp_path, "a", [1.0, 2.0, 3.5, 4.5], began=5000.0)
    quick = log(tmp_path, "b", [0.5, 1.5, 2.5, 3.4])
    pair = Pair([read(slow), read(quick)])
    assert [side.zero for side in pair.sides] == pytest.approx([5001.0, 0.5])
    assert (pair.begin, pair.end) == pytest.approx((-1.0, 3.7))
    assert pair.names == ["Simulated 1", "Simulated 2"]
    times, gates, late = zip(*pair.lost(), strict=True)
    assert times == pytest.approx((1.0, 2.5, 3.5))  # of the first flight
    assert gates == (1, 2, 0)
    assert late == pytest.approx((0.0, 0.5, 0.1), abs=1e-6)


def test_only_gates_that_both_passed_are_compared(tmp_path):
    whole = read(log(tmp_path, "a", [1.0, 2.0, 3.0, 4.0]))
    part = read(log(tmp_path, "b", [1.0, 2.2], ends="crash"))
    pair = Pair([whole, part])
    assert [late for _, _, late in pair.lost()] == pytest.approx([-0.2])
    assert [side.ends_badly for side in pair.sides] == [False, True]


def test_a_drone_is_drawn_between_two_frames(tmp_path):
    side = Side(read(log(tmp_path, "a", [1.0])))
    place, attitude = side.at(0.505)
    assert place[0] == pytest.approx(1.01)
    np.testing.assert_allclose(attitude, [1.0, 0.0, 0.0, 0.0])
    assert side.at(-3.0)[0][0] == 0.0  # before it began, and after it ended
    assert side.at(99.0)[0][0] == pytest.approx(2.4)


def test_the_distance_between_the_routes_does_not_depend_on_speed(tmp_path):
    one = read(log(tmp_path, "a", [0.5, 1.0]))
    other = read(log(tmp_path, "b", [0.5, 1.0]))
    for frame in other.frames:
        frame["position"][1] = 0.25
    assert Pair([one, other]).apart_m() == pytest.approx(0.25, abs=1e-3)


def test_the_newest_real_flight_goes_beside_a_simulated_one_on_the_same_track(tmp_path):
    elsewhere = [[x + 3.0, *rest] for x, *rest in GATES]
    log(tmp_path, "2026-01-01_real", [1.0], "real")
    real = log(tmp_path, "2026-01-02_real", [1.0], "real")
    same = log(tmp_path, "2026-01-03_simulated", [1.0], gates=GATES[::-1])
    log(tmp_path, "2026-01-04_simulated", [1.0], gates=elsewhere)
    (tmp_path / "2026-01-05.jsonl").write_text("something else")
    assert newest(tmp_path) == [real, same]
    same.unlink()
    assert newest(tmp_path) == [real]


def test_a_folder_without_flights_says_so(tmp_path):
    with pytest.raises(FileNotFoundError, match="no flight logs"):
        newest(tmp_path)


def test_gates_are_the_same_in_any_order():
    assert alike(GATES, GATES[::-1])
    assert not alike(GATES, GATES[:2])


def test_whatever_ended_a_real_flight_is_told(tmp_path):
    why = "lost: its pictures aren't what it expects"
    assert _ended(read(log(tmp_path, "a", [1.0], "real", ends=why))) == why
    assert _ended(read(log(tmp_path, "b", [1.0], ends="end of recording"))) == "still flying"
