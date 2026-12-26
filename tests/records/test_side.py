"""Two flight logs on one clock."""

import json

import numpy as np
import pytest

from air65.records.debrief import _ended
from air65.records.flightlog import read
from air65.records.side import Side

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


def test_it_knows_when_it_passed_each_gate_and_whether_it_ended_badly(tmp_path):
    side = Side(read(log(tmp_path, "a", [1.0, 2.0, 3.0, 4.0], ends="crash")))
    assert [gate for _, gate in side.passes.values()] == [0, 1, 2, 0]
    assert [t for t, _ in side.passes.values()] == pytest.approx([1.0, 2.0, 3.0, 4.0])
    assert side.ends_badly
    assert not Side(read(log(tmp_path, "b", [1.0]))).ends_badly


def test_a_drone_is_drawn_between_two_frames(tmp_path):
    side = Side(read(log(tmp_path, "a", [1.0])))
    place, attitude = side.at(0.505)
    assert place[0] == pytest.approx(1.01)
    np.testing.assert_allclose(attitude, [1.0, 0.0, 0.0, 0.0])
    assert side.at(-3.0)[0][0] == 0.0  # before it began, and after it ended
    assert side.at(99.0)[0][0] == pytest.approx(2.4)


def test_whatever_ended_a_real_flight_is_told(tmp_path):
    why = "lost: its pictures aren't what it expects"
    assert _ended(read(log(tmp_path, "a", [1.0], "real", ends=why))) == why
    assert _ended(read(log(tmp_path, "b", [1.0], ends="end of recording"))) == "still flying"
