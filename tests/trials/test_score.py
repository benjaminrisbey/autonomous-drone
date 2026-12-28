"""Whether a flight passed, its score, and how flights are sorted."""

import math

import pytest

from air65.trials.score import judge


def a_flight(**changes):
    """Three clean laps of a track of two gates, in 9 s, landing 5 cm from its spot."""
    k = 1101
    rows = {
        "air": [0.2] * k,
        "doubt": [0.02] * k,
        "gate": [1] * k,
        "position": [[0.0, 0.05, 0.0]] * k,
        "attitude": [[1.0, 0.0, 0.0, 0.0]] * k,
    } | changes.pop("rows", {})
    return {
        "kind": "log",
        "dt": 0.01,
        "rows": rows,
        "track": {"middle": [0, 1], "records": {"Best human (A)": 9.0, "A machine": 2.0}},
        "laps": [3.0, 3.0, 3.0],
        "best_s": 9.0,
        "crossings": [1.0, 4.0, 7.0, 10.0],
        "planned": 3,
        "passed": 7,
        "ending": {"what": "landed", "into": "something"},
        "blind_s": 0.0,
        "home": {"at": [0.0, 0.0], "facing": [1.0, 0.0]},
    } | changes


def points(told):
    return {part.name: part.points for part in judge(told).parts}


def test_a_clean_flight_as_quick_as_the_best_human():
    found = judge(a_flight())
    assert found.passed and not found.partly and found.most == 100
    assert points(a_flight()) == pytest.approx(
        {
            "Whole flight": 50,
            "Air to pipes": 15,
            "Video": 5,
            "Position": 5,
            "Speed": 7.5,
            "Landing": 10,
        }
    )


def test_slow_laps_end_with_the_landing_and_not_at_the_first_gate():
    phase = ["slow lap"] * 900 + ["landing"] * 201
    air = [0.2] * 850 + [0.04] * 50 + [0.0] * 201
    slow = {"slow": True, "laps": [3.0, 3.0], "crossings": [1.0, 4.0, 7.0], "best_s": None}
    rows = {"phase": phase, "air": air}
    found = judge(a_flight(**slow, passed=6, rows=rows))
    assert found.passed
    # The last lap counts too, and what comes after it doesn't.
    assert found.parts[1].measured == "4 cm at its closest"
    short = judge(a_flight(**slow, passed=5, rows=rows))
    assert not short.passed and short.parts[0].measured == "5 of 6 gates"
    assert not judge(a_flight(laps=[3.0, 3.0], passed=6)).passed  # but a race isn't over then


def test_what_goes_badly_costs_points():
    k = 1101
    low = points(a_flight(blind_s=0.4, rows={"air": [0.04] * k, "doubt": [0.3] * k}, best_s=6.0))
    assert low["Air to pipes"] == pytest.approx(7.5)
    assert low["Video"] == pytest.approx(3.0)
    assert low["Position"] == 0.0
    assert low["Speed"] == pytest.approx(15.0)
    turned = [[math.cos(math.pi / 4), 0.0, 0.0, math.sin(math.pi / 4)]] * k
    askew = points(a_flight(rows={"attitude": turned, "position": [[0.499, 0.0, 0.0]] * k}))
    assert askew["Landing"] == pytest.approx(0.0, abs=0.02)


def test_before_the_first_gate_and_after_the_last_no_pipe_is_too_near():
    air = [0.0] * 100 + [0.2] * 901 + [0.0] * 100
    assert points(a_flight(rows={"air": air}))["Air to pipes"] == 15


def test_what_is_not_known_is_not_guessed():
    told = a_flight(home=None)
    found = judge(told)
    assert found.partly and found.most == 90 and found.passed
    best = judge(told | {"kind": "run", "blind_s": None})
    assert best.passed and best.most == 85  # no landing, and nothing about the video
    box = judge({"kind": "blackbox"})
    assert box.passed is None and box.most == 0


def test_a_flight_that_failed_has_less_than_any_that_passed():
    crash = {"what": "crash", "into": "a pipe"}
    early = judge(a_flight(ending=crash, laps=[3.0], crossings=[1.0, 4.0], passed=4))
    assert early.passed is False and early.reason == "hit a pipe, gate 2, lap 2"
    assert early.points == round(45 * 4 / 7)
    late = judge(a_flight(ending=crash))
    assert late.passed is False and early.points < late.points < 50
    assert late.reason == "laps done, landing failed: hit a pipe"
    # It says that it landed, but not where it should have: it fell there.
    fell = judge(a_flight(rows={"position": [[1.4, 0.3, 0.0]] * 1101}))
    assert fell.passed is False and fell.points == late.points
    assert fell.reason == "laps done, landing failed: came down 143 cm from its spot"
    lost = judge(a_flight(ending={"what": "lost: no video"}, laps=[], crossings=[], passed=0))
    assert (lost.points, lost.reason) == (0, "lost: no video, gate 2, lap 1")
    short = judge(a_flight(ending={"what": "end of recording"}, laps=[3.0], passed=3))
    assert short.passed is False and short.reason.startswith("ended too early")


def test_a_flight_without_laps_has_no_score():
    found = judge(a_flight(planned=0, laps=[], crossings=[]))
    assert found.passed and found.most == 0 and found.reason == "no laps were planned"


def test_the_figures_that_flights_are_sifted_by():
    k = 1101
    low, high = [[0.0, 0.0, 0.0]] * 100, [[0.0, 0.0, -0.6]] * (k - 100)
    rows = {
        "position": low + high,
        # On the floor beside a pipe, then past one.
        "air": [0.0] * 100 + [0.07] + [0.2] * (k - 101),
        "velocity": [[3.0, 0.0, 4.0]] * k,
        "volts": [4.2] * 500 + [3.71] * (k - 500),
    }
    told = judge(a_flight(rows=rows)).summary()
    assert (told["closest_m"], told["top_mps"], told["least_volts"]) == (0.07, 5.0, 3.71)
    assert "closest_m" not in judge(a_flight()).summary()  # it never took off
