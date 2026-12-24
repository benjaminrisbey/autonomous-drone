"""What is counted while many drones fly a track, and the film of it that can be wound back."""

import math

import numpy as np
import pytest

from air65.tracks.circuit_race import LAPS_TIMED
from air65.windows.crowd import CHARGE, RaceMoment
from air65.windows.film import Film
from air65.windows.tally import ENOUGH, GATE, NUMBER, PLACE, Tally

GATES = 4
MOMENT_S = 0.02


class Flyers:
    """Drones that pass a gate every so many seconds, until they are told to crash."""

    def __init__(self, seconds_a_gate: list[float], due: int = 0):
        self.pace, n = np.array(seconds_a_gate), len(seconds_a_gate)
        self.first, self.flight = np.full(n, due), np.zeros(n)
        self.time, self.down_s, self.passed = np.zeros(n), np.zeros(n), np.zeros(n, dtype=int)

    def moment(self, dt: float = MOMENT_S) -> RaceMoment:
        flying = self.down_s == 0
        self.time += dt * flying
        self.down_s += dt * ~flying
        self.passed = np.floor(self.time / self.pace + 1e-9).astype(int)
        poses = np.zeros((len(self.pace), 3, 4), dtype=np.float32)
        poses[:, 0, 0], poses[:, 0, 3] = self.time, self.flight
        poses[:, 2, 3] = self.down_s
        due = (self.first + self.passed) % GATES
        race = np.column_stack((due, self.passed, self.passed * self.pace)).astype(np.float32)
        return RaceMoment(poses, race, np.full((len(self.pace), CHARGE + 1), math.nan))

    def crash(self, drones) -> None:
        self.down_s[drones] = 1e-6

    def restart(self, drones, due: int = 0) -> None:
        self.flight[drones] += 1
        self.time[drones] = self.down_s[drones] = 0.0
        self.first[drones] = due


def fly(tally: Tally, flyers: Flyers, seconds: float, start: int = 0) -> int:
    end = start + round(seconds / MOMENT_S)
    for number in range(start, end):
        tally.add(flyers.moment(), number)
    return end


def test_runs_are_timed_from_the_first_gate_to_the_first_gate():
    tally = Tally(2, GATES)
    # The first pass of gate 0 only starts the clock.
    fly(tally, Flyers([0.5, 0.4]), 0.5 * (LAPS_TIMED * GATES + 1) + 0.1)
    assert tally.quickest_s == pytest.approx(0.4 * LAPS_TIMED * GATES, abs=1e-3)
    assert tally.quickest_drone == 1
    assert tally.quickest_lap_s == pytest.approx(0.4 * GATES, abs=1e-3)
    assert tally.runs == 2
    assert tally.quicker_than(5.5) == 0.5
    assert tally.run_times(4.5, 6.5, 2).tolist() == [1, 1]


def test_the_quickest_of_every_moment_is_kept():
    tally = Tally(2, GATES)
    fly(tally, Flyers([0.5, 0.4]), 0.5 * (LAPS_TIMED * GATES + 1) + 0.1)
    slow = [run for run in tally.recent if run[1] == 0]
    assert [run[2] for run in slow] == pytest.approx([0.5 * LAPS_TIMED * GATES], abs=1e-3)
    assert min(tally.recent, key=lambda run: run[2])[:2] == (tally.quickest_at, 1)


def test_lost_time_is_what_a_usual_drone_needs_more_than_the_fastest():
    tally = Tally(5, GATES)
    fly(tally, Flyers([0.5, 0.5, 0.5, 0.5, 0.4]), 8.0)
    np.testing.assert_allclose(tally.quickest_splits, 0.4, atol=1e-3)
    np.testing.assert_allclose(tally.lost_s, 0.1, atol=2e-3)


def test_a_crash_is_counted_once_at_the_gate_it_was_due_at():
    tally, flyers = Tally(3, GATES), Flyers([0.5] * 3)
    number = fly(tally, flyers, 1.2)  # past gates 0 and 1
    flyers.crash([1])
    fly(tally, flyers, 0.4, number)
    assert tally.crashed.tolist() == [0, 0, 1, 0]
    assert tally.passes.tolist() == [3, 3, 2, 0]
    (crash,) = tally.crashes_since(0)
    assert crash[[NUMBER, GATE]].tolist() == [number, 2]
    assert crash[PLACE][0] == pytest.approx(1.2)
    assert len(tally.crashes_since(number + 1)) == 0
    np.testing.assert_allclose(tally.crash_places()[2], [1.2, 0.0, 0.0], atol=1e-6)
    assert np.isnan(tally.crash_places()[0]).all()


def test_a_crash_right_at_the_start_of_a_flight_counts():
    tally, flyers = Tally(1, GATES), Flyers([0.5])
    number = fly(tally, flyers, 0.1)
    flyers.restart([0], due=3)
    flyers.crash([0])
    fly(tally, flyers, 0.1, number)
    assert tally.crashed.tolist() == [0, 0, 0, 1]


def test_nobody_knows_how_many_finish_before_enough_have_come_that_far():
    tally = Tally(ENOUGH, GATES)
    flyers = Flyers([0.5] * ENOUGH)
    number = fly(tally, flyers, 0.5 * LAPS_TIMED * GATES)
    assert tally.finish is None
    fly(tally, flyers, 1.0, number)
    assert tally.finish == 1.0


def test_if_all_crash_nobody_finishes():
    tally, flyers = Tally(ENOUGH, GATES), Flyers([0.5] * ENOUGH)
    number = fly(tally, flyers, 0.1)
    flyers.crash(slice(None))
    fly(tally, flyers, 0.1, number)
    assert tally.finish == 0.0


def test_the_share_that_finishes_does_not_depend_on_when_one_looks():
    """Each drone has one chance in fifty to crash at each gate, and starts again wherever."""
    random, drones, risk = np.random.default_rng(0), 3000, 0.02
    flyers, tally = Flyers([0.5] * drones), Tally(drones, GATES)
    needed, shares = LAPS_TIMED * GATES + 1, []
    for number in range(round(30.0 / MOMENT_S)):
        before = flyers.passed.copy()
        tally.add(flyers.moment(), number)
        passed = (flyers.passed > before) & (flyers.down_s == 0)
        flyers.crash(passed & (random.random(drones) < risk))
        flyers.restart(flyers.down_s > 0.2, due=int(random.integers(GATES)))
        if number * MOMENT_S in (9.0, 15.0) or number == round(30.0 / MOMENT_S) - 1:
            shares.append(tally.finish)
    assert len(shares) == 3
    np.testing.assert_allclose(shares, (1 - risk) ** (needed - 1), atol=0.03)


def test_a_drone_that_takes_too_long_has_not_finished():
    tally, flyers = Tally(ENOUGH, GATES), Flyers([0.5] * ENOUGH)
    number = fly(tally, flyers, 0.1)
    flyers.restart(slice(None))
    fly(tally, flyers, 0.1, number)
    assert tally.finish == 0.0
    assert tally.crashed.sum() == 0


def film(count: int, longest: int = 100) -> tuple[Film[RaceMoment], Flyers]:
    flyers = Flyers([0.5])
    return Film([flyers.moment() for _ in range(count)], longest), flyers


class TestFilm:
    def test_every_moment_is_new_once(self):
        reel, _ = film(10)
        assert list(reel.go_to(3.5)) == [1, 2, 3]
        assert list(reel.go_to(1.0)) == []
        assert list(reel.go_to(4.2)) == [4]
        assert reel.seen == 4

    def test_it_stops_at_both_ends(self):
        reel, flyers = film(10, longest=10)
        reel.go_to(99.0)
        assert reel.at == 8.0  # there has to be one after it to go towards
        reel.add([flyers.moment() for _ in range(5)])
        reel.go_to(-3.0)
        assert reel.at == reel.first == 5

    def test_what_is_shown_moves_on_when_it_is_forgotten(self):
        reel, flyers = film(10, longest=10)
        reel.add([flyers.moment() for _ in range(5)])
        assert reel.at == 5.0

    def test_places_between_two_moments(self):
        reel, _ = film(10)
        reel.go_to(2.5)
        assert reel.poses()[0, 0, 0] == pytest.approx(3.5 * MOMENT_S, abs=1e-6)
        assert reel.earlier(0, 2)[0] == pytest.approx(MOMENT_S, abs=1e-6)
        assert reel.route(0, 1, 3)[:, 0] == pytest.approx(
            [2 * MOMENT_S, 3 * MOMENT_S, 4 * MOMENT_S]
        )

    def test_earlier_stays_within_the_flight(self):
        flyers = Flyers([0.5])
        moments = [flyers.moment() for _ in range(5)]
        flyers.restart([0])
        moments += [flyers.moment() for _ in range(5)]
        reel = Film(moments, 100)
        reel.go_to(6.0)
        assert reel.earlier(0, 4)[0] == pytest.approx(MOMENT_S, abs=1e-6)

    def test_how_a_drone_flew_between_two_moments(self):
        flyers = Flyers([0.5])
        first, second, *rest = [flyers.moment() for _ in range(4)]
        first.poses[0, 1] = 1.0, 0.0, 0.0, 0.0
        second.poses[0, 1] = math.cos(0.05), 0.0, 0.0, math.sin(0.05)  # 0.1 rad to the right
        first.poses[0, 2, :3] = second.poses[0, 2, :3] = 3.0, 0.0, 0.0
        flying = Film([first, second, *rest], 100).flying(0, 0.5, MOMENT_S)
        assert flying[0] == pytest.approx(1.5 * MOMENT_S, abs=1e-6)
        np.testing.assert_allclose(flying[3:7], [math.cos(0.025), 0, 0, math.sin(0.025)], atol=1e-4)
        np.testing.assert_allclose(flying[7:10], [3.0, 0.0, 0.0], atol=1e-6)
        np.testing.assert_allclose(flying[10:], [0.0, 0.0, 5.0], atol=0.02)


def test_no_time_is_typical_before_the_first():
    tally = Tally(1, GATES)
    assert math.isnan(tally.typical_s) and np.isnan(tally.lost_s).all()
    assert tally.quicker_than(10.0) == 0.0
