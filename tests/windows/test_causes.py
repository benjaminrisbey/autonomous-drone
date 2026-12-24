"""Why drones crash, and how much is to spare at each gate, from flights that are made up here."""

import math

import numpy as np
import pytest

from air65.windows.causes import A_LITTLE_OFF, LOST, MISSED, TOO_CLOSE, Causes, Crash
from air65.windows.crowd import (
    AIR,
    AIR_BELIEVED,
    CHARGE,
    FASTEST_MPS,
    OFF,
    SEEN,
    USED,
    RaceMoment,
)
from air65.windows.film import Film
from air65.windows.margins import CLOSE_M, Margins, nearest_on_pipes, troubles
from air65.windows.tally import DUE, PASSED

MOMENT_S = 0.02
GATES = 3
PIPES = np.array([[[0.0, 0.0, -0.6], [0.0, 0.6, -0.6]]])


def moment(drones: int = 1, due: int = 0, passed: int = 5) -> RaceMoment:
    """Everybody flies a metre above the ground at 3.2 m/s, sure of its place and far from pipes."""
    poses = np.zeros((drones, 3, 4), dtype=np.float32)
    poses[:, 0, 2], poses[:, 0, 3], poses[:, 1, 0] = -1.0, 3.2 / FASTEST_MPS, 1.0
    race = np.zeros((drones, 3), dtype=np.float32)
    race[:, DUE], race[:, PASSED] = due, passed
    state = np.zeros((drones, CHARGE + 1), dtype=np.float32)
    state[:, AIR] = state[:, AIR_BELIEVED] = 0.4
    state[:, USED], state[:, CHARGE] = 4, 0.8
    return RaceMoment(poses, race, state)


def crashed(drones: int = 1, **more: int) -> RaceMoment:
    last = moment(drones, **more)
    last.poses[:, 2, 3], last.state[:, AIR], last.state[:, AIR_BELIEVED] = 0.02, 0.0, 0.0
    return last


def counted(moments: list[RaceMoment]) -> np.ndarray:
    causes = Causes(len(moments[0].poses), GATES, MOMENT_S)
    for each in moments:
        causes.add(each)
    return causes.counts


class TestWhyTheyCrash:
    def test_each_crash_counts_once_for_what_was_wrong(self):
        astray, last = moment(3, due=1), crashed(3, due=1)
        astray.state[0, OFF] = 0.0, 0.2, 0.0
        last.state[1, AIR_BELIEVED] = 0.03
        counts = counted([moment(3, due=1), astray, last, last])
        assert counts[1].tolist() == [1, 1, 1, 0]
        assert (LOST, A_LITTLE_OFF, TOO_CLOSE) == (0, 1, 2)
        assert counts.sum() == 3

    def test_who_was_lost_long_before_knew_its_place_again(self):
        astray = moment()
        astray.state[:, OFF] = 0.0, 0.2, 0.0
        assert counted([astray] * 5 + [moment()] * 30 + [crashed()])[0, TOO_CLOSE] == 1

    def test_to_give_up_is_to_have_missed_a_gate(self):
        again = moment(passed=0)
        again.poses[:, 0, 3] += 1  # the next flight
        assert counted([moment(due=2), again])[2, MISSED] == 1

    def test_an_empty_battery_is_no_fault(self):
        empty, again = moment(), moment(passed=0)
        empty.state[:, CHARGE], again.poses[:, 0, 3] = 0.1, again.poses[:, 0, 3] + 1
        assert counted([empty, again]).sum() == 0

    def test_the_first_gates_of_a_flight_say_nothing(self):
        assert counted([moment(passed=1), crashed(passed=1)]).sum() == 0

    def test_nothing_is_counted_of_drones_that_nothing_is_known_of(self):
        moments = [moment(), crashed()]
        for each in moments:
            each.state[:, :CHARGE] = math.nan
        assert counted(moments).sum() == 0


def look(moments: list[RaceMoment]) -> Crash | None:
    film = Film([*moments, moments[-1]], 200)
    return Crash.look(film, len(moments) - 1, 0, PIPES, MOMENT_S, 1.6)


class TestOneCrash:
    def test_it_is_told_from_the_beginning_of_that_flight(self):
        before = moment()
        before.poses[:, 0, 3] += 1
        crash = look([before] * 10 + [moment()] * 20 + [crashed()])
        assert crash is not None
        assert (crash.begins, crash.number, len(crash.off)) == (10, 30, 21)
        assert crash.hit_mps == pytest.approx(3.2, abs=1e-3)
        assert crash.story == "It knew where it was to 0 cm, and flew too close. It hit a pipe."

    def test_a_drone_that_saw_nothing_and_took_joints_for_others(self):
        blind, astray, last = moment(), moment(), crashed()
        blind.state[:, USED] = 0
        astray.state[:, OFF] = last.state[:, OFF] = 0.01, -0.6, 0.0  # from joint to joint
        crash = look([moment()] * 30 + [blind] * 15 + [astray] * 10 + [last])
        assert crash is not None
        assert crash.why == LOST
        assert crash.blind == (30, 45)
        assert crash.story == (
            "It saw no joint for 0.3 s and lost its place. Then it was one pipe length off, as if "
            "it took the joints for others. It hit a pipe."
        )

    def test_a_few_centimetres_can_be_enough(self):
        last = crashed()
        last.state[:, OFF], last.state[:, AIR_BELIEVED] = (0.03, 0.0, 0.0), 0.02
        crash = look([moment()] * 30 + [last])
        assert crash is not None
        assert (
            crash.story
            == "It was 3 cm off its place and thought it had 2 cm to spare. It hit a pipe."
        )

    def test_without_a_pipe_near_it_was_the_floor(self):
        last = crashed()
        last.state[:, AIR], last.poses[:, 0, 2] = 0.5, -0.03
        crash = look([moment()] * 5 + [last])
        assert crash is not None
        assert crash.hit == "the floor"

    def test_nothing_is_said_of_a_drone_that_nothing_is_known_of(self):
        moments = [moment(), crashed()]
        for each in moments:
            each.state[:, OFF] = math.nan
        assert look(moments) is None


class TestWhatIsToSpare:
    def test_the_least_air_on_the_way_to_a_gate_counts(self):
        margins = Margins(2, GATES)
        near = moment(2, due=1)
        near.state[:, AIR] = 0.05, 0.2
        for each in (moment(2, due=1), near, moment(2, due=1), moment(2, due=2, passed=6)):
            margins.add(each)
        assert margins.closest.counts.sum(1).tolist() == [0, 2, 0]
        assert margins.closest.at(0.4)[1] == pytest.approx(0.05, abs=0.003)
        assert margins.closest.at(0.9)[1] == pytest.approx(0.2, abs=0.003)
        assert np.isnan(margins.closest.at(0.5)[[0, 2]]).all()

    def test_a_way_that_ends_in_a_crash_is_no_pass(self):
        margins = Margins(1, GATES)
        for each in (moment(), crashed(), moment(due=1, passed=0)):
            margins.add(each)
        assert margins.closest.counts.sum() == 0

    def test_how_far_off_they_are_is_counted_at_the_gate_they_fly_to(self):
        margins, astray = Margins(1, GATES), moment(due=2)
        astray.state[:, OFF] = 0.03, 0.0, 0.04
        margins.add(astray)
        assert margins.off.at(0.5)[2] == pytest.approx(0.05, abs=0.003)


class TestNearAPipe:
    def test_the_nearest_place_is_on_the_pipe_itself(self):
        place = nearest_on_pipes(np.array([0.3, 0.2, -0.6]), PIPES)
        np.testing.assert_allclose(place, [0.0, 0.2, -0.6])
        np.testing.assert_allclose(nearest_on_pipes(np.array([0.0, 2.0, 0.0]), PIPES), PIPES[0, 1])

    def test_only_close_calls_and_lost_drones_are_marked(self):
        now = moment(4)
        now.state[:, AIR] = 0.4, 0.0, CLOSE_M / 2, math.nan
        now.state[0, OFF], now.state[3, OFF] = (0.3, 0.0, 0.0), math.nan
        np.testing.assert_allclose(troubles(now), [[0, 1], [1, 0], [0.5, 0], [0, 0]], atol=1e-6)


class TestWhatIsRecognised:
    def test_joints_are_numbered_from_the_first(self):
        now = moment()
        now.state[:, SEEN] = 2.0**0 + 2.0**23, 2.0**1
        recognised = now.recognised(0)
        assert recognised is not None
        assert recognised.tolist() == [0, 23, 25]

    def test_a_drone_that_is_told_its_place_recognises_nothing(self):
        now = moment()
        now.state[:, SEEN] = math.nan
        assert now.recognised(0) is None
