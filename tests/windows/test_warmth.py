"""What the thermal look of the race window tells: how warm everything is, and why drones crash."""

import math

import numpy as np
import pytest
import torch

from air65.physics.params import AIR65
from air65.physics.sim import Sim
from air65.tracks.circuit import load
from air65.tracks.circuit_race import CircuitRace
from air65.windows.causes import A_LITTLE_OFF, LOST, MISSED, TOO_CLOSE, Causes
from air65.windows.crowd import (
    AIR,
    AIR_BELIEVED,
    CHARGE,
    FASTEST_MPS,
    OFF,
    RaceMoment,
)
from air65.windows.remembered import Remembered, place
from air65.windows.tally import PASSED
from air65.windows.warmth import (
    ASTRAY,
    CLOSE,
    CRASHES,
    KINDS,
    PIECES,
    PIPE_PIECES,
    SPEED,
    Lap,
    PipeWarmth,
    heats,
    known,
)

MOMENT_S = 0.02


def moments(drones: int, count: int) -> list[RaceMoment]:
    """Drones that hang in the air far from any pipe, know their place and have passed 3 gates."""
    poses, race, state = np.zeros((drones, 3, 4)), np.zeros((drones, 3)), np.zeros((drones, 6))
    race[:, PASSED], state[:, 3:] = 3, 1.0
    return [RaceMoment(poses.copy(), race.copy(), state.copy()) for _ in range(count)]


def crash(film: list[RaceMoment], drone: int, at: int) -> None:
    for moment in film[at:]:
        moment.poses[drone, 2, 3] = 1.0


def test_the_news_since_the_moment_before():
    was, now = moments(4, 2)
    now.poses[[0, 1], 2, 3] = 0.02  # both lie there
    was.poses[1, 2, 3] = 0.01  # this one did so already
    now.poses[2, 0, 3] = 1.0  # another flight
    new, crashed, ended = now.news(was)
    assert new.tolist() == [False, False, True, False]
    assert crashed.tolist() == [True, False, False, False]
    assert ended.tolist() == [False, False, True, False]


def test_no_air_is_left_where_a_drone_crashes():
    circuits = load(["track1"])
    race = CircuitRace(Sim(AIR65, 400, device="cpu"), circuits)
    random = torch.Generator().manual_seed(0)
    pipes = circuits.pipes[0][torch.randint(len(circuits.pipes[0]), (400,), generator=random)]
    share = torch.rand(400, 1, generator=random)
    beside = 0.07 * torch.randn(400, 3, generator=random)
    race.sim.position = pipes[:, 0] + share * (pipes[:, 1] - pipes[:, 0]) + beside
    crashed = race.step(torch.zeros(400, 4)).crashed
    air, down = race.air(race.sim.position), race.sim.position[:, 2]
    # Far from the floor and the ceiling, and not just at the edge, because they have moved a bit.
    clear = (down < -0.15) & (down > -2.0) & (air.abs() > 0.003)
    assert 50 < crashed[clear].sum() < clear.sum() - 50
    torch.testing.assert_close(crashed[clear], (air < 0)[clear])


class TestCauses:
    def causes(self, film: list[RaceMoment]) -> list[int]:
        causes = Causes(len(film[0].poses), MOMENT_S)
        for moment in film:
            causes.add(moment)
        return causes.counts.tolist()

    def wanted(self, cause: int) -> list[int]:
        return [int(i == cause) for i in range(4)]

    def test_lost_a_short_time_before(self):
        film = moments(1, 60)
        film[30].state[0, OFF] = 0.0, 0.2, 0.0
        crash(film, 0, 40)
        assert self.causes(film) == self.wanted(LOST)
        film = moments(1, 90)
        film[30].state[0, OFF] = 0.0, 0.2, 0.0  # found it again long before
        crash(film, 0, 80)
        assert self.causes(film) == self.wanted(A_LITTLE_OFF)

    def test_a_drone_that_saw_it_coming_flew_too_close(self):
        film = moments(2, 20)
        film[10].state[:, AIR] = -0.001
        film[10].state[:, AIR_BELIEVED] = -0.001, 0.03
        crash(film, 0, 10)
        crash(film, 1, 10)
        counts = self.causes(film)
        assert counts[TOO_CLOSE] == counts[A_LITTLE_OFF] == 1

    def test_a_flight_that_ends_in_the_air_missed_a_gate(self):
        film = moments(2, 20)
        for moment in film[:10]:
            moment.state[1, CHARGE] = 0.1  # this one's battery is empty
        for moment in film[10:]:
            moment.poses[:, 0, 3] = 1.0
        assert self.causes(film) == self.wanted(MISSED)

    def test_who_was_just_thrown_into_the_air_does_not_count(self):
        film = moments(1, 20)
        for moment in film:
            moment.race[0, PASSED] = 1
        crash(film, 0, 10)
        assert sum(self.causes(film)) == 0


class TestHeat:
    def test_of_each_kind(self):
        (moment,) = moments(2, 1)
        moment.poses[0, 0, 3] = 7.0 + 4.0 / FASTEST_MPS  # its seventh flight, at 4 m/s
        moment.state[0, OFF], moment.state[0, AIR] = (0.03, 0.0, 0.04), 0.075
        moment.poses[1, 2, 3] = 0.02
        warm = heats(moment)
        kinds = {kind: i for i, kind in enumerate(KINDS)}
        assert warm[0, kinds[SPEED]] == pytest.approx(0.5)
        assert warm[0, kinds[ASTRAY]] == pytest.approx(0.5)
        assert warm[0, kinds[CLOSE]] == pytest.approx(0.75)
        assert warm[1, kinds[CRASHES]] == 1.0 > warm[0, kinds[CRASHES]]

    def test_only_what_is_known_can_be_shown(self):
        (moment,) = moments(2, 1)
        assert known(moment) == list(KINDS)
        moment.state[:] = math.nan
        assert known(moment) == [SPEED, CRASHES]
        assert not np.isnan(heats(moment)).any()


class TestLap:
    """A square of 4 m, flown from corner to corner. Gate 0 is at its first corner."""

    corners = np.array([[0.0, 0.0, -1.0], [4.0, 0.0, -1.0], [4.0, 4.0, -1.0], [0.0, 4.0, -1.0]])

    def lap(self) -> Lap:
        share = np.linspace(0.0, 1.0, 9)[:, None]
        return Lap(
            np.roll(self.corners, 1, 0)[:, None] * (1 - share) + self.corners[:, None] * share
        )

    def test_gates_stand_where_they_are_flown_through(self):
        # It begins at gate 0 and ends there again, which is where that one is written.
        np.testing.assert_allclose(self.lap().gate_at, [1.0, 0.25, 0.5, 0.75])

    def test_it_is_as_warm_as_most_who_came_past(self):
        lap, random = self.lap(), np.random.default_rng(0)
        for _ in range(200):  # those on their way to gate 1 are fast
            due = random.integers(4, size=50)
            begin, end = self.corners[due - 1], self.corners[due]
            places = begin + random.random((50, 1)) * (end - begin)
            warm = np.repeat(np.where(due == 1, 0.9, 0.3)[:, None], len(KINDS), 1)
            lap.add(places, due, warm)
        along = lap.along(SPEED, 400)
        np.testing.assert_allclose(along[10:90], 0.9, atol=0.03)
        np.testing.assert_allclose(along[110:390], 0.3, atol=0.03)

    def test_a_stray_drone_does_not_stand_for_a_place(self):
        lap = self.lap()
        usual = lap.middles.reshape(-1, 3)
        due = np.repeat(np.arange(4), PIECES)
        there = np.arange(len(usual)) // 8 != 7  # they all cut this corner
        for _ in range(20):
            lap.add(usual[there], due[there], np.full((there.sum(), len(KINDS)), 0.5))
        lap.add(usual[~there], due[~there], np.ones((8, len(KINDS))))
        np.testing.assert_allclose(lap.usual(SPEED), 0.5, atol=0.03)

    def test_crashes_are_warmest_where_there_are_most(self):
        lap = self.lap()
        lap.crash(np.array([[2.0, 0.0, -1.0]] * 9 + [[4.0, 2.0, -1.0]]), np.array([1] * 9 + [2]))
        along = lap.along(CRASHES, 400)
        assert along.argmax() == pytest.approx(50, abs=5)
        assert along.max() == pytest.approx(1.0, abs=0.1)
        assert along[150] == pytest.approx(1 / 9, abs=0.05)


def test_a_pipe_is_warm_where_it_was_hit():
    pipes = np.array([[[0.0, 0.0, 0.0], [0.0, 0.0, -2.0]], [[1.0, 0.0, 0.0], [1.0, 0.0, -2.0]]])
    warmth = PipeWarmth(pipes, 0.05)
    assert warmth.warmth().max() == 0.0
    warmth.add(np.array([[0.9, 0.05, -1.5]]), np.ones(1))
    warm = warmth.warmth()
    assert warm[0].max() == 0.0
    assert warm[1].argmax() == pytest.approx(0.75 * PIPE_PIECES, abs=1)
    assert warm[1].max() == 1.0
    assert warm[1, : PIPE_PIECES // 2].max() < 0.01


def test_drones_among_gates_have_no_pipes_to_warm():
    warmth = PipeWarmth(np.zeros((0, 2, 3)), 0.05)
    warmth.add(np.zeros((3, 3)), np.ones(3))
    assert warmth.warmth().shape == (0, PIPE_PIECES)


class TestRemembered:
    @pytest.fixture(autouse=True)
    def elsewhere(self, tmp_path, monkeypatch):
        monkeypatch.setenv("XDG_CONFIG_HOME", str(tmp_path))

    def test_the_window_opens_as_it_was_left(self):
        assert Remembered.load() == Remembered("thermal", "Speed")
        Remembered("light", "Crashes").save()
        assert Remembered.load() == Remembered("light", "Crashes")

    @pytest.mark.parametrize("told", ["", "[]", '{"look": 3}', '{"other": "light"}'])
    def test_a_file_that_makes_no_sense_changes_nothing(self, told):
        Remembered().save()
        place().write_text(told, encoding="utf-8")
        assert Remembered.load() == Remembered()

    def test_it_works_where_nothing_can_be_kept(self, tmp_path):
        (tmp_path / "air65").write_text("a file where the folder should be", encoding="utf-8")
        Remembered("light").save()
        assert Remembered.load() == Remembered()


class TestPicture:
    @pytest.fixture(autouse=True)
    def with_raylib(self):
        pytest.importorskip("pyray", reason="needs the live group", exc_type=ImportError)

    def test_a_pipe_is_round_and_knows_its_place_on_the_map_of_heat(self):
        from air65.windows.thermal import SIDES, tube

        start, end = np.array([1.0, 2.0, 0.0]), np.array([1.0, 2.0, -1.5])
        corners = tube(start, end, 0.02, np.array([[1, 0, 0.5], [1, 1, 0.5]]))
        assert corners.shape == (6 * SIDES, 9)
        np.testing.assert_allclose(np.linalg.norm(corners[:, :2] - start[:2], axis=-1), 0.02)
        np.testing.assert_allclose(
            corners[:, 0:2] - 0.02 * corners[:, 3:5], [start[:2]] * len(corners)
        )
        np.testing.assert_allclose(corners[:, 7], corners[:, 2] / -1.5)

    def test_the_colours_get_brighter_with_the_heat(self):
        from air65.windows.thermal import KNOTS, iron

        colours = iron(np.linspace(0.0, 1.0, 101))
        assert colours[[0, -1]].tolist() == [list(KNOTS[0]), list(KNOTS[-1])]
        assert (np.diff(colours @ [0.3, 0.6, 0.1]) > 0).all()

    @pytest.mark.parametrize("track", ["track1", "track2"])
    def test_the_whole_track_stays_in_the_picture(self, track):
        import pyray as rl

        from air65.windows.thermal_show import ACROSS, WIDEST, lens
        from air65.windows.window import Eye

        circuit, eye = load([track]), Eye()
        places = circuit.pipes[0].numpy().reshape(-1, 3)
        eye.look_at(circuit.joints[0].numpy())
        angle = lens(eye, places)
        assert 20 < angle <= WIDEST
        old = rl.Camera3D()
        for eye.turn in np.linspace(0, 6, 7).tolist():
            camera = eye.camera(np.zeros(3), np.zeros(3), 0.0, old)
            seen = rl.matrix_multiply(
                rl.matrix_look_at(camera.position, camera.target, camera.up),
                rl.matrix_perspective(math.radians(angle), ACROSS, 0.05, 200.0),
            )
            look = np.array([getattr(seen, f"m{i}") for i in range(16)]).reshape(4, 4).T
            spots = np.column_stack(
                (places[:, 0], -places[:, 2], places[:, 1], np.ones(len(places)))
            )
            flat = spots @ look.T
            assert (np.abs(flat[:, :2]) < flat[:, 3:]).all()
