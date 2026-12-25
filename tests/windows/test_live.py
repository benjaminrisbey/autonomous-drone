"""The copies kept of a policy as it learns, and the crowd that flies them for the live view."""

import math
from dataclasses import replace
from functools import partial

import numpy as np
import pytest
import torch

from air65.navigation.joint_sight import JointSight
from air65.physics import quat
from air65.pilots.policy import Policy
from air65.tracks.circuit import built, load, together
from air65.tracks.course import Room, random_tracks
from air65.tracks.random_circuits import random_built
from air65.training.history import Copy, History
from air65.trials.pipe_pilots import ANY_PIPE_PILOT, PIPE_PILOT, PipePilot
from air65.vision.camera import HEIGHT, TILT_DEG, WIDTH
from air65.vision.render import Renderer
from air65.windows.aboard import Camera
from air65.windows.crowd import (
    AIR,
    AIR_BELIEVED,
    CHARGE,
    DOWN_S,
    FASTEST_MPS,
    MOMENT,
    OFF,
    Crowd,
    Moment,
    PipeCrowd,
)
from air65.windows.film import Film
from air65.windows.tally import PASSED, Tally

on_gpu = [
    pytest.mark.skipif(not torch.cuda.is_available(), reason="needs an NVIDIA GPU"),
    pytest.mark.xdist_group("gpu"),
]


def test_history_is_saved_and_loaded_whole(tmp_path):
    history, policy = History(drones=16384, frames=32), Policy()
    history.keep(policy, 0, 0.0)
    before = {name: value.clone() for name, value in policy.act.state_dict().items()}
    with torch.no_grad():
        policy.act.get_parameter("0.weight").add_(1.0)
    history.keep(policy, 10, 12.5)
    history.copies[1].gates_per_s = 0.5
    history.save(tmp_path / "h.pt")

    again = History.load(tmp_path / "h.pt")
    assert (again.drones, again.frames) == (16384, 32)
    assert [(c.updates, c.elapsed_s, c.gates_per_s) for c in again.copies] == [
        (0, 0.0, None),
        (10, 12.5, 0.5),
    ]
    other = Policy()
    again.copies[0].load_into(other)
    for name, value in other.act.state_dict().items():
        torch.testing.assert_close(value, before[name])


def test_resumed_training_replaces_the_copies_it_repeats():
    history, policy = History(drones=1, frames=32), Policy()
    for updates in (0, 5, 10, 5):
        history.keep(policy, updates, float(updates))
    assert [c.updates for c in history.copies] == [0, 5]


def test_practice_counts_every_drone():
    copy = Copy(updates=100, elapsed_s=30.0, act={})
    assert History(drones=1000, frames=32).flown_s(copy) == pytest.approx(32_000)


def moment(north: float, flight: float) -> Moment:
    poses = np.zeros((1, 3, 4), dtype=np.float32)
    poses[0, 0, 0], poses[0, 0, 3] = north, flight
    return Moment(poses)


def test_flying_time_in_words():
    live = pytest.importorskip(
        "air65.windows.live", reason="needs the live group", exc_type=ImportError
    )
    assert live.duration(0.0) == ("0", "seconds")
    assert live.duration(88.0) == ("88", "seconds")
    assert live.duration(480.0) == ("8", "minutes")
    assert live.duration(31.6 * 86400) == ("32", "days")
    assert live.duration(360 * 86400) == ("1", "year")


def test_only_gates_with_clearly_more_crashes_are_pointed_out():
    live = pytest.importorskip(
        "air65.windows.live", reason="needs the live group", exc_type=ImportError
    )
    assert live.worst_gates(np.array([10, 90, 12, 60, 8])) == [1, 3]
    assert live.worst_gates(np.array([25, 26, 24, 25])) == []
    assert live.worst_gates(np.array([0, 9, 0, 0])) == []  # too few to say


def test_shares_are_only_round_when_they_are_exact():
    insight = pytest.importorskip(
        "air65.windows.insight", reason="needs the live group", exc_type=ImportError
    )
    shares = (0.0, 0.004, 0.33, 0.998, 1.0)
    assert [insight.percent(s) for s in shares] == ["0 %", "0.4 %", "33 %", "99.8 %", "100 %"]


def test_the_view_turns_round_the_middle_of_the_track():
    window = pytest.importorskip(
        "air65.windows.window", reason="needs the live group", exc_type=ImportError
    )
    eye = window.Eye(north=5.0, east=5.0)
    eye.look_at(np.array([[0.0, -1.0, 0.0], [4.0, 1.0, -1.6]]))
    assert (eye.north, eye.east, eye.height) == (2.0, 0.0, pytest.approx(0.8))
    eye.turn = 0.0  # from the north, so that east is on the left
    eye.move(right=1.0, ahead=0.5)
    assert (eye.north, eye.east) == pytest.approx((1.5, -1.0))
    assert not eye.drifts


def test_through_a_drones_eyes_the_view_goes_where_its_camera_points():
    window = pytest.importorskip(
        "air65.windows.window", reason="needs the live group", exc_type=ImportError
    )
    tilt = math.radians(TILT_DEG)
    ahead, above = window.looking(np.array([1.0, 0.0, 0.0, 0.0]))
    np.testing.assert_allclose(ahead, [math.cos(tilt), 0.0, -math.sin(tilt)], atol=1e-6)
    np.testing.assert_allclose(above, [-math.sin(tilt), 0.0, -math.cos(tilt)], atol=1e-6)
    # Turned to the east and leaning so far forward that its camera looks along the floor.
    east, lean = math.radians(90) / 2, -tilt / 2
    turned = [math.cos(east), 0.0, 0.0, math.sin(east)]
    leaning = [math.cos(lean), 0.0, math.sin(lean), 0.0]
    attitude = quat.multiply(torch.tensor(turned), torch.tensor(leaning)).numpy()
    ahead, above = window.looking(attitude)
    np.testing.assert_allclose(ahead, [0.0, 1.0, 0.0], atol=1e-6)
    np.testing.assert_allclose(above, [0.0, 0.0, -1.0], atol=1e-6)


def test_the_floor_has_squares_of_a_metre():
    glow = pytest.importorskip(
        "air65.windows.glow", reason="needs the live group", exc_type=ImportError
    )
    lines = glow.floor_lines(3.0, 1.0)  # from -2 to 2 and from -1 to 1
    assert lines.shape == (4 * 3 + 5 * 2, 2, 4)
    np.testing.assert_allclose(np.linalg.norm(lines[:, 0] - lines[:, 1], axis=-1), 1.0)
    assert (np.abs(lines[..., :3]).max((0, 1)) == [2.0, 1.0, 0.0]).all()


def test_gates_are_drawn_as_two_squares_across_the_way_through():
    glow = pytest.importorskip(
        "air65.windows.glow", reason="needs the live group", exc_type=ImportError
    )
    lines = glow.gate_lines([((1.0, 2.0, -1.5), 0.0)], 0.4, 0.6)  # flown through northwards
    assert lines.shape == (8, 2, 4)
    np.testing.assert_allclose(lines[..., 0], 1.0)
    lengths = np.linalg.norm(lines[:, 0, :3] - lines[:, 1, :3], axis=-1)
    np.testing.assert_allclose(sorted(lengths), [0.4] * 4 + [0.6] * 4, atol=1e-6)
    np.testing.assert_allclose(lines[..., :3].mean((0, 1)), [1.0, 2.0, -1.5], atol=1e-6)


def test_a_route_bends_evenly_through_all_its_places():
    glow = pytest.importorskip(
        "air65.windows.glow", reason="needs the live group", exc_type=ImportError
    )
    turn = np.linspace(0.0, 2.0, 9)
    places = np.column_stack((np.cos(turn), np.sin(turn), np.zeros(9)))
    lines = glow.route_lines(places, np.linspace(1.0, 2.0, 9), smooth=4)
    assert lines.shape == (4 * 8, 2, 4)
    np.testing.assert_array_equal(lines[1:, 0], lines[:-1, 1])  # so that they are drawn joined
    np.testing.assert_allclose(lines[::4, 0, :3], places[:-1], atol=1e-6)
    np.testing.assert_allclose(lines[-1, 1], [*places[-1], 2.0], atol=1e-6)
    off_circle = np.abs(np.linalg.norm(lines[4:-4, 0, :3], axis=-1) - 1.0)
    assert off_circle.max() < 2e-4  # straight from place to place it would be 8e-3


def test_pipes_are_drawn_from_joint_to_joint():
    glow = pytest.importorskip(
        "air65.windows.glow", reason="needs the live group", exc_type=ImportError
    )
    circuit = load(["track1"])
    pipes, joints = circuit.pipes[0].numpy(), circuit.joints[0].numpy()
    lines = glow.pipe_lines(pipes, joints)
    assert lines.shape == (len(pipes) + len(joints), 2, 4)
    np.testing.assert_allclose(lines[: len(pipes), :, :3], pipes)
    np.testing.assert_allclose(lines[len(pipes) :, :, :3].mean(1), joints, atol=1e-6)


@pytest.mark.parametrize("every", [0, 1, 25, 40])
@pytest.mark.parametrize("followed", [-1, 0, 75, 999])
def test_each_drone_that_is_wanted_is_drawn_once(every, followed):
    swarm = pytest.importorskip(
        "air65.windows.swarm", reason="needs the live group", exc_type=ImportError
    )
    drawn = [
        first + step * i
        for first, step, count in swarm.rows(1000, followed, every)
        for i in range(count)
    ]
    wanted = {i for i in range(1000) if (every and i % every == 0) or i == followed}
    assert sorted(drawn) == sorted(wanted)


def test_the_view_stays_behind_a_drone_that_has_crashed():
    window = pytest.importorskip(
        "air65.windows.window", reason="needs the live group", exc_type=ImportError
    )
    rl = window.rl
    eye = window.Eye(way="behind")
    nowhere = rl.Vector3(0, 0, 0)
    camera = rl.Camera3D(nowhere, nowhere, rl.Vector3(0, 1, 0), 50.0, 0)
    here = np.array([1.0, 2.0, -1.0])
    for was in (here - [0.0, 0.6, 0.0], here, here):  # it flies eastwards, and then lies still
        camera = eye.camera(here, was, 1.0, camera)
    place = camera.position
    np.testing.assert_allclose([place.x, place.y, place.z], [1.0, 1.08, 1.5], atol=1e-5)


def test_the_drones_fly_in_a_program_of_their_own():
    airfield = pytest.importorskip(
        "air65.windows.airfield", reason="needs the live group", exc_type=ImportError
    )
    field = airfield.Airfield(partial(airfield.Grounds, 4, 0))
    with pytest.raises(RuntimeError, match="go to a track first") as refused:
        field.fly().result(timeout=120)
    assert "Traceback" in str(refused.value.__cause__)  # it went wrong in the other program
    field.close()


def test_the_tracks_to_start_with_have_a_pilot_of_their_own(monkeypatch, tmp_path, left_behind):
    grounds = pytest.importorskip(
        "air65.windows.grounds", reason="needs the live group", exc_type=ImportError
    )
    flown = []
    monkeypatch.setattr(grounds, "PipeCrowd", lambda *asked: flown.append(len(asked[1])))
    folder, _ = left_behind(name="starter1", circuits=["box", "orbit", "clover"])
    there = grounds.Grounds(4, 0, tmp_path / "none", folder)
    starter, real = there.fliers(grounds.STARTERS), there.fliers(grounds.REAL_TRACKS)
    assert (starter.pilot, starter.practised) == ("starter1 of 2 January, by camera", True)
    assert (real.pilot, real.practised) == ("pipes.pt", True)
    without = grounds.Grounds(4, 0, folder, tmp_path / "none").fliers(grounds.STARTERS)
    assert (without.pilot, without.practised) == ("any-pipes.pt", False)
    assert flown == [3, 2, 3]


def test_drones_are_drawn_between_two_moments():
    assert moment(1.0, 7.1).towards(moment(2.0, 7.4), 0.25)[0, 0, 0] == pytest.approx(1.25)


def test_a_drone_does_not_slide_to_its_next_start():
    assert moment(1.0, 7.1).towards(moment(2.0, 8.0), 0.25)[0, 0, 0] == 1.0


class TestCrowd:
    pytestmark = on_gpu

    @pytest.fixture(scope="class")
    @classmethod
    def crowd(cls):
        return Crowd(64, random_tracks(Room(), 5, 0, "cuda", oval_share=0.0))

    def test_shows_where_the_drones_are(self, crowd):
        crowd.begin()
        *_, last = moments = crowd.fly(5)
        sim = crowd.race.sim
        assert len(moments) == 5
        torch.testing.assert_close(
            torch.from_numpy(last.poses[:, 0, :3].copy()), sim.position.cpu()
        )
        speed = torch.from_numpy(last.poses[:, 0, 3] % 1.0) * FASTEST_MPS
        torch.testing.assert_close(speed, sim.velocity.norm(dim=-1).cpu(), atol=5e-3, rtol=0)

    def test_a_crashed_drone_lies_still_and_starts_a_new_flight(self, crowd):
        crowd.begin()
        crowd.fly(1)
        flight = crowd.flight.clone()
        crowd.race.sim.crashed[:] = True
        first, *_, last = crowd.fly(5)
        assert (last.poses[:, 2, 3] > 0).all()
        np.testing.assert_array_equal(first.poses[:, 0, :3], last.poses[:, 0, :3])
        torch.testing.assert_close(crowd.flight, flight)
        crowd.fly(round(DOWN_S / crowd.stick_dt / MOMENT))
        assert (crowd.flight > flight).all()

    def test_everyone_moves_to_the_next_track(self, crowd):
        crowd.go_to(1)
        used = int(crowd.tracks.count[crowd.track])
        assert (crowd.race.mine.count == used).all()
        wanted = crowd.tracks.middles[crowd.track].expand(64, -1, -1)
        torch.testing.assert_close(crowd.race.mine.middles, wanted)


@pytest.mark.skipif(not PIPE_PILOT.exists(), reason="needs the pipe pilot")
class TestPipeCrowd:
    pytestmark = on_gpu

    @pytest.fixture(scope="class")
    @classmethod
    def crowd(cls):
        circuits = together(built(["track1", "track2"]) + random_built(1, 0))
        return PipeCrowd(64, circuits, PipePilot.saved(ANY_PIPE_PILOT))

    @pytest.mark.parametrize("track", [1, 2, 0])
    def test_everyone_flies_the_chosen_track(self, crowd, track):
        crowd.go_to(track)
        mine, wanted = crowd.race.mine, crowd.circuits
        assert (mine.gates == wanted.gates[track]).all()
        torch.testing.assert_close(mine.pipes, wanted.pipes[track].expand_as(mine.pipes))
        *_, last = crowd.fly(100)
        assert last.race[:, PASSED].mean() > 1.0
        # They are told their place a few centimetres wrong, and that is known here.
        off = np.linalg.norm(last.state[:, OFF], axis=-1)
        assert 0.005 < np.median(off) < 0.15
        assert (last.state[~last.down, AIR] > 0).all()
        assert ((last.state[:, CHARGE] > 0) & (last.state[:, CHARGE] <= 1)).all()
        assert last.recognised(0) is None

    def test_spare_pipes_far_below_are_left_out(self, crowd):
        crowd.go_to(0)
        alone = load(["track1"])
        np.testing.assert_allclose(crowd.pipes(), alone.pipes[0], atol=1e-6)
        np.testing.assert_allclose(crowd.joints(), alone.joints[0], atol=1e-6)

    def test_the_quickest_run_is_as_quick_as_the_race_says(self, crowd):
        crowd.go_to(0)
        tally, quickest = Tally(len(crowd), len(crowd.gates())), np.inf
        for number in range(800):
            tally.add(*crowd.fly(1), number)
            quickest = np.fmin(quickest, crowd.race.run_time.cpu().numpy()).min()
        assert 7.0 < tally.quickest_s < 16.0
        assert tally.quickest_s == pytest.approx(quickest, abs=1e-3)

    def test_by_camera_they_look_at_the_track_they_are_on(self):
        pilot = replace(PipePilot.saved(PIPE_PILOT), by_camera=True)
        crowd = PipeCrowd(64, load(["track1", "track2"]), pilot)
        crowd.go_to(1)
        sight = crowd.pilot.link
        assert isinstance(sight, JointSight)
        work, joints = sight.eyes.work, crowd.circuits.joints[1]
        torch.testing.assert_close(work.joints, joints.expand_as(work.joints))
        *_, last = crowd.fly(100)
        assert last.race[:, PASSED].mean() > 1.0
        assert np.median(np.linalg.norm(last.state[:, OFF], axis=-1)) < 0.15
        believed = last.state[:, AIR_BELIEVED] - last.state[:, AIR]
        assert np.median(np.abs(believed)) < 0.1
        # Somebody has just steered by joints that it recognised.
        recognised = [last.recognised(drone) for drone in range(64)]
        assert max(len(joints) for joints in recognised if joints is not None) >= 3

    def test_the_followed_drone_has_a_picture_with_joints_in_it(self):
        crowd = PipeCrowd(4, load(["track1"]), PipePilot.saved(ANY_PIPE_PILOT))
        crowd.fly(50)
        position = crowd.race.sim.position[0].cpu().numpy()
        # Level, a metre and a half from the middle of the track and looking at it.
        away = position - crowd.joints().mean(0)
        turn = math.atan2(away[1], away[0]) / 2 + math.pi / 2
        attitude = [math.cos(turn), 0.0, 0.0, math.sin(turn)]
        flying = np.array([*position, *attitude, *[0.0] * 6], dtype=np.float32)
        picture = Camera.of(crowd, 0).take(Renderer(compiled=False), flying)
        assert picture.pixels.shape == (HEIGHT, WIDTH, 4)
        assert picture.pixels[..., :3].std() > 5
        assert len(picture.spots) == len(picture.in_view) == crowd.circuits.joints.shape[1]
        assert picture.in_view.sum() >= 3

    def test_the_window_gets_all_it_needs_from_the_other_program(self):
        airfield = pytest.importorskip(
            "air65.windows.airfield", reason="needs the live group", exc_type=ImportError
        )
        field = airfield.Airfield(partial(airfield.Grounds, 8, 0))
        place = field.go("track1", 0, Copy(updates=0, elapsed_s=0.0, act={})).result(timeout=300)
        assert (place.drones, place.title) == (8, "Track 1")
        assert place.moment_s == pytest.approx(0.02)
        first, second = field.fly(), field.fly()
        assert len(first.result()) == len(second.result()) == len(place.moments)
        film = Film(place.moments + first.result() + second.result(), 100)
        picture, took_s = field.look(3, film.flying(3, 5.5, place.moment_s)).result()
        assert picture.pixels.shape == (HEIGHT, WIDTH, 4)
        assert took_s > 0
        field.close()
