"""The copies kept of a policy as it learns, and the crowd that flies them for the live view."""

import numpy as np
import pytest
import torch

from air65.course import Room, random_tracks
from air65.crowd import DOWN_S, FASTEST_MPS, MOMENT, Crowd, Moment
from air65.history import Copy, History
from air65.policy import Policy

on_gpu = [
    pytest.mark.skipif(not torch.cuda.is_available(), reason="needs an NVIDIA GPU"),
    pytest.mark.xdist_group("gpu"),
]


def test_history_is_saved_and_loaded_whole(tmp_path):
    history, policy = History(drones=16384, frames=32), Policy()
    history.keep(policy, 0, 0.0)
    before = {name: value.clone() for name, value in policy.act.state_dict().items()}
    with torch.no_grad():
        policy.act[0].weight += 1.0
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
    return Moment(poses, 0.0, 0.0)


def test_flying_time_in_words():
    live = pytest.importorskip("air65.live", reason="needs the live group", exc_type=ImportError)
    assert live.duration(0.0) == ("0", "seconds")
    assert live.duration(88.0) == ("88", "seconds")
    assert live.duration(480.0) == ("8", "minutes")
    assert live.duration(31.6 * 86400) == ("32", "days")
    assert live.duration(360 * 86400) == ("1", "year")


def test_gates_are_drawn_as_two_squares_across_the_way_through():
    glow = pytest.importorskip("air65.glow", reason="needs the live group", exc_type=ImportError)
    lines = glow.gate_lines([((1.0, 2.0, -1.5), 0.0)], 0.4, 0.6)  # flown through northwards
    assert lines.shape == (8, 2, 4)
    np.testing.assert_allclose(lines[..., 0], 1.0)
    lengths = np.linalg.norm(lines[:, 0, :3] - lines[:, 1, :3], axis=-1)
    np.testing.assert_allclose(sorted(lengths), [0.4] * 4 + [0.6] * 4, atol=1e-6)
    np.testing.assert_allclose(lines[..., :3].mean((0, 1)), [1.0, 2.0, -1.5], atol=1e-6)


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
        crowd.change_track()
        used = int(crowd.tracks.count[crowd.track])
        assert (crowd.race.mine.count == used).all()
        wanted = crowd.tracks.middles[crowd.track].expand(64, -1, -1)
        torch.testing.assert_close(crowd.race.mine.middles, wanted)


def test_a_new_start_is_a_new_flight_in_the_solo_window():
    solo = pytest.importorskip("air65.solo", reason="needs the live group", exc_type=ImportError)

    def picture(time_s: float, phase: int) -> dict:
        state = dict.fromkeys(solo.STATE, 0.0) | {"time": time_s, "phase": phase, "speed": 3.2}
        state["last"] = None  # before the first lap
        return {"poses": [[1.0, 2.0, -1.0, 1.0, 0.0, 0.0, 0.0]], "state": [list(state.values())]}

    poses = solo.Poses()
    race = solo.PHASES.index("race")
    flying = poses.moment(picture(1.0, race), 0.02).poses[0]
    down = [poses.moment(picture(1.02, solo.CRASHED), 0.02).poses[0] for _ in range(2)]
    again = poses.moment(picture(0.02, race), 0.02).poses[0]
    np.testing.assert_allclose(flying[0], [1.0, 2.0, -1.0, 3.2 / FASTEST_MPS])
    assert [p[2, 3] for p in (flying, *down, again)] == pytest.approx([0.0, 0.02, 0.04, 0.0])
    assert [int(p[0, 3]) for p in (flying, *down, again)] == [0, 0, 0, 1]
