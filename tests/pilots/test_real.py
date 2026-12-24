"""Delays, wrong gate positions and drones that differ."""

import pytest
import torch

from air65.physics.params import AIR65
from air65.physics.sim import Sim
from air65.pilots.policy import HISTORY, LOOK, MOTION, Policy, look, to_sticks
from air65.pilots.real import EXACT, REAL, Conditions, GateLink, LearnedPilot, assorted
from air65.tracks.course import Room, oval, random_tracks
from air65.tracks.race import Race


def flying(n: int) -> Race:
    race = Race(Sim(AIR65, n), random_tracks(Room(), 50), floor_starts=0.0)
    race.restart(torch.ones(n, dtype=torch.bool))
    return race


@pytest.mark.parametrize(("video", "stick"), [(0, 0), (3, 2)])
def test_pictures_and_sticks_arrive_as_late_as_they_should(video, stick):
    race = flying(5)
    link = GateLink(race, HISTORY, Conditions((video, video), 0.0, (stick, stick), 0.0, 0.0))
    truths, sent = [], []
    for frame in range(12):
        truths.append(look(race, race.mine))
        told = link.see()
        old = truths[max(0, frame - video)]
        torch.testing.assert_close(told[:, :MOTION], old[:, :MOTION])
        torch.testing.assert_close(told[:, MOTION + 4 * HISTORY :], old[:, MOTION:])
        if sent:
            torch.testing.assert_close(told[:, MOTION : MOTION + 4], sent[-1])
        sent.append(0.2 * torch.randn(5, 4))
        sticks = link.send(sent[-1])
        due = sent[frame - stick] if frame >= stick else torch.zeros(5, 4)
        torch.testing.assert_close(sticks, to_sticks(due))
        race.step(sticks)


def test_a_restarted_drone_sees_nothing_from_before():
    race = flying(4)
    link = GateLink(race, HISTORY, Conditions((3, 3), 0.0, (1, 1), 0.0, 0.0))
    for _ in range(6):
        link.see()
        race.step(link.send(torch.ones(4, 4)))
    some = torch.tensor([True, False, True, False])
    race.restart(some)
    link.forget(some)
    told, now = link.see(), look(race, race.mine)
    torch.testing.assert_close(told[some][:, :MOTION], now[some][:, :MOTION])
    assert (told[some][:, MOTION : MOTION + 4 * HISTORY] == 0).all()
    assert (told[~some][:, MOTION : MOTION + 4 * HISTORY] != 0).any(-1).all()
    assert not torch.allclose(told[~some][:, :MOTION], now[~some][:, :MOTION])


def test_delays_and_gate_errors_have_the_size_they_should():
    n = 4000
    race = Race(Sim(AIR65, n), oval(Room()))
    link = GateLink(race, HISTORY, REAL)
    assert link.video_delay.unique().tolist() == [2, 3, 4]
    assert link.stick_delay.unique().tolist() == [1, 2]
    assert link.gate_off.std().item() == pytest.approx(0.03, rel=0.05)
    assert link.gate_turned.rad2deg().std().item() == pytest.approx(3.0, rel=0.05)
    before = link.gate_off.clone()
    link.see()
    link.send(torch.zeros(n, 4))
    assert (link.gate_off == before).all()  # the same all through a flight


def test_assorted_drones_differ_within_their_ranges():
    drone = assorted(AIR65, 5000, seed=1)
    thrust = torch.as_tensor(drone.quad.max_thrust_n) / AIR65.quad.max_thrust_n
    assert 0.85 <= thrust.min() < 0.86 and 1.14 < thrust.max() <= 1.15
    lag = torch.as_tensor(drone.quad.motor_tau_s) / AIR65.quad.motor_tau_s
    assert abs(torch.corrcoef(torch.stack((thrust, lag)))[0, 1]) < 0.05
    assert drone.quad.arm_length_m == AIR65.quad.arm_length_m
    Sim(drone, 5000).step(torch.full((5000, 4), 0.3))


def test_policies_are_saved_and_loaded_whole(tmp_path):
    for history, truth in ((1, False), (HISTORY, True)):
        policy = Policy(history, truth)
        torch.save(policy.state_dict(), tmp_path / "p.pt")
        again = Policy.load(tmp_path / "p.pt")
        assert again.history == history and again.inputs == LOOK + 4 * history
        x = torch.randn(3, again.inputs)
        torch.testing.assert_close(policy.act(x), again.act(x))


def test_the_learned_pilot_remembers_and_forgets():
    pilot = LearnedPilot(flying(2), Policy(), EXACT, link=GateLink)
    pilot.sticks()
    assert (pilot.link.actions[:, 0] != 0).any(-1).all()
    pilot.forget(torch.tensor([True, False]))
    assert (pilot.link.actions[0] == 0).all() and (pilot.link.actions[1, 0] != 0).any()
