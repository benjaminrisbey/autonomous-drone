"""Delays, and drones that differ."""

from dataclasses import replace

import pytest
import torch

from air65.physics.params import AIR65
from air65.physics.sim import Sim
from air65.pilots.circuit_link import CircuitLink, circuit_look
from air65.pilots.inputs import CIRCUIT_LOOK, ITSELF, MOTION
from air65.pilots.policy import HISTORY, Policy, Wants, to_sticks
from air65.pilots.real import EXACT, REAL, Conditions, LearnedPilot, assorted, fleet
from air65.tracks.circuit import load
from air65.tracks.circuit_race import CircuitRace, Starts


def flying(n: int) -> CircuitRace:
    race = CircuitRace(Sim(AIR65, n), load(["track1"]), starts=Starts(standing=0.0))
    race.restart(torch.ones(n, dtype=torch.bool))
    return race


def truth(race: CircuitRace) -> torch.Tensor:
    sim = race.sim
    return circuit_look(race.mine, sim, race.next_gate, sim.position, sim.velocity)


@pytest.mark.parametrize(("video", "stick"), [(0, 0), (3, 2)])
def test_pictures_and_sticks_arrive_as_late_as_they_should(video, stick):
    race = flying(5)
    link = CircuitLink(race, Wants(), Conditions((video, video), 0.0, (stick, stick), 0.0, 0.0))
    truths, sent = [], []
    for frame in range(12):
        truths.append(truth(race))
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


def test_a_policy_that_looks_ahead_is_told_of_now():
    race = flying(64)
    link = CircuitLink(race, Wants(HISTORY, looks_ahead=True), replace(REAL, gate_off_m=0.0))
    for _ in range(5):
        told, now = link.see(), truth(race)
        torch.testing.assert_close(told[:, :MOTION], now[:, :MOTION])
        torch.testing.assert_close(told[:, MOTION + 4 * HISTORY :], now[:, MOTION:])
        race.step(link.send(torch.zeros(64, 4)))


def test_a_restarted_drone_sees_nothing_from_before():
    race = flying(4)
    link = CircuitLink(race, Wants(), Conditions((3, 3), 0.0, (1, 1), 0.0, 0.0))
    for _ in range(6):
        link.see()
        race.step(link.send(torch.ones(4, 4)))
    some = torch.tensor([True, False, True, False])
    race.restart(some)
    link.forget(some)
    told, now = link.see(), truth(race)
    torch.testing.assert_close(told[some][:, :MOTION], now[some][:, :MOTION])
    assert (told[some][:, MOTION : MOTION + 4 * HISTORY] == 0).all()
    assert (told[~some][:, MOTION : MOTION + 4 * HISTORY] != 0).any(-1).all()
    assert not torch.allclose(told[~some][:, :MOTION], now[~some][:, :MOTION])


def test_delays_have_the_size_they_should():
    link = CircuitLink(flying(4000), Wants(), REAL)
    assert link.video_delay.unique().tolist() == [2, 3, 4]
    assert link.stick_delay.unique().tolist() == [1, 2]
    before = link.off.clone()
    link.see()
    link.send(torch.zeros(4000, 4))
    assert (link.off == before).all()  # the same all through a flight


def test_assorted_drones_differ_within_their_ranges():
    drone = assorted(AIR65, 5000, seed=1)
    thrust = torch.as_tensor(drone.quad.max_thrust_n) / AIR65.quad.max_thrust_n
    assert 0.85 <= thrust.min() < 0.86 and 1.14 < thrust.max() <= 1.15
    lag = torch.as_tensor(drone.quad.motor_tau_s) / AIR65.quad.motor_tau_s
    assert abs(torch.corrcoef(torch.stack((thrust, lag)))[0, 1]) < 0.05
    assert drone.quad.arm_length_m == AIR65.quad.arm_length_m
    Sim(drone, 5000).step(torch.full((5000, 4), 0.3))


def test_one_motor_of_each_drone_can_be_weak():
    n, rough = 5000, replace(REAL, weak_motor=0.15)
    drones = fleet(AIR65, n, rough, seed=1)
    assert drones.motors is not None
    shares = torch.stack([torch.as_tensor(motor) for motor in drones.motors], -1)
    assert ((shares < 1).sum(-1) == 1).all()  # never two
    weakest, which = shares.min(-1)
    assert 0.85 <= weakest.min() < 0.86 and weakest.max() > 0.99
    assert which.bincount().min() > 0.2 * n
    # In all else they are the same drones as without.
    plain = fleet(AIR65, n, REAL, seed=1)
    assert plain.motors is None
    assert torch.equal(torch.as_tensor(plain.quad.mass_kg), torch.as_tensor(drones.quad.mass_kg))


def test_policies_are_saved_and_loaded_whole(tmp_path):
    for history, truth in ((1, False), (HISTORY, True)):
        policy = Policy(history, truth)
        torch.save(policy.state_dict(), tmp_path / "p.pt")
        again = Policy.load(tmp_path / "p.pt")
        assert again.history == history and again.inputs == CIRCUIT_LOOK + 4 * history
        x = torch.randn(3, again.inputs)
        torch.testing.assert_close(policy.act(x), again.act(x))


def test_a_policy_that_learns_to_know_its_drone_flies_the_same_at_first(tmp_path):
    policy = Policy(HISTORY)
    policy.looks_ahead |= True
    torch.save(policy.knowing_itself().state_dict(), tmp_path / "p.pt")
    knowing = Policy.load(tmp_path / "p.pt")
    assert knowing.wants == Wants(HISTORY, looks_ahead=True, knows_itself=True)
    assert knowing.knowing_itself() is knowing
    told, itself, truth = (torch.randn(5, k) for k in (policy.inputs, ITSELF, CIRCUIT_LOOK))
    torch.testing.assert_close(knowing.act(torch.cat((told, itself), 1)), policy.act(told))
    judged = knowing.judge(torch.cat((told, itself, truth), 1))
    torch.testing.assert_close(judged, policy.judge(torch.cat((told, truth), 1)))

    longer = knowing.remembering(HISTORY + 4)
    assert longer.wants == Wants(HISTORY + 4, looks_ahead=True, knows_itself=True)
    end = MOTION + 4 * HISTORY  # where the older actions go in
    more = torch.cat((told[:, :end], torch.randn(5, 16), told[:, end:], itself), 1)
    torch.testing.assert_close(longer.act(more), policy.act(told))


def test_only_a_filter_can_tell_a_policy_about_its_drone():
    with pytest.raises(ValueError, match="only flies by camera"):
        LearnedPilot(flying(2), Policy(knows_itself=True), link=CircuitLink)


def test_the_learned_pilot_remembers_and_forgets():
    pilot = LearnedPilot(flying(2), Policy(), EXACT, link=CircuitLink)
    pilot.sticks()
    assert (pilot.link.actions[:, 0] != 0).any(-1).all()
    pilot.forget(torch.tensor([True, False]))
    assert (pilot.link.actions[0] == 0).all() and (pilot.link.actions[1, 0] != 0).any()
