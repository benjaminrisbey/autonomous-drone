"""Working out where a drone will be when its next sticks take effect."""

from dataclasses import replace
from itertools import pairwise

import pytest
import torch

from air65.navigation.ahead import Ahead, between
from air65.navigation.estimator import Filter
from air65.navigation.eyes import READOUT_S
from air65.navigation.joint_sight import JointSight
from air65.navigation.sight import JOINT_OFF_M
from air65.paths import SAVED
from air65.physics.params import AIR65
from air65.physics.sim import Sim
from air65.pilots.circuit_link import CircuitLink
from air65.pilots.policy import Policy, Wants, to_sticks
from air65.pilots.real import REAL
from air65.tracks.circuit import load
from air65.tracks.circuit_race import CircuitRace
from air65.training.saving import save_weights
from air65.vision.camera import Lens

PIPES = SAVED / "pipes.pt"
FRAMES = 9


def in_the_air(n: int, device: str = "cpu") -> tuple[Filter, torch.Tensor, torch.Tensor]:
    """A filter of drones that hover, their place, and what they have been sent, newest first."""
    f = Filter(n, device, Lens(), READOUT_S, map_m=JOINT_OFF_M)
    start = torch.tensor([0.0, 0.0, -2.0], device=device).expand(n, 3)
    level = torch.tensor([1.0, 0.0, 0.0, 0.0], device=device).expand(n, 4)
    everyone = torch.ones(n, dtype=torch.bool, device=device)
    f.reset(everyone, start, torch.zeros_like(start), level, torch.ones(n, device=device))
    random = torch.Generator().manual_seed(0)
    steps = 0.3 * torch.randn(n, FRAMES + 5, 4, generator=random)
    return f, start, steps.cumsum(1).clamp(-1, 1).to(device)


def stay(_start: torch.Tensor, _end: torch.Tensor, gate: torch.Tensor) -> torch.Tensor:
    return gate


@pytest.mark.parametrize(("substeps", "within_m"), [(10, 1e-5), (5, 0.01)])
def test_flies_each_drone_as_far_as_its_own_delay(substeps, within_m):
    delays = torch.tensor([0, 1, 4, 7, 9])
    f, start, sent = in_the_air(len(delays))
    ahead = Ahead(f, FRAMES, substeps)
    ahead.fly(sent, delays.float(), -torch.ones(5), torch.zeros(5, dtype=torch.long), stay)
    for i, delay in enumerate(delays.tolist()):
        alone = Sim(AIR65, 5)
        alone.reset(position=start, attitude=f.attitude)
        for frame in range(delay):
            alone.step(to_sticks(sent[:, delay - 1 - frame]))
        assert (ahead.position[i] - alone.position[i]).norm() < within_m
        assert (ahead.velocity[i] - alone.velocity[i]).norm() < 20 * within_m
    assert (f.position == start).all()  # the filter itself hasn't moved


def test_stays_put_for_as_long_as_nothing_sent_has_arrived():
    f, start, sent = in_the_air(3)
    ahead = Ahead(f, FRAMES)
    at, gate = torch.full((3,), 6.0), torch.zeros(3, dtype=torch.long)
    ahead.fly(sent, at, torch.tensor([-1.0, 4.0, 6.0]), gate, stay)
    moved = (ahead.position - start).norm(dim=-1)
    assert moved[0] > moved[1] > 0 == moved[2]


def test_a_delay_between_two_frames_mixes_their_actions():
    sent = torch.tensor([1.0, 2.0, 4.0])[:, None, None].expand(3, 3, 4)
    mixed = between(*sent, torch.tensor([0.0, 0.4, -0.4]))
    torch.testing.assert_close(mixed[:, 0], torch.tensor([2.0, 2.8, 1.6]))


def test_counts_the_gates_it_will_have_flown_through():
    f, start, sent = in_the_air(2)
    ahead, moves = Ahead(f, FRAMES), []

    def after(begin: torch.Tensor, end: torch.Tensor, gate: torch.Tensor) -> torch.Tensor:
        moves.append((begin.clone(), end.clone()))
        return gate + 1

    ahead.fly(sent, torch.full((2,), 9.0), -torch.ones(2), torch.tensor([3, 5]), after)
    assert ahead.next_gate.tolist() == [6, 8]
    torch.testing.assert_close(moves[0][0], start)
    torch.testing.assert_close(moves[-1][1], ahead.position)
    for (_, end), (begin, _) in pairwise(moves):
        torch.testing.assert_close(end, begin)


@pytest.mark.xdist_group("gpu")
@pytest.mark.skipif(not torch.cuda.is_available(), reason="needs an NVIDIA GPU")
def test_the_gpu_works_out_the_same_again_and_again():
    n = 64
    at = torch.linspace(0, FRAMES, n)
    places = {}
    for device in ("cpu", "cuda"):
        f, _, sent = in_the_air(n, device)
        ahead, gate = Ahead(f, FRAMES), torch.zeros(n, dtype=torch.long, device=device)
        for _ in range(3):
            ahead.fly(sent, at.to(device), -torch.ones(n, device=device), gate, stay)
        places[device] = ahead.position.cpu()
    torch.testing.assert_close(places["cpu"], places["cuda"], atol=1e-3, rtol=0)


def test_by_camera_it_foresees_where_the_drone_will_be():
    """The policy flies on the truth, and the filter only watches."""
    n = 24
    torch.manual_seed(0)
    late = replace(REAL, video_frames=(5, 7), stick_frames=(1, 3), measured_to=0.0)
    race = CircuitRace(Sim(AIR65, n), load(["track1"]))
    race.restart(torch.ones(n, dtype=torch.bool))
    policy = Policy.load(PIPES)
    wants = replace(policy.wants, looks_ahead=True)
    sight = JointSight(race, wants, late, 5)
    truth = CircuitLink(race, wants, REAL)
    alive, past, told = torch.ones(n, dtype=torch.bool), [], []
    ahead = sight.ahead
    assert ahead is not None
    for _ in range(80):
        past.append(race.sim.position.clone())
        sight.see()
        told.append((sight.filter.position.clone(), ahead.position.clone()))
        action = policy.act(truth.see())
        truth.send(action)
        alive = alive & ~race.step(sight.send(action)).done
    assert alive.sum() >= 12
    now, far = 70, torch.arange(n)
    # An action sent now is flown `stick_delay` frames from now, from where the drone is then.
    then = torch.stack(past)[now + sight.link.stick_delay, far]
    believed, foreseen = ((x - then).norm(dim=-1)[alive].median() for x in told[now])
    assert foreseen < 0.1 and foreseen < believed / 2


def test_told_where_it_is_there_is_no_delay_to_look_past():
    race = CircuitRace(Sim(AIR65, 4), load(["track1"]))
    link = CircuitLink(race, Wants(looks_ahead=True), REAL)
    assert link.conditions.video_frames == link.conditions.stick_frames == (0, 0)
    assert link.conditions.gate_off_m == REAL.gate_off_m


def test_the_saved_policy_says_whether_it_looks_ahead(tmp_path):
    policy = Policy()
    assert not policy.looks_ahead
    policy.looks_ahead |= True
    save_weights(policy, tmp_path / "p.pt")
    assert Policy.load(tmp_path / "p.pt").looks_ahead
    assert Policy.load(tmp_path / "p.pt").remembering(12).looks_ahead
    assert not Policy.load(PIPES).looks_ahead  # saved before there was a choice
