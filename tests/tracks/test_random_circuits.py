"""Made-up circuits."""

import torch

from air65.physics.params import AIR65
from air65.physics.sim import Sim
from air65.tracks.circuit_race import CircuitRace, Starts, apart
from air65.tracks.random_circuits import CLEAR_M, random_circuits


def test_the_same_seed_gives_the_same_circuits_and_another_gives_others():
    a, b, c = (random_circuits(5, seed) for seed in (1, 1, 2))
    assert torch.equal(a.guide, b.guide) and not torch.equal(a.guide, c.guide)


def test_the_guide_goes_through_every_gate_in_turn_and_hits_nothing():
    """Carried along the guide, a drone has to get a clean lap."""
    circuits = random_circuits(40, 3)
    guide = circuits.guide
    pipes = circuits.pipes
    gap = apart(
        guide[:, :, None], guide.roll(-1, 1)[:, :, None], pipes[:, None, :, 0], pipes[:, None, :, 1]
    )
    assert gap.min() > CLEAR_M - 0.02
    race = CircuitRace(Sim(AIR65, 40), circuits, starts=Starts(1.0))
    everyone = torch.ones(40, dtype=torch.bool)
    race.restart(everyone)
    race.sim.on_ground[:] = False
    for i in range(guide.shape[1] + 40):
        before = race.sim.position.clone()
        race.sim.position = guide[:, i % guide.shape[1]].clone()
        if i:
            out = race.judge(before)
            assert not out.crashed.any()
    assert (race.laps == 1).all()
    assert (race.gates_passed >= circuits.gates).all()


def test_some_have_a_box_to_dive_into():
    circuits = random_circuits(40, 3)
    down = circuits.front[..., 2] > 0.9
    assert 0.1 < down.any(1).float().mean() < 0.8
