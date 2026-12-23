"""Made-up circuits."""

import pytest
import torch

from air65.physics.params import AIR65
from air65.physics.sim import Sim
from air65.tracks.circuit import PIPE_M
from air65.tracks.circuit_race import CircuitRace, Starts, apart
from air65.tracks.random_circuits import CLEAR_M, HARD, PLAIN, random_circuits


def test_the_same_seed_gives_the_same_circuits_and_another_gives_others():
    a, b, c = (random_circuits(5, seed) for seed in (1, 1, 2))
    assert torch.equal(a.guide, b.guide) and not torch.equal(a.guide, c.guide)
    assert not torch.equal(random_circuits(5, 1, HARD).guide, a.guide)


@pytest.mark.parametrize("kind", [PLAIN, HARD])
def test_the_guide_goes_through_every_gate_in_turn_and_hits_nothing(kind):
    """Carried along the guide, a drone has to get a clean lap."""
    circuits = random_circuits(40, 3, kind)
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
    for i in range(guide.shape[1] + 100):  # the first gate again, which can be a way in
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


def there_and_back(circuits, step) -> torch.Tensor:
    """Which circuits (c,) have a gate that is flown the other way than the one before, with their
    middles this far apart, in pipes north, east and down."""
    move = (circuits.middle[:, 1:] - circuits.middle[:, :-1]).abs() / PIPE_M
    turned = (circuits.front[:, 1:] * circuits.front[:, :-1]).sum(-1) < -0.9
    near = (move.sort(-1).values - torch.tensor(step).sort().values).abs().amax(-1) < 0.01
    up = move[..., 2] > 0.5
    return ((up if step[2] else ~up) & near & turned).any(1)


def test_hard_ones_have_gates_on_top_of_each_other_and_side_by_side_and_posts():
    plain, hard = random_circuits(40, 3), random_circuits(40, 3, HARD)
    for step in ((0.0, 0.0, 1.0), (1.0, 0.0, 0.0)):
        assert there_and_back(hard, step).float().mean() > 0.3
        assert not there_and_back(plain, step).any()
    tall = 2 * hard.upright.norm(dim=-1) / PIPE_M > 1.9  # beside a post two pipes high
    assert tall.any(1).float().mean() > 0.3
    assert hard.gates.float().mean() > plain.gates.float().mean() + 2
