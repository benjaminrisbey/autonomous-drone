"""The scripted pilot flies the oval through the gates."""

import math

import pytest
import torch

from air65.course import Oval
from air65.params import AIR65
from air65.pilot import ScriptedPilot
from air65.sim import Sim


def gate_passes(course: Oval, before: torch.Tensor, after: torch.Tensor):
    """(gate, how far from its middle) for each gate's plane crossed forwards nearby."""
    for i, gate in enumerate(course.gates()):
        middle = torch.tensor(gate["position"], dtype=before.dtype)
        ahead = torch.tensor([math.cos(gate["heading"]), math.sin(gate["heading"]), 0.0]).to(before)
        d0, d1 = (before - middle) @ ahead, (after - middle) @ ahead
        if d0 < 0 <= d1:
            miss = (before + (after - before) * (-d0 / (d1 - d0)) - middle).norm().item()
            if miss < 1.0:
                yield i, miss


@pytest.mark.parametrize("speed", [2.0, 3.5, 5.0])
def test_flies_three_laps_through_the_gates(speed):
    course = Oval()
    sim = Sim(AIR65, 1, dtype=torch.float64)
    pilot = ScriptedPilot(sim, course, torch.zeros(1), speed)
    pilot.restart(torch.ones(1, dtype=torch.bool))
    passes = []
    for _ in range(3000):
        before = sim.position[0].clone()
        sim.step(pilot.sticks())
        passes += gate_passes(course, before, sim.position[0])
        if len(passes) == 12:
            break
    print(f"\n{speed} m/s: worst {max(m for _, m in passes) * 100:.1f} cm off the middle")
    assert not sim.crashed[0]
    assert [i for i, _ in passes] == [0, 1, 2, 3] * 3
    # The opening is 20 cm from middle to edge and the drone about 5 cm from middle to edge.
    assert max(m for _, m in passes) < 0.13
