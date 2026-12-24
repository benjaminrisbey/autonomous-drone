"""FastSim must fly as Sim does, through resets, crashes and drones that differ."""

from dataclasses import replace

import pytest
import torch

from air65.physics.fast import FastSim
from air65.physics.params import AIR65
from air65.physics.sim import STATE, Sim

# One worker runs all the GPU tests: at the same time, they can run out of the driver's memory.
pytestmark = [
    pytest.mark.skipif(not torch.cuda.is_available(), reason="needs an NVIDIA GPU"),
    pytest.mark.xdist_group("gpu"),
]


def test_flies_as_the_plain_simulator_does():
    # One after another in one process, because later ones reuse the first one's compiled code.
    check(256, substeps=10, gain=1.0)
    check(300, substeps=5, gain=1.0)
    check(4096, substeps=10, gain=0.8)


def check(n: int, substeps: int, gain: float) -> None:
    torch.manual_seed(n)
    mass = AIR65.quad.mass_kg * (0.9 + 0.2 * torch.rand(n))
    drone = replace(
        AIR65,
        quad=replace(AIR65.quad, mass_kg=mass),
        controller=AIR65.controller.scaled(gain),
    )
    # Some wait on the ground, some fall a short way onto it, the rest have room to fly.
    start = torch.zeros(n, 3, device="cuda")
    start[n // 4 : n // 2, 2] = -0.5
    start[n // 2 :, 2] = -50.0
    plan = torch.rand(10, n, 4, device="cuda")
    plan[..., :3] = plan[..., :3] * 2 - 1
    plan[..., 3] *= 0.6

    plain = Sim(drone, n, substeps=substeps, device="cuda")
    fast = FastSim(drone, n, substeps=substeps)
    for sim in (plain, fast):
        sim.reset(position=start)

    def compare():
        for name in STATE:
            a, b = getattr(plain, name), getattr(fast, name)
            if a.dtype == torch.bool:
                assert (a != b).sum() == 0, name
            else:
                torch.testing.assert_close(b, a, rtol=1e-3, atol=2e-3, msg=lambda m, k=name: k + m)

    for sim in (plain, fast):
        sim.step(plan[0])
    compare()  # setting up must not move the drones
    for i in range(1, 100):
        if i == 50:
            assert plain.crashed.any() and not plain.crashed.all()
            for sim in (plain, fast):
                sim.reset(torch.arange(n, device="cuda") % 3 == 0, position=start)
        for sim in (plain, fast):
            sim.step(plan[i // 10])
    compare()
    assert plain.velocity.norm(dim=-1).max() > 3


def test_refuses_to_run_without_a_gpu():
    with pytest.raises(ValueError, match="needs an NVIDIA GPU"):
        FastSim(AIR65, 1, device="cpu")
