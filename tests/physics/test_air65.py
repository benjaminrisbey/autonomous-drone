"""Does the simulated Air65 behave like one? Published figures where there are any, else physics."""

import math
from dataclasses import replace

import pytest
import torch

from air65.physics.params import AIR65, GRAVITY, TUNES
from air65.physics.sim import Sim, cell_voltage

HIGH = torch.tensor([[0.0, 0.0, -50.0]])
DRAG = ("drag_area_x", "drag_area_y", "drag_area_z", "rotor_drag_ns_per_m")


def sticks(n=1, roll=0.0, pitch=0.0, yaw=0.0, throttle=0.0):
    return torch.tensor([[roll, pitch, yaw, throttle]], dtype=torch.float64).repeat(n, 1)


def flying(n=1, drone=AIR65, **kwargs) -> Sim:
    sim = Sim(drone, n, dtype=torch.float64, **kwargs)
    sim.reset(position=HIGH)
    return sim


def hover_throttle(charge: float) -> float:
    """The throttle that settles at no climb, from 81 drones each trying a different one."""
    tries = torch.linspace(0.2, 0.6, 81, dtype=torch.float64)
    sim = flying(len(tries))
    sim.reset(position=HIGH, charge=charge)
    command = torch.zeros(len(tries), 4, dtype=torch.float64)
    command[:, 3] = tries
    for _ in range(100):
        sim.step(command)
    before = sim.velocity[:, 2].clone()
    for _ in range(20):
        sim.step(command)
    climbing = sim.velocity[:, 2] < before  # down is +
    return tries[climbing.int().argmax()].item()


def test_hovers_at_the_published_throttle():
    throttle = hover_throttle(0.8)
    print(f"\nhover throttle {throttle:.3f}")
    assert 0.28 <= throttle <= 0.37  # 30 to 35 % in Oscar Liang's review


def test_hover_needs_more_throttle_as_the_battery_empties():
    assert hover_throttle(0.15) > hover_throttle(1.0) + 0.01


def test_battery_lasts_as_long_as_in_the_review():
    # Oscar Liang flew a 300 mAh battery for 4 to 4.5 minutes at 50 to 60 % throttle.
    sim = flying()
    sim.reset(position=HIGH, charge=0.55)
    for _ in range(300):
        sim.step(sticks(throttle=0.55))
    minutes = 3.0 / (0.55 - sim.charge[0].item()) / 60
    print(f"\n55 % throttle: {minutes:.1f} min a battery, {sim.current[0]:.1f} A")
    assert 3.0 <= minutes <= 5.5


@pytest.mark.parametrize("axis", [0, 1, 2])
def test_turns_the_way_the_stick_asks_without_ringing(axis):
    sim = flying()
    for _ in range(50):
        sim.step(sticks(throttle=0.33))
    command = [0.0, 0.0, 0.0]
    command[axis] = 0.5
    want = sim.controller.rates_for(
        torch.tensor([command], dtype=torch.float64) * sim.controller.demand_sign
    )[0, axis].item()
    rates = []
    for _ in range(40):
        sim.step(sticks(throttle=0.33, **dict(zip(("roll", "pitch", "yaw"), command, strict=True))))
        rates.append(math.degrees(sim.rate[0, axis].item()) / want)
    late = rates[25:]
    print(
        f"\naxis {axis}: peak {max(rates):.2f} of the ask, settles {min(late):.2f}-{max(late):.2f}"
    )
    assert (want < 0) == (axis == 1)  # pitch stick forward: nose down
    assert max(rates) < 1.35
    assert min(late) > 0.8 and max(late) < 1.2


def test_falls_at_one_g_with_the_motors_off():
    sim = flying()
    dt = sim.dt
    for _ in range(200):
        sim.step_physics(torch.zeros(1, 4, dtype=torch.float64))
    assert sim.velocity[0, 2].item() == pytest.approx(GRAVITY * 200 * dt, rel=0.02)


def test_a_drone_given_more_drag_flies_like_one_made_with_it():
    more = {name: 2 * getattr(AIR65.quad, name) for name in DRAG}
    given, made = flying(), flying(drone=replace(AIR65, quad=replace(AIR65.quad, **more)))
    for share in (5.0, 2.0):  # both of the drag it was made with, so the first is forgotten
        given.set_drag(torch.full((1,), share, dtype=torch.float64))
    for sim in (given, made):
        sim.reset(position=HIGH, velocity=torch.tensor([[8.0, 3.0, -1.0]]))
        for _ in range(50):
            sim.step(sticks(throttle=0.35))
    torch.testing.assert_close(given.velocity, made.velocity)
    assert given.velocity[0, 0] < 7


def test_waits_on_the_ground_then_takes_off_then_crashes_on_landing_hard():
    sim = Sim(AIR65, 1, dtype=torch.float64)
    for _ in range(50):
        sim.step(sticks(throttle=0.1))
    assert sim.on_ground[0] and not sim.crashed[0]
    assert sim.position[0].abs().max() < 1e-9
    for _ in range(50):
        sim.step(sticks(throttle=0.6))
    assert not sim.on_ground[0] and sim.position[0, 2] < -0.3
    for _ in range(200):
        sim.step(sticks(throttle=0.0))
    assert sim.crashed[0]


def test_a_batch_flies_as_its_members_do_alone_and_resets_one_at_a_time():
    torch.manual_seed(0)
    n = 16
    mass = 0.025 * (1 + 0.2 * (torch.rand(n, dtype=torch.float64) - 0.5))
    plan = torch.rand(50, n, 4, dtype=torch.float64)
    plan[..., :3] = plan[..., :3] * 2 - 1
    together = flying(n, replace(AIR65, quad=replace(AIR65.quad, mass_kg=mass)))
    for row in plan:
        together.step(row)
    for i in (0, 7, 15):
        alone = flying(1, replace(AIR65, quad=replace(AIR65.quad, mass_kg=mass[i].item())))
        for row in plan:
            alone.step(row[i : i + 1])
        torch.testing.assert_close(alone.position[0], together.position[i])
        torch.testing.assert_close(alone.attitude[0], together.attitude[i])

    others = together.position.clone()
    mask = torch.arange(n) == 7
    together.reset(mask, position=HIGH)
    assert together.position[7, 2] == -50 and together.velocity[7].abs().max() == 0
    assert together.controller.integral[7].abs().max() == 0
    torch.testing.assert_close(together.position[~mask], others[~mask])


def test_single_precision_is_close_enough():
    torch.manual_seed(0)
    plan = torch.rand(300, 1, 4, dtype=torch.float64)
    plan[..., :3] = plan[..., :3] - 0.5
    exact, single = flying(), Sim(AIR65, 1, dtype=torch.float32)
    single.reset(position=HIGH)
    for row in plan:
        exact.step(row)
        single.step(row.float())
    assert (exact.position - single.position).norm() < 0.01


def test_cell_voltage_falls_with_charge():
    v = cell_voltage(torch.linspace(0, 1, 50, dtype=torch.float64))
    assert (v.diff() > 0).all()
    assert v[0].item() == pytest.approx(3.30) and v[-1].item() == pytest.approx(4.35)


def test_the_compiled_simulator_flies_the_same():
    plain, quick = Sim(AIR65, 2), Sim(AIR65, 2)
    random = torch.Generator().manual_seed(1)
    if not quick.compile():
        pytest.skip("needs a C++ compiler")
    with torch.no_grad():
        for frame in range(200):
            sticks = torch.rand(2, 4, generator=random) * torch.tensor([0.6, 0.6, 0.6, 0.4])
            sticks = sticks + torch.tensor([-0.3, -0.3, -0.3, 0.3])
            for sim in (plain, quick):
                if frame == 100:  # as the filter does
                    sim.set_mass(sim.quad.mass_kg * 1.2)
                    sim.set_drag(torch.full((sim.n,), 1.5, device=sim.device))
                    sim.crashed = torch.zeros_like(sim.crashed)
                if frame == 150:
                    sim.reset(torch.tensor([True, False]))
                sim.step(sticks)
    for name in ("position", "velocity", "attitude", "rate", "voltage"):
        assert torch.allclose(getattr(plain, name), getattr(quick, name), atol=2e-3), name


@pytest.mark.parametrize("tune", TUNES)
@pytest.mark.parametrize("axis", range(3))
def test_turns_as_fast_as_full_stick_asks(tune, axis):
    """Within a quarter of a second, nearly, whichever settings its flight controller has."""
    sim = flying(drone=replace(AIR65, controller=TUNES[tune]))
    command = sticks(throttle=0.45)
    command[:, axis] = 1.0
    for _ in range(25):
        sim.step(command)
    assert math.degrees(sim.rate[0, axis].abs().item()) == pytest.approx(670, rel=0.1)


def test_a_weak_motor_tips_the_drone_and_equal_ones_change_nothing():
    motors = None, (1.0, 1.0, 1.0, 1.0), (0.8, 1.0, 1.0, 1.0)
    plain, equal, weak = (Sim(replace(AIR65, motors=shares), 1) for shares in motors)
    for sim in (plain, equal, weak):
        sim.reset(position=torch.tensor([[0.0, 0.0, -2.0]]))
        for _ in range(100):  # straight at the motors: no controller makes up for it
            sim.step_physics(torch.full((1, 4), 0.4))
    assert torch.equal(plain.attitude, equal.attitude)
    assert torch.equal(plain.position, equal.position)
    assert plain.rate.norm() < 1e-4
    assert weak.rate.norm() > 0.1
