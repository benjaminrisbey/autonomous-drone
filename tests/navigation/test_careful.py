"""The pilot for first flights: what it knows, how it plans, and whether it gets there."""

import math
from dataclasses import replace

import pytest
import torch

from air65.flight.rehearsal import Plan, rehearse
from air65.hardware.setup import Setup
from air65.navigation.careful import PASS_M, Careful, Line
from air65.navigation.estimator import Filter
from air65.navigation.eyes import READOUT_S
from air65.navigation.foresee import foresee
from air65.navigation.standing import find_place
from air65.physics import quat
from air65.physics.params import AIR65
from air65.physics.sim import Sim
from air65.pilots.policy import to_action
from air65.pilots.real import REAL
from air65.tracks.circuit import load, names, nearest_on
from air65.tracks.course import Room, placed
from air65.tracks.ground import stand
from air65.vision.camera import Lens
from air65.vision.detector import Found
from shared import EXAMPLE_SETUP, SMALL_ROOM, TWO_GATES

# What the real one is expected to have.
LATE = replace(REAL, video_frames=(5, 7), stick_frames=(1, 3), camera_deg=35)


@pytest.mark.parametrize("name", names())
def test_the_slow_line_goes_through_every_gate_with_room_to_spare(name):
    course = load([name])
    line = Line.through(course, Lens())
    points, pipes = line.points[0], course.pipes[0]
    near, _ = nearest_on(points[:, None], pipes[None, :, 0], pipes[None, :, 1])
    assert (near - points[:, None]).norm(dim=-1).min() > PASS_M - 0.01
    count, passed = int(course.gates), 0
    for here, then in zip(points, points.roll(-1, 0), strict=True):
        gate = torch.tensor([passed % count])
        passed += int(course.through(gate, here[None], then[None])[0])
    assert passed == count
    apart = (points.roll(-1, 0) - points).norm(dim=-1)
    assert apart.max() < 1.05 * apart.min()


def test_it_never_turns_quickly_to_look():
    look = Line.through(load(["track1"]), Lens()).look[0]
    turn = torch.remainder(look.roll(-1) - look + math.pi, 2 * math.pi) - math.pi
    assert turn.abs().max() < math.radians(16)


def test_a_line_is_planned_once_for_a_course_and_a_lens():
    """Planning takes too long for the middle of a flight, so it isn't done again for nothing."""
    track1, lens = load(["track1"]), Lens()
    careful = Careful(1, track1.guide)
    line = careful.plan(track1, lens)
    assert careful.plan(load(["track1"]), Lens()) is line  # the same numbers in other objects
    other = careful.plan(load(["track2"]), lens)
    assert not torch.equal(other.points, line.points)
    assert careful.plan(load(["track2"]), replace(lens, tilt_deg=20.0)) is not other
    again = careful.plan(track1, lens)
    assert torch.equal(again.points, line.points)
    track1.joints.add_(0.5)  # the same object with other numbers
    assert careful.plan(track1, lens) is not again


def test_what_is_on_its_way_is_foreseen():
    """A drone that is told to roll while its pilot sees it as it was 9 frames ago."""
    n, late = 1, 9
    sim = Sim(AIR65, n)
    f = Filter(n, sim.device, None, Lens(), READOUT_S)
    level = quat.from_heading(torch.zeros(n))
    up = torch.tensor([[0.0, 0.0, -2.0]])
    sim.reset(position=up, attitude=level)
    sent = torch.zeros(n, late + 6, 4)
    beliefs = []
    for k in range(52):
        roll = 0.6 * math.sin(k / 6)
        sticks = torch.tensor([[roll, 0.0, 0.0, 0.42]])
        sent = torch.cat((to_action(sticks)[:, None], sent[:, :-1]), 1)
        beliefs.append([getattr(sim, x).clone() for x in ("position", "velocity", "attitude")])
        beliefs[-1] += [sim.rate.clone(), sim.rotor.clone(), sim.charge.clone()]
        sim.step(sticks)
    position, velocity, attitude, rate, rotor, charge = beliefs[-late]
    f.reset(torch.ones(n, dtype=torch.bool), position, velocity, attitude, charge)
    f.model.rate, f.model.rotor = rate, rotor
    f.model.on_ground = torch.zeros(n, dtype=torch.bool)
    then = foresee(f, sent, float(late))
    stale = quat.degrees_between(attitude, sim.attitude).item()
    assert stale > 10
    assert quat.degrees_between(then.attitude, sim.attitude).item() < 0.3 * stale
    assert (then.position - sim.position).norm() < 0.03


def test_it_finds_out_where_it_was_put_down():
    course, lens = load(["track1"]), Lens()
    sim = Sim(AIR65, 1)
    stand(course, sim)
    told, facing = sim.position, sim.attitude
    truly = told + torch.tensor([[0.10, -0.07, 0.0]])
    turned = quat.multiply(quat.from_heading(torch.tensor([math.radians(6)])), facing)
    marks = course.joints
    body = quat.rotate_inverse(turned[:, None].expand(-1, marks.shape[1], -1), marks - truly)
    spot, inside = lens.pixels(body)
    found = Found(spot, spot, inside.float())
    assert inside.sum() >= 4
    place, attitude = find_place(found, marks, lens, told, facing)
    assert (place - truly).norm() < 0.02
    assert quat.degrees_between(attitude, turned).item() < 1.5


def test_gates_that_someone_has_put_up():
    track = placed(SMALL_ROOM, TWO_GATES)
    assert track.count.tolist() == [2]
    assert track.middles[0, 1].tolist() == pytest.approx([0.0, 1.0, -0.8])
    assert track.ahead[0, 1].tolist() == pytest.approx([-1.0, 0.0], abs=1e-6)
    with pytest.raises(ValueError, match="2 to 6 gates"):
        placed(SMALL_ROOM, TWO_GATES[:1])


def test_the_setup_file_says_where_they_stand(tmp_path):
    example = EXAMPLE_SETUP.read_text(encoding="utf-8")
    assert Setup.read(EXAMPLE_SETUP).gates is None
    gate = "\n[[gates]]\nnorth_m = {}\neast_m = {}\nheight_m = {}\nheading_deg = {}\n"
    path = tmp_path / "my-drone.toml"
    path.write_text(example + "".join(gate.format(*g) for g in TWO_GATES), encoding="utf-8")
    gates = Setup.read(path).gates
    assert gates is not None
    assert torch.equal(gates.middles, placed(Room(), TWO_GATES).middles)


@pytest.mark.parametrize("conditions", [REAL, LATE])
@pytest.mark.parametrize("pipes", [True, False])
def test_it_hovers_and_lands(pipes, conditions):
    course = load(["track1"]) if pipes else placed(SMALL_ROOM, TWO_GATES)
    flown = rehearse(Plan(None, 0), course, AIR65, 16, conditions)
    assert flown.landed >= 15


def test_it_can_stand_anywhere():
    course = placed(SMALL_ROOM, TWO_GATES)
    flown = rehearse(Plan(None, 0), course, AIR65, 16, place=(-1.8, 0.0, 0.0))
    assert flown.landed >= 15


def test_a_single_joint_in_view_is_enough_to_take_off():
    """From where the example setup file puts it. A few, that lean away, don't see even that one."""
    flown = rehearse(Plan(None, 0), load(["track1"]), AIR65, 32, place=(0.0, -2.0, 0.0))
    assert flown.landed >= 27


def test_it_stays_on_the_floor_where_it_sees_nothing():
    away = (0.0, -2.0, 270.0)  # it looks at the wall
    assert rehearse(Plan(None, 0), load(["track1"]), AIR65, 16, place=away).flown == 0


def test_it_flies_a_slow_lap_with_late_video():
    flown = rehearse(Plan(None, 1, 0.5), load(["track1"]), AIR65, 16, LATE)
    assert flown.flown >= 14
    assert flown.landed >= flown.flown - 1


@pytest.mark.parametrize("name", ["box", "orbit", "clover"])
def test_it_flies_the_tracks_to_start_with(name):
    flown = rehearse(Plan(None, 1, 0.5), load([name]), AIR65, 16, LATE)
    assert flown.flown >= 15
    assert flown.landed >= flown.flown - 1
