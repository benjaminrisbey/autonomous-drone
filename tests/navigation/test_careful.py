"""The pilot for first flights: what it knows, how it plans, and whether it gets there."""

import math
from dataclasses import replace

import pytest
import torch

from air65.flight.rehearsal import Plan, rehearse
from air65.hardware.setup import Setup
from air65.navigation.careful import BEFORE_M, BRAKE_MPS2, CALM, PASS_M, Careful, Line
from air65.navigation.estimator import Filter
from air65.navigation.eyes import READOUT_S
from air65.navigation.foresee import foresee
from air65.navigation.joint_sight import JointSight
from air65.navigation.landing import gentle
from air65.navigation.sight import SeeingPilot, wanted_by
from air65.navigation.standing import Place, put_together, search
from air65.paths import SAVED
from air65.physics import quat
from air65.physics.params import AIR65
from air65.physics.sim import Sim
from air65.pilots.circuit_link import CIRCUIT_LOOK
from air65.pilots.policy import Policy, to_action
from air65.pilots.real import REAL, fleet
from air65.tracks.circuit import Circuits, load, nearest_on
from air65.tracks.circuit_race import apart
from air65.tracks.course import Room, placed
from air65.tracks.ground import stand
from air65.tracks.layouts import names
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


def find_place(*how) -> Place:
    """What a search finds, once all its steps are done."""
    return next(place for place in search(*how) if place)


def test_it_finds_out_where_it_was_put_down():
    course, lens = load(["track3"]), Lens()
    sim = Sim(AIR65, 1)
    stand(course, sim)
    told, facing = sim.position, sim.attitude
    truly = told + torch.tensor([[0.10, -0.07, 0.0]])
    turned = quat.multiply(quat.from_heading(torch.tensor([math.radians(6)])), facing)
    marks = course.joints
    body = quat.rotate_inverse(turned[:, None].expand(-1, marks.shape[1], -1), marks - truly)
    spot, inside = lens.pixels(body)
    inside = inside & (marks[..., 2] < -0.1)  # it sees none that lie on the floor
    found = Found(spot, spot, inside.float())
    assert inside.sum() >= 4
    place, attitude, clear = find_place(found, marks, lens, told, facing)
    assert clear.all()
    assert (place - truly).norm() < 0.02
    assert quat.degrees_between(attitude, turned).item() < 1.5


def test_it_finds_its_place_anywhere_on_the_floor_or_knows_that_it_cannot():
    """Joints alone say where it stands, if it sees enough of them. Two could be many others."""
    course, lens = load(["track3"]), Lens(tilt_deg=35.0)
    facing = quat.from_heading(course.facing)
    truly = course.start + torch.tensor([[0.6, 0.5, 0.0]])
    turned = quat.multiply(quat.from_heading(torch.tensor([math.radians(40)])), facing)
    marks = course.joints
    body = quat.rotate_inverse(turned[:, None].expand(-1, marks.shape[1], -1), marks - truly)
    spot, inside = lens.pixels(body)
    shown = inside & (marks[..., 2] < -0.1)
    assert shown.sum() >= 6
    place, attitude, clear = find_place(
        Found(spot, spot, shown.float()), marks, lens, course.start, facing
    )
    assert clear.all()
    assert (place - truly).norm() < 0.03
    assert quat.degrees_between(attitude, turned).item() < 2
    two = shown & (shown.cumsum(1) <= 2)
    found = Found(spot, spot, two.float())
    place, _, clear = find_place(found, marks, lens, course.start, facing)
    assert not clear.any()
    assert torch.equal(place, course.start)


def test_it_trusts_the_mark_and_not_what_it_has_come_to_believe():
    """On small tracks one joint looks like the next, and until it is placed its filter may take
    one for another."""
    n = 24
    race = stand(load(["box"]), Sim(AIR65, n))
    sight = JointSight(race, Policy.load(SAVED / "pipes.pt", CIRCUIT_LOOK).wants, LATE, 3)
    sight.look_first = True
    truly = race.sim.position.clone()
    away = torch.linspace(-0.8, 0.8, n)[:, None] * torch.tensor([[1.0, 0.0, 0.0]])
    for _ in range(60):
        sight.see()
        f = sight.filter
        f.reset(~sight.placed, truly + away, torch.zeros(n, 3), f.attitude, torch.ones(n))
        sight.send(to_action(torch.zeros(n, 4)))  # motors idle
    assert sight.placed.float().mean() > 0.8
    off = (sight.filter.position - truly)[sight.placed].norm(dim=-1)
    assert off.max() < 0.15


def test_a_drone_that_is_put_back_is_not_put_where_it_stood_before():
    n = 2
    race = stand(load(["box"]), Sim(AIR65, n))
    sight = JointSight(race, Policy.load(SAVED / "pipes.pt", CIRCUIT_LOOK).wants, LATE, 3)
    sight.look_first = True
    while not sight.searches:
        sight.see()
        sight.send(to_action(torch.zeros(n, 4)))  # motors idle
    again = torch.tensor([True, False])
    sight.forget(again)
    while sight.searches:
        assert not sight.placed.any()
        sight.see()
        sight.send(to_action(torch.zeros(n, 4)))  # motors idle
    assert sight.placed.tolist() == [False, True]


def test_what_only_one_picture_shows_is_left_out():
    spots = torch.full((1, 12, 32, 2), 50.0)
    sure = torch.zeros(1, 12, 32)
    sure[0, :, 0] = 0.9
    spots[0, :, 0] = torch.tensor([100.0, 60.0]) + 0.5 * torch.randn(12, 2)
    sure[0, 3, 1], spots[0, 3, 1] = 0.9, torch.tensor([30.0, 30.0])
    both = put_together(spots, sure)
    assert (both.sure > 0.5).sum() == 1
    assert (both.spot[0, 0] - torch.tensor([100.0, 60.0])).norm() < 1.0


@pytest.mark.parametrize("off", [0.1, 0.5])
def test_it_lands_where_it_stood_unless_that_was_meant_to_be_the_mark(off):
    course = leaving("track3", 1.8, 4.8)
    f = Filter(1, course.guide.device, None, Lens(), READOUT_S)
    new = torch.ones(1, dtype=torch.bool)
    stood = course.start + torch.tensor([[0.0, off, 0.0]])
    f.reset(new, stood, torch.zeros(1, 3), quat.from_heading(course.facing), torch.ones(1))
    pilot = Careful(1, stood)
    pilot.stands(new, f, course)
    begun = course.on_guide(course.slow_from[:, None])[:, 0]
    f.reset(new, begun, torch.zeros(1, 3), quat.from_heading(course.facing), torch.ones(1))
    pilot.begin(new, f, course, course.slow_from)
    home = pilot.line.home
    assert home
    wanted = stood if off > 0.15 else course.start
    assert (home.spot - wanted)[:, :2].norm() < 1e-4
    assert (pilot.line.at(home.along) - wanted)[:, :2].norm() < 0.03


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
    flown = rehearse(Plan(None, 0), course, AIR65, 64, place=(-1.8, 0.0, 0.0))
    assert flown.landed >= 58  # one in forty can't tell its place from the pictures, and stays down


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
def test_it_flies_the_tracks_to_start_with_and_lands_where_it_stood(name):
    flown = rehearse(Plan(None, 1, 0.5), load([name]), AIR65, 16, LATE)
    assert flown.flown >= 15
    assert flown.landed >= flown.flown - 1
    assert flown.off_m < 0.06
    assert flown.turned_deg < 5


def test_it_lands_where_it_was_put_down_if_that_is_somewhere_else():
    place = (-1.35, 0.25, 20.0)  # 45 cm from the spot of the track, and turned
    flown = rehearse(Plan(None, 1, 0.5), load(["box"]), AIR65, 16, LATE, place)
    assert flown.landed >= 14
    assert flown.off_m < 0.06
    assert flown.turned_deg < 5


def test_after_a_race_it_flies_back_to_where_it_started():
    """Of those whose race ends well: the pilot here is an early one that often crashes in it."""
    n = 96
    race = stand(load(["track1"]), Sim(fleet(AIR65, n, REAL, 3), n))
    policy = Policy.load(SAVED / "pipes.pt", CIRCUIT_LOOK)
    sight = JointSight(race, wanted_by(policy), REAL, 3, look_first=True)
    pilot, sim = SeeingPilot(sight, policy, 1), race.sim
    began, facing = sim.position.clone(), sim.attitude.clone()
    over, back, landed = torch.zeros(3, n, dtype=torch.bool)
    off, turned = torch.zeros(2, n)
    for frame in range(3000):
        if frame > 200 and (over | pilot.looking).all():
            break
        before = [x.clone() for x in (sim.position, sim.velocity, sim.attitude)]
        new = race.step(pilot.sticks()).crashed & ~over
        back = back | (pilot.lander.down & ~over)
        landed = landed | (new & gentle(*before) & pilot.lander.down)
        over = over | new
        off = torch.where(new, (before[0] - began)[:, :2].norm(dim=-1), off)
        turned = torch.where(new, quat.degrees_between(before[2], facing), turned)
    assert back.sum() >= 50
    assert landed.sum() >= 0.9 * back.sum()
    assert off[landed].median() < 0.06
    assert turned[landed].median() < 5


@pytest.mark.parametrize("at_once", [True, False])
def test_a_racing_drone_can_be_asked_to_land_at_once(at_once):
    """It slows down where it is then, not at the place for that, and doesn't fly back."""
    n = 8
    race = stand(load(["track1"]), Sim(AIR65, n))
    policy = Policy.load(SAVED / "pipes.pt", CIRCUIT_LOOK)
    pilot = SeeingPilot(JointSight(race, policy.wants, REAL, 3), policy, 1)
    lander = pilot.careful
    for _ in range(800):
        if at_once and (race.gates_passed >= 4).any():
            pilot.laps = 0
        race.step(pilot.sticks())
        if lander.down.any():
            break
    new = lander.down
    assert new.any()
    off = race.mine.on_guide(race.mine.slow_from[:, None])[:, 0] - race.sim.position
    left = (lander.goal - lander.along)[new]
    if at_once:
        assert (race.gates_passed[new] <= 5).all()
        assert (left < 4.0).all()
        assert ((lander.line.at(lander.along) - race.sim.position)[new].norm(dim=-1) < 0.6).all()
    else:
        assert (off[new].norm(dim=-1) < 0.8).all()
        assert lander.straight[new].all()
        home = lander.line.home
        assert home
        assert torch.equal(lander.goal[new], home.along[new])  # all of the way back


def test_asked_to_land_at_once_it_does_not_fly_back():
    course = leaving("box", 0.3, math.inf)  # round the guide
    f = Filter(1, course.guide.device, None, Lens(), READOUT_S)
    far = course.on_guide(course.lap_m[:, None] / 2)[:, 0]
    level = quat.from_heading(torch.zeros(1))
    everyone = torch.ones(1, dtype=torch.bool)
    f.reset(everyone, far, torch.zeros(1, 3), level, torch.ones(1))
    now, home = Careful(1, far), Careful(1, far)
    now.begin(everyone, f, course)
    home.begin(everyone, f, course, course.lap_m / 2)
    left = [(pilot.goal - pilot.along).item() for pilot in (now, home)]
    assert left[0] < 2.0
    assert left[1] == pytest.approx(home.line.length.item() / 2, abs=0.6)


def leaving(name: str, slow_from: float, leave_at: float) -> Circuits:
    """A circuit whose drones fly straight back after their last lap."""
    course = load([name])
    return replace(
        course,
        slow_from=torch.full_like(course.slow_from, slow_from),
        leave_at=torch.full_like(course.leave_at, leave_at),
    )


@pytest.mark.parametrize(
    "name", ["track1", "track2", "track3", "track4", "track5", "box", "orbit", "clover"]
)
def test_it_turns_back_soon_after_the_last_lap(name):
    """And not on another part of the lap, which looked as if the race went on."""
    course = load([name])
    assert course.slow_from.item() <= 2.0
    back = Line.through(course, Lens()).straight_back(course, Lens())
    assert back.home
    assert back.home.along.item() - BEFORE_M < 7.0


@pytest.mark.parametrize("height", [0.0, 0.3])
def test_it_stops_its_motors_when_it_lies_on_the_floor(height):
    """And not when it flies as it should."""
    course = load(["track4"])
    f = Filter(1, course.guide.device, None, Lens(), READOUT_S)
    everyone = torch.ones(1, dtype=torch.bool)
    place = course.on_guide(course.slow_from[:, None])[:, 0]
    place[:, 2] = -height
    f.reset(everyone, place, torch.zeros(1, 3), quat.from_heading(torch.zeros(1)), torch.ones(1))
    pilot = Careful(1, place)
    pilot.begin(everyone, f, course, course.slow_from)
    for _ in range(80):
        sticks = pilot.action(f, torch.zeros(1, 8, 4), 2.0)
    assert pilot.fallen.item() == (height == 0.0)
    assert torch.equal(sticks, to_action(torch.zeros(1, 4))) == (height == 0.0)
    assert not pilot.off.any()


def test_a_race_that_ends_low_and_on_the_way_down_does_not_end_on_the_floor():
    """As on Track 4, where one in ten touched it when braking came first."""
    course = load(["track4"])
    f = Filter(1, course.guide.device, None, Lens(), READOUT_S)
    everyone = torch.ones(1, dtype=torch.bool)
    begun = course.on_guide(course.slow_from[:, None])[:, 0]
    way = course.on_guide(course.slow_from[:, None] + 0.1)[:, 0] - begun
    begun[:, 2] = -0.2
    pace = 6.0 * way / way.norm() + torch.tensor([0.0, 0.0, 1.2])
    f.reset(everyone, begun, pace, quat.from_heading(torch.zeros(1)), torch.ones(1))
    pilot = Careful(1, begun)
    pilot.begin(everyone, f, course, course.slow_from)
    calm, t = torch.tensor(CALM), torch.linspace(0, 1, 101)[:, None]
    aside = (pilot.off_by + pilot.off_pace * t) * torch.exp(-calm * t)
    assert (pilot.line.at(pilot.along) + aside)[:, 2].max() < -0.12
    before = pilot.pace.clone()
    pilot.action(f, torch.zeros(1, 8, 4), 2.0)
    assert before - pilot.pace < 0.1 * BRAKE_MPS2 * f.model.stick_dt + 1e-4


@pytest.mark.parametrize("name", ["track1", "track2", "track3", "track4", "track5"])
def test_the_straight_way_back_keeps_clear_of_pipes_and_ends_over_the_spot(name):
    course = leaving(name, 0.3, 4.0)
    round_it = Line.through(course, Lens())
    back = round_it.straight_back(course, Lens())
    assert back.home and round_it.home
    over = back.at(back.home.along)
    assert (over - course.start)[:, :2].norm() < 0.03
    assert back.length < round_it.length
    share = torch.linspace(0, 1, 200)
    way = torch.stack([back.at(back.home.along * x) for x in share], 1)
    pipes = course.pipes[:, None]
    gap = apart(way[:, :, None], way[:, :, None], pipes[..., 0, :], pipes[..., 1, :]).amin()
    assert gap > 0.15


@pytest.mark.parametrize("name", ["track2", "track3", "track4", "track5"])
def test_it_lands_only_where_it_sees_joints_on_its_way_down(name):
    """On Track 4 there is a place with free air from which it saw one or two, and got lost."""
    lens = Lens(tilt_deg=35.0)
    course = load([name])
    round_it = Line.through(course, lens)
    marks = course.joints[0][course.joints[0][:, 2] < -0.1]
    for line in (round_it, round_it.straight_back(course, lens)):
        assert line.free.any()
        for i in line.free[0].nonzero()[::20, 0].tolist():
            way = line.look[0, i * line.look.shape[1] // line.free.shape[1]]
            body = quat.rotate_inverse(
                quat.from_heading(way[None])[:, None].expand(-1, len(marks), -1),
                (marks - line.points[0, i])[None],
            )
            assert lens.pixels(body)[1].sum() >= 2  # three, at the stop it was counted for


def test_some_drones_fly_straight_back_and_others_round():
    """Side by side, on circuits of which only one says where to leave the guide."""
    course = load(["track1", "track1"])
    slow_from, leave_at = torch.tensor([0.3, 0.3]), torch.tensor([3.3, math.inf])
    course = replace(course, slow_from=slow_from, leave_at=leave_at)
    begun = course.on_guide(course.slow_from[:, None])[:, 0]
    f = Filter(2, begun.device, None, Lens(), READOUT_S)
    both = torch.ones(2, dtype=torch.bool)
    f.reset(both, begun, torch.zeros(2, 3), quat.from_heading(torch.zeros(2)), torch.ones(2))
    pilot = Careful(2, begun)
    pilot.begin(both, f, course, course.slow_from)
    assert pilot.straight.tolist() == [True, False]
    straight, round_it = (pilot.goal - pilot.along).tolist()
    assert straight < round_it


@pytest.mark.parametrize("share", [0.0, 0.3, 0.6, 0.9])
def test_asked_to_land_on_the_straight_way_back_it_lands_near_there(share):
    course = leaving("track1", 0.3, 4.0)
    f = Filter(1, course.guide.device, None, Lens(), READOUT_S)
    everyone = torch.ones(1, dtype=torch.bool)
    pilot = Careful(1, torch.zeros(1, 3))
    begun = course.on_guide(course.slow_from[:, None])[:, 0]
    level = quat.from_heading(torch.zeros(1))
    f.reset(everyone, begun, torch.zeros(1, 3), level, torch.ones(1))
    pilot.begin(everyone, f, course, course.slow_from)
    line, end = pilot.line, pilot.goal.clone()
    assert pilot.straight.all() and line.home
    assert end == pytest.approx(line.home.along)
    there = line.at(pilot.along + share * (end - pilot.along))
    f.reset(everyone, there, torch.zeros(1, 3), level, torch.ones(1))
    pilot.begin(everyone, f, course)
    assert pilot.straight.all() and not pilot.homing.any()
    assert (line.at(pilot.along) - there).norm() < 0.1
    assert pilot.goal <= end + 1e-4
    assert line.free[0, int(pilot.goal / line.length * line.free.shape[1])]
