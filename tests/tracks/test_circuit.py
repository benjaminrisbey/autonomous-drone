"""Circuits of pipes: their layouts, the rules, and what the policy is told."""

import json
import math

import pytest
import torch

from air65.navigation.careful import FREE_M
from air65.physics import quat
from air65.physics.params import AIR65
from air65.physics.sim import Sim
from air65.pilots.circuit_link import CIRCUIT_LOOK, CircuitLink, circuit_look
from air65.pilots.policy import Wants
from air65.pilots.real import REAL
from air65.tracks.circuit import (
    PIPE_M,
    PIPE_RADIUS_M,
    Circuits,
    build,
    load,
    nearest_on,
    together,
)
from air65.tracks.circuit_race import CircuitRace, Starts, apart
from air65.tracks.ground import stand
from air65.tracks.layouts import LAYOUTS, PRACTISED, about, drawn, names, races, short
from air65.vision.camera import Lens

BALL_M = 0.05


def test_drones_are_put_down_near_the_spot_but_not_in_a_pipe():
    starts = Starts(standing=1.0, off_m=1.0, off_deg=90.0)
    race = CircuitRace(Sim(AIR65, 2000), load(["track1"]), starts=starts)
    race.restart(torch.ones(2000, dtype=torch.bool))
    off = (race.sim.position - race.mine.start).norm(dim=-1)
    assert off.max() <= 1.0 + 1e-5
    assert 0.2 < (off > 0.5).float().mean() < 0.8
    assert race.air(race.sim.position).min() > 0
    ahead = quat.rotate(race.sim.attitude, torch.tensor([1.0, 0.0, 0.0]).expand(2000, 3))
    turned = torch.atan2(ahead[:, 1], ahead[:, 0]) - race.mine.facing
    turned = torch.remainder(turned + math.pi, 2 * math.pi) - math.pi
    assert math.radians(80) < turned.abs().max() < math.radians(90) + 0.31


def racing(circuit: str, n: int = 1, standing: float = 1.0) -> CircuitRace:
    race = CircuitRace(Sim(AIR65, n), load([circuit]), starts=Starts(standing))
    race.restart(torch.ones(n, dtype=torch.bool))
    return race


def follow(race: CircuitRace, laps: int, step_m: float = 0.05) -> int:
    """Slides every drone along the guide, through judge(). Returns the frames flown."""
    race.sim.on_ground[:] = False
    length = race.mine.lap_m[0].item()
    frames = math.ceil((laps + 0.5) * length / step_m)
    for i in range(frames):
        before = race.mine.on_guide(torch.full((race.sim.n, 1), i * step_m))[:, 0]
        race.sim.position = race.mine.on_guide(torch.full((race.sim.n, 1), (i + 1) * step_m))[:, 0]
        out = race.judge(before)
        assert not out.done.any(), f"frame {i}, before gate {race.next_gate.tolist()}"
    return frames


@pytest.mark.parametrize("name", names())
def test_the_guide_flies_clean_laps(name):
    race = racing(name)
    follow(race, laps=3)
    count = race.mine.gates[0].item()
    assert race.laps.item() == 3
    assert race.gates_passed.item() >= 3 * count + 1
    expected = race.mine.lap_m.item() / 0.05 * race.sim.stick_dt
    assert race.lap_time.item() == pytest.approx(expected, abs=0.02)
    assert race.run_time.item() == pytest.approx(3 * expected, abs=0.04)


# Three tracks have pieces cut shorter: a stub on a post, and pipes with a tee in their middle.
CUT = {"season1-track5": [0.4], "season1-track8": [0.5, 0.5], "season1-track10": [0.55, 0.55]}


@pytest.mark.parametrize("name", names())
def test_pipes_are_whole_lengths_that_end_at_joints_or_in_the_air(name):
    c = load([name])
    lengths = (c.pipes[0, :, 1] - c.pipes[0, :, 0]).norm(dim=-1).sort().values / PIPE_M
    cut = torch.tensor(CUT.get(name, []))
    torch.testing.assert_close(lengths[: len(cut)], cut)
    torch.testing.assert_close(lengths[len(cut) :], torch.ones(len(lengths) - len(cut)))
    assert (c.pipes[..., 2] <= 0).all()  # nothing under the floor
    ends = (c.joints[0][:, None] - c.pipes[0].flatten(0, 1)).norm(dim=-1)
    assert (ends.amin(-1) < 1e-6).all()  # every joint holds a pipe


@pytest.mark.parametrize("name", names())
def test_what_is_said_of_a_track_is_as_it_is_built(name):
    told = about(name)
    assert told["gates"] == int(load([name]).gates[0])
    assert told["title"]
    # Nobody races on those to start with.
    raced = name in races()
    assert raced is (told["maker"] == "RaceGOW")
    assert raced is (told["season"] is not None) is (told["number"] is not None)
    if raced:
        assert told["title"] == f"RaceGOW {told['season']}, Track {told['number']}"
    # The times to beat over three laps, by who flew them.
    assert raced or not told["records"]
    assert all(seconds > 0 for seconds in told["records"].values())


def test_a_usual_training_is_on_race_tracks():
    assert set(PRACTISED) <= set(races())


def test_the_layouts_are_not_mirrored():
    """Track 1 as its designer drew it: the first gate is on the right when flying through it."""
    c = load(["track1"])
    right = torch.linalg.cross(torch.tensor([0.0, 0.0, 1.0]), c.front[0, 0])
    assert (c.middle[0, 0] - torch.zeros(3)) @ right > 0


def test_circuits_of_different_sizes_go_together():
    both, one = load(names()), load(names()[:1])
    assert len(both) == len(names()) and LAYOUTS.exists()
    k = int(one.gates[0])
    torch.testing.assert_close(both.middle[0, :k], one.middle[0])
    assert isinstance(both.pick(torch.tensor([1, 0, 1])), Circuits)


def test_apart_against_many_small_steps():
    random = torch.Generator().manual_seed(0)
    a0, a1, b0, b1 = torch.randn(4, 300, 3, generator=random, dtype=torch.float64)
    b1[:50] = b0[:50] + (a1 - a0)[:50]  # some parallel
    a1[50:60] = a0[50:60]  # some that don't move
    u = torch.linspace(0, 1, 2001, dtype=torch.float64)[:, None, None]
    near, _ = nearest_on(a0 + (a1 - a0) * u, b0, b1)
    slow = (near - (a0 + (a1 - a0) * u)).norm(dim=-1).amin(0)
    torch.testing.assert_close(apart(a0, a1, b0, b1), slow, atol=2e-3, rtol=0)


def test_a_fast_drone_cannot_jump_over_a_pipe():
    race = racing("track1")
    pipe = race.mine.pipes[0, 1]  # the top of the first gate
    middle, way = pipe.mean(0), race.mine.front[0, 0]
    race.sim.on_ground[:] = False
    for miss, hits in ((0.0, True), (BALL_M + PIPE_RADIUS_M + 0.01, False)):
        race.sim.crashed[:] = False
        off = torch.tensor([0.0, 0.0, -miss])
        race.sim.position = (middle + 0.15 * way + off)[None]
        assert race.judge((middle - 0.15 * way + off)[None]).crashed.item() is hits


def test_a_gate_counts_only_forwards_and_only_when_due():
    race = racing("track1")
    race.sim.on_ground[:] = False
    middle, front = race.mine.middle[0], race.mine.front[0]

    def cross(gate: int, way: int) -> bool:
        race.sim.position = (middle[gate] + 0.02 * way * front[gate])[None]
        return bool(race.judge((middle[gate] - 0.02 * way * front[gate])[None]).passed.item())

    assert not cross(0, -1)
    assert not cross(3, 1)
    assert cross(0, 1)
    assert not cross(0, 1)


def test_starts_fly_along_the_guide_or_stand_before_the_first_gate():
    race = racing("track2", n=2000, standing=0.3)
    sim, standing = race.sim, race.sim.on_ground
    assert 0.25 < standing.float().mean() < 0.35
    assert (race.next_gate[standing] == 0).all() and race.next_gate.unique().numel() == 14
    assert (sim.velocity[standing] == 0).all()
    assert (race.to_go <= race.mine.leg_m.gather(1, race.next_gate[:, None])[:, 0] + 1e-5).all()


def test_a_drone_that_is_put_down_sees_the_pipes():
    """Going round the box it would look past it, if it faced the way it is about to fly."""
    for name in names():
        race = racing(name)
        there = quat.rotate_inverse(
            race.sim.attitude[:, None], race.mine.joints - race.sim.position
        )
        _, inside = Lens().pixels(there)
        assert inside.sum() >= 4, name


@pytest.mark.parametrize(("name", "heading"), [("box", 0.0), ("orbit", -30.0), ("clover", 20.0)])
def test_the_spot_to_start_from_is_marked(name, heading):
    sim = Sim(AIR65, 1)
    race = stand(load([name]), sim)
    north, east = json.loads(LAYOUTS.read_text(encoding="utf-8"))[name]["start"]["at"]
    spot = torch.tensor([[north, -east, 0.0]]) * PIPE_M
    torch.testing.assert_close(sim.position, spot, atol=1e-3, rtol=0)
    facing = quat.from_heading(torch.tensor([math.radians(heading)]))
    assert quat.degrees_between(sim.attitude, facing).item() < 0.5
    torch.testing.assert_close(race.mine.guide[0, 0, :2], spot[0, :2], atol=1e-3, rtol=0)


def test_the_clover_goes_through_the_box_from_every_side():
    course = load(["clover"])
    assert torch.equal(course.pipes, load(["box"]).pipes)
    ways = course.front[0, ::2, :2]
    torch.testing.assert_close(course.front[0, 1::2, :2], ways)  # out the way it came in
    assert {tuple(way) for way in ways.round().int().tolist()} == {(1, 0), (0, 1), (-1, 0), (0, -1)}


@pytest.mark.parametrize("name", names())
def test_there_is_free_air_above_the_spot_to_start_from(name):
    course = load([name])
    start, end = course.pipes[0].unbind(1)
    up = torch.linspace(0.0, 1.0, 50)[:, None, None] * course.guide[0, 0, 2]
    column = course.start[0] + up * torch.tensor([0.0, 0.0, 1.0])
    near, _ = nearest_on(column, start[None], end[None])
    assert (near - column).norm(dim=-1).min() > FREE_M


def test_without_a_start_a_flight_begins_below_the_guide():
    layout = json.loads(LAYOUTS.read_text(encoding="utf-8"))["orbit"]
    del layout["start"]
    course = together([build("orbit", layout)])
    way = course.guide[0, 1] - course.guide[0, 0]
    assert torch.equal(course.start[0, :2], course.guide[0, 0, :2])
    assert course.start[0, 2] == 0
    assert course.facing.item() == pytest.approx(math.atan2(way[1], way[0]), abs=1e-5)


def test_a_place_of_ones_own_is_where_the_circuit_starts():
    race = stand(load(["box"]), Sim(AIR65, 2), (-1.5, 0.2, 90.0))
    assert race.mine.start[1].tolist() == pytest.approx([-1.5, 0.2, 0.0])
    assert race.mine.facing.tolist() == pytest.approx([math.pi / 2] * 2)
    torch.testing.assert_close(race.sim.position, race.mine.start)


def test_a_drone_is_past_a_place_only_once_it_has_passed_the_gates_before_it():
    course = load(["track1"])
    along = (course.gate_at[:, 2] + course.gate_at[:, 3]) / 2
    before, after = (course.on_guide((along + d)[:, None])[:, 0] for d in (-0.1, 0.1))
    assert not course.past(along, torch.tensor([3]), before)
    assert course.past(along, torch.tensor([3]), after)
    assert not course.past(along, torch.tensor([2]), after)  # it is there, but on another leg
    assert course.past(along, torch.tensor([4]), before)
    last = course.gate_at[:, -1] + 0.5  # the next gate is the first one of the next lap
    before, after = (course.on_guide((last + d)[:, None])[:, 0] for d in (-0.1, 0.1))
    assert not course.past(last, course.gates, before)
    assert course.past(last, course.gates, after)


def test_the_orbit_goes_round_the_box_and_never_into_it():
    course = load(["orbit"])
    assert torch.equal(course.pipes, load(["box"]).pipes)
    off = course.guide[0, :, :2]
    assert off.norm(dim=-1).min() > 1.2  # m from its middle
    turned = torch.atan2(off[:, 1], off[:, 0]).diff().remainder(2 * math.pi)
    turned = torch.where(turned > math.pi, turned - 2 * math.pi, turned)
    assert (turned < 0).all() or (turned > 0).all()


def test_what_it_is_told_does_not_depend_on_where_north_is():
    race = racing("track1", n=64, standing=0.0)
    race.sim.voltage[:] = 3.8
    told = circuit_look(race.mine, race.sim, race.next_gate, race.sim.position, race.sim.velocity)
    assert told.shape == (64, CIRCUIT_LOOK)

    turn = torch.tensor([math.cos(0.4), 0.0, 0.0, math.sin(0.4)])
    mine, sim = race.mine, race.sim
    for name in ("middle", "front", "across", "upright", "pipes", "guide", "legs"):
        value = getattr(mine, name)
        value.copy_(quat.rotate(turn.expand(*value.shape[:-1], 4), value))
    q = turn.expand(64, 4)
    sim.attitude = quat.multiply(q, sim.attitude)
    position, velocity = quat.rotate(q, sim.position), quat.rotate(q, sim.velocity)
    torch.testing.assert_close(
        circuit_look(race.mine, race.sim, race.next_gate, position, velocity),
        told,
        atol=2e-4,
        rtol=0,
    )


def test_the_link_tells_the_truth_a_little_late_and_wrong():
    race = racing("track1", n=500, standing=0.0)
    link = CircuitLink(race, Wants(), REAL)
    link.forget(torch.ones(500, dtype=torch.bool))
    seen = link.see()
    assert seen.shape == (500, CIRCUIT_LOOK + 32)
    truth = circuit_look(race.mine, race.sim, race.next_gate, race.sim.position, race.sim.velocity)
    height = seen[:, 9] - truth[:, 9]
    assert 0.01 < height.std() < 0.04


def test_a_circuit_looks_the_same_whichever_others_it_is_loaded_with():
    """Track 1 has fewer pipes than Track 2, so its list has spares when both are loaded."""
    looks = []
    for circuits in (load(["track1"]), load(["track1", "track2"]).pick(torch.tensor([0]))):
        race = CircuitRace(Sim(AIR65, 50), circuits, seed=3)
        race.restart(torch.ones(50, dtype=torch.bool))
        sim = race.sim
        looks.append(circuit_look(race.mine, sim, race.next_gate, sim.position, sim.velocity))
    assert torch.equal(*looks)


@pytest.mark.parametrize("name", names())
def test_a_circuit_as_it_really_stands(name):
    plan = load([name])
    by = torch.tensor([0.02, -0.01, 0.03])
    # Everything goes along with joints that all move the same way.
    all_moved = plan.standing(plan.joints + by)
    assert torch.allclose(all_moved.pipes, plan.pipes + by, atol=1e-6)
    assert torch.allclose(all_moved.middle, plan.middle + by, atol=1e-6)
    # And only what is at a joint goes along with that one.
    joints = plan.joints.clone()
    joints[0, 0] += by
    one_moved = plan.standing(joints)
    moved = (one_moved.pipes - plan.pipes).abs().amax((0, 2, 3)) > 1e-6
    near = (plan.pipes[0] - plan.joints[0, 0]).norm(dim=-1) < 0.05
    assert near.any()
    assert (moved == near.any(-1)).all()
    assert (one_moved.middle - plan.middle).norm(dim=-1).max() < by.norm()
    with pytest.raises(ValueError, match="don't belong"):
        plan.standing(joints[:, 1:])


def test_no_two_tracks_have_a_name_alike_where_there_is_little_room():
    assert (short("track2"), short("box")) == ("S6 Track 2", "Box")
    assert len({short(name) for name in names()}) == len(names())
    assert [told["name"] for told in drawn().values()] == names()
