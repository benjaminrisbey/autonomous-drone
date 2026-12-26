"""Where the joints really stand, from a video of the drone being carried past them."""

import math
from dataclasses import replace

import pytest
import torch

from air65.navigation.eyes import READOUT_S
from air65.navigation.joint_sight import JointEyes
from air65.physics import quat
from air65.physics.params import AIR65
from air65.physics.sim import Sim
from air65.tracks.circuit import load
from air65.tracks.ground import stand
from air65.training.measuring import Measuring, measured, told, without_the_whole
from air65.training.tracing import Poses, Scenery, Trace, Tracer
from air65.vision.camera import Lens
from air65.vision.detector import Found

LIFT_S, SECONDS, HZ = 1.0, 6.0, 30
OFF_M = 0.03


@pytest.fixture(scope="module")
def carried():
    """Someone lifts the drone and walks part of the way round the track, looking at its middle:
    when each picture was taken, what the detector's stand-in found in it, and the true joints."""
    course = load(["track1"])
    low, high = course.joints[0].amin(0), course.joints[0].amax(0)
    middle, half = (low + high) / 2, (high - low) / 2 + 1.0
    times = torch.arange(round(SECONDS * HZ)).double() / HZ
    up = ((times - 0.3) / LIFT_S).clamp(0, 1)
    walked = math.pi + 0.5 * (times - LIFT_S).clamp(min=0)
    ring = (middle[0] + half[0] * walked.cos(), middle[1] + half[1] * walked.sin(), -1.2 * up)
    place = torch.stack(ring, -1)
    ahead = middle - place
    level = quat.from_heading(torch.atan2(ahead[:, 1], ahead[:, 0]))
    down = torch.zeros(len(times), 3).double()
    down[:, 1] = -math.radians(38) * up  # the nose goes down, as the camera looks up
    still = torch.zeros_like(place)
    poses = Poses(place, quat.integrate(level, down, 1.0), still, still)
    moved = HZ * poses[slice(1, None)].beyond(poses[slice(None, -1)])
    moved = torch.cat((moved[:1], moved))
    poses = replace(poses, velocity=moved[:, :3], rate=moved[:, 3:6])

    race = stand(course, Sim(AIR65, 1), None, 0)
    # In two of five such rooms it finds the camera's place in too few pictures, and says so.
    eyes, everyone = JointEyes(race, 4), torch.ones(1, dtype=torch.bool)
    found = []
    for i in range(len(times)):
        one = poses[[i]]
        state = [x.float() for x in (one.position, one.attitude, one.velocity, one.rate)]
        found.append(eyes.picture((state[0], state[1], state[2], state[3]), everyone))
    seen = Found(*(torch.cat([getattr(f, n) for f in found]) for n in ("spot", "middle", "sure")))
    return times, seen, course


def laid_over(points, others):
    """Points (k, 3) shifted and turned to lie on the others as well as they can."""
    a, b = points - points.mean(0), others - others.mean(0)
    u, _, v = torch.linalg.svd(a.T @ b)
    flip = torch.diag(torch.tensor([1.0, 1.0, torch.det(v.T @ u.T).sign().item()]))
    return a @ (v.T @ flip @ u.T).T + others.mean(0)


def test_it_finds_joints_that_are_not_where_the_plan_has_them(carried):
    times, seen, course = carried
    truth, random = course.joints[0], torch.Generator().manual_seed(2)
    plan = truth + OFF_M * torch.randn(truth.shape, generator=random)
    tracer = Tracer(replace(Scenery.of(course), points=plan), Lens(), READOUT_S)
    found = measured(times, seen, tracer, OFF_M)
    before, after = (
        (laid_over(x, truth) - truth).square().mean().sqrt().item() for x in (plan, found.joints)
    )
    assert before > 0.02
    assert after < 0.006
    # And it knows how well it knows them. It says 1 to 3.3 times what it is off.
    assert 0.5 * after < found.sure_m.square().mean().sqrt() < 4 * after


def test_nothing_comes_of_a_video_of_something_else(carried):
    times, seen, course = carried
    tracer = Tracer(Scenery.of(course), Lens(), READOUT_S)
    nothing = replace(seen, sure=torch.zeros_like(seen.sure))
    with pytest.raises(ValueError, match="nowhere clear"):
        measured(times[:30], Found(*(x[:30] for x in vars(nothing).values())), tracer, OFF_M)


def test_it_refuses_a_video_that_shows_it_too_little(carried, monkeypatch):
    times, seen, course = carried
    k, known = course.joints.shape[1], len(times) // 3
    still = Poses(*(torch.zeros(known, n).double() for n in (3, 4, 3, 3)))
    which = torch.zeros(known, k, dtype=torch.long)
    short = Trace(torch.arange(known), still, torch.zeros(known, 12, 12), which, which > 0)
    monkeypatch.setattr(Tracer, "trace", lambda *_: [short])
    with pytest.raises(ValueError, match=f"in only {known} of {len(times)} pictures"):
        measured(times, seen, Tracer(Scenery.of(course), Lens(), READOUT_S), OFF_M)


def test_what_moves_all_joints_together_is_no_error():
    points = load(["track1"]).joints[0].double()
    k = len(points)
    shift = torch.tensor([1.0, -2.0, 0.5]).double().repeat(k)
    turn = torch.linalg.cross(torch.tensor([[0.0, 0.3, 1.0]]).double().expand(k, 3), points)
    own = torch.zeros(3 * k).double()
    own[4] = 1.0
    for error in (shift, turn.flatten()):
        assert without_the_whole(error[:, None] * error, points).abs().max() < 1e-9
    assert without_the_whole(own[:, None] * own, points)[4, 4] > 0.5


def test_it_says_which_joints_to_look_at_again():
    plan = torch.tensor([[1.0, 2.0, -0.6], [0.0, 0.0, 0.0], [3.0, 0.0, 0.0]])
    joints = plan + torch.tensor([[0.02, 0.0, 0.0], [0.0, 0.01, 0.0], [0.0, 0.0, 0.0]])
    says = told(Measuring(joints, torch.tensor([0.02, 0.003, 0.003]), Lens(), 90), plan, 100)
    assert "90 of 100 pictures" in says
    assert "typically 1.0 cm from the plan, and at most 2.0 cm" in says
    assert "1.00 m north, 2.00 m east and 0.60 m up is only known to 2.0 cm" in says
    assert says.count("again") == 1
    assert "missing" not in says
    far = told(Measuring(joints + plan, torch.full((3,), 0.003), Lens(), 90), plan, 100)
    assert "Is a pipe missing" in far
