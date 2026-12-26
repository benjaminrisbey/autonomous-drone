"""Pipes and joints in the simulated camera."""

import torch

from air65.tracks.circuit import JOINT_RADIUS_M, PIPE_M, PIPE_RADIUS_M, load
from air65.tracks.course import Room
from air65.tracks.layouts import names
from air65.vision.camera import HEIGHT, WIDTH, Lens, View
from air65.vision.pipework import Pipework, _round, find_joints, of_circuits, random_pipework
from air65.vision.render import FAR, random_scenes


def one_pipe() -> Pipework:
    """From the floor up to 1 m, 2 m north of the middle, with a joint on top."""
    return Pipework(
        torch.tensor([[[[2.0, 0.0, 0.0], [2.0, 0.0, -1.0]]]]),
        torch.tensor([[[2.0, 0.0, -1.0]]]),
        plastic=torch.tensor([[0.9, 0.9, 0.9]]),
        paint=torch.tensor([[0.8, 0.0, 0.4]]),
        sleeve_m=torch.tensor([0.03]),
    )


def test_a_ray_meets_a_ball_where_it_should():
    off = torch.tensor([[-2.0, 0.0, 0.0], [-2.0, 0.3, 0.0], [2.0, 0.0, 0.0]])
    t, spot = _round(off, torch.tensor([[1.0, 0.0, 0.0]]).expand(3, 3), 0.25)
    assert t[0].item() == 1.75 and t[1] == t[2] == FAR  # past it, and behind
    torch.testing.assert_close(spot[0], torch.tensor([-0.25, 0.0, 0.0]))


def test_rays_meet_the_pipe_and_its_joint_and_nothing_beside_them():
    start = torch.tensor([0.0, 0.0, -0.5])
    goals = torch.tensor(
        [[2.0, 0.0, -0.5], [2.0, 0.02, -0.5], [2.0, 0.0, -0.98], [2.0, 0.015, -1.0], [2, 0, -1.03]]
    )
    way = (goals - start)[None]
    far, normal, colour = one_pipe().meet(start.expand_as(way), way)
    assert (far[0] < 1).tolist() == [True, False, True, True, False]
    assert (colour[0, :, 1] == 0).tolist()[2:4] == [True, True] and colour[0, 0, 1] > 0.8
    torch.testing.assert_close(far[0, 0], torch.tensor(1 - PIPE_RADIUS_M / 2))
    torch.testing.assert_close(normal[0, 0], torch.tensor([-1.0, 0.0, 0.0]))


def looking_north(position: list[float]) -> View:
    still = torch.zeros(1, 3)
    level = torch.tensor([[1.0, 0.0, 0.0, 0.0]])
    return View(torch.tensor([position]), level, still, still, torch.zeros(1))


def test_joints_are_labelled_unless_something_hides_them():
    scene = random_scenes(1, Room(), torch.Generator().manual_seed(0))
    scene.box_half[:] = 0.0  # no furniture
    pipe = one_pipe()
    c = find_joints(scene, pipe, looking_north([0.0, 0.0, -1.0]), Lens())
    assert c.seen.tolist() == [[[True]]] and c.fair.item()
    x, y = c.spot[0, 0, 0].tolist()
    assert abs(x - WIDTH / 2) < 0.01 and y > HEIGHT / 2  # the camera is tilted up
    torch.testing.assert_close(c.distance, torch.tensor([[2.0]]))

    before = torch.tensor([[[[1.0, 0.0, 0.0], [1.0, 0.0, -2.0]]]])  # another pipe in front
    both = Pipework(torch.cat((pipe.pipes, before), 1), *list(vars(pipe).values())[1:])
    assert not find_joints(scene, both, looking_north([0.0, 0.0, -1.0]), Lens()).seen.any()


def test_a_joint_listed_twice_is_only_asked_for_once():
    scene = random_scenes(1, Room(), torch.Generator().manual_seed(0))
    scene.box_half[:] = 0.0
    pipe = one_pipe()
    twice = Pipework(pipe.pipes, pipe.joints.expand(-1, 3, -1), *list(vars(pipe).values())[2:])
    c = find_joints(scene, twice, looking_north([0.0, 0.0, -1.0]), Lens())
    assert c.seen.flatten().tolist() == [True, False, False]


def test_random_pipes_are_one_length_and_every_end_has_a_joint():
    random = torch.Generator().manual_seed(1)
    work = random_pipework(50, random)
    length = (work.pipes[:, :, 1] - work.pipes[:, :, 0]).norm(dim=-1)
    torch.testing.assert_close(length, torch.full_like(length, PIPE_M))
    assert work.pipes[..., 2].max() < JOINT_RADIUS_M  # none below the floor
    gap = (work.pipes.flatten(1, 2)[:, :, None] - work.joints[:, None]).norm(dim=-1).amin(-1)
    assert (gap < 1e-4).float().mean() > 0.95  # the list has room for most


def test_the_same_seed_makes_the_same_pipes():
    first, again = (random_pipework(20, torch.Generator().manual_seed(4)) for _ in range(2))
    assert torch.equal(first.pipes, again.pipes) and torch.equal(first.joints, again.joints)


def test_known_circuits_can_be_drawn():
    circuits = load(names())
    work = of_circuits(circuits, torch.Generator().manual_seed(0))
    assert work.pipes.shape[0] == work.plastic.shape[0] == len(circuits)
    assert work.pick(torch.tensor([1, 1, 0])).joints.shape[0] == 3


def test_a_few_rays_at_once_or_a_picture_of_them_get_equally_far():
    random = torch.Generator().manual_seed(2)
    work = random_pipework(20, random)
    start = torch.randn(20, 200, 3, generator=random) - torch.tensor([0.0, 0.0, 1.0])
    pick = torch.randint(0, work.joints.shape[1], (20, 200, 1), generator=random).expand(-1, -1, 3)
    way = work.joints.gather(1, pick) + 0.03 * torch.randn(20, 200, 3, generator=random) - start
    far = work.nearest(start, way)
    assert 0.2 < (far < FAR).float().mean() < 1
    torch.testing.assert_close(far, work.meet(start, way)[0])
