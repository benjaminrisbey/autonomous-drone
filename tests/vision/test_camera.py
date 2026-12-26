"""The lens, the pictures, the joints' labels, and the detector."""

from dataclasses import replace

import pytest
import torch

from air65.paths import DETECTOR
from air65.physics import quat
from air65.tracks.circuit import load
from air65.tracks.layouts import names
from air65.tracks.room import Room
from air65.vision.camera import HEIGHT, WIDTH, Lens, View
from air65.vision.detector import CELL, TO_MIDDLE, corners_in, loss, wanted
from air65.vision.pipework import Pipework, find_joints, of_circuits
from air65.vision.render import Scene, nearest, random_scenes
from air65.vision.video import Settings, analog


def setting(b: int, seed: int = 0) -> tuple[Scene, Pipework, View, torch.Generator]:
    """b cameras, each somewhere on its way round a known track, in a room of its own."""
    random = torch.Generator().manual_seed(seed)
    course = load(names()).pick(torch.randint(0, len(names()), (b,), generator=random))
    along = torch.rand(b, 1, generator=random) * course.lap_m[:, None]
    position, then = (course.on_guide(along + ahead)[:, 0] for ahead in (0.0, 0.1))
    half = torch.atan2(*(then - position)[:, [1, 0]].unbind(-1)) / 2
    zero = torch.zeros(b)
    view = View(
        position,
        torch.stack((half.cos(), zero, zero, half.sin()), -1),
        3 * torch.randn(b, 3, generator=random),
        4 * torch.randn(b, 3, generator=random),
        torch.full((b,), 0.01),
    )
    return random_scenes(b, Room(), random), of_circuits(course, random), view, random


def test_the_lens_there_and_back():
    lens = Lens(torch.tensor([150.0, 170.0]), torch.tensor([0.05, -0.05]), 163.0, 118.0, 30.0)
    x, y = torch.meshgrid(
        torch.arange(5, WIDTH, 31.0), torch.arange(5, HEIGHT, 23.0), indexing="ij"
    )
    pixels = torch.stack((x, y), -1).view(1, -1, 2).expand(2, -1, -1)
    rays = lens.rays(pixels)
    torch.testing.assert_close(rays.norm(dim=-1), torch.ones(rays.shape[:2]))
    back, inside = lens.pixels(rays)
    assert inside.all()
    torch.testing.assert_close(back, pixels, atol=0.01, rtol=0)


def test_what_is_behind_the_lens_is_somewhere_outside_the_picture():
    """A lens that bends inwards has no place at all for what is far enough behind it. That used
    to come out as no number, once in some 60 million directions, and one of those is enough to
    spoil a training."""
    turn = torch.linspace(2.5815, 2.5825, 200_000, dtype=torch.float64)  # rad from straight ahead
    way = torch.stack((turn.cos(), turn.sin(), 0 * turn), -1).float()[None]
    spot, inside = Lens(bend=-0.05, tilt_deg=0.0).pixels(way)
    assert spot.isfinite().all() and not inside.any()
    everywhere = torch.randn(1, 200_000, 3, generator=torch.Generator().manual_seed(0))
    for bend in (-0.05, 0.0, 0.05):
        lens = Lens(bend=bend)
        spot, inside = lens.pixels(everywhere)
        ways = everywhere[inside] / everywhere[inside].norm(dim=-1, keepdim=True)
        assert spot.isfinite().all() and 0.1 < inside.float().mean() < 0.5
        torch.testing.assert_close(lens.rays(spot[inside][None])[0], ways, atol=1e-3, rtol=0)


def test_the_lens_is_160_degrees_corner_to_corner_and_tilted_up():
    ends = Lens().rays(torch.tensor([[[0.0, 0.0], [WIDTH, HEIGHT], [WIDTH / 2, HEIGHT / 2]]]))[0]
    assert torch.rad2deg(torch.acos(ends[0] @ ends[1])).item() == pytest.approx(160, abs=0.1)
    up = torch.rad2deg(torch.atan2(-ends[2, 2], ends[2, 0])).item()
    assert up == pytest.approx(32, abs=0.1) and ends[2, 1].abs() < 1e-5
    assert ends[0, 1] < 0 < ends[1, 1]  # left of the picture is the drone's left


def test_joints_are_where_the_rays_say():
    """Going out through each joint's pixel, at its line's moment, has to lead to the joint."""
    scene, work, view, _ = setting(40)
    lens = Lens()
    c = find_joints(scene, work, view, lens)
    start, way = view.looking(lens.rays(c.middle), view.line_time(c.middle[..., 1]))
    miss = quat.cross(way, work.joints - start).norm(dim=-1) / way.norm(dim=-1)
    seen = c.seen[..., 0]
    assert seen.sum() > 100
    assert miss[seen].max() < 0.01  # metres


def test_furniture_in_front_hides_a_joint():
    scene, work, view, _ = setting(60)
    before = find_joints(scene, work, view, Lens()).seen
    row, joint, _ = before.nonzero()[0].tolist()
    middle, half = scene.box_middle.clone(), scene.box_half.clone()
    middle[row, 0] = (view.position[row] + work.joints[row, joint]) / 2
    half[row, 0] = 0.05 + (view.position[row] - work.joints[row, joint]).norm() / 8
    scene = replace(scene, box_middle=middle, box_half=half)
    after = find_joints(scene, work, view, Lens()).seen
    assert not after[row, joint].any()
    others = torch.arange(60) != row
    assert (after[others] == before[others]).all()


def test_rays_stop_at_the_walls():
    scene, work, view, random = setting(20)
    way = torch.randn(20, 100, 3, generator=random)
    start = view.position[:, None].expand_as(way)
    end = start + way * nearest(scene, work, start, way)[..., None]
    assert (end > scene.low[:, None] - 1e-3).all() and (end < scene.high[:, None] + 1e-3).all()


def test_video_stays_a_picture_and_gets_worse_with_a_bad_link():
    random = torch.Generator().manual_seed(0)
    light = torch.full((8, 3, HEIGHT, WIDTH), 0.5)
    good, bad = (analog(light, random, badness) for badness in (0.0, 1.0))
    for x in (good, bad):
        assert x.shape == light.shape and x.min() >= 0 and x.max() <= 1
    # From one line to the next, so that text, exposure and dark edges don't count.
    good_snow, bad_snow = (x.diff(dim=2).abs().median() for x in (good, bad))
    assert bad_snow > 3 * good_snow > 0


def test_a_perfect_answer_is_read_back_and_costs_little():
    scene, work, view, _ = setting(30)
    c = find_joints(scene, work, view, Lens())
    find, _ = wanted(c)
    answer = torch.zeros(30, 5, HEIGHT // CELL, WIDTH // CELL)
    answer[:, 0] = -20.0
    for b, g, k in find.nonzero().tolist():
        spot = c.spot[b, g, k]
        x, y = (spot / CELL).long().tolist()
        answer[b, 0, y, x] = 20.0
        for dx, dy in ((1, 0), (-1, 0), (0, 1), (0, -1), (0, 0)):
            i, j = min(max(x + dx, 0), 159), min(max(y + dy, 0), 119)
            answer[b, 1:3, j, i] = spot / CELL - torch.tensor([i + 0.5, j + 0.5])
            answer[b, 3:, j, i] = (c.middle[b, g] - spot) / TO_MIDDLE
    # Joints in neighbouring cells overwrite each other, so not quite nothing.
    assert loss(answer, c) < 0.2 < loss(torch.zeros_like(answer), c)
    found = corners_in(answer)
    for b in range(30):
        spots = found.spot[b][found.sure[b] > 0.5]
        truth = c.spot[b][find[b]]
        if len(truth):
            gaps = (truth[:, None] - spots[None]).norm(dim=-1).min(-1).values
            assert gaps.median() < 0.01 and (gaps < 0.01).float().mean() > 0.7


@pytest.mark.xdist_group("gpu")
@pytest.mark.skipif(not torch.cuda.is_available(), reason="needs an NVIDIA GPU")
def test_the_saved_detector_finds_joints_among_pipes_it_never_saw():
    from air65.training.train_joints import JointPictures, test
    from air65.trials.racers import UNSEEN
    from air65.vision.detector import Detector

    detector = Detector.load(DETECTOR).cuda()
    score = test(detector, JointPictures(64, UNSEEN, testing=True), 8, badness=0.05)
    print(f"\n{score}")
    assert score.found > 0.78 and score.real > 0.8 and score.middle_px < 1.0


def test_a_flight_keeps_its_camera():
    random = torch.Generator().manual_seed(4)
    light = torch.full((3, 3, HEIGHT, WIDTH), 0.4)
    settings = Settings.random(3, random)
    one, other = (analog(light, random, 0.15, settings) for _ in range(2))
    level = [x.mean((2, 3)) for x in (one, other)]
    assert (level[0] - level[1]).abs().max() < 0.01  # as bright, and of the same colour
    assert (one - other).abs().mean() > 0.01  # but with new noise
    assert (level[0][0] - level[0][1]).abs().max() > 0.02  # each drone has its own
    some = settings.pick(torch.tensor([2, 0]))
    assert torch.equal(some.bright, settings.bright[[2, 0]])
