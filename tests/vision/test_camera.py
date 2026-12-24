"""The lens, the pictures, the corners' labels, and the detector."""

from dataclasses import replace

import pytest
import torch

from air65.navigation.joint_sight import DETECTOR as JOINT_DETECTOR
from air65.paths import DETECTOR
from air65.physics import quat
from air65.tracks.course import Room, random_tracks
from air65.vision.camera import HEIGHT, WIDTH, Lens, View
from air65.vision.detector import CELL, TO_MIDDLE, corners_in, loss, wanted
from air65.vision.render import _gates, find_corners, nearest, random_scenes
from air65.vision.video import Settings, analog


def setting(b: int, seed: int = 0, moving: float = 1.0):
    """b cameras, each some way before a gate on its own track in its own room."""
    random = torch.Generator().manual_seed(seed)
    tracks = random_tracks(Room(), b, seed)
    position, first, _ = tracks.line(torch.rand(b, generator=random) * tracks.count)
    half = torch.atan2(first[:, 1], first[:, 0]) / 2
    zero = torch.zeros(b)
    view = View(
        position,
        torch.stack((half.cos(), zero, zero, half.sin()), -1),
        moving * 3 * torch.randn(b, 3, generator=random),
        moving * 4 * torch.randn(b, 3, generator=random),
        torch.full((b,), 0.01),
    )
    return random_scenes(b, Room(), random), tracks, view, random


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


def test_corners_are_where_the_rays_say():
    """Going out through each corner's pixel, at its line's moment, has to lead to the corner."""
    scene, tracks, view, _ = setting(40)
    lens = Lens()
    c = find_corners(scene, tracks, view, lens)
    spots = c.spot.flatten(1, 2)
    start, way = view.looking(lens.rays(spots), view.line_time(spots[..., 1]))
    ahead = tracks.ahead
    right = torch.stack((-ahead[..., 1], ahead[..., 0], 0 * ahead[..., 0]), -1)
    top_left = tracks.middles - 0.2 * right - torch.tensor([0, 0, 0.2])
    miss = quat.cross(way, top_left.repeat_interleave(4, 1) - start).norm(dim=-1)
    miss = miss / way.norm(dim=-1)
    first = torch.zeros_like(c.seen)
    first[..., 0] = True
    good = (first & c.seen).flatten(1)
    assert good.sum() > 40
    assert miss[good].max() < 0.01  # metres


def test_gates_are_drawn_where_the_corners_are():
    """Just outside each corner there is board, and just inside there is the opening."""
    scene, tracks, view, _ = setting(60, moving=0.0)
    lens = Lens()
    c = find_corners(scene, tracks, view, lens)
    clear = c.seen & (c.size > 25)[..., None]
    assert clear.sum() > 100
    for step, board in ((3.0, True), (-3.0, False)):
        away = c.spot - c.middle[:, :, None]
        spot = c.spot + step * away / away.norm(dim=-1, keepdim=True)
        start, way = view.looking(lens.rays(spot.flatten(1, 2)), torch.zeros(60, 24))
        _, _, _, which = _gates(tracks, start, way)
        far = _gates(tracks, start, way)[0]
        own = torch.arange(6).repeat_interleave(4)
        on = (far < 1e5) & (which == own)
        assert (on[clear.flatten(1)] == board).float().mean() > 0.97


def test_furniture_in_front_hides_a_corner():
    scene, tracks, view, _ = setting(60)
    before = find_corners(scene, tracks, view, Lens()).seen
    row, gate, corner = before.nonzero()[0].tolist()
    middle, half = scene.box_middle.clone(), scene.box_half.clone()
    middle[row, 0] = (view.position[row] + tracks.middles[row, gate]) / 2
    half[row, 0] = 0.05 + (view.position[row] - tracks.middles[row, gate]).norm() / 8
    scene = replace(scene, box_middle=middle, box_half=half)
    after = find_corners(scene, tracks, view, Lens()).seen
    assert not after[row, gate, corner]
    others = torch.arange(60) != row
    assert (after[others] == before[others]).all()


def test_rays_stop_at_the_walls():
    scene, tracks, view, random = setting(20)
    way = torch.randn(20, 100, 3, generator=random)
    start = view.position[:, None].expand_as(way)
    end = start + way * nearest(scene, tracks, start, way)[..., None]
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
    scene, tracks, view, _ = setting(30)
    c = find_corners(scene, tracks, view, Lens())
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
    # Corners in neighbouring cells overwrite each other, so not quite nothing.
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
def test_the_saved_detector_finds_gates_in_rooms_it_never_saw():
    from air65.training.train_detector import GatePictures, test
    from air65.trials.evaluate import UNSEEN
    from air65.vision.detector import Detector

    score = test(
        Detector.load(DETECTOR).cuda(), GatePictures(64, UNSEEN, testing=True), 8, badness=0.05
    )
    print(f"\n{score}")
    assert score.found > 0.8 and score.real > 0.9 and score.middle_px < 1.0


@pytest.mark.xdist_group("gpu")
@pytest.mark.skipif(not torch.cuda.is_available(), reason="needs an NVIDIA GPU")
def test_the_saved_detector_finds_joints_among_pipes_it_never_saw():
    from air65.training.train_detector import test
    from air65.training.train_joints import JointPictures
    from air65.trials.evaluate import UNSEEN
    from air65.vision.detector import Detector

    score = test(
        Detector.load(JOINT_DETECTOR).cuda(),
        JointPictures(64, UNSEEN, testing=True),
        8,
        badness=0.05,
    )
    print(f"\n{score}")
    # A joint is smaller in a picture than a gate's corner, and more of what it names is none.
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
