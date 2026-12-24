"""Where the playback window looks from, and the skin of its scanned room. No window is opened."""

import math

import numpy as np
import pytest
import torch

from air65.physics import quat
from air65.vision import camera

playback = pytest.importorskip(
    "air65.windows.playback", reason="needs the live group", exc_type=ImportError
)
hall = pytest.importorskip("air65.windows.hall", reason="needs the live group")
look = pytest.importorskip("air65.windows.look", reason="needs the live group")
solid = pytest.importorskip("air65.windows.solid", reason="needs the live group")
shine = pytest.importorskip("air65.windows.shine", reason="needs the live group")

LEVEL = np.array([1.0, 0.0, 0.0, 0.0])
CAME_FROM = np.array([-1.0, 0.0])  # it flies north


def at(vector):
    return np.array([vector.x, vector.y, vector.z])


def test_it_chases_from_behind_and_above_and_never_loses_the_drone():
    point = playback.Viewpoint()
    point.go("Chase")
    place = np.array([3.0, 2.0, -1.0])
    camera = point.camera(place, LEVEL, CAME_FROM, 0.02)
    assert at(camera.target) == pytest.approx([3.0, 1.0, 2.0])
    assert at(camera.position) == pytest.approx([2.45, 1.1925, 2.0])
    far = np.linalg.norm(at(camera.position) - at(camera.target))
    for _ in range(50):  # it turns round, and the camera glides after it
        place = place + np.array([0.0, 0.1, 0.0])
        camera = point.camera(place, LEVEL, np.array([0.0, -1.0]), 0.02)
        assert np.linalg.norm(at(camera.position) - at(camera.target)) == pytest.approx(far)
    assert camera.position.z < camera.target.z - 0.5


def test_on_board_it_looks_ahead_and_a_little_up():
    point = playback.Viewpoint()
    point.go("On board")
    camera = point.camera(np.array([0.0, 0.0, -1.0]), LEVEL, CAME_FROM, 0.02)
    look = at(camera.target) - at(camera.position)
    assert look[0] > 0 and look[1] > 0 and look[2] == pytest.approx(0.0)
    assert camera.up.y > 0


def test_the_free_view_goes_on_from_where_it_was():
    point = playback.Viewpoint()
    before = point.camera(np.array([1.0, 1.0, -1.0]), LEVEL, CAME_FROM, 0.02)
    point.go("Free")
    after = point.camera(np.array([9.0, 9.0, -1.0]), LEVEL, CAME_FROM, 0.02)
    assert at(after.position) == pytest.approx(at(before.position))
    old, new = (at(c.target) - at(c.position) for c in (before, after))
    assert new / np.linalg.norm(new) == pytest.approx(old / np.linalg.norm(old), abs=1e-5)


def test_the_skin_of_a_round_room_is_as_far_away_everywhere():
    spot = np.array([1.0, 2.0, -1.5])
    corners = hall.skin(np.full((12, 24), 0.5), spot, 0.3, 1.0)
    away = corners[:, :3] - [spot[0], -spot[2], spot[1]]
    assert np.linalg.norm(away, axis=1) == pytest.approx(2.0, rel=1e-5)
    assert corners[:, 3:].min() == 0.0 and corners[:, 3:].max() == 1.0
    ceiling = corners[corners[:, 4] == 0.0]
    assert ceiling[:, 1] == pytest.approx(3.5)
    # The middle of the panorama is where its own north is, turned by 0.3 in the room.
    ahead = corners[(corners[:, 3] == 0.5) & (corners[:, 4] == 0.5)][0, :3]
    assert ahead == pytest.approx([1 + 2 * math.cos(0.3), 1.5, 2 + 2 * math.sin(0.3)], abs=1e-5)


def test_the_lens_puts_things_where_the_simulated_camera_does():
    told = {"diagonal_deg": 155.0, "bend": 0.05, "middle_x": 163.0, "middle_y": 118.0}
    attitude = np.array([0.9, 0.2, -0.3, 0.1])
    attitude /= np.linalg.norm(attitude)
    ahead, over = (playback.in_raylib(way) for way in playback.looking(attitude))
    here = np.array([0.3, -0.2, -1.0])
    seen = look.Look.aboard(playback.in_raylib(here), ahead, over, 4 / 3, told)
    ways = np.random.default_rng(0).normal(size=(200, 3))
    w, x, y, z = torch.tensor(attitude, dtype=torch.float64)
    turned = quat.rotate(torch.stack((w, x, y, z)).expand(200, 4), torch.tensor(ways))
    shares, straight = seen.see((here + turned.numpy()) * (1, 1, -1) @ np.eye(3)[[0, 2, 1]])
    pixels, _ = camera.Lens(**told).pixels(torch.tensor(ways)[None])
    # 180 of its 240 lines are shown, and with this shape as large a share of the columns.
    wanted = (pixels[0].numpy() - (40, 30)) / (240, 180)
    front = straight > -0.9  # right behind it, every way is one
    assert front.sum() > 150
    assert shares[front] == pytest.approx(wanted[front], abs=1e-3)


def test_a_plain_camera_sees_the_middle_in_the_middle():
    seen = look.Look.plain(np.array([0.0, 1.0, 0.0]), np.array([2.0, 1.0, 0.0]), 90.0, 2.0)
    shares, straight = seen.see(np.array([[2.0, 1.0, 0.0], [1.0, 2.0, 0.0], [1.0, 1.0, 2.0]]))
    assert shares == pytest.approx(np.array([[0.5, 0.5], [0.5, 0.0], [1.0, 0.5]]))
    assert straight[0] == pytest.approx(1.0)


def test_the_slider_has_every_speed_and_keeps_to_the_true_one():
    assert playback.speed_at(-1) == pytest.approx(0.1)
    assert playback.speed_at(2) == pytest.approx(4.0)
    middle = playback.share_of(1.0)
    assert playback.speed_at(middle + 0.02) == playback.speed_at(middle - 0.02) == 1.0
    assert playback.speed_at(playback.share_of(0.3)) == pytest.approx(0.3)


def test_a_joint_holds_the_ends_of_its_pipes():
    corners = solid.pipework(np.array([[[0, 0, 0], [0, 0, -1.0]]]), np.array([[0, 0, -1.0]]))
    pink = corners[corners[:, 6] != corners[:, 7]]
    assert corners[:, 1].min() == pytest.approx(0.0) and corners[:, 1].max() > 1.0
    assert corners[corners[:, 11] == 0][:, 9].max() == pytest.approx(1.0)  # metres along the pipe
    assert pink[:, 1].min() == pytest.approx(0.95)


def test_the_light_of_a_room_falls_on_the_pipes():
    even = np.full((90, 180, 3), 0.4, dtype=np.float32)
    assert shine.soft(even) == pytest.approx(np.full((32, 64, 3), 0.4), abs=0.01)
    even[12:18, 120:128] = 60.0  # a lamp 60 degrees up, and as far to the right of north
    way, share = shine.lamp(even)
    up, across = math.degrees(math.asin(-way[2])), math.degrees(math.atan2(way[1], way[0]))
    assert (up, across) == (pytest.approx(60, abs=4), pytest.approx(68, abs=6))
    assert 0.3 < share < 1.0
    lit = shine.soft(even)
    assert lit[5].mean() > 1.5 * lit[-5].mean()  # what faces up gets more of it


def test_a_smaller_panorama_is_as_bright():
    light = np.random.default_rng(0).random((720, 1440, 3)).astype(np.float32)
    small = shine.smaller(light, 32, 64)
    assert small.shape == (32, 64, 3)
    assert small.mean() == pytest.approx(light.mean(), abs=1e-3)
