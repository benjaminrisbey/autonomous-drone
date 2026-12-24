"""Where the playback window looks from, and the skin of its scanned room. No window is opened."""

import math

import numpy as np
import pytest

playback = pytest.importorskip(
    "air65.windows.playback", reason="needs the live group", exc_type=ImportError
)
hall = pytest.importorskip("air65.windows.hall", reason="needs the live group")

LEVEL = np.array([1.0, 0.0, 0.0, 0.0])
CAME_FROM = np.array([-1.0, 0.0])  # it flies north


def at(vector):
    return np.array([vector.x, vector.y, vector.z])


def test_it_chases_from_behind_and_above_and_never_loses_the_drone():
    point = playback.Viewpoint()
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
