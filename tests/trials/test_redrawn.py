"""Drawing what the camera of a simulated flight saw afterwards."""

import numpy as np
import pytest
import torch

from air65.trials import logged_run
from air65.trials.backdrop import BACKDROP, scene
from air65.trials.redrawn import AT_ONCE, redrawn
from air65.vision.camera import HEIGHT, WIDTH, Lens, View
from air65.vision.real_rooms import HIGH, WIDE, RealRooms


@pytest.fixture
def room(tmp_path):
    """The file of a dark room, all of it 6 m away."""
    path = tmp_path / BACKDROP
    grey, far = torch.full((HIGH, WIDE, 3), 0.1), torch.full((HIGH, WIDE), 6.0)
    RealRooms.of("dark_room", grey, far, 1.5).save(path)
    return path


def test_the_room_stands_as_the_page_shows_it(room):
    drawn = scene(room)
    assert drawn.rooms.names == ("dark_room",)
    assert drawn.spot[0, 2] == pytest.approx(-1.5 * float(drawn.size[0]))


def test_a_pipe_is_drawn_where_the_lens_sees_it_and_the_last_few_pictures_are_not_forgotten(room):
    ends = [[1.5, -0.8, -1.0], [1.5, 0.8, -1.0]]
    count = AT_ONCE + 1
    told = {
        "track": {"pipes": [ends], "joints": ends},
        "lens": vars(Lens(tilt_deg=20.0)),
        "rows": {
            "position": [[0.0, 0.0, -1.0]] * 3,
            "attitude": [[1.0, 0.0, 0.0, 0.0]] * 3,
            "velocity": [[0.0, 0.0, 0.0]] * 3,
            "rate": [[0.0, 0.0, 0.0]] * 3,
        },
        "pictures": [{"at": 9}] * count,  # taken after the last row
    }
    threads = torch.get_num_threads()
    pictures = np.stack(list(redrawn(told, room)))
    assert torch.get_num_threads() == threads
    assert pictures.shape == (count, HEIGHT, WIDTH, 3)
    still = torch.zeros(1, 3)
    view = View(torch.tensor([[0.0, 0.0, -1.0]]), torch.eye(4)[:1], still, still, torch.zeros(1))
    middle = torch.tensor([[[1.5, 0.0, -1.0]]])
    x, y = view.find(middle, Lens(tilt_deg=20.0))[0][0, 0].round().int().tolist()
    column = pictures.astype(float).mean(axis=(0, 3))[:, x - 3 : x + 4].mean(1)
    other = np.abs(column - np.median(column))  # than the wall behind it
    assert abs(int(other.argmax()) - y) <= 3


def test_the_joints_that_were_found_say_how_far_the_camera_looks_up():
    joints = [[2.0, -0.6, -0.4], [2.0, 0.6, -0.4], [2.0, 0.0, -1.6]]
    count = 150
    rows = {
        "position": [[i / 200, 0.0, -1.0] for i in range(count)],
        "attitude": [[1.0, 0.0, 0.0, 0.0]] * count,
        "velocity": [[0.5, 0.0, 0.0]] * count,
        "rate": [[0.0, 0.0, 0.0]] * count,
    }
    state = (torch.tensor(rows[name]) for name in ("position", "attitude", "velocity", "rate"))
    view = View(*state, torch.full((count,), 0.009))
    spots = view.find(torch.tensor(joints).expand(count, -1, 3), Lens(tilt_deg=41.0))[0].tolist()
    pictures = [{"at": i, "marks": [[*spot, 0] for spot in s]} for i, s in enumerate(spots)]
    assert logged_run.lens_by(rows, pictures, joints).tilt_deg == 41.0
    assert logged_run.lens_by(rows, pictures[:20], joints) == Lens()  # too few to tell
