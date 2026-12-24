"""A detector's training: what it writes down about itself, and how what it taught is scored."""

import math
from dataclasses import replace
from typing import override

import pytest
import torch
from torch import Tensor

from air65.training import train_detector
from air65.training.labels import RealPictures
from air65.training.train_detector import GatePictures
from air65.training.train_joints import JointPictures
from air65.vision.camera import HEIGHT, WIDTH
from air65.vision.detector import CELL, Detector, wanted
from air65.vision.real_rooms import HIGH, WIDE, RealRooms
from shared import some_labels


def test_a_progress_file_calls_the_pictures_what_it_always_has():
    """A training is only resumed with the kind of pictures it began with, and the dashboard shows
    which. Both go by this name, so it stays when a class gets another."""
    assert GatePictures.known_as == "Pictures"
    assert JointPictures.known_as == "JointPictures"


class Blind(Detector):
    """Is sure that there is nothing in any picture, as one that has hardly been taught."""

    @override
    def forward(self, pictures: Tensor) -> Tensor:
        answer = torch.zeros(len(pictures), 5, HEIGHT // CELL, WIDTH // CELL)
        answer[:, 0] = -20.0
        return answer


def test_a_detector_that_finds_nothing_is_scored_as_that(tmp_path):
    """A training of a few seconds used to end with an error of torch's here, after it had saved
    what it had: nothing found is nothing to take the distances of."""
    some_labels(20, 3).save(tmp_path / "a.pt")
    marked = RealPictures([tmp_path / "a.pt"], 4, 0, "cpu", testing=True)
    score = train_detector.test(Blind(), marked, batches=2)
    assert score.pictures == 8
    assert score.found == 0 and score.real == 0 and score.together == 0
    assert math.isnan(score.middle_px) and math.isnan(score.worst_px)
    assert str(score).startswith("found 0.0 % (")


def test_every_other_picture_is_of_pipes_in_a_real_room():
    """Here the real room is green all over and the light in it white, so it is easy to tell."""
    green = torch.tensor([0.02, 1.0, 0.02]).expand(HIGH, WIDE, 3)
    room = RealRooms.of("green", green, torch.full((HIGH, WIDE), 30.0), 1.5)
    room = replace(room, shade=RealRooms.of("", green * 0 + 1, 1 / room.near[0], 1.5).shade)
    pictures = JointPictures(8, 3, flying=16, rooms=room, device="cpu")
    light, corners = pictures.light()
    assert light.shape == (8, 3, HEIGHT, WIDTH) and len(corners.seen) == 8
    greens = (light[:, 1] > 5 * light[:, 0]).float().mean((1, 2))
    assert (greens[4:] > 0.5).all() and (greens[:4] < 0.5).all()

    # The joints are where it says. Some are hardly wider than a pixel, so it may be the next one.
    find, _ = wanted(corners)
    picture, joint, _ = find[4:].nonzero(as_tuple=True)
    assert len(picture) > 5
    column, row = corners.spot[4:][picture, joint, 0].long().unbind(-1)
    redder = torch.nn.functional.max_pool2d(light[4:, 0] - light[4:, 1], 3, 1, 1)
    assert (redder[picture, row, column] > 0).all()


def test_gates_stand_in_made_up_rooms_only():
    far = torch.full((HIGH, WIDE), 5.0)
    room = RealRooms.of("a", torch.ones(HIGH, WIDE, 3), far, 1.5)
    pictures = GatePictures(2, 3, testing=True, flying=4, rooms=room, device="cpu")
    with pytest.raises(ValueError, match="only pipes"):
        pictures.light()
