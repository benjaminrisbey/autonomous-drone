"""A detector's training: what it writes down about itself, and how what it taught is scored."""

import math
from typing import override

import torch
from torch import Tensor

from air65.training import train_detector
from air65.training.labels import RealPictures
from air65.training.train_detector import GatePictures
from air65.training.train_joints import JointPictures
from air65.vision.camera import HEIGHT, WIDTH
from air65.vision.detector import CELL, Detector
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
