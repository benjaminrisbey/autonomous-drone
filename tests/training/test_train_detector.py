"""What a detector's training writes down about itself."""

from air65.training.train_detector import GatePictures
from air65.training.train_joints import JointPictures


def test_a_progress_file_calls_the_pictures_what_it_always_has():
    """A training is only resumed with the kind of pictures it began with, and the dashboard shows
    which. Both go by this name, so it stays when a class gets another."""
    assert GatePictures.known_as == "Pictures"
    assert JointPictures.known_as == "JointPictures"
