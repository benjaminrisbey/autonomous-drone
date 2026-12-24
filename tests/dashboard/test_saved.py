"""Reading what a training saves beside its log."""

import hashlib

import torch

from air65.dashboard import lessons, saved
from air65.pilots.circuit_link import CIRCUIT_LOOK
from air65.pilots.policy import HISTORY
from air65.training.train_circuit import Lesson
from shared import there


def test_what_a_training_goes_on_from_says_how_far_it_is_and_what_it_was_told(left):
    pilot = left.saved("p", Lesson(("track1",), updates=1500), updates=600, elapsed_s=1234.5)
    progress = there(saved.progress(pilot.with_suffix(".progress")))
    assert (progress.updates, progress.elapsed_s) == (600, 1234.5)
    assert progress.settings["updates"] == 1500
    assert progress.settings["circuits"] == ["track1"]


def test_what_a_detectors_training_goes_on_from_is_read_too(tmp_path):
    path = tmp_path / "d.progress"
    told = [30.0, 256, 0, "Pictures", None]
    torch.save({"settings": told, "updates": 340, "elapsed_s": 120.0, "student": {}}, path)
    progress = there(saved.progress(path))
    assert (progress.settings["minutes"], progress.settings["batch"]) == (30.0, 256)
    assert (progress.updates, progress.elapsed_s) == (340, 120.0)


def test_settings_that_cannot_be_read_are_kept_as_they_were_saved(tmp_path):
    path = tmp_path / "p.progress"
    torch.save({"settings": "learn(fast)!", "updates": 5, "elapsed_s": 1.0}, path)
    assert there(saved.progress(path)).settings == {lessons.UNNAMED: ["learn(fast)!"]}


def test_a_file_that_is_missing_cut_short_or_not_a_trainings_says_nothing(left, tmp_path):
    pilot = left.saved("p", Lesson(("track1",)), updates=5)
    whole = pilot.with_suffix(".progress").read_bytes()
    cut, words, other = (tmp_path / name for name in ("cut", "words", "other"))
    cut.write_bytes(whole[: len(whole) // 2])
    words.write_text("not what a training saves", encoding="utf-8")
    torch.save([1, 2, 3], other)
    for path in (cut, words, other, tmp_path / "missing"):
        assert saved.progress(path) is None
        assert saved.shapes(path) is None


def test_a_file_is_known_again_by_its_fingerprint(tmp_path):
    file = tmp_path / "p.pt"
    file.write_bytes(b"one")
    assert saved.fingerprint(file) == hashlib.sha256(b"one").hexdigest()
    file.write_bytes(b"another")
    assert saved.fingerprint(file) == hashlib.sha256(b"another").hexdigest()
    file.unlink()
    assert saved.fingerprint(file) is None


def test_the_tables_of_a_saved_pilot_are_listed_by_name(left):
    shapes = there(saved.shapes(left.saved("p", Lesson(("track1",)), updates=5)))
    assert shapes["act.0.weight"][1] == CIRCUIT_LOOK + 4 * HISTORY
    assert shapes["log_std"] == (4,)
    assert all(isinstance(size, int) for shape in shapes.values() for size in shape)
