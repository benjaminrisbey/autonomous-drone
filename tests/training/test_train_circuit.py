"""What a training on circuits is made of, and that an interrupted one can go on."""

import pytest
import torch

from air65.physics.params import AIR65, FACTORY_TUNE, RACING_II_TUNE
from air65.pilots.circuit_link import CIRCUIT_LOOK
from air65.pilots.options import tuned
from air65.pilots.policy import HISTORY, Policy
from air65.pilots.real import EXACT, REAL
from air65.training.history import History
from air65.training.ppo import load_progress, save_policy, save_progress
from air65.training.train_circuit import Lesson, _lesson, _parser, train
from air65.trials import racers


def lesson_for(command: str) -> Lesson:
    return _lesson(_parser().parse_args(command.split()))


def test_options_for_a_real_drone():
    lesson = lesson_for(
        "--circuits track2 --tune air65-ii-racing --video 3 6 --sticks 1 3 --remember 12"
    )
    assert lesson.circuits == ("track2",)
    assert tuned(lesson.tune).controller == RACING_II_TUNE
    assert tuned(lesson.tune).quad == AIR65.quad
    assert lesson.conditions.video_frames == (3, 6)
    assert lesson.conditions.stick_frames == (1, 3)
    assert lesson.conditions.gate_off_m == REAL.gate_off_m
    assert lesson.policy().history == 12


def test_without_options_nothing_is_different():
    lesson = lesson_for("--circuits track1")
    assert lesson == Lesson(("track1",))
    assert tuned(lesson.tune) == AIR65
    assert tuned("air65").controller == FACTORY_TUNE
    assert lesson_for("--exact").conditions == EXACT


def test_goes_on_from_a_saved_policy_and_can_remember_more(tmp_path):
    saved = Policy(look=CIRCUIT_LOOK)
    save_policy(saved, tmp_path / "p.pt")
    same = Lesson(("track1",), carry_on=tmp_path / "p.pt").policy()
    torch.testing.assert_close(same.state_dict(), saved.state_dict())
    assert Lesson(("track1",), carry_on=tmp_path / "p.pt", remember=12).policy().history == 12


@pytest.mark.xdist_group("gpu")
@pytest.mark.skipif(not torch.cuda.is_available(), reason="needs an NVIDIA GPU")
def test_a_training_goes_on_where_it_was_interrupted(tmp_path):
    out, kept = tmp_path / "p.pt", tmp_path / "p.history"
    lesson = Lesson(("track1", "track2"), updates=3, drones=64, tune="air65-ii-racing", remember=12)
    train(lesson, out, keep_history=kept)
    assert [copy.updates for copy in History.load(kept).copies] == [0, 3]

    progress = load_progress(out, repr(lesson))
    progress.updates = 2
    save_progress(out, progress)
    train(lesson, out, resume=True, keep_history=kept)
    assert load_progress(out, repr(lesson)).updates == 3
    assert [copy.updates for copy in History.load(kept).copies] == [0, 3]
    assert Policy.load(out, CIRCUIT_LOOK).history == 12 != HISTORY

    raced = racers.test(out, "track1", n=16, conditions=lesson.conditions, drone=tuned(lesson.tune))
    assert (raced.drones, raced.finished) == (16, 0)  # it has hardly learned anything
