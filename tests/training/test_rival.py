"""Giving a training up that falls far behind an earlier one."""

import math
import sys
from pathlib import Path

import pytest
import torch

from air65.physics.sim import Sim
from air65.training import ppo, train_circuit
from air65.training.logs import Log, Step
from air65.training.ppo import Crashes, line_of_progress
from air65.training.rival import FellBehind, Rival, lost
from air65.training.train_circuit import main
from air65.trials.details import Details
from air65.trials.racers import Raced

NOBODY = Details("track1", 8, 8, 1, 8, None, None, None, 10.667, 0, [], False, None, None, False)
RACED = Raced("track1", 8, 10, 0, math.nan, math.inf, math.inf, 13.5, NOBODY)
TESTED = str(Raced("track1", 1000, 10, 950, 9.5, 8.5, 2.8, 13.5))


def line(update: int, crashes: float, gave_up: float = 0.0) -> str:
    """A drone passes two gates a second."""
    return line_of_progress(2.0 * update, update, 1e6, (5.0, 2.0, crashes, gave_up), 0.3, 1e-4)


def steps(*crashes_at: tuple[int, float]) -> list[Step]:
    log = Log()
    for update, crashes in crashes_at:
        log.take(line(update, crashes))
    return log.steps


@pytest.fixture
def earlier(tmp_path: Path) -> Path:
    """The log of a training of 1,000 updates that loses fewer flights the longer it goes on."""
    path = tmp_path / "earlier.log"
    lines = [line(update, 0.2 - 0.00018 * update) for update in range(10, 1001, 10)]
    path.write_text("\n".join([*lines, TESTED]), encoding="utf-8")
    return path


def test_flights_lost_at_a_gate_are_those_of_the_last_few_lines():
    log = Log()
    for each in (line(40, 0.9), line(97, 0.1, 0.02), line(99, 0.2, 0.04), line(101, 0.9)):
        log.take(each)
    assert lost(log.steps, 200, 0.5) == pytest.approx((0.12 + 0.24) / 4.0)
    assert lost(log.steps, 200, 0.4) is None


@pytest.mark.parametrize(
    ("update", "crashes", "behind"),
    [
        (240, 0.9, False),  # not half of it is over
        (260, 0.25, False),  # the earlier one lost 0.11 a second when 52 % of it was over
        (260, 0.3, True),
        (490, 0.08, True),  # and 0.03 near its end
    ],
)
def test_it_is_compared_with_the_same_point_of_the_earlier_one(earlier, update, crashes, behind):
    now = steps((update - 5, crashes), (update, crashes))
    if behind:
        with pytest.raises(FellBehind, match=r"^gave up after .*earlier\.log lost .* --resume"):
            Rival(earlier).check(now, 500)
    else:
        Rival(earlier).check(now, 500)


def test_only_a_pilots_training_that_got_to_its_end_can_be_the_rival(monkeypatch, tmp_path, capsys):
    path = tmp_path / "stopped.log"
    path.write_text(line(10, 0.1), encoding="utf-8")
    monkeypatch.setattr(sys, "argv", ["air65", "--rival", str(path)])
    with pytest.raises(SystemExit):
        main()
    assert "stopped.log is not the log of a pilot's training" in capsys.readouterr().err


def test_a_crash_costs_as_much_as_at_the_end():
    assert [Crashes().settled(spent) for spent in (0.0, 0.69, 0.7)] == [False, False, True]
    assert Crashes(first=-5.0, last=-5.0).settled(0.0)


def test_a_training_that_falls_behind_ends_and_can_go_on(monkeypatch, tmp_path, capsys):
    earlier, out = tmp_path / "earlier.log", tmp_path / "p.pt"
    earlier.write_text("\n".join([*(line(u, 0.0) for u in range(1, 21)), TESTED]))
    monkeypatch.setattr(train_circuit, "FastSim", Sim)
    monkeypatch.setattr(torch, "compile", lambda function: function)
    monkeypatch.setattr(ppo, "SHOW_EVERY_S", 0.0)  # a line after every update
    monkeypatch.setattr(train_circuit, "test_all", lambda *_, **__: [RACED])
    fly = ppo.Learner.fly

    # So few drones that know nothing may reach no gate at all.
    def crashing(learner: ppo.Learner) -> None:
        fly(learner)
        learner.tally[1:3] += 100.0

    monkeypatch.setattr(ppo.Learner, "fly", crashing)
    typed = ["air65", "--circuits", "track1", "--drones", "8", "--updates", "10", "--out", str(out)]
    monkeypatch.setattr(sys, "argv", [*typed, "--rival", str(earlier)])
    main()
    said = capsys.readouterr().out
    # From scratch a crash costs the full price from 70 % on: the first update after that counts.
    assert "gave up after 80 % of its updates" in said and "clean laps" not in said
    monkeypatch.setattr(sys, "argv", [*typed, "--resume"])
    main()
    assert "0 of 8 flew 10 clean laps" in capsys.readouterr().out
