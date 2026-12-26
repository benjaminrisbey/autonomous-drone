"""Testing a pilot on circuits of pipes."""

import pytest

from air65.paths import SAVED
from air65.tracks.circuit import load
from air65.trials import racers

PIPES, GIVEN = SAVED / "pipes.pt", racers.Given(device="cpu")


def test_circuits_flown_together_give_what_each_gives_alone():
    names, n = ("track2", "track1"), 40
    together = racers.test_all(PIPES, names, n, laps=3, given=GIVEN)
    assert [raced.circuit for raced in together] == list(names)
    for raced in together:
        alone = racers.test(PIPES, raced.circuit, n, laps=3, given=GIVEN)
        assert (raced.drones, raced.laps) == (alone.drones, alone.laps) == (n, 3)
        # Other drones, so not quite the same. This pilot learned both circuits.
        assert min(raced.finished, alone.finished) > 0.4 * n
        assert raced.run_s == pytest.approx(alone.run_s, rel=0.05)
        assert raced.best_lap_s < raced.run_s / 3 * 1.02 and raced.best_run_s <= raced.run_s
        assert raced.fastest_mps == pytest.approx(alone.fastest_mps, rel=0.25)


def test_the_details_of_a_test_agree_with_what_its_line_says():
    n, laps = 40, 3
    raced = racers.test(PIPES, "track1", n, laps, given=GIVEN)
    more = raced.details
    assert more and more.circuit == "track1"
    unfinished = n - raced.finished
    assert unfinished, "this seed has none that crash, so nothing is tested of them"
    assert 0 < more.crashed <= unfinished and more.first_lap <= unfinished
    assert more.gate and 1 <= more.gate <= 12 and 1 <= more.at_gate <= unfinished
    assert more.quarter_s and more.three_quarters_s and more.slowest_s
    assert raced.best_run_s <= more.quarter_s <= raced.run_s <= more.three_quarters_s
    assert more.three_quarters_s <= more.slowest_s
    assert more.human_s == pytest.approx(10.667)
    assert more.beat_human is not None and raced.finished / 4 < more.beat_human <= raced.finished
    assert len(more.fastest_laps_s) == 3
    assert sum(more.fastest_laps_s) == pytest.approx(raced.best_run_s, abs=0.01)
    assert min(more.fastest_laps_s) >= raced.best_lap_s - 0.001
    assert more.best_lap and 1 <= more.best_lap <= laps
    assert more.best_lap_mps and more.best_lap_mps <= raced.fastest_mps + 0.01


def test_a_gate_has_no_number_across_several_circuits():
    more = racers.test(PIPES, "unseen", 6, 1, GIVEN, load(["track1", "track2"])).details
    assert more
    assert (more.gate, more.at_gate) == (None, 0)
    assert (more.human_s, more.beat_human) == (None, None)
