"""Testing a pilot on circuits of pipes."""

import pytest

from air65.paths import SAVED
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
