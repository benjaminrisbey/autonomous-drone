"""Where each drone of a test ended."""

import pytest
import torch

from air65.paths import SAVED
from air65.physics.sim import STICK_HZ
from air65.pilots.circuit_link import CIRCUIT_LOOK
from air65.pilots.policy import Policy
from air65.tracks.circuit import load
from air65.tracks.layouts import about
from air65.training.saving import save_weights
from air65.trials import racers
from air65.trials.places import FRAMES, Ending, Flown, fly
from air65.trials.racers import Given, Racers

# On the processor the simulator is made quick once for each number of drones, which takes some
# seconds. So these fly the same number, in one process.
pytestmark = pytest.mark.xdist_group("cpu")
DRONES, LAPS = 16, 2
PILOT = SAVED / "pipes.pt"
ON_THE_PROCESSOR = Given(device="cpu")


@pytest.fixture(scope="module")
def flown() -> tuple[Flown, list[float]]:
    """The test of a trained pilot with a few drones, and what was heard of it on the way."""
    heard: list[float] = []
    flying = Racers(PILOT, load(["track1"]), DRONES, ON_THE_PROCESSOR)
    return fly(flying, LAPS, heard.append), heard


def test_every_drone_finishes_or_ends_somewhere_on_its_way(flown):
    told, gates = flown[0], about("track1")["gates"]
    assert (told.drones, told.laps) == (DRONES, LAPS)
    assert told.finished + len(told.endings) == DRONES
    assert told.finished > 0
    for ending in told.endings:
        assert 0 <= ending.gate < gates
        assert 0 <= ending.lap < LAPS
        assert 0.0 < ending.after_s <= FRAMES / STICK_HZ
        assert len(ending.position) == 3
    assert sum(told.crashes_at(gates)) == sum(ending.crashed for ending in told.endings)


def test_as_many_finish_as_in_the_test_that_only_counts_them(flown):
    raced = racers.test(PILOT, "track1", n=DRONES, laps=LAPS, given=ON_THE_PROCESSOR)
    assert (raced.drones, raced.finished) == (DRONES, flown[0].finished)


def test_it_says_how_far_it_is_and_never_less_than_before(flown):
    heard = flown[1]
    assert heard == sorted(heard)
    assert {0.0} <= set(heard) <= {lap / LAPS for lap in range(LAPS)}


def test_no_drone_of_a_pilot_that_has_learnt_nothing_finishes(tmp_path):
    torch.manual_seed(0)
    save_weights(Policy(look=CIRCUIT_LOOK), tmp_path / "new.pt")
    told = fly(Racers(tmp_path / "new.pt", load(["track1"]), DRONES, ON_THE_PROCESSOR), LAPS)
    assert (told.finished, len(told.endings)) == (0, DRONES)
    assert {ending.lap for ending in told.endings} == {0}


def test_crashes_are_counted_at_the_gate_the_drone_was_on_its_way_to():
    somewhere = (0.0, 0.0, -1.0)
    endings = (
        Ending(crashed=True, gate=2, lap=0, after_s=1.0, position=somewhere),
        Ending(crashed=True, gate=2, lap=3, after_s=9.5, position=somewhere),
        Ending(crashed=True, gate=0, lap=1, after_s=4.0, position=somewhere),
        Ending(crashed=False, gate=3, lap=0, after_s=3.1, position=somewhere),  # it gave up
    )
    assert Flown(drones=5, laps=10, finished=1, endings=endings).crashes_at(4) == [1, 0, 2, 0]
