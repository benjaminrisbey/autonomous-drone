"""What the policy is told, its sticks, and that the saved one still flies."""

import math

import pytest
import torch

from air65.paths import SAVED
from air65.physics.params import AIR65
from air65.physics.sim import Sim
from air65.pilots.policy import LOOK, Policy, look, policy_input, to_sticks
from air65.pilots.real import EXACT, REAL
from air65.tracks.course import Room, Tracks, oval, random_tracks
from air65.tracks.race import Race

FIRST = SAVED / "first.pt"
REAL_LIFE = SAVED / "real.pt"


def turned(tracks: Tracks, angle: float, shift: torch.Tensor) -> Tracks:
    """The same tracks, turned round the vertical and moved along the floor."""
    c, s = math.cos(angle), math.sin(angle)
    turn = torch.tensor([[c, -s, 0], [s, c, 0], [0, 0, 1]], dtype=tracks.middles.dtype)
    return Tracks(
        tracks.room, tracks.middles @ turn.T + shift, tracks.headings + angle, tracks.count
    )


def test_is_not_told_where_in_the_room_it_is():
    n = 50
    tracks = random_tracks(Room(), n, dtype=torch.float64)
    moved = turned(tracks, 1.1, torch.tensor([0.7, -0.4, 0.0], dtype=torch.float64))
    told = []
    for course in (tracks, moved):
        race = Race(Sim(AIR65, n, dtype=torch.float64), course)
        race.start_on_floor(
            torch.ones(n, dtype=torch.bool), torch.arange(n), torch.full((n,), 0.4).double()
        )
        told.append(look(race, race.mine))
    assert told[0].shape == (n, LOOK)
    torch.testing.assert_close(told[0], told[1])
    assert told[0].abs().max() < 2.5


def test_sees_the_next_gate_ahead():
    race = Race(Sim(AIR65, 1), oval(Room()))
    # Two metres before gate 2, level with it, and facing through it.
    middle, ahead = race.tracks.middles[0, 2], race.tracks.ahead[0, 2]
    back = torch.cat((ahead * 2, torch.zeros(1)))
    half = race.tracks.headings[0, 2] / 2
    attitude = torch.stack((torch.cos(half), half * 0, half * 0, torch.sin(half)))
    race.begin(torch.tensor([True]), torch.tensor([0]), torch.tensor([1.6]))
    race.sim.reset(position=(middle - back)[None], attitude=attitude[None])
    seen = look(race, race.mine)[0]
    torch.testing.assert_close(seen[11:17], torch.tensor([0.4, 0, 0, 1, 0, 0]), atol=1e-5, rtol=0)


def test_sticks_stay_in_range():
    sticks = to_sticks(20 * torch.randn(1000, 4))
    assert sticks[:, :3].abs().max() == 1.0
    assert sticks[:, 3].min() == 0.0 and sticks[:, 3].max() == 1.0


@pytest.mark.xdist_group("gpu")
@pytest.mark.skipif(not torch.cuda.is_available(), reason="needs an NVIDIA GPU")
def test_the_first_policy_flies_tracks_it_never_saw():
    from air65.trials.evaluate import evaluate

    result = evaluate(FIRST, conditions=EXACT)
    print(f"\n{result}")
    assert result.finished >= 0.95 * result.drones


@pytest.mark.xdist_group("gpu")
@pytest.mark.skipif(not torch.cuda.is_available(), reason="needs an NVIDIA GPU")
def test_the_real_life_policy_copes_with_delays_errors_and_different_drones():
    from air65.trials.evaluate import evaluate

    result = evaluate(REAL_LIFE, conditions=REAL)
    print(f"\n{result}")
    assert result.finished >= 0.95 * result.drones


def test_remembering_more_changes_nothing_at_first():
    short = Policy(8)
    for weights in short.parameters():
        torch.nn.init.normal_(weights, std=0.1)
    longer = short.remembering(12)
    seen, actions, truth = torch.randn(64, LOOK), torch.randn(64, 12, 4), torch.randn(64, LOOK)
    told, told_more = policy_input(seen, actions[:, :8]), policy_input(seen, actions)
    torch.testing.assert_close(longer.act(told_more), short.act(told))
    torch.testing.assert_close(
        longer.judge(torch.cat((told_more, truth), 1)), short.judge(torch.cat((told, truth), 1))
    )
    with pytest.raises(ValueError, match="already remembers 12"):
        longer.remembering(8)
