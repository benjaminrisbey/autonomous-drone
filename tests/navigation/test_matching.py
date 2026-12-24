"""Telling which answer of the detector is which point."""

import pytest
import torch

from air65.navigation.matching import tell_apart
from air65.vision.detector import Found

SPOTS = torch.tensor([[60.0, 60.0], [90.0, 65.0], [200.0, 80.0], [230.0, 180.0], [80.0, 190.0]])


def told(
    seen: torch.Tensor, moved: tuple[float, float] = (0.0, 0.0), doubt_px: float = 0.0
) -> list[int | None]:
    """For each of the SPOTS, which of the spots `seen` it is said to be, if any. All of them are
    out by `moved`, and it doubts by `doubt_px` where the whole picture is."""
    k = len(SPOTS)
    everywhere = torch.eye(2).repeat(k, k) * doubt_px**2
    found = Found(seen[None], seen[None], torch.ones(1, len(seen)))
    spot = SPOTS[None] - torch.tensor(moved)
    every = torch.ones(1, k, dtype=torch.bool)
    which, paired = tell_apart(found, spot, everywhere[None], torch.ones(1, k), every)
    return [int(w) if p else None for w, p in zip(which[0], paired[0], strict=True)]


def test_each_answer_goes_to_its_point_in_any_order():
    assert told(SPOTS) == [0, 1, 2, 3, 4]
    assert told(SPOTS.flip(0)) == [4, 3, 2, 1, 0]


def test_all_are_moved_together_when_the_drone_is_further_out_than_two_points_are_apart():
    # The first is now nearest to the second one's spot.
    assert told(SPOTS, moved=(30.0, 5.0), doubt_px=20.0) == [0, 1, 2, 3, 4]


@pytest.mark.parametrize("moved", [(0.0, 0.0), (30.0, 5.0)])
def test_what_is_made_up_belongs_to_nothing(moved):
    made_up = torch.tensor([[150.0, 130.0], [20.0, 220.0]])
    seen = torch.cat((made_up, SPOTS[[1, 2, 4]]))
    assert told(seen, moved, doubt_px=20.0) == [None, 2, 3, None, 4]


def test_a_lone_answer_counts_only_if_it_is_clear_which_point_it_is():
    alone = SPOTS[:1]
    assert told(alone, doubt_px=1.0) == [0, None, None, None, None]
    assert told(alone, doubt_px=40.0) == [None] * 5  # it may be the second one, or made up


def test_a_point_just_outside_the_picture_may_still_be_the_one_that_is_seen():
    # It is expected 8 pixels left of the edge, and all the others where they are.
    at_the_edge = torch.tensor([[2.0, 120.0]])
    spot = torch.cat((SPOTS, torch.tensor([[-8.0, 120.0]])))
    k = len(spot)
    found = Found(at_the_edge[None], at_the_edge[None], torch.ones(1, 1))
    shared = torch.eye(2 * k)[None] * 6.0**2
    every = torch.ones(1, k, dtype=torch.bool)
    which, paired = tell_apart(found, spot[None], shared, torch.ones(1, k), every)
    assert paired.tolist() == [[False] * 5 + [True]] and which[0, 5] == 0


def test_what_ought_to_be_in_view_as_well_tells_which_point_a_lone_answer_is():
    # If it were one of the others, which are expected just outside, the first would be seen too.
    spot = torch.tensor([[304.0, 105.0], [328.0, 105.0], [330.0, 125.0]])
    alone, k = torch.tensor([[312.0, 105.0]]), len(spot)
    found = Found(alone[None], alone[None], torch.ones(1, 1))
    everywhere = torch.eye(2).repeat(k, k)[None] * 10.0**2
    every = torch.ones(1, k, dtype=torch.bool)
    which, paired = tell_apart(found, spot[None], everywhere, torch.ones(1, k), every)
    assert paired.tolist() == [[True, False, False]] and which[0, 0] == 0


def test_a_picture_with_nothing_in_it_says_nothing():
    found = Found(SPOTS[None], SPOTS[None], torch.zeros(1, len(SPOTS)))
    k = len(SPOTS)
    every = torch.ones(1, k, dtype=torch.bool)
    _, paired = tell_apart(
        found, SPOTS[None], torch.zeros(1, 2 * k, 2 * k), torch.ones(1, k), every
    )
    assert not paired.any()
