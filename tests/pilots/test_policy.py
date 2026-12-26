"""A policy's sticks, and what it keeps when it learns more or is loaded."""

import pytest
import torch

from air65.pilots.inputs import CIRCUIT_LOOK
from air65.pilots.policy import Policy, policy_input, to_sticks


def test_sticks_stay_in_range():
    sticks = to_sticks(20 * torch.randn(1000, 4))
    assert sticks[:, :3].abs().max() == 1.0
    assert sticks[:, 3].min() == 0.0 and sticks[:, 3].max() == 1.0


def test_remembering_more_changes_nothing_at_first():
    short = Policy(8)
    for weights in short.parameters():
        torch.nn.init.normal_(weights, std=0.1)
    longer = short.remembering(12)
    seen, truth = torch.randn(2, 64, CIRCUIT_LOOK)
    actions = torch.randn(64, 12, 4)
    told, told_more = policy_input(seen, actions[:, :8]), policy_input(seen, actions)
    torch.testing.assert_close(longer.act(told_more), short.act(told))
    torch.testing.assert_close(
        longer.judge(torch.cat((told_more, truth), 1)), short.judge(torch.cat((told, truth), 1))
    )
    with pytest.raises(ValueError, match="already remembers 12"):
        longer.remembering(8)


def test_a_policy_of_another_kind_is_refused(tmp_path):
    """Such as those for free-standing square gates, which were told fewer numbers."""
    torch.save(Policy(look=CIRCUIT_LOOK - 40).state_dict(), tmp_path / "other.pt")
    with pytest.raises(ValueError, match="no pilot for pipes"):
        Policy.load(tmp_path / "other.pt")
