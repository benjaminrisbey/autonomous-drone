"""That an interrupted training can go on."""

import pytest
import torch

from air65.pilots.policy import Policy
from air65.training.ppo import Progress, load_progress, save_progress


def test_progress_is_saved_and_loaded_whole(tmp_path):
    out = tmp_path / "p.pt"
    assert load_progress(out, "a") is None
    policy = Policy()
    adam = torch.optim.Adam(policy.parameters())
    policy.act(torch.randn(3, policy.inputs)).square().sum().backward()
    adam.step()
    state = policy.state_dict(), adam.state_dict()
    save_progress(out, Progress("a", *state, 3e-4, 12, 34.5))

    saved = load_progress(out, "a")
    assert saved is not None
    assert (saved.rate, saved.updates, saved.elapsed_s) == (3e-4, 12, 34.5)
    again = Policy()
    again.load_state_dict(saved.policy)
    adam_again = torch.optim.Adam(again.parameters())
    adam_again.load_state_dict(saved.adam)
    x = torch.randn(3, policy.inputs)
    for p, a in ((policy, adam), (again, adam_again)):
        a.zero_grad()
        p.act(x).square().sum().backward()
        a.step()
    torch.testing.assert_close(policy.act(x), again.act(x))


def test_progress_with_other_settings_is_refused(tmp_path):
    policy = Policy()
    adam = torch.optim.Adam(policy.parameters())
    state = policy.state_dict(), adam.state_dict()
    save_progress(tmp_path / "p.pt", Progress("a", *state, 1e-3, 1, 1.0))
    with pytest.raises(ValueError, match="other settings"):
        load_progress(tmp_path / "p.pt", "b")
