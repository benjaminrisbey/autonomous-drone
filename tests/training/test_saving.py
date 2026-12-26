"""That what a training has reached is saved whole, and never over what another one has reached."""

import pytest
import torch
from torch import nn

from air65.training.saving import alone, save_weights, write_whole


def test_a_file_is_replaced_as_a_whole_and_nothing_is_left_beside_it(tmp_path):
    path = tmp_path / "runs" / "p.pt"
    for number in (1, 2):
        write_whole({"number": number}, path)
        assert torch.load(path, weights_only=True) == {"number": number}
    assert list(path.parent.iterdir()) == [path]


def test_what_cannot_be_saved_leaves_what_was_there(tmp_path):
    path = tmp_path / "p.pt"
    write_whole({"number": 1}, path)
    with pytest.raises(AttributeError):
        write_whole({"number": lambda: 2}, path)
    assert torch.load(path, weights_only=True) == {"number": 1}


def test_two_trainings_cannot_save_to_one_name_at_once(tmp_path):
    out = tmp_path / "runs" / "p.pt"
    refused = pytest.raises(FileExistsError, match="another training is saving to")
    with alone(out), alone(out.with_name("q.pt")), refused, alone(out):
        pytest.fail("both of them may save to it")
    with alone(out):
        pass  # it is free again


def test_a_network_that_broke_down_is_not_saved_over_a_good_one(tmp_path):
    network, out = nn.Linear(2, 2), tmp_path / "p.pt"
    save_weights(network, out)
    good = torch.load(out, weights_only=True)
    network.bias.data[1] = torch.nan
    with pytest.raises(FloatingPointError, match="is from before that"):
        save_weights(network, out)
    assert torch.equal(torch.load(out, weights_only=True)["bias"], good["bias"])
