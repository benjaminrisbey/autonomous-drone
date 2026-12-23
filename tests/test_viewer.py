"""What the viewer page is sent."""

import math

import torch

from air65.viewer import laid_over

GATES = torch.tensor([[2.0, 0.0, -1.0], [0.0, 1.5, -1.2], [-2.0, 0.0, -0.8], [0.0, -1.5, -1.4]])


def moved(places: torch.Tensor, angle: float, shift: tuple[float, float, float]) -> torch.Tensor:
    c, s = math.cos(angle), math.sin(angle)
    return places @ torch.tensor([[c, s, 0.0], [-s, c, 0.0], [0.0, 0.0, 1.0]]) + torch.tensor(shift)


def test_a_map_that_only_drifted_lands_on_the_gates():
    angle, shift = 0.1, (0.2, -0.1, 0.05)
    drone = torch.tensor([0.5, 0.3, -1.0])
    headings = torch.tensor([[0.0], [1.0], [2.0], [3.0]])
    own = torch.cat((moved(GATES, angle, shift), headings + angle), -1)
    shown, place = laid_over(own, GATES, moved(drone[None], angle, shift)[0])
    assert torch.allclose(shown[:, :3], GATES, atol=1e-5)
    assert torch.allclose(shown[:, 3:], headings, atol=1e-5)
    assert torch.allclose(place, drone, atol=1e-5)  # and the drone with it


def test_a_gate_out_of_place_still_shows():
    own = torch.cat((GATES, torch.zeros(4, 1)), -1)
    own[0, 1] += 0.4
    shown = laid_over(own, GATES)[0]
    off = (shown[:, :3] - GATES).norm(dim=-1)  # the best fit shares it out a little
    assert off.argmax() == 0 and off[0] > 0.15


def test_a_map_with_few_gates():
    none = torch.zeros(0, 4)
    drone = torch.tensor([0.5, 0.3, -1.0])
    shown, place = laid_over(none, GATES, drone)
    assert len(shown) == 0 and torch.equal(place, drone)
    one = torch.tensor([[2.1, 0.1, -1.0, 0.5]])
    shown, place = laid_over(one, GATES, drone)
    assert torch.allclose(shown, torch.tensor([[2.0, 0.0, -1.0, 0.5]]), atol=1e-6)
    assert torch.allclose(place, drone - torch.tensor([0.1, 0.1, 0.0]), atol=1e-6)
    far = torch.tensor([[9.0, 9.0, -1.0, 0.5]])
    assert torch.equal(laid_over(far, GATES)[0], far)  # like none of the gates
