"""Real rooms from panoramas. Here they are boxes, for which the truth is easy to work out."""

import math

import pytest
import torch
from torch import Tensor

from air65.vision.real_rooms import HIGH, WIDE, RealRooms, basis, directions

LOW, TOP = torch.tensor([-4.0, -3.0, -2.6]), torch.tensor([5.0, 3.5, 0.0])  # the floor is at 0
SPOT = torch.tensor([0.5, -0.4, -1.5])


def to_box(start: Tensor, way: Tensor) -> Tensor:
    """How far it is to the box's inside, in lengths of `way`."""
    way = torch.where(way.abs() < 1e-7, 1e-7, way)
    return (torch.where(way > 0, TOP - start, LOW - start) / way).amin(-1)


def box_room(colour: Tensor | None = None) -> RealRooms:
    way = directions()
    light = torch.ones(HIGH, WIDE, 3) if colour is None else colour
    return RealRooms.of("box", light, to_box(SPOT, way), height_m=1.5)


def some_ways(b: int, k: int, random: torch.Generator) -> Tensor:
    way = torch.randn(b, k, 3, generator=random)
    return way / way.norm(dim=-1, keepdim=True)


def seen_from(b: int, off_m: float, random: torch.Generator):
    """The box as its own panorama says, with cameras this far from the panorama's spot."""
    scene = box_room().around(SPOT.expand(b, 3), random)
    still = torch.zeros(b)
    scene = type(scene)(scene.rooms, scene.which, SPOT.expand(b, 3), still, still + 1)
    level = some_ways(b, 1, random)[:, 0] * torch.tensor([1.0, 1.0, 0.0])
    return scene, SPOT + off_m * level / level.norm(dim=-1, keepdim=True)


@pytest.mark.parametrize(("off_m", "wrong_m"), [(0.0, 0.01), (0.5, 0.02), (2.0, 0.05)])
def test_rays_end_at_the_walls(off_m: float, wrong_m: float):
    random = torch.Generator().manual_seed(1)
    scene, camera = seen_from(20, off_m, random)
    way = some_ways(20, 4000, random)
    start = camera[:, None].expand_as(way)
    wrong = (scene.nearest(start, 2 * way) * 2 - to_box(start, way)).abs()
    assert wrong.flatten().quantile(0.98) < wrong_m


def test_what_stands_on_the_floor_is_not_under_it():
    """A pipe's joint may be on the floor, and is only marked if the room isn't before it."""
    random = torch.Generator().manual_seed(2)
    b = 50
    camera = torch.cat(
        (3 * torch.rand(b, 2, generator=random), -0.2 - 2 * torch.rand(b, 1, generator=random)), -1
    )
    scene = box_room().around(camera, random)
    place = torch.cat(
        (camera[:, None, :2] + 3 * torch.rand(b, 40, 2) - 1.5, torch.zeros(b, 40, 1)), -1
    )
    way = place - camera[:, None]
    far = way.norm(dim=-1)
    before = far * (1 - scene.nearest(camera[:, None].expand_as(way), way))
    assert before.flatten().quantile(0.99) < 0.02


def test_the_picture_is_the_panorama_turned():
    """From its own spot, whatever its size, a room looks as the panorama does."""
    way = directions()
    random = torch.Generator().manual_seed(3)
    rooms = box_room(0.5 + 0.4 * way)
    scene = rooms.around(torch.zeros(8, 3), random)
    ways = some_ways(8, 500, random)
    start = scene.spot[:, None].expand_as(ways)
    nothing = torch.full(ways.shape[:2], 1e6), torch.zeros_like(ways), torch.zeros_like(ways)
    seen = scene.colours(nothing, start, ways)
    c, s = scene.turn.cos()[:, None], scene.turn.sin()[:, None]
    x, y, z = ways.unbind(-1)
    own = torch.stack((c * x + s * y, c * y - s * x, z), -1)
    level = rooms.light.float().mean() / 0.5
    torch.testing.assert_close(seen, (0.5 + 0.4 * own) * level, atol=0.01, rtol=0)


def test_pipes_are_lit_from_where_the_light_is():
    """A white surface in light that is the same from everywhere looks like that light, and one
    that faces the only bright side is the brightest."""
    ones = box_room()
    white = basis(some_ways(1, 100, torch.Generator().manual_seed(4))) @ ones.shade[0]
    torch.testing.assert_close(
        white, torch.full_like(white, ones.light.float().mean().item()), atol=1e-3, rtol=0
    )
    way = directions()
    right = box_room((way[..., 1:2] > 0).float().expand(-1, -1, 3))
    turned = torch.tensor([[0.0, 1.0, 0.0], [0.0, -1.0, 0.0], [1.0, 0.0, 0.0], [0.0, 0.0, 1.0]])
    lit = (basis(turned) @ right.shade[0])[:, 0]
    assert lit[0] == lit.max() and lit[1] == lit.min()
    assert lit[2].item() == pytest.approx(right.light.float().mean().item(), rel=0.02)
    # Half of all directions send light, and the surface that faces them gets all of it.
    assert lit[0].item() == pytest.approx(2 * right.light.float().mean().item(), rel=0.03)


def test_rooms_are_kept(tmp_path):
    rooms = RealRooms.together([box_room(), box_room(directions().abs())])
    rooms.save(tmp_path / "rooms.pt")
    back = RealRooms.load(tmp_path / "rooms.pt")
    assert back.names == rooms.names == ("box", "box") and len(back) == 2
    assert torch.equal(back.light, rooms.light) and torch.equal(back.near, rooms.near)
    assert math.isclose(back.height_m[1].item(), 1.5)
