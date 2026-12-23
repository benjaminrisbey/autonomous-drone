"""Finding the gates without being told where they are."""

import math
from pathlib import Path

import pytest
import torch

from air65.camera import Lens, View
from air65.course import Room, random_tracks
from air65.detector import Found
from air65.estimator import Filter, gate_corners
from air65.mapping import GATES, LOOP_MPS, WALLS_M, _loop_at, _loop_s, next_gate
from air65.seeing import READOUT_S

POLICIES = Path(__file__).parents[1] / "policies"


def seen_from(tracks, position, heading) -> Found:
    """Every corner in view of level drones that hang still there."""
    n = len(position)
    half, still = heading / 2, torch.zeros(n, 3)
    attitude = torch.stack((half.cos(), 0 * half, 0 * half, half.sin()), -1)
    view = View(position, attitude, still, still, torch.full((n,), READOUT_S))
    spot, inside, _ = view.find(gate_corners(tracks), Lens())
    middle, _, _ = view.find(tracks.middles, Lens())
    return Found(spot, middle.repeat_interleave(4, 1), inside.float())


def hanging(n: int, back_m: float, aside: float = 0.0):
    """Tracks, and a filter for drones that know they hang `back_m` before gate 0, at `aside` radians
    to its axis, and face it."""
    tracks = random_tracks(Room(), n, 4, oval_share=0.0)
    away = tracks.headings[:, 0] + aside
    way = torch.stack((away.cos(), away.sin(), torch.zeros(n)), -1)
    position = tracks.middles[:, 0] - back_m * way
    f = Filter(n, "cpu", Room(), Lens(), READOUT_S, own_map=GATES)
    half = away / 2
    attitude = torch.stack((half.cos(), 0 * half, 0 * half, half.sin()), -1)
    f.reset(torch.ones(n, dtype=torch.bool), position, 0 * position, attitude, torch.ones(n))
    f.model.on_ground[:] = False
    return tracks, position, away, f


def turned_wrong(a: torch.Tensor, b: torch.Tensor) -> torch.Tensor:
    """How far apart two headings are, if either side may be the front."""
    return (torch.remainder(a - b + math.pi / 2, math.pi) - math.pi / 2).abs()


def test_the_easiest_way_on_is_the_next_gate():
    n = 400
    tracks = random_tracks(Room(), n, 9, oval_share=0.0)
    slot = torch.arange(tracks.headings.shape[1])
    used = slot < tracks.count[:, None]
    right = total = 0
    for i in slot.tolist():
        ahead = torch.cat((tracks.ahead[:, i], torch.zeros(n, 1)), -1)
        best, sign, some = next_gate(
            tracks.middles[:, i], ahead, tracks.middles, tracks.headings, used & (slot != i)
        )
        here = i < tracks.count
        assert some.all()
        right += (here & (best == (i + 1) % tracks.count) & (sign > 0)).sum().item()
        total += here.sum().item()
    assert right >= 0.995 * total


def test_it_puts_a_gate_it_sees_in_the_right_place():
    n = 50
    tracks, position, heading, f = hanging(n, 2.0, 0.5)
    everyone = torch.ones(n, dtype=torch.bool)
    found = seen_from(tracks, position, heading)
    for _ in range(10):
        f.correct(found, None, everyone)
    gap = (f.middles[:, :, None] - tracks.middles[:, None]).norm(dim=-1)
    near, which = gap.min(-1)
    assert f.known.any(-1).float().mean() > 0.9
    assert (near[f.known] < 0.15).float().mean() > 0.95
    turned = turned_wrong(f.headings, tracks.headings.gather(1, which))[f.known]
    assert (turned < math.radians(5)).float().mean() > 0.9


def test_empty_pictures_change_nothing():
    tracks, position, heading, f = hanging(8, 2.0)
    nothing = Found(torch.zeros(8, 32, 2), torch.zeros(8, 32, 2), torch.zeros(8, 32))
    f.correct(nothing, None, torch.ones(8, dtype=torch.bool))
    assert not f.known.any() and f.cov.isfinite().all()
    f.correct(seen_from(tracks, position, heading), None, torch.ones(8, dtype=torch.bool))
    known = f.known.clone()
    f.correct(nothing, None, torch.ones(8, dtype=torch.bool))
    assert known.any() and (f.known == known).all() and f.cov.isfinite().all()


def test_it_turns_round_a_gate_it_took_for_its_mirror_image():
    n = 40
    tracks, position, heading, f = hanging(n, 1.5, 0.6)
    f.middles[:, 0], f.known[:, 0] = tracks.middles[:, 0], True
    f.headings[:, 0] = 2 * heading - tracks.headings[:, 0]  # as far off the other way
    assert (turned_wrong(f.headings[:, 0], tracks.headings[:, 0]) > 1.0).all()
    found = seen_from(tracks, position, heading)
    for _ in range(20):
        f.correct(found, None, torch.ones(n, dtype=torch.bool))
    turned = turned_wrong(f.headings[:, 0], tracks.headings[:, 0])
    assert (turned < math.radians(6)).float().mean() > 0.9


def test_a_gate_has_to_be_seen_a_few_times_and_goes_if_it_is_not_there():
    n = 20
    tracks, position, heading, f = hanging(n, 2.0, 0.5)
    everyone = torch.ones(n, dtype=torch.bool)
    found = seen_from(tracks, position, heading)
    nothing = Found(found.spot, found.middle, torch.zeros_like(found.sure))
    f.correct(found, None, everyone)
    assert f.known.any(-1).float().mean() > 0.8 and not f.firm.any()
    once = [x.clone() for x in (f.known, f.middles)]
    for _ in range(8):
        f.correct(nothing, None, everyone)
    assert not f.known.any() and f.cov.isfinite().all()  # seen once, and then never again
    for _ in range(10):
        f.correct(found, None, everyone)
    assert (f.firm.any(-1) | ~once[0].any(-1)).all()
    f.needed = f.firm.clone()
    for _ in range(40):
        f.correct(nothing, None, everyone)
    assert (f.known >= f.needed).all()  # one it has flown through stays


def test_the_loop_goes_once_round_the_room_and_keeps_off_the_walls():
    n, room = 60, Room()
    tracks = random_tracks(room, n, 5, oval_share=0.0)
    home, attitude = tracks.on_floor(torch.full((n,), 0.4))
    heading = 2 * torch.atan2(attitude[:, 3], attitude[:, 0])
    way = torch.stack((heading.cos(), heading.sin(), torch.zeros(n)), -1)
    whole = _loop_s(room)
    times = torch.linspace(0, whole, 1500)
    path = torch.stack([_loop_at(t.expand(n), home, way, room) for t in times])  # (t, n, 3)
    assert torch.allclose(path[0], home, atol=1e-5)
    walls = torch.tensor([room.length_m, room.width_m]) / 2
    assert (path[..., :2].abs() <= walls - WALLS_M + 1e-4).all()
    speed = (path[1:] - path[:-1]).norm(dim=-1) / (times[1] - times[0])
    assert speed.max() < 2 * LOOP_MPS and speed[-1].max() < 0.1
    # Once round, the way it faced, and it ends outside the gates rather than back among them.
    angle = torch.atan2(path[..., 1] / walls[1], path[..., 0] / walls[0])
    turns = torch.remainder(angle[1:] - angle[:-1] + math.pi, 2 * math.pi) - math.pi
    assert torch.allclose(turns.sum(0).abs(), torch.full((n,), 2 * math.pi), atol=0.02)
    ahead = ((path[20] - path[0]) * way).sum(-1)
    assert (ahead > 0).float().mean() > 0.95
    assert ((path[-1, :, :2] / (walls - WALLS_M)).norm(dim=-1) - 1).abs().max() < 1e-3


@pytest.mark.xdist_group("gpu")
@pytest.mark.skipif(not torch.cuda.is_available(), reason="needs an NVIDIA GPU")
def test_it_flies_a_track_nobody_told_it_about():
    from air65.seeing import fly

    result = fly(POLICIES / "seeing.pt", n=300, laps=3, find_gates=True)
    print(f"\n{result}")
    assert result.landed >= 0.8 * result.drones


@pytest.mark.xdist_group("gpu")
@pytest.mark.skipif(not torch.cuda.is_available(), reason="needs an NVIDIA GPU")
def test_it_can_look_at_the_room_from_a_loop():
    from air65.seeing import fly

    result = fly(POLICIES / "seeing.pt", n=200, laps=1, find_gates=True, loop=True)
    print(f"\n{result}")
    assert result.landed >= 0.85 * result.drones
