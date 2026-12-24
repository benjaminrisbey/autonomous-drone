"""The rules of the track, on moves with a known answer and then on whole flights."""

import math

import pytest
import torch

from air65.physics.fast import FastSim
from air65.physics.params import AIR65
from air65.physics.sim import Sim
from air65.pilots.pilot import ScriptedPilot
from air65.tracks.course import Room, Tracks, is_fair, oval, random_tracks
from air65.tracks.race import Race

DOUBLE = torch.float64
OVAL = oval(Room(), dtype=DOUBLE)


def race_at(n: int = 1, tracks: Tracks = OVAL, **kwargs) -> Race:
    return Race(Sim(AIR65, n, dtype=DOUBLE), tracks, **kwargs)


def every(n: int, device="cpu") -> torch.Tensor:
    return torch.ones(n, dtype=torch.bool, device=device)


def move(gate: int, across: float, above: float, start: float, end: float, due: int | None = None):
    """Judges one straight move near a gate: metres right of and above its middle, and from
    `start` to `end` metres past its plane."""
    race = race_at()
    c, s = OVAL.ahead[0, gate].tolist()

    def at(past: float) -> torch.Tensor:
        offset = [past * c - across * s, past * s + across * c, -above]
        return (OVAL.middles[0, gate] + torch.tensor(offset, dtype=DOUBLE))[None]

    phase = torch.tensor([gate if due is None else due], dtype=DOUBLE)
    race.begin(every(1), torch.tensor([0]), phase)
    race.sim.reset(position=at(end))
    return race, race.judge(at(start))


@pytest.mark.parametrize("gate", [0, 1, 2, 3])
@pytest.mark.parametrize(("across", "above"), [(0, 0), (0.14, 0), (-0.14, 0.14), (0, -0.14)])
def test_through_the_hole_counts(gate, across, above):
    race, out = move(gate, across, above, -0.2, 0.1)
    assert out.passed.item() and not out.crashed.item()
    assert race.gates_passed.item() == 1 and race.next_gate.item() == (gate + 1) % 4


@pytest.mark.parametrize(("across", "above"), [(0.16, 0), (-0.25, 0), (0, 0.3), (0.34, -0.34)])
@pytest.mark.parametrize(("start", "end"), [(-0.2, 0.1), (0.1, -0.2), (-0.2, -0.04)])
def test_touching_the_board_is_a_crash(across, above, start, end):
    race, out = move(1, across, above, start, end)
    assert out.crashed.item() and not out.passed.item()
    assert race.sim.crashed.item() and race.gates_passed.item() == 0


@pytest.mark.parametrize(
    "case",
    [
        (0.36, 0, -0.2, 0.1),  # past the outside
        (0, 0, 0.1, -0.2),  # backwards
        (0, 0, -0.2, 0.1, 3),  # not the gate it was due at
        (0, 0, -0.3, -0.1),  # not there yet
    ],
)
def test_other_moves_neither_count_nor_crash(case):
    _, out = move(1, *case)
    assert not out.passed.item() and not out.crashed.item()


@pytest.mark.parametrize(
    ("position", "crash"),
    [
        ((4.9, 0, -1), False),
        ((4.96, 0, -1), True),
        ((0, -3.46, -1), True),
        ((0, 0, -2.4), False),
        ((0, 0, -2.46), True),
    ],
)
def test_walls_and_ceiling(position, crash):
    race = race_at()
    here = torch.tensor([position], dtype=DOUBLE)
    race.sim.reset(position=here)
    assert race.judge(here).crashed.item() == crash


def fly(tracks: Tracks, speed: float, laps: int, seconds: float) -> Race:
    """One scripted drone on each track, from the floor. None may crash."""
    n = len(tracks)
    race = race_at(n, tracks)
    start = torch.full((n,), 0.5, dtype=DOUBLE)
    race.begin(every(n), torch.arange(n), start)
    pilot = ScriptedPilot(race.sim, race.mine, start, speed)
    pilot.restart(every(n))
    assert (race.next_gate == 1).all()
    for _ in range(int(seconds * 100)):
        out = race.step(pilot.sticks())
        assert not out.done.any(), f"drones {out.done.nonzero()[:, 0].tolist()}"
        if race.laps.min() >= laps:
            return race
    raise AssertionError(f"too slow: {race.laps.tolist()} laps")


@pytest.mark.parametrize("speed", [2.0, 5.0])
def test_times_laps_of_the_oval(speed):
    race = fly(OVAL, speed, laps=3, seconds=40)
    points, _, _ = OVAL.line(torch.linspace(0, 4, 2001, dtype=DOUBLE)[None])
    around = points.diff(dim=1).norm(dim=-1).sum().item()
    print(f"\n{speed} m/s: lap {race.lap_time.item():.3f} s, expected {around / speed:.3f} s")
    # Flying a little inside or outside the line, or behind the point, changes it slightly.
    assert race.lap_time.item() == pytest.approx(around / speed, rel=0.03)


@pytest.mark.parametrize("room", [Room(), Room(6.5, 5.0, 2.4, clearance_m=1.0)])
def test_random_tracks_can_be_flown(room):
    tracks = random_tracks(room, 200, seed=5, dtype=DOUBLE)
    assert is_fair(tracks).all()
    assert tracks.count.unique().numel() >= 3  # some of three gates, of four and so on
    assert tracks.middles[:, 0].unique(dim=0).shape[0] == 191  # 10 ovals, the rest all different
    fly(tracks, 1.8, laps=1, seconds=30)


def test_is_fair_refuses_a_bad_track():
    good = random_tracks(Room(), 50, dtype=DOUBLE)
    close, backwards = good.pick(torch.arange(50)), good.pick(torch.arange(50))
    close.middles[:, 1] = close.middles[:, 0] + 0.5
    backwards.headings[:, 1] += math.pi
    assert not is_fair(close).any() and not is_fair(backwards).any()


def test_a_room_too_small_says_so():
    with pytest.raises(ValueError, match="too narrow"):
        Room(3.0, 2.0, 2.5)
    with pytest.raises(ValueError, match="opening"):
        Room(gate_opening_m=0.6, gate_board_m=0.6)


def test_a_smaller_gate_keeps_its_border():
    room = Room(6.5, 5.0, 2.4, clearance_m=1.0).with_gates(0.3)
    assert (room.length_m, room.gate_opening_m) == (6.5, 0.3)
    assert room.gate_board_m == pytest.approx(0.5)


def test_restarts_somewhere_fair_and_only_those_asked():
    n = 4000
    tracks = random_tracks(Room(), 500, seed=1, dtype=DOUBLE)
    race = race_at(n, tracks, seed=3)
    race.restart(every(n))
    sim, mine = race.sim, race.mine
    assert 0.17 < sim.on_ground.double().mean() < 0.23
    assert mine.middles[:, 0].unique(dim=0).shape[0] > 400
    # The gate it is due at lies ahead of it.
    row = torch.arange(n)
    to_gate = (mine.middles[row, race.next_gate] - sim.position)[:, :2]
    assert ((to_gate * mine.ahead[row, race.next_gate]).sum(-1) > 0).all()
    assert not race.judge(sim.position.clone()).done.any()

    race.gates_passed += 5
    before, on = sim.position.clone(), mine.middles.clone()
    some = row % 2 == 0
    race.restart(some)
    assert (race.gates_passed[some] == 0).all() and (race.gates_passed[~some] == 5).all()
    torch.testing.assert_close(sim.position[~some], before[~some])
    torch.testing.assert_close(race.mine.middles[~some], on[~some])
    assert (sim.position[some] != before[some]).any(-1).all()


def test_gives_up_when_no_gate_comes():
    race = race_at(patience_s=0.5)
    idle = torch.zeros(1, 4, dtype=DOUBLE)
    ended = [race.step(idle).gave_up.item() for _ in range(60)]
    assert ended.index(True) in (49, 50, 51)


@pytest.mark.xdist_group("gpu")
@pytest.mark.skipif(not torch.cuda.is_available(), reason="needs an NVIDIA GPU")
def test_the_gpu_version_agrees_with_the_plain_one():
    """The same random starts, tracks and sticks, with crashes and restarts along the way."""
    n = 2000
    tracks = random_tracks(Room(), 300, device="cuda")
    races = [Race(kind(AIR65, n, device="cuda"), tracks, seed=2) for kind in (Sim, FastSim)]
    for race in races:
        race.restart(every(n, "cuda"))
    torch.manual_seed(0)
    crashes = passes = 0
    for frame in range(150):
        sticks = 0.3 * (2 * torch.rand(n, 4, device="cuda") - 1)
        sticks[:, 3] = 0.33
        plain, fast = (race.step(sticks) for race in races)
        assert (plain.passed != fast.passed).sum() + (plain.done != fast.done).sum() <= 2, frame
        crashes += plain.crashed.sum().item()
        passes += plain.passed.sum().item()
        for race in races:
            race.restart(plain.done)
    assert crashes > 100 and passes > 20
    off = (races[0].sim.position - races[1].sim.position).norm(dim=-1)
    assert (off < 0.01).float().mean() > 0.99
    assert (races[0].next_gate == races[1].next_gate).float().mean() > 0.99
