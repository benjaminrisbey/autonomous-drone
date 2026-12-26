"""What a drone's own flights tell about it."""

import tomllib
from dataclasses import replace

import pytest
import torch

from air65.flight.remote import RemotePilot, fly, put_down
from air65.flight.stand_in import SimulatedAir65
from air65.hardware.settings import built
from air65.hardware.setup import Setup
from air65.physics.params import AIR65, FACTORY_TUNE
from air65.records import fit
from air65.records.fit import NUMBERS, Answer, Guess, best, how_likely, loop_of, to_paste
from air65.records.flightlog import read
from air65.tracks.circuit import load
from air65.vision.camera import Lens

DRONE = replace(AIR65, controller=FACTORY_TUNE)
VIDEO_LATE, STICKS_LATE = 4, 4  # frames; the pilot expects 1.5 for the sticks


@pytest.fixture(scope="module")
def hover(tmp_path_factory):
    """The log of a drone that hovered and obeys later than its pilot thought."""
    folder = tmp_path_factory.mktemp("logs")
    race = put_down(load(["track1"]), "cpu")
    aircraft = SimulatedAir65(race, seed=2, video_late=VIDEO_LATE, sticks_late=STICKS_LATE)
    pilot = RemotePilot(race, None, 0, aircraft.late_s, hover_s=3.0)
    assert fly(aircraft, pilot, folder, policy="none", circuit="track1") == "landed"
    [log] = folder.glob("*.jsonl")
    return read(log)


def test_finds_the_top_among_nonsense():
    """Near the top it is a hill, and far from it there are only bumps."""
    top, wide = torch.tensor([0.7, -0.4, 0.1]), torch.tensor([0.05, 0.3, 0.1])

    def score(points):
        hill = -0.5 * ((points - top) / wide).square().sum(-1)
        return torch.where(hill > -40, hill, -40 - 5 * torch.sin(9 * points).sum(-1).abs())

    found, unsure = best(score, torch.zeros(3), lambda _: None)
    assert ((found - top).abs() < 0.2 * wide).all()
    assert unsure.tolist() == pytest.approx(wide.tolist(), rel=0.1)


def test_small_bumps_dont_change_how_sure_it_is():
    """The hill of a real flight has some, as filters that are a little unlike pair joints
    otherwise."""
    wide = torch.tensor([0.1, 0.35, 0.18])

    def score(points):
        bumps = 0.1 * torch.sin(150 * points + torch.arange(3)).sum(-1)
        return -0.5 * (points / wide).square().sum(-1) + bumps

    for seed in range(10):
        _, unsure = best(score, torch.full((3,), 0.3), lambda _: None, seed)
        assert unsure.tolist() == pytest.approx(wide.tolist(), rel=0.25)


def test_a_hover_tells_how_late_it_obeys(hover, monkeypatch):
    monkeypatch.setattr(fit, "COPIES", 40)
    monkeypatch.setattr(fit, "THROWS", 5)
    monkeypatch.setattr(fit, "KEPT", 8)
    which = [n for n in NUMBERS if n.name in fit.FOR_DELAY]
    answer = fit.fit([hover], Guess(DRONE, Lens(), loop_of(hover)), which, lambda _: None)
    true = (VIDEO_LATE + STICKS_LATE) * hover.start["stick_dt"]
    assert loop_of(hover) == pytest.approx(true - 0.025)
    assert float(answer.guess.loop_s) == pytest.approx(true, abs=0.008)
    assert answer.unsure[-1] < 0.7


def test_a_guess_that_is_right_is_likelier(hover):
    true = (VIDEO_LATE + STICKS_LATE) * hover.start["stick_dt"]
    loops = Guess(DRONE, Lens(), torch.tensor([true, true - 0.03, true + 0.03]))
    likely = how_likely(hover, loops, 3)
    assert likely.argmax() == 0


def test_it_tells_long_delays_apart(hover):
    """Also those that the pilot's own filter would never have believed."""
    told = loop_of(hover)
    loops = Guess(DRONE, Lens(), torch.tensor([told + 0.05, told + 0.08]))
    nearer, further = how_likely(hover, loops, 2).tolist()
    assert nearer > further + 10


def test_a_flight_that_can_tell_nothing_is_refused(hover):
    guess = Guess(DRONE, Lens(), 0.05)
    short = replace(hover, records=hover.records[: 2 * fit.SETTLED // 3])
    with pytest.raises(ValueError, match="too soon"):
        fit.fit([hover, short], guess)
    unsaid = {k: v for k, v in hover.start.items() if k != "late_s"}
    with pytest.raises(ValueError, match="over a radio"):
        fit.fit([replace(hover, start=unsaid)], guess)


def test_what_it_prints_can_go_into_the_setup_file(hover, tmp_path):
    guess = Guess(DRONE, Lens(), 0.05).moved(torch.full((len(NUMBERS),), 0.5))
    unsure = torch.full((len(NUMBERS),), 0.1)
    unsure[[n.name for n in NUMBERS].index("drag_area")] = 0.9  # this flight couldn't tell
    told = to_paste(Answer(guess, torch.zeros(len(NUMBERS)), unsure), [hover])
    path = tmp_path / "my-drone.toml"
    path.write_text(
        """[radio]
port = ""
baud = 0
"""
        + told.replace("[video]", '[video]\ninput = ""\nlate_s = 0.04')
    )
    setup = Setup.read(path)
    assert setup.sticks_late_s == pytest.approx(0.05 + 0.015 - 0.04)
    assert setup.lens.tilt_deg == pytest.approx(33.5)
    drone, true = setup.drone, guess.drone
    assert drone.quad.max_thrust_n == pytest.approx(float(true.quad.max_thrust_n), rel=1e-3)
    assert drone.battery and true.battery
    assert drone.battery.resistance_ohm == pytest.approx(
        float(true.battery.resistance_ohm), rel=1e-3
    )
    assert "drag_area_x" not in tomllib.loads(told)["drone"]
    assert built({}, None).quad.drag_area_x == drone.quad.drag_area_x


def test_a_flight_that_names_no_pipes_is_refused(hover):
    blind = replace(hover, records=[dict(r) for r in hover.records])
    del blind.start["circuit"]
    with pytest.raises(ValueError, match="which pipes"):
        how_likely(blind, Guess(DRONE, Lens(), 0.05), 1)
