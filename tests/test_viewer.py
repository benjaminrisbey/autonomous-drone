"""What the viewer page is sent."""

import json
import math

import pytest
import torch

from air65.course import Room, random_tracks
from air65.viewer import BOARD, CRASHED, PHASES, RACE, STATE, Flight, laid_over, record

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


@pytest.fixture(scope="module")
def flight():
    torch.set_grad_enabled(False)
    tracks = random_tracks(Room(), 3, seed=0, oval_share=0.0)
    yield Flight(3, 3.5, tracks, (1, "script", False))
    torch.set_grad_enabled(True)


def test_the_page_is_told_every_lap_of_every_drone(flight):
    pictures = []
    while len(flight.lap_times[0]) < 2:
        flight.advance()
        pictures.append(flight.picture())
        assert pictures[-1]["t"] < 60
    last = pictures[-1]
    drone = dict(zip(STATE, last["state"][0], strict=True))
    assert len(last["state"]) == len(last["laps"]) == len(last["best"]) == 3
    assert PHASES[int(drone["phase"])] == "race"
    assert drone["laps"] == len(last["laps"][0]) == 2 and drone["part"] == 0
    assert last["laps"][0][-1] == drone["last"]
    assert last["best"][0] == min(last["laps"][0])
    assert drone["height"] == pytest.approx(-last["poses"][0][2], abs=1e-3)
    # A lap takes as long as the clock says, and its gates are counted one by one.
    began, ended = (
        next(p["t"] for p in pictures if p["state"][0][STATE.index("laps")] == n) for n in (1, 2)
    )
    assert last["laps"][0][-1] == pytest.approx(ended - began, abs=0.05)
    parts = {p["state"][0][STATE.index("part")] for p in pictures}
    assert parts == set(range(int(flight.race.mine.count[0])))


def test_only_the_latest_laps_are_sent(flight):
    flight.lap_times[1] = [3.0 - 0.1 * i for i in range(BOARD + 5)]
    picture = flight.picture()
    assert picture["laps"][1] == flight.lap_times[1][-BOARD:]
    assert picture["best"][1] == min(flight.lap_times[1])


def test_a_crash_shows_and_a_new_start_clears_the_laps(flight):
    flight.lap_times[2] = [2.0]
    flight.sim.crashed[2] = True
    phase = STATE.index("phase")
    assert [row[phase] for row in flight.picture()["state"]] == [RACE, RACE, CRASHED]
    flight.restart(torch.tensor([False, False, True]))
    picture = flight.picture()
    assert picture["state"][2][phase] == RACE and picture["laps"][2] == []


def test_a_recording_holds_what_the_page_needs(flight, tmp_path):
    record(tmp_path / "flight.html", flight, 0.2)
    page = (tmp_path / "flight.html").read_text()
    start = "const RECORDING = "
    data = json.JSONDecoder().raw_decode(page[page.index(start) + len(start) :])[0]
    assert data["setup"]["state"] == list(STATE)
    assert len(data["pictures"]) == 10 and "laps" in data["pictures"][0]
