"""Writing flight logs, reading them back, and what the debrief makes of them."""

import json
import os
import subprocess
import sys
from dataclasses import replace
from pathlib import Path

import pytest
import torch

from air65.navigation.joint_sight import JointSight
from air65.navigation.sight import GateSight, SeeingPilot, wanted_by
from air65.paths import SAVED
from air65.physics.params import AIR65
from air65.physics.sim import Sim
from air65.pilots.policy import Policy
from air65.pilots.real import REAL, assorted
from air65.records import flightlog
from air65.records.debrief import again, column, in_force, numbers, page, times
from air65.records.flightlog import FlightLog, read
from air65.records.recorder import Recorder
from air65.tracks.circuit import load
from air65.tracks.circuit_race import CircuitRace
from air65.tracks.course import Room, random_tracks
from air65.tracks.race import Race

CORNER = [1.0, 2.0, 3.0, 4.0, 0.9]


def whats(flight) -> list[str]:
    return [e["what"] for e in flight.events if e["what"] != "phase"]


def test_what_is_written_can_be_read(tmp_path):
    with FlightLog(tmp_path / "new" / "a.jsonl", source="real") as log:
        log.picture(0.0, [CORNER], 1)
        log.frame(0.0, "race", 0, volts=float("nan"), position=[1 / 3, 0.0, -1.0])
        log.frame(0.01, "race", 1)
    flight = read(log.path)
    assert flight.start["source"] == "real"
    assert flight.frames[0]["position"] == [0.33333, 0.0, -1.0]
    assert flight.frames[0]["volts"] is None
    assert flight.pictures[0]["corners"] == [CORNER]
    assert whats(flight) == ["gate"]


def test_an_older_flight_is_never_overwritten(tmp_path):
    FlightLog(tmp_path / "a.jsonl").close()
    with pytest.raises(FileExistsError):
        FlightLog(tmp_path / "a.jsonl")


def test_it_notices_lost_video_and_lost_gates(tmp_path):
    with FlightLog(tmp_path / "a.jsonl") as log:
        for i in range(400):
            t = i / 100
            if not 100 <= i < 150:  # no video for half a second
                log.picture(t, [CORNER], fitted=int(not 200 <= i < 300))  # then nothing it knows
            log.frame(t, "race", 0)
    events = [e for e in read(log.path).events if e["what"] != "phase"]
    assert [e["what"] for e in events] == [
        "video lost", "video back", "no gates seen", "gates seen again",
    ]  # fmt: skip
    assert [e["t"] for e in events] == pytest.approx([1.1, 1.5, 2.5, 3.0], abs=0.011)
    assert events[1]["after_s"] == pytest.approx(0.51)
    assert events[3]["after_s"] == pytest.approx(1.01)


def test_it_notices_that_it_never_saw_a_gate(tmp_path):
    with FlightLog(tmp_path / "a.jsonl") as log:
        for i in range(200):
            log.picture(i / 100, [], fitted=int(i >= 150))
            log.frame(i / 100, "race", 0)
    events = [e for e in read(log.path).events if e["what"] != "phase"]
    assert [e["what"] for e in events] == ["no gates seen", "gates seen"]
    assert events[1]["after_s"] == pytest.approx(1.5)


def test_frames_keep_their_10_ms_after_days_on_the_clock():
    a_month = 30 * 86400.0
    steps = times([{"t": a_month + i / 100} for i in range(5)]).diff()
    assert steps.tolist() == pytest.approx([0.01] * 4, abs=1e-6)


def test_a_program_that_dies_leaves_its_log(tmp_path):
    path = tmp_path / "a.jsonl"
    code = (
        "import os, sys, time; from pathlib import Path\n"
        "from air65.records.flightlog import FlightLog\n"
        "log = FlightLog(Path(sys.argv[1]))\n"
        "for i in range(50): log.frame(i / 100, 'race', 0); time.sleep(0.002)\n"
        "time.sleep(0.1); os._exit(1)"
    )
    assert subprocess.run([sys.executable, "-c", code, str(path)], check=False).returncode == 1
    assert len(read(path).frames) == 50
    # Cut off in the middle of a line, it is still a log. Damaged further up, it isn't.
    text = path.read_text()
    path.write_text(text[:-10])
    assert len(read(path).frames) == 49
    path.write_text(text.replace('"kind":"frame"', '"kind":"fr', 1))
    with pytest.raises(ValueError, match="line 2"):
        read(path)


@pytest.mark.skipif(not os.path.exists("/dev/full"), reason="needs Linux")
def test_a_full_disk_does_not_stop_the_flight(tmp_path, monkeypatch):
    real_open = Path.open
    monkeypatch.setattr(Path, "open", lambda *_, **__: real_open(Path("/dev/full"), "w"))
    log = FlightLog(tmp_path / "a.jsonl")
    for i in range(1000):
        log.frame(i / 100, "race", 0)
    with pytest.raises(OSError, match="No space"):
        log.close()


def test_other_formats_are_refused(tmp_path):
    path = tmp_path / "a.jsonl"
    path.write_text(json.dumps({"kind": "start", "format": flightlog.FORMAT + 1}) + "\n")
    with pytest.raises(ValueError, match="format"):
        read(path)


def fly(folder: Path | None, frames: int, n: int = 3, find_gates: bool = False, drone=None):
    """Flies by camera on the CPU, with logs if there is a folder for them."""
    torch.manual_seed(0)
    sim = Sim(drone or assorted(AIR65, n, 5), n)
    race = Race(sim, random_tracks(Room(), n, 5, oval_share=0.0), patience_s=30.0)
    race.start_on_floor(torch.ones(n, dtype=torch.bool), torch.arange(n), torch.full((n,), 0.4))
    policy = Policy.load(SAVED / "seeing.pt")
    history, ahead = wanted_by(policy)
    sight = GateSight(race, history, REAL, 5, find_gates=find_gates, looks_ahead=ahead)
    pilot = SeeingPilot(sight, policy, laps=1)
    recorder = Recorder(pilot, folder, list(range(n)), policy="seeing.pt") if folder else None
    with torch.no_grad():
        for _ in range(frames):
            sticks = pilot.sticks()
            if recorder:
                recorder.frame()
            before = sim.position.clone(), sim.velocity.clone(), sim.attitude.clone()
            out = race.step(sticks)
            if recorder:
                recorder.outcome(out, before)
    if recorder:
        recorder.close()
        return race, [read(p) for p in recorder.paths]
    return race, []


def test_simulated_flights_among_pipes_are_not_logged_yet(tmp_path):
    race = CircuitRace(Sim(AIR65, 1), load(["track1"]))
    history, ahead = wanted_by(None)
    pilot = SeeingPilot(JointSight(race, history, looks_ahead=ahead), None)
    with pytest.raises(TypeError, match="only those through gates are logged"):
        Recorder(pilot, tmp_path, [0])


one_worker = pytest.mark.xdist_group("logged flight")  # so that it is flown only once


@pytest.fixture(scope="module")
def flown(tmp_path_factory):
    return fly(tmp_path_factory.mktemp("logs"), 900)


@one_worker
def test_logging_changes_nothing_about_the_flight(flown):
    race, _ = fly(None, 900)
    assert torch.equal(race.sim.position, flown[0].sim.position)
    assert torch.equal(race.gates_passed, flown[0].gates_passed)


@one_worker
def test_a_flight_is_logged_from_take_off_to_landing(flown):
    race, flights = flown
    assert any(f.events[-1]["what"] == "landed" for f in flights)
    for i, flight in enumerate(flights):
        frames = flight.frames
        t = column(frames, "t")
        assert t.diff().sub(0.01).abs().max() < 1e-4
        assert len(flight.pictures) == pytest.approx(0.6 * len(frames), abs=3)
        said = numbers(flight)
        assert float(said["Error of its position, cm"]) < 20
        assert said["Times the video was lost"] == 0
        # It believes it has passed about as many gates as it has.
        assert abs(whats(flight).count("gate") - int(race.gates_passed[i])) <= 1
        assert len(flight.maps) == 1  # it was given one, which doesn't change


@pytest.mark.parametrize("find_gates", [False, True])
def test_todays_filter_can_fly_an_old_log_again(tmp_path, find_gates):
    """The log holds all the filter goes by: shown it again, it believes the same."""
    _, flights = fly(tmp_path, 1100 if find_gates else 500, n=2, find_gates=find_gates)
    for flight in flights:
        new, frames = again(flight), flight.frames
        off = (column(new, "position") - column(frames, "position")).norm(dim=-1)
        assert off.max() < 0.005
        assert (column(new, "strength") - column(frames, "strength")).abs().max() < 0.005
        if find_gates:
            assert any(g for g in flight.maps[-1]["gates"])


@one_worker
def test_the_debrief_uses_the_sticks_the_filter_did(flown):
    """A tenth of a second after a change of stick, not at once."""
    flight = flown[1][0]
    frames = flight.frames
    k, late = 300, flight.start["filter"]["expected"] + frames[300]["delay"]
    age = k - 1 - late
    a, b = (column(frames, "sticks")[int(age) + i] for i in (0, 1))
    low, high = torch.minimum(a, b) - 1e-3, torch.maximum(a, b) + 1e-3
    assert ((in_force(flight)[k] >= low) & (in_force(flight)[k] <= high)).all()


def test_the_debrief_shows_how_a_drone_differs(tmp_path):
    """Flown by drones that are 12 % stronger, and by some with twice the drag."""
    q = AIR65.quad
    drag = ("drag_area_x", "drag_area_y", "drag_area_z", "rotor_drag_ns_per_m")
    kinds = {
        "strong": {"max_thrust_n": 1.12 * q.max_thrust_n},
        "draggy": {name: 2 * getattr(q, name) for name in drag},
    }
    said = {}
    for kind, change in kinds.items():
        drone = replace(AIR65, quad=replace(q, **change))
        said[kind] = numbers(fly(tmp_path / kind, 400, n=1, drone=drone)[1][0])
    slower = "Slows down more than it, m/s²"
    assert said["strong"]["Stronger than a typical Air65, %"] == pytest.approx(12, abs=4)
    assert abs(float(said["strong"][slower])) < 0.5 < float(said["draggy"][slower])


@one_worker
def test_the_page_holds_the_flight(flown):
    text = page(flown[1][0])
    assert "/*FLIGHT*/" not in text
    data = text.split("const F = ", 1)[1].split(";\n", 1)[0]
    flight = json.loads(data.replace("<\\/", "</"))
    assert len(flight["t"]) == len(flight["position"]) == len(flight["truth"])
