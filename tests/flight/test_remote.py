"""Video from a capture device, and whole flights of a stand-in for the real drone."""

import contextlib
import gc
import json
import math
import shutil
import socket
import sys
import threading
import time
from collections.abc import Callable
from dataclasses import replace
from functools import partial
from typing import override

import numpy as np
import pytest
import torch
from torch import Tensor

from air65.flight import remote
from air65.flight.remote import Limits, RealAir65, RemotePilot, fly, put_down, watch
from air65.flight.stand_in import SimulatedAir65, practice_track
from air65.hardware.pipes import Measured
from air65.hardware.radio import STALE_S, Phase, Radio, never
from air65.hardware.receiver import Picture, Receiver, Sighting, Source
from air65.hardware.setup import Setup
from air65.navigation.careful import Line
from air65.navigation.joint_sight import OfJoints
from air65.paths import SAVED
from air65.physics.params import AIR65
from air65.pilots.circuit_link import CIRCUIT_LOOK
from air65.pilots.policy import Policy
from air65.records import footage
from air65.records.flightlog import read
from air65.records.recorder import Recorder
from air65.tracks.circuit import load
from air65.trials import logged_run
from air65.vision.camera import HEIGHT, WIDTH
from shared import EXAMPLE_SETUP, FRAMES, READY, recording, there

needs_ffmpeg = pytest.mark.skipif(not shutil.which("ffmpeg"), reason="needs ffmpeg")


def everything(receiver: Receiver) -> list[Picture]:
    pictures: list[Picture] = []
    end = time.monotonic() + 20
    while not receiver.over and time.monotonic() < end:
        pictures += receiver.new()
        time.sleep(0.002)
    return pictures + receiver.new()


@needs_ffmpeg
@pytest.mark.parametrize("fields", ["tff", "bff"])
def test_frames_are_taken_apart_in_the_right_order(tmp_path, fields):
    path = recording(tmp_path / "video.nut", fields)
    with Receiver(Source(str(path), frames_hz=FRAMES, fields=fields, live=False)) as receiver:
        pictures = everything(receiver)
    assert not receiver.trouble
    assert len(pictures) + receiver.missed == 2 * FRAMES
    assert all(p.seen.shape == (HEIGHT, WIDTH, 3) for p in pictures)
    left = np.array([p.seen[:, :150].mean() for p in pictures])
    assert (np.diff(left) > 2).all()  # in the order they were filmed, and never two mixed
    assert all(p.seen[:, :150].std() < 1 for p in pictures)
    red, green, _ = pictures[0].seen[:, 170:].reshape(-1, 3).mean(0)
    assert red - green == pytest.approx(40, abs=2)
    times = [p.taken for p in pictures]
    assert times == sorted(times)
    # The older field first, and the newer one with it, not with the next frame.
    assert np.median(np.diff(times)[::2]) == pytest.approx(1 / 60, abs=0.002)
    assert np.median(np.diff(times)[1::2]) == pytest.approx(1 / 60, abs=0.006)


@needs_ffmpeg
def test_video_that_cant_be_had_says_why():
    with Receiver(Source("/dev/no-such-camera")) as receiver:
        assert everything(receiver) == []
        assert receiver.over
        time.sleep(0.05)
        assert "no-such-camera" in receiver.trouble


def _show(server: socket.socket, sent: list[float], stop: threading.Event) -> None:
    """What a program that receives the drone's video would do: 60 pictures a second to whoever
    connects. Each is a little brighter than the one before."""
    line, _ = server.accept()
    with line, contextlib.suppress(OSError):
        due = time.monotonic()
        while not stop.is_set():
            level = len(sent) % 200
            sent.append(time.monotonic())
            line.sendall(bytes([level]) * (WIDTH * HEIGHT * 3))
            due += 1 / 60
            time.sleep(max(0.0, due - time.monotonic()))


@needs_ffmpeg
def test_pictures_from_another_program():
    as_they_are = ("-f", "rawvideo", "-pixel_format", "rgb24", "-video_size", "320x240")
    sent, stop, pictures = [], threading.Event(), []
    with socket.create_server(("127.0.0.1", 0)) as server:
        threading.Thread(target=_show, args=(server, sent, stop), daemon=True).start()
        address = f"tcp://127.0.0.1:{server.getsockname()[1]}"
        source = Source(address, (*as_they_are, "-framerate", "60"), 60.0, "", late_s=0.0)
        with Receiver(source) as receiver:
            end = time.monotonic() + 20  # ffmpeg may take its time to start
            while time.monotonic() < end:
                new = receiver.new()
                if new and not pictures:  # but from the first picture on they have to flow
                    end = time.monotonic() + 3
                pictures += new
                time.sleep(0.002)
            stop.set()
            assert not receiver.trouble
    assert len(pictures) > 150
    assert all(p.seen.min() == p.seen.max() for p in pictures)  # never two mixed
    # Which of those sent each one is. The brightness starts again after 200.
    shown = np.unwrap([int(p.seen[0, 0, 0]) for p in pictures], period=200).astype(int)
    late = [p.taken - sent[i] for p, i in zip(pictures, shown, strict=True)]
    print(f"{1000 * np.median(late):.1f} ms late, {1000 * max(late[30:]):.1f} at worst")
    assert np.median(late) < 0.008  # it doesn't wait for the next one


def test_the_example_setup_can_be_read():
    setup = Setup.read(EXAMPLE_SETUP)
    assert setup.source.pictures_hz == pytest.approx(59.94)
    assert setup.place == (0.0, -2.0, 0.0)
    assert setup.lens.diagonal_deg == 160.0
    assert setup.settings and setup.settings.name == "my-drone.txt"
    assert setup.joint_off_m == 0.01


def test_pilots_go_by_the_measured_joints(tmp_path):
    plan = load(["track1"])
    joints = plan.joints[0] + torch.tensor([0.02, 0.0, -0.01])
    Measured("track1", joints, 0.004).save(tmp_path / "track1.joints.toml")
    path, example = tmp_path / "my-drone.toml", EXAMPLE_SETUP.read_text(encoding="utf-8")
    assert "\n# measured = " in example
    path.write_text(example.replace("\n# measured = ", "\nmeasured = "), encoding="utf-8")
    setup = Setup.read(path)
    course, off_m = setup.pipes("track1")
    assert off_m == 0.004
    assert torch.allclose(course.joints[0], joints, atol=1e-4)
    race = put_down(course, "cpu")
    pilot = RemotePilot(race, None, 0, 0.04, joint_off_m=off_m)
    assert isinstance(pilot.sight, OfJoints)
    assert torch.allclose(pilot.sight.joints[0], joints, atol=1e-4)
    assert pilot.sight.filter.map_m == 0.004
    # Another track was not measured.
    course, off_m = setup.pipes("track2")
    assert off_m == setup.joint_off_m
    assert torch.equal(course.joints, load(["track2"]).joints)


def test_a_setup_file_says_how_exactly_the_pipes_were_built(tmp_path):
    example, path = EXAMPLE_SETUP.read_text(encoding="utf-8"), tmp_path / "my-drone.toml"
    says = "joint_off_m = 0.01"
    path.write_text(example.replace(says, "joint_off_m = 0.03"), encoding="utf-8")
    assert Setup.read(path).joint_off_m == 0.03
    path.write_text(example.replace(says, ""), encoding="utf-8")
    assert Setup.read(path).joint_off_m is None
    path.write_text(example.replace(says, "joint_off_m = 3"), encoding="utf-8")  # centimetres
    with pytest.raises(ValueError, match="it is in metres"):
        Setup.read(path)


def test_the_pilot_and_its_log_know_how_exactly_the_pipes_were_built(tmp_path):
    for told, off in ((None, 0.01), (0.03, 0.03)):
        race = put_down(load(["track1"]), "cpu")
        aircraft = SimulatedAir65(race)
        pilot = RemotePilot(race, None, 0, aircraft.late_s, joint_off_m=told)
        assert pilot.sight.filter.map_m == off
        folder = tmp_path / str(off)
        fly(aircraft, pilot, folder, asked_to_stop=lambda now=aircraft.now: now() > 1.2)
        (log,) = folder.glob("*.jsonl")
        assert read(log).start["filter"]["map_m"] == off


def test_a_stand_in_waits_with_a_full_battery_and_empties_it_only_once_started():
    battery = there(AIR65.battery)
    small = replace(AIR65, battery=replace(battery, capacity_mah=0.2))  # it lasts two seconds
    aircraft = SimulatedAir65(put_down(load(["track1"]), "cpu"), drone=small)
    aircraft.wait_until(1.0)
    full = aircraft.heard().volts
    aircraft.wait_until(5.0)
    assert aircraft.heard().volts == full > 4.2
    aircraft.start()
    aircraft.wait_until(8.0)
    assert aircraft.heard().volts < 4.0


def snow(picture: Picture | Sighting) -> Sighting:
    """The same moment with nothing sure in it. Only a stand-in that doesn't draw can be told so."""
    if not isinstance(picture, Sighting):
        raise TypeError("snow is made of what a stand-in says it found, not of pixels")
    return replace(picture, found=replace(picture.found, sure=0 * picture.found.sure))


class Snowed(SimulatedAir65):
    """Its pictures show nothing until `clears_s` after its motors are on."""

    def __init__(self, race, clears_s: float):
        super().__init__(race)
        self.clears_s, self.clears, self.highest = clears_s, math.inf, [0.0]

    @override
    def start(self, asked_to_stop=never) -> None:
        super().start(asked_to_stop)
        self.clears = self.now() + self.clears_s

    @override
    def pictures(self):
        self.highest.append(-self.race.sim.position[0, 2].item())
        clear = self.now() > self.clears
        return [p if clear else snow(p) for p in super().pictures()]


class Trouble(SimulatedAir65):
    """Something goes wrong a second and a half into its flight."""

    def __init__(self, race, what: str = "", draw: bool = False):
        super().__init__(race, draw=draw)
        self.what, self.began = what, math.inf

    @override
    def start(self, asked_to_stop=never) -> None:
        super().start(asked_to_stop)
        self.began = self.now()

    @override
    def pictures(self):
        got = super().pictures()
        if self.now() < self.began + 1.5:
            return got
        if self.what == "no video":
            return []
        if self.what == "snow":
            return [snow(p) for p in got]
        return got

    @override
    def heard(self):
        said = super().heard()
        if self.now() < self.began + 1.5:
            return said
        changes = {
            "silent": dict.fromkeys(("volts_at", "link_at", "mode_at", "tilt_at"), self.began),
            "empty battery": {"volts": 2.8},
            "full throttle": {"volts": 2.8 if self.now() < self.began + 2.5 else 3.6},
            "broken radio": {"phase": Phase.BROKEN},
            "failsafe": {"failsafe": True},
            "disarmed": {"armed": False},
            "upside down": {"tilt": math.pi},
        }
        return replace(said, **changes.get(self.what, {}))

    @override
    def send(self, sticks) -> None:
        if self.what == "slow computer" and self.now() >= self.began + 1.5:
            self.wait_until(self.now() + 0.1)  # its clock only runs on while the pilot waits
        super().send(sticks)


def ready(what: str = "", laps: int = 1, draw: bool = False) -> tuple[Trouble, RemotePilot]:
    race = put_down(practice_track(0, "cpu"), "cpu")
    aircraft = Trouble(race, what, draw)
    return aircraft, RemotePilot(race, SAVED / "seeing.pt", laps, aircraft.late_s)


def test_a_flight_from_the_floor_and_back(tmp_path, monkeypatch):
    aircraft, pilot = ready()
    pilot.warm_up()
    # It would raise an error if the warm-up had left anything to compile.
    stance = torch.compiler.set_stance
    monkeypatch.setattr(torch.compiler, "set_stance", lambda _: stance("fail_on_recompile"))
    assert fly(aircraft, pilot, tmp_path, policy="seeing.pt") == "landed"
    assert not aircraft.board.armed
    assert aircraft.race.gates_passed.item() >= pilot.sight.lap_gates.item()
    [path] = tmp_path.glob("*_stand-in_*.jsonl")
    flight = read(path)
    assert flight.start["source"] == "stand-in"
    assert "truth" not in flight.start
    assert not any("truth" in line for line in (*flight.frames, *flight.pictures))
    late = [p["t"] - p["taken"] for p in flight.pictures]
    assert min(late) > 0.03
    assert max(late) < 0.07
    assert flight.events[-1]["what"] == "landed"
    assert "gate" in [e["what"] for e in flight.events]


@pytest.mark.parametrize(
    ("what", "why", "within_s"),
    [
        ("no video", "no video", 0.4),
        ("snow", "lost", 0.7),
        ("silent", "silent", 0.6),
        ("empty battery", "battery", 2.0),
        ("broken radio", "radio", 0.1),
        ("failsafe", "switched its motors off", 0.1),
        ("disarmed", "switched its motors off", 0.1),
        ("upside down", "crashed", 0.6),
        ("slow computer", "too slow", 0.2),
    ],
)
def test_what_ends_a_flight(what, why, within_s):
    aircraft, pilot = ready(what, laps=20)
    assert why in fly(aircraft, pilot)
    assert not aircraft.board.armed
    # stop() then waits for a second.
    assert aircraft.now() - 1.0 - (aircraft.began + 1.5) < within_s


class Compiler:
    """Takes the place of torch's own. It is quick, and it counts."""

    def __init__(self) -> None:
        self.compiled = 0

    def __call__(self, graph: torch.fx.GraphModule, _: object) -> Callable[..., object]:
        self.compiled += 1
        return graph.forward


def test_however_often_the_settings_change_the_pilot_is_compiled(monkeypatch):
    compiler = Compiler()
    monkeypatch.setattr(torch, "compile", partial(torch.compile, backend=compiler))
    drone = AIR65
    for name in ("motor_idle", "tpa_rate", "d_cutoff_hz", "gyro_cutoff_hz", "i_throttle_min"):
        changed = {name: 1.1 * getattr(drone.controller, name)}
        drone = replace(drone, controller=replace(drone.controller, **changed))
        before = compiler.compiled
        race = put_down(practice_track(0, "cpu"), "cpu", drone=drone)
        RemotePilot(race, None, 0, late_s=0.03).warm_up()
        assert compiler.compiled > before, name


def test_nothing_is_compiled_while_the_sticks_wait(monkeypatch):
    compiler = Compiler()
    unknown = torch.compile(lambda x: x + 1, backend=compiler)
    aircraft, pilot = ready("broken radio")
    sticks = pilot.sticks

    def surprised() -> Tensor:
        assert unknown(torch.zeros(1)) == 1
        return sticks()

    monkeypatch.setattr(pilot, "sticks", surprised)
    assert "radio" in fly(aircraft, pilot)
    assert not compiler.compiled
    unknown(torch.zeros(1))
    assert compiler.compiled


@pytest.mark.parametrize("alone", [True, False])
def test_a_drone_that_hangs_in_a_gate_stops_its_motors(alone):
    aircraft, pilot = ready(laps=20)
    hung, passed = [], [(0.0, 0.0)]  # when, and how many gates it believes it has passed

    def hangs() -> bool:
        now, gates = aircraft.now(), pilot.sight.passed.item()
        if gates != passed[-1][1]:
            passed.append((now, gates))
        if now > aircraft.began + 1.5:
            aircraft.race.sim.crashed |= True  # the simulator holds it still
            hung.append(now)
        return False

    # Two other rules may notice it first, depending on where it hangs. Without them it may take
    # longer, as in its imagination it may get through a few more gates.
    only = Limits(unsure_s=math.inf, outside_m=math.inf) if alone else Limits()
    why = fly(aircraft, pilot, limits=only, asked_to_stop=hangs)
    if alone:
        assert why == "lost: it gets through no more gates"
        assert hung[-1] - passed[-1][0] < Limits.stuck_s + 0.05
    else:
        assert why.startswith("lost")
        assert hung[-1] - hung[0] < 2 * Limits.stuck_s


@pytest.mark.parametrize("policy", [SAVED / "seeing.pt", None])
def test_a_drone_that_sees_nothing_stays_on_the_floor(policy, tmp_path):
    aircraft = Snowed(put_down(practice_track(0, "cpu"), "cpu"), clears_s=math.inf)
    pilot = RemotePilot(aircraft.race, policy, 1, aircraft.late_s)
    pilot.warm_up()
    assert fly(aircraft, pilot, tmp_path) == "it can't see where it stands"
    assert max(aircraft.highest) == 0
    assert not aircraft.board.armed
    [log] = tmp_path.glob("*.jsonl")
    assert [e["to"] for e in read(log).events if e["what"] == "phase"] == ["look"]


@pytest.mark.parametrize("policy", [SAVED / "seeing.pt", None])
def test_it_takes_off_once_it_sees_where_it_stands(policy):
    aircraft = Snowed(put_down(practice_track(0, "cpu"), "cpu"), clears_s=0.6)
    pilot = RemotePilot(aircraft.race, policy, 1 if policy else 0, aircraft.late_s)
    pilot.warm_up()
    up_at = []

    def rises() -> bool:
        if not up_at and aircraft.highest[-1] > 0:
            up_at.append(aircraft.now())
        return False

    assert fly(aircraft, pilot, asked_to_stop=rises) == "landed"
    # Twelve pictures, a search of eight frames, and a few pictures that agree.
    assert aircraft.clears < up_at[0] < aircraft.clears + 0.4


def test_the_motors_dont_start_without_video(tmp_path, module, monkeypatch):
    line = module()
    lines = EXAMPLE_SETUP.read_text(encoding="utf-8").splitlines()
    video = {"input": str(tmp_path / "no video.nut"), "options": []}
    own = {**video, "port": line.port, "baud": 420000}
    for name, value in own.items():
        [k] = [k for k, said in enumerate(lines) if said.startswith(f"{name} =")]
        lines[k] = f"{name} = {json.dumps(value)}"
    setup = tmp_path / "my-drone.toml"
    setup.write_text("\n".join(lines), encoding="utf-8")
    (tmp_path / "my-drone.txt").write_text(READY, encoding="utf-8")
    monkeypatch.setattr(remote, "check_fit", lambda *_: None)
    monkeypatch.setattr("builtins.input", lambda _: pytest.fail("it offers to start the motors"))
    monkeypatch.setattr(sys, "argv", ["remote", "--circuit", "track1", "--setup", str(setup)])
    with pytest.raises(SystemExit, match="video"):
        remote.main()
    assert not any(armed for _, armed, _ in line.frames)


def test_a_battery_that_sags_for_a_moment_doesnt_end_a_flight():
    aircraft, pilot = ready("full throttle", laps=20)
    why = fly(aircraft, pilot, asked_to_stop=lambda: aircraft.now() > aircraft.began + 2.6)
    assert why == "stopped by hand"


def test_stopped_by_hand_before_it_flies():
    aircraft, pilot = ready()
    assert fly(aircraft, pilot, asked_to_stop=lambda: True) == "stopped by hand"
    assert aircraft.began == math.inf
    assert not aircraft.board.armed


def test_stopped_by_hand():
    aircraft, pilot = ready()
    assert fly(aircraft, pilot, asked_to_stop=lambda: aircraft.now() > 2) == "stopped by hand"
    assert not aircraft.board.armed


def test_a_pilot_that_fails_leaves_the_motors_off_and_its_log_closed(tmp_path, monkeypatch):
    aircraft, pilot = ready()
    thinks = pilot.sticks

    def breaks():
        if aircraft.now() > aircraft.began + 0.5:
            raise RuntimeError("oh no")
        return thinks()

    monkeypatch.setattr(pilot, "sticks", breaks)
    with pytest.raises(RuntimeError, match="oh no"):
        fly(aircraft, pilot, tmp_path)
    assert not aircraft.board.armed
    [path] = tmp_path.glob("*.jsonl")
    assert read(path).events[-1]["what"] == "the program failed"


def test_python_tidies_its_memory_before_a_flight_and_not_in_it():
    """Looking through everything takes it 0.2 s once a pilot is warmed up, and the sticks can't
    wait that long. In a flight it is left with what the flight itself has made."""
    aircraft, pilot = ready()
    before, in_flight = len(gc.get_objects()), []

    def look() -> bool:
        in_flight.append(len(gc.get_objects()))
        return len(in_flight) == 20

    assert fly(aircraft, pilot, asked_to_stop=look) == "stopped by hand"
    assert max(in_flight) < before / 4
    assert len(gc.get_objects()) > before / 2  # and afterwards with all of it again


@pytest.mark.parametrize("pipes", [True, False])
def test_without_a_policy_it_flies_slowly_and_lands(pipes, tmp_path):
    race = put_down(load(["track1"]) if pipes else practice_track(0, "cpu"), "cpu")
    aircraft = SimulatedAir65(race)
    aircraft.warm_up()
    pilot = RemotePilot(race, None, 1 if pipes else 0, aircraft.late_s, hover_s=1.0)
    pilot.warm_up()
    circuit = "track1" if pipes else None
    assert fly(aircraft, pilot, tmp_path, circuit=circuit, policy="none") == "landed"
    assert aircraft.race.gates_passed.item() == (12 if pipes else 0)
    [log] = tmp_path.glob("*.jsonl")
    flight = read(log)
    phases = [e["to"] for e in flight.events if e["what"] == "phase"]
    lap = ["slow lap", "flying back"] if pipes else []
    assert phases == ["look", "take-off", "hover", *lap, "landing", "motors off"]
    if pipes:  # It says where it was to land, which is where it stood, and it did.
        home, stood = flight.start["home"], load(["track1"])
        assert home["at"] == pytest.approx(stood.start[0, :2].tolist())
        facing = math.atan2(*reversed(home["facing"]))
        assert facing == pytest.approx(float(stood.facing[0]), abs=1e-5)
        assert math.dist(flight.frames[-1]["position"][:2], home["at"]) < 0.05
    assert flight.events[-1]["what"] == "landed"
    kept = [Measured.read(path) for path in tmp_path.glob("*.joints.toml")]
    assert [found.circuit for found in kept] == ([circuit] if pipes else [])
    for found in kept:  # the stand-in's joints are where the plan has them
        assert (found.joints - load([found.circuit]).joints[0]).abs().mean() < 0.01
        assert 0 < found.off_m < 0.01


def test_put_down_beside_its_mark_it_says_where_it_will_land(tmp_path):
    race = put_down(load(["track2"]), "cpu")
    aircraft = SimulatedAir65(race, seed=4, off_m=0.15)
    stood = aircraft.race.sim.position[0, :2].tolist()
    aircraft.warm_up()
    pilot = RemotePilot(race, SAVED / "pipes.pt", 1, aircraft.late_s)
    pilot.warm_up()
    fly(aircraft, pilot, tmp_path, circuit="track2", policy="pipes.pt")
    [log] = tmp_path.glob("*.jsonl")
    mark, flight = read(log).start["home"]["at"], logged_run.told(log)
    assert math.dist(stood, mark) > 0.2
    assert math.dist(stood, flight["home"]["at"]) < 0.06
    assert sum("beside its mark" in words for _, words in flight["events"]) == 1


@pytest.mark.parametrize(("pipes", "policy"), [(True, None), (True, "pipes.pt"), (False, None)])
def test_the_careful_pilots_line_is_planned_before_the_flight(pipes, policy, monkeypatch):
    """Planning it takes a tenth of a second among pipes, and the sticks can't wait that long: not
    at take-off, and not when a race is over and the careful pilot takes over to land. Round gates
    it flies only when there is no policy."""
    race = put_down(load(["track1"]) if pipes else practice_track(0, "cpu"), "cpu")
    aircraft = SimulatedAir65(race)
    # No laps: without a policy it only hovers, and with one it is to land after its first gate.
    pilot = RemotePilot(race, SAVED / policy if policy else None, 0, aircraft.late_s)
    pilot.warm_up()

    def too_late(*_: object) -> Line:
        raise AssertionError("the line was planned in the middle of a flight")

    def took_over() -> bool:
        return bool(pilot.lander.down.any())

    monkeypatch.setattr(Line, "through", too_late)
    assert fly(aircraft, pilot, asked_to_stop=took_over) == "stopped by hand"
    assert took_over()


def test_a_policy_that_wants_to_know_is_told_where_the_drone_will_be(tmp_path):
    policy = Policy.load(SAVED / "pipes.pt", CIRCUIT_LOOK)
    policy.looks_ahead |= True
    torch.save(policy.state_dict(), tmp_path / "ahead.pt")
    race = put_down(load(["track1"]), "cpu")
    aircraft = SimulatedAir65(race)
    pilot = RemotePilot(race, tmp_path / "ahead.pt", 2, aircraft.late_s)
    sight, off = pilot.sight, []
    foreseen = sight.ahead or pytest.fail("this policy is to be told where it will be")

    def stop() -> bool:
        true, now, ahead = aircraft.race.sim.position, sight.filter.position, foreseen.position
        off.append([(place - true).norm().item() for place in (now, ahead)])
        return aircraft.now() > 2.5

    fly(aircraft, pilot, asked_to_stop=stop)
    # Not the mean: this pilot loses its place at times, and then both are far out.
    believed, foreseen = np.median(off, 0)
    print(f"{believed:.3f} m behind, {foreseen:.3f} m off looking ahead")
    assert foreseen < believed / 2


def test_it_flies_among_pipes():
    race = put_down(load(["track1"]), "cpu")
    aircraft = SimulatedAir65(race)
    pilot = RemotePilot(race, SAVED / "pipes.pt", 2, aircraft.late_s)
    fly(aircraft, pilot, asked_to_stop=lambda: aircraft.now() > 4)
    assert aircraft.race.gates_passed.item() >= 1


def test_it_cannot_be_told_to_find_pipes():
    race = put_down(load(["track1"]), "cpu")
    with pytest.raises(ValueError, match="only gates can be found, not pipes"):
        RemotePilot(race, None, 1, 0.04, find_gates=True)


def test_only_a_simulated_flight_tells_its_recorder_how_it_ended(tmp_path):
    aircraft, pilot = ready()
    recorder = Recorder(pilot, tmp_path, [0], aircraft.kind)
    sim = aircraft.race.sim
    before = sim.position.clone(), sim.velocity.clone(), sim.attitude.clone()
    out = aircraft.race.step(torch.zeros(1, 4))
    with pytest.raises(TypeError, match="a real one is ended with end"):
        recorder.outcome(out, before)


@needs_ffmpeg
def test_the_detector_reads_whole_pictures(tmp_path):
    aircraft, pilot = ready(draw=True)
    sight, off, used = pilot.sight, [], 0

    def look() -> bool:
        nonlocal used
        if sight.found:
            off.append((sight.filter.position - aircraft.race.sim.position).norm().item())
            used += sight.filter.used.item()
        return aircraft.now() > aircraft.began + 1.2

    fly(aircraft, pilot, tmp_path, asked_to_stop=look)
    [log] = tmp_path.glob("*.jsonl")
    kept = list(footage.pictures(read(log)))
    assert len(kept) > 30
    # What is in the video is what the pilot saw: the detector finds the same corners in it.
    seen = {round(p["taken"], 4): p["corners"] for p in read(log).pictures}
    compared = 0
    for picture in kept:
        corners = [c for c in seen.get(round(picture.taken, 4), []) if c[4] > 0.9]
        if not corners:
            continue
        found = sight._find(picture)  # noqa: SLF001
        again = found.spot[found.sure > 0.5]
        near = torch.cdist(torch.tensor(corners)[:, :2], again).min(-1).values
        compared += len(corners)
        assert near.median() < 1.0  # pixels
    assert compared > 20
    assert len(off) > 30
    assert used / len(off) > 2
    assert max(off) < 0.5


class Remembered:
    """Stands in for a detector, and says again what that said about one picture."""

    def __init__(self, detector: Callable[[Tensor], Tensor], picture: Picture):
        with torch.no_grad():
            light = torch.from_numpy(picture.seen).permute(2, 0, 1)[None].float() / 255
            self.said = detector(light)

    def __call__(self, _pictures: Tensor) -> Tensor:
        return self.said


def next_picture(receiver: Receiver) -> Picture:
    end = time.monotonic() + 20
    while not (pictures := receiver.new()):
        assert time.monotonic() < end, f"no video. {receiver.trouble}"
        time.sleep(0.002)
    return pictures[-1]


@needs_ffmpeg
@pytest.mark.parametrize("policy", ["pipes.pt", None])
def test_the_real_thing_as_far_as_that_goes(policy, tmp_path, module, pilots_work):
    """Video from a recording and a serial line, in real time. The recording shows no gates, so the
    pilot has to give up, and that before it takes off.

    How busy the machine is must not decide a test, so three things are not as in a real flight. The
    detector looks at the video before the flight, and in it only says again what it said then:
    without a graphics card it needs longer for a picture than there is until the next one comes.
    And this flight's guard lets a frame be as late as it likes. That rule has a test of its own,
    with a clock that the test moves: the slow computer in test_what_ends_a_flight.
    And the radio, which switches the motors off when it has had no sticks for STALE_S, is patient.
    The test counts the pilot's own work between two sendings instead.
    """
    path = recording(tmp_path / "video.nut", "bff")
    again = Source(str(path), ("-stream_loop", "-1"), frames_hz=FRAMES, live=False)
    line = module()
    race = put_down(load(["track1"]), "cpu")
    with Receiver(again) as receiver, Radio(line.port, 420000) as radio:
        aircraft = RealAir65(receiver, radio)
        pilot = RemotePilot(race, SAVED / policy if policy else None, 1, aircraft.late_s)
        pilot.warm_up()
        radio.open()
        detector, on = pilot.sight.detector, pilot.sight.looks_on
        assert watch(receiver, detector, on, 1.0).things == 0
        pilot.sight.detector = Remembered(detector, next_picture(receiver))
        why = fly(aircraft, pilot, tmp_path / "logs", Limits(slow_s=math.inf))
    assert why == "it can't see where it stands"
    assert np.diff(pilots_work).max() < STALE_S
    assert {sticks[3] for _, armed, sticks in line.frames if armed} == {0.0}
    assert any(armed for _, armed, _ in line.frames)
    assert not line.drone.armed
    [log] = (tmp_path / "logs").glob("*_real_*.jsonl")
    flight = read(log)
    assert flight.events[-1]["what"] == why
    assert Limits.look_s < flight.events[-1]["t"] < Limits.look_s + 0.03
    kept = list(footage.pictures(flight))
    # 60 pictures a second come, and the last ones are still on their way when the flight ends.
    assert len(kept) == len(flight.films) >= 30 * Limits.look_s


def test_a_picture_that_is_repeated_is_left_out():
    race = put_down(load(["track1"]), "cpu")
    pilot = RemotePilot(race, None, 1, late_s=0.03)
    first, other = (np.full((HEIGHT, WIDTH, 3), value, np.uint8) for value in (10, 11))
    pilot.tell(0.0, [Picture(0.00, first), Picture(0.02, first.copy())], 4.0)
    pilot.tell(0.1, [Picture(0.05, first.copy()), Picture(0.07, other), Picture(0.08, first)], 4.0)
    assert [picture.taken for picture in pilot.sight.waiting] == [0.00, 0.07, 0.08]
