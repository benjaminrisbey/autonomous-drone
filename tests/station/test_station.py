"""The ground station: what it works out, whole flights of a stand-in through it, and the time on
the ground with a real video and a real serial line."""

import http.client
import json
import math
import os
import shutil
import socket
import sys
import threading
import time
from dataclasses import fields
from functools import partial
from itertools import pairwise
from pathlib import Path
from typing import Any

import pytest
import torch

from air65.dashboard.flying import AFAR, LOOKS, ORDERS, SITE
from air65.flight import preflight
from air65.flight.rehearsal import Rehearsal
from air65.flight.remote import FALLEN, Limits
from air65.flight.stand_in import SimulatedAir65
from air65.hardware.radio import STALE_S, StoppedByHandError
from air65.records import fit
from air65.records.flightlog import Flight, FlightLog, read
from air65.station import station as st
from air65.station.station import HOVER, RACE, SLOW, Choice, LapClock, Station
from air65.tracks.circuit import load
from air65.vision.camera import HEIGHT, WIDTH
from shared import EXAMPLE_SETUP, READY, recording, there

needs_ffmpeg = pytest.mark.skipif(not shutil.which("ffmpeg"), reason="needs ffmpeg")


@pytest.fixture
def asides(monkeypatch) -> list[str]:
    """Has the station's long calculations done here, so that a test can change them. Says which
    they were."""
    done = []

    def here(work, *args):
        done.append(work.__name__)
        return work(*args)

    monkeypatch.setattr(st, "aside", here)
    return done


def test_lap_times_come_from_the_gates_it_has_passed():
    clock = LapClock()
    for passed, t in [
        (0, 0.5),
        (1, 1.0),
        (2, 1.6),
        (3, 2.4),
        (4, 3.0),
        (5, 3.5),
        (5, 3.6),
        (6, 4.3),
    ]:
        clock.note(passed, t)
    # Three gates a lap, and a lap runs from the first gate to the first gate.
    assert clock.laps(3) == pytest.approx([2.0])
    assert clock.last_lap(3) == pytest.approx([0.6, 1.4, 2.0])
    assert clock.this_lap(3) == pytest.approx([0.5, 1.3])
    assert clock.into_lap(3, 5.0) == pytest.approx(2.0)
    assert clock.laps(0) == []
    assert LapClock().into_lap(3, 1.0) is None


def test_laps_start_again_when_its_map_is_finished():
    clock = LapClock()
    for passed, t in [(1, 1.0), (2, 2.0), (3, 3.0), (0, 3.5), (1, 4.0), (2, 4.5), (3, 5.0)]:
        clock.note(passed, t)
    assert clock.at == [4.0, 4.5, 5.0]
    assert clock.laps(2) == pytest.approx([1.0])


def test_the_best_laps_in_a_row():
    assert st.best_run([3.0, 2.0, 2.5, 2.1, 4.0]) == pytest.approx(6.6)
    assert st.best_run([3.0, 2.0]) is None


def test_tilt_from_its_attitude():
    half = 2**-0.5
    assert st.tilt_of([1.0, 0.0, 0.0, 0.0]) == pytest.approx((0.0, 0.0, 0.0))
    assert st.tilt_of([half, half, 0.0, 0.0]) == pytest.approx((90.0, 0.0, 0.0))
    assert st.tilt_of([half, 0.0, 0.0, half]) == pytest.approx((0.0, 0.0, 90.0))


def test_a_choice_that_cant_be_flown_is_refused():
    choice = Choice()
    assert choice.changed({"laps": 5, "limits": {"volts": 3.2}}).limits.volts == 3.2
    assert choice.changed({"plan": SLOW, "laps": 2}).flown_laps == 2
    assert choice.changed({"laps": 2}).flown_laps == 0  # a hover flies none
    for told in (
        {"plan": "loop the loop"},
        {"laps": 0},
        {"limits": {"video_s": 0}},
        {"laps": "many"},
        {"limits": {"volts": None}},
        {"limits": {"volts": math.nan}},
        {"limits": {"tilt_deg": math.inf}},
        {"start_volts": 0},
        {"start_volts": 9},
    ):
        with pytest.raises((ValueError, TypeError)):
            choice.changed(told)


def a_flight(folder: Path, seconds: float, video_until: float) -> Flight:
    """The log of a race with a picture every 20 ms until its video stops."""
    with FlightLog(folder / "a.jsonl", source="real") as log:
        for i in range(round(100 * seconds)):
            t = i / 100
            if i % 2 == 0 and t < video_until:
                log.picture(t, [[1.0, 1.0, 2.0, 2.0, 0.9]] * 4, 4)
            moves = {"position": [0.0, 0.0, -1.0], "velocity": [3.0, 0.0, 0.0]}
            log.frame(t, "race", 0, **moves, doubt=0.05, volts=3.8)
        log.event(seconds, "no video")
    return read(log.path)


@pytest.mark.parametrize(
    ("seconds", "video_until", "longest_ms"), [(5.0, 9.0, 20), (5.0, 4.69, 310), (0.32, 0.0, 310)]
)
def test_the_wait_that_ends_a_flight_counts(seconds, video_until, longest_ms, tmp_path):
    findings = st.diagnosis(a_flight(tmp_path, seconds, video_until))["findings"]
    said = [found for found in findings if "Longest wait" in found["what"]]
    waited = f"Longest wait for a picture: {longest_ms} ms."
    assert said == [{"what": waited, "bad": longest_ms > 100}]


def test_how_near_a_flight_came_to_what_stops_it_is_told(tmp_path):
    near = st.nearest(a_flight(tmp_path, 5.0, 4.69), Limits())
    assert near["video_s"] == pytest.approx(0.31, abs=0.02)
    assert (near["volts"], near["flight_s"]) == (3.8, pytest.approx(4.99))
    assert near["fit"] == 1.0 and near["unsure_s"] == near["video_s"]
    assert near["stuck_s"] == pytest.approx(4.99), "it went through no gate"
    # Its log has neither how late its orders were nor how large its room is.
    assert not {"slow_s", "outside_m"} & set(near)
    assert set(near) <= {f.name for f in fields(Limits)}
    with FlightLog(tmp_path / "empty.jsonl") as log:
        log.event(0.0, "no video")
    assert st.nearest(read(log.path), Limits()) == {}


def test_the_page_is_told_the_opening_of_each_gate():
    course = load(["track1"])
    gates = torch.tensor(st.openings(course))
    used = int(course.gates[0])
    assert gates.shape == (used, 4, 3)
    assert torch.allclose(gates.mean(1), course.middle[0, :used], atol=2e-3)
    # One after the other round it, so opposite sides are as long as each other.
    sides = (gates.roll(-1, 1) - gates).norm(dim=-1)
    assert torch.allclose(sides[:, :2], sides[:, 2:], atol=3e-3) and bool((sides > 0.3).all())


def test_every_way_a_flight_ends_has_something_to_say():
    for why in ("landed", "no video", "crashed, by its tilt", FALLEN, "the drone doesn't answer"):
        state, happened, _ = st.ending(why)
        assert state in (st.LANDED, st.STOPPED, st.LINK_LOST, st.FAILED)
        assert happened
    assert st.ending("the radio on /dev/ttyUSB0 has stopped working")[0] == st.FAILED
    assert "something new" in st.ending("something new")[1]


def test_the_measured_delay_goes_into_the_setup_file():
    example = EXAMPLE_SETUP.read_text(encoding="utf-8")
    assert "\n# loop_s = 0.045" in example
    once = st.with_loop(example, 0.0512)
    assert "\nloop_s = 0.0512" in once
    assert "# loop_s = 0.045" not in once
    twice = st.with_loop(once, 0.06)
    assert twice.count("loop_s =") == 1
    assert "\nloop_s = 0.0600" in twice
    bare = st.with_loop('[video]\ninput = "x"\n\n[radio]\n', 0.05)
    assert bare.startswith("[video]\nloop_s = 0.0500")
    # Only a line of that part counts, and one in force before one in a comment.
    elsewhere = "# loop_s = 1 is a note\n[radio]\n# loop_s = 2\n[video]\n# loop_s = 3\nloop_s = 4\n"
    put = st.with_loop(elsewhere, 0.05)
    assert "# loop_s = 1 is" in put
    assert "# loop_s = 2\n" in put
    assert "# loop_s = 3\nloop_s = 0.0500" in put
    with pytest.raises(ValueError, match=r"no \[video\] part"):
        st.with_loop("[radio]\n", 0.05)


def test_a_port_that_isnt_there_is_said_before_anything_is_opened(tmp_path):
    pytest.importorskip("serial")
    assert "Is the radio module plugged in" in st.port_trouble(str(tmp_path / "ttyUSB7"))


def test_a_second_station_opens_nothing(tmp_path, monkeypatch):
    opened: list[bool] = []
    monkeypatch.setattr(Station, "start", lambda _: opened.append(True))
    monkeypatch.setenv("CUDA_VISIBLE_DEVICES", "0")
    with socket.create_server(("127.0.0.1", 0)) as first:
        port = str(first.getsockname()[1])
        told = ["station", "--simulate", "--logs", str(tmp_path), "--port", port]
        monkeypatch.setattr(sys, "argv", told)
        with pytest.raises(SystemExit, match=f"port {port}"):
            st.main()
    assert not opened
    assert os.environ["CUDA_VISIBLE_DEVICES"] == ""  # the card is not for a stand-in


def station_for(tmp_path, **told) -> Station:
    choice = Choice().changed(told)
    return Station(choice, tmp_path, None, simulate=True, real_time=False, needs_page=False)


def wait_for(station: Station, state: str, seconds: float = 120.0, and_also=None) -> dict[str, Any]:
    end = time.monotonic() + seconds
    while time.monotonic() < end:
        view = station.look()
        if view["state"] == state and (and_also is None or and_also(view)):
            return view
        time.sleep(0.02)
    raise AssertionError(f"still {station.look()['state']}: {station.look().get('why')}")


def missing(view: dict[str, Any]) -> list[str]:
    """What still keeps it on the ground, or one thing as long as it hasn't looked at all."""
    return [
        str(row["name"])
        for row in view.get("checks") or [{"name": "?", "ok": False}]
        if not row["ok"]
    ]


def happened(view: dict[str, Any]) -> list[str]:
    """What the station noticed lately, the newest first."""
    return [event["what"] for event in view["events"]]


def check_room(station: Station, seconds: float = 120.0) -> dict[str, Any]:
    """Says that nobody is near the track once nothing else is missing, as it only counts then."""
    wait_for(station, st.NOT_READY, seconds, lambda v: missing(v) == ["Room"])
    station.order("room")
    return wait_for(station, st.READY)


def fly_one(station: Station, ends: str = st.LANDED) -> dict[str, Any]:
    check_room(station)
    station.order("start")
    return wait_for(station, ends, and_also=lambda v: v.get("ended"))


def test_a_hover_from_the_checks_to_the_log_and_then_another(tmp_path):
    station = station_for(tmp_path)
    station.start()
    try:
        # Its first word comes a moment after the first look, so that is waited for.
        view = wait_for(station, st.NOT_READY, and_also=lambda v: missing(v) == ["Room"])
        assert "Nobody near the track?" in view["why"]
        assert view["can"] == ["choose"]
        station.order("start")  # which does nothing while a check fails
        over = fly_one(station)
        last = over["last"]
        assert last["why"] == "landed"
        assert not [found for found in last["findings"] if found["bad"]]
        assert "slow lap" in last["next"]
        [log] = tmp_path.glob("*.jsonl")
        flight = read(log)
        assert flight.start["plan"] == HOVER
        assert flight.events[-1]["what"] == "landed"
        assert station.flights()[0]["good"]
        assert station.flight(log.name)["diagnosis"]["why"] == "landed"
        # Everything it noticed is kept beside the logs, and in the report.
        assert "Last flight" in station.report()

        station.order("clear")
        again = fly_one(station)
        assert again["last"]["why"] == "landed"
        assert len(list(tmp_path.glob("*.jsonl"))) == 2
    finally:
        station.close()
    journal = (tmp_path / st.JOURNAL).read_text(encoding="utf-8")
    assert "Motors on" in journal
    assert "landed" in journal


def test_what_was_asked_or_said_long_ago_starts_no_motors(tmp_path, monkeypatch):
    station = station_for(tmp_path)
    station.start()
    try:
        check_room(station)
        station.orders.put(("start", {}, time.monotonic() - st.START_GOOD_S))
        wait_for(station, st.READY, and_also=lambda v: "too late" in happened(v)[0])
        # Somebody swaps the battery, or stops it on the ground, or it is a while ago.
        volts, changed = station.choice.start_volts, {"start_volts": 4.4}
        with monkeypatch.context() as swapped:
            swapped.setattr(st, "battery_trouble", lambda *_: "there is none")
            wait_for(station, st.NOT_READY, and_also=lambda v: missing(v) == ["Battery", "Room"])
            station.order("room")
            wait_for(station, st.NOT_READY, and_also=lambda v: "last" in happened(v)[0])
        check_room(station)
        station.order("stop")
        wait_for(station, st.STOPPED)
        station.order("clear")
        check_room(station)
        monkeypatch.setattr(st, "ROOM_S", 0.0)
        wait_for(station, st.NOT_READY, and_also=lambda v: missing(v) == ["Room"])
        # What is chosen is what the page shows, without a new track being loaded.
        version = station.version
        station.order("choose", changed)
        wait_for(station, st.NOT_READY, and_also=lambda _: station.version > version)
        assert volts != station.scene["choice"]["start_volts"] == 4.4
    finally:
        station.close()


def test_a_pilot_that_hangs_in_flight_is_told_to_the_page(tmp_path):
    station = Station(Choice(), tmp_path, None)
    station.show(state=st.SLOW_LAP, motors=True, can=["stop", "land"])
    station.frame_at = time.monotonic()
    assert station.look()["motors"]
    station.frame_at -= st.HANGS_S
    assert station.look()["state"] == st.LINK_LOST
    assert not station.look()["motors"]


def test_a_journal_that_cant_be_written_is_said_once(tmp_path):
    (tmp_path / st.JOURNAL).mkdir()
    station = station_for(tmp_path)
    station.journal.start()
    station.note("one")
    station.note("two")
    station.journal.stop()
    said = [e["what"] for e in station.events if "written down" in e["what"]]
    assert len(said) == 1


def test_a_station_that_was_closed_can_be_closed_again(tmp_path):
    """Its program closes it at its end, and Python does so once more on its way out. That second
    time there is nothing left to do, and nothing to complain of."""
    station = station_for(tmp_path)
    station.start()
    station.close()
    station.close()
    assert not station.crew.is_alive()


def test_a_log_with_numbers_that_were_none_can_be_looked_at(tmp_path):
    with FlightLog(tmp_path / "a.jsonl", source="real") as log:
        for i in range(300):
            at = [math.nan if i > 200 else 0.0, 0.0, -1.0]
            log.frame(i / 100, "race", i // 50, position=at, velocity=at, doubt=at[0], volts=at[0])
        log.event(3.0, "lost: its position makes no sense")
    station = station_for(tmp_path)
    assert station.flights()[0]["name"] == "a.jsonl"
    assert "reckoning broke down" in station.flight("a.jsonl")["diagnosis"]["happened"]


def test_a_slow_lap_can_be_told_to_land_early(tmp_path):
    station = station_for(tmp_path, plan=SLOW, laps=3)
    station.start()
    try:
        check_room(station)
        station.order("land")  # on the ground, which the flight must not take for its own
        station.order("start")
        flying = wait_for(station, st.SLOW_LAP, and_also=lambda v: v.get("passed", 0) >= 1)
        assert "land" in flying["can"]
        station.order("land")
        over = wait_for(station, st.LANDED, and_also=lambda v: v.get("ended"))
        assert over["passed"] < over["gates"]  # of three laps, not one was finished
        assert any(e["what"] == "Landing asked for" for e in over["events"])
    finally:
        station.close()


def flown_back(tmp_path, plan, told_to_land):
    """A station whose drone has flown its laps and landed after them, the folder of its log, and
    what the station said on the way back and at the end. The saved pilot may get lost, by no more
    than a rounding error, so there are three drones for that."""
    for number in (3, 4, 2):
        folder = tmp_path / str(number)
        folder.mkdir()
        station = station_for(folder, track="track1", plan=plan, number=number)
        station.start()
        try:
            check_room(station)
            station.order("start")
            back = wait_for(station, st.FLYING_BACK, seconds=60.0)
            if told_to_land:
                station.order("land")
            over = wait_for(station, st.LANDED, 60.0, lambda v: v.get("ended"))
            return station, folder, back, over
        except AssertionError as error:
            station.close()
            why = error
    raise why


@pytest.mark.parametrize("plan", [SLOW, RACE])
@pytest.mark.parametrize("told_to_land", [False, True])
def test_after_its_laps_it_flies_back_which_is_no_lap_and_can_be_cut_short(
    tmp_path, monkeypatch, plan, told_to_land
):
    monkeypatch.setattr(st, "NEWEST_PILOT", tmp_path / "none")  # the saved one is always there
    station, folder, back, over = flown_back(tmp_path, plan, told_to_land)
    try:
        assert "land" in back["can"]
        assert "back to where it started" in back["why"]
        said = [e["what"] for e in over["events"]]
        assert "Slow lap" not in said[: said.index("Flying back")]  # the newest comes first
        assert over["passed"] == back["passed"] <= over["gates"] + 1  # though it flew through more
        assert len(over["laps"]) == (plan == RACE)
        [log] = folder.glob("*.jsonl")
        flight = read(log)
        off_m = math.dist(flight.frames[-1]["position"][:2], flight.start["home"]["at"][:2])
        # Its way back begins near the start, so asked early it may land close to that too.
        assert ("Landing asked for" in said) if told_to_land else (off_m < 0.1)
    finally:
        station.close()


def test_stop_ends_a_flight_even_while_the_motors_are_starting(tmp_path, monkeypatch):
    def start(_self, asked_to_stop):
        """A drone that takes its time to arm, as a real one does."""
        end = time.monotonic() + 30
        while not asked_to_stop():
            assert time.monotonic() < end, "nobody asked it to stop"
            time.sleep(0.01)
        raise StoppedByHandError

    monkeypatch.setattr(st.SimulatedAir65, "start", start)
    station = station_for(tmp_path)
    station.start()
    try:
        check_room(station)
        station.order("start")
        wait_for(station, st.TAKING_OFF)
        station.order("stop")
        over = wait_for(station, st.STOPPED, and_also=lambda v: v.get("ended"))
        assert not over["motors"]
        assert over["last"]["why"] == "stopped by hand"
        assert "Esc" in over["why"]
    finally:
        station.close()


def test_a_flight_ends_when_the_page_stops_asking(tmp_path):
    station = station_for(tmp_path)
    station.needs_page, station.real_time = True, True
    station.start()
    try:
        check_room(station)
        station.order("start")
        time.sleep(st.PAGE_GONE_S + 3.0)  # nobody looks
        over = wait_for(station, st.STOPPED, and_also=lambda v: v.get("ended"))
        assert "stopped asking" in over["why"]
    finally:
        station.close()


def test_only_the_page_that_started_a_flight_watches_over_it(tmp_path):
    station = station_for(tmp_path)
    station.asked_at = 0.0
    station.look(None)  # another device, which could not stop it
    assert station.asked_at == 0.0
    station.look("any")
    assert station.asked_at > 0.0
    station.order("start", {"page": "mine"})
    station.asked_at = 0.0
    station.look("another window")
    station.look(None)
    assert station.asked_at == 0.0
    station.look("mine")
    assert station.asked_at > 0.0


def test_a_practice_from_another_device_outlasts_a_hiccup(tmp_path):
    station = station_for(tmp_path)
    station.order("start", {"page": "phone"}, afar=True)
    telling = st.Telling.__new__(st.Telling)
    telling.station, telling.stopped_by = station, ""
    station.needs_page = True
    station.asked_at = time.monotonic() - st.AFAR_GONE_S + 1.0
    assert not telling.asked_to_stop()
    station.asked_at = time.monotonic() - st.AFAR_GONE_S - 0.1
    assert telling.asked_to_stop()
    # The next flight is started here, and is watched over as closely as before.
    station.order("start", {"page": "here"})
    station.asked_at, telling.stopped_by = time.monotonic() - st.PAGE_GONE_S - 0.1, ""
    assert telling.asked_to_stop()


def test_a_stand_in_that_was_left_ends(tmp_path):
    station = station_for(tmp_path)
    waited = threading.Event()

    def wait() -> None:
        assert station.wait_until_left(0.5)
        waited.set()

    threading.Thread(target=wait, daemon=True).start()
    for _ in range(10):
        time.sleep(0.1)
        station.look(None)
        assert not waited.is_set()
    assert waited.wait(5.0)
    station.closing.set()
    station.look()
    assert not station.wait_until_left(60.0)


@pytest.mark.parametrize("simulate", [True, False])
def test_another_device_can_fly_a_stand_in_and_never_the_real_drone(tmp_path, simulate):
    station = Station(Choice(), tmp_path, None, simulate=simulate)
    serving = st.server(station, 0)
    threading.Thread(target=serving.serve_forever, daemon=True).start()

    def ask(how: str, what: str, body: bytes | None = None) -> int:
        asking = http.client.HTTPConnection("127.0.0.1", serving.server_address[1], timeout=5)
        try:
            asking.request(how, f"/{what}", body, {AFAR: "1", st.OURS: "page"})
            return asking.getresponse().status
        finally:
            asking.close()

    allowed = 200 if simulate else 403
    try:
        for look in LOOKS:
            assert ask("GET", look) == 200
        assert ask("GET", "report") == ask("GET", "flights") == allowed
        # Only somebody who could stop the drone watches over it.
        station.asked_at = 0.0
        assert ask("GET", "state?phone") == 200
        assert (station.asked_at > 0.0) == simulate
        for order in sorted(ORDERS - {"close", "save-delay"}):
            assert ask("POST", order, b'{"page": "phone", "real": true}') == allowed, order
        assert ask("POST", "save-delay") == 403  # into the real drone's setup file
        assert station.simulate == simulate
        if not simulate:
            assert station.orders.empty()
            assert not station.stop_now.is_set()
            assert not station.land_now.is_set()
            assert station.watcher == ""
            for order in ORDERS:
                with pytest.raises(PermissionError):
                    station.order(order, afar=True)
        assert ask("POST", "close") == allowed
    finally:
        serving.shutdown()
        serving.server_close()


def test_a_track_that_isnt_there_is_said_and_can_be_put_right(tmp_path):
    station = station_for(tmp_path)
    station.start()
    try:
        wait_for(station, st.NOT_READY, and_also=lambda v: v.get("checks"))
        station.order("choose", {"track": "no such track", "plan": SLOW})
        first = station.scene["title"]
        said = "Not changed: there is no circuit called no such track"
        wait_for(station, st.NOT_READY, and_also=lambda v: said in happened(v))
        assert station.choice == Choice()
        station.order("choose", {"track": "track2", "plan": SLOW})
        wait_for(station, st.NOT_READY, and_also=lambda _: station.scene["title"] != first)
        assert station.scene["pipes"]
        assert station.scene["pilot"] == "careful"
    finally:
        station.close()


def test_the_usual_pilot_is_a_trainings_newest_on_the_tracks_it_practised_on(
    left_behind, monkeypatch
):
    monkeypatch.setattr(st, "NEWEST_PILOT", left_behind(name="cam9")[0])
    known = st.policies("track1")
    first, *others = known
    assert first.startswith("cam9 of 2 January")
    assert known[first] == st.NEWEST_PILOT / "pipes.pt"
    assert others == ["pipes.pt", "any-pipes.pt"]  # the saved ones can still be chosen
    assert list(st.policies("track3")) == ["pipes.pt", "any-pipes.pt"]


def test_the_page_can_tell_the_newest_pilot_from_the_saved_one(left_behind, monkeypatch, tmp_path):
    (tmp_path / "logs").mkdir()
    monkeypatch.setattr(st, "NEWEST_PILOT", left_behind(name="cam9")[0])
    station = station_for(tmp_path / "logs", track="track1", plan=RACE)
    station.start()
    try:
        wait_for(station, st.NOT_READY, and_also=lambda v: v["why"].startswith("Room"))
        assert station.scene["pilot"] == station.scene["policies"][0]
        assert station.scene["pilot"].startswith("cam9")
        assert station.bench
        assert station.bench.plan.policy == st.NEWEST_PILOT / "pipes.pt"
        station.order("choose", {"policy": "pipes.pt"})
        wait_for(station, st.NOT_READY, and_also=lambda _: station.scene["pilot"] == "pipes")
        assert station.bench.plan.policy == st.SAVED / "pipes.pt"
        station.order("choose", {"track": "track3", "policy": "cam9"})
        view = wait_for(station, st.NOT_READY, and_also=lambda v: "isn't a pilot for" in v["why"])
        assert view["checks"][-1]["name"] == "Track and pilot"
    finally:
        station.close()


def test_the_page_and_what_it_may_ask(tmp_path):
    station = station_for(tmp_path)
    serving = st.server(station, 0)
    port = serving.server_address[1]
    answering = threading.Thread(target=serving.serve_forever, daemon=True)
    answering.start()

    def allowed(how: str, what: str, headers: dict[str, str]) -> str | None:
        """Which page a browser may let read that answer."""
        asking = http.client.HTTPConnection("127.0.0.1", port, timeout=5)
        try:
            asking.request(how, "/" + what, None, headers)
            return asking.getresponse().getheader("Access-Control-Allow-Origin")
        finally:
            asking.close()

    def ask(how: str, what: str, headers: dict[str, str] | None = None) -> tuple[int, bytes]:
        asking = http.client.HTTPConnection("127.0.0.1", port, timeout=5)
        try:
            asking.request(how, "/" + what, b"" if how == "POST" else None, headers or {})
            answer = asking.getresponse()
            return answer.status, answer.read()
        finally:
            asking.close()

    def order(what: str, body: bytes) -> int:
        asking = http.client.HTTPConnection("127.0.0.1", port, timeout=5)
        try:
            asking.request("POST", f"/{what}", body, {st.OURS: "page"})
            return asking.getresponse().status
        finally:
            asking.close()

    def post(what: str, headers: dict[str, str]) -> int:
        return ask("POST", what, headers)[0]

    try:
        assert ask("GET", "")[0] == 302  # to the site, which has the page
        assert json.loads(ask("GET", "state")[1])["state"] == st.GETTING_READY
        assert b"Ground station report" in ask("GET", "report")[1]
        # Only our own page may start the motors, but anyone may stop them.
        assert post("start", {}) == 403
        assert post("stop", {}) == 200
        assert station.stop_now.is_set()
        assert post("start", {st.OURS: "page"}) == 200
        assert post("fly-away", {st.OURS: "page"}) == 404
        # An order that makes no sense is refused here, and never reaches the crew.
        waiting = station.orders.qsize()
        assert order("choose", b"[1, 2]") == order("choose", b"{") == 400
        assert order("choose", b" " * (st.BODY_BYTES + 1)) == 400
        assert station.orders.qsize() == waiting
        station.stop_now.clear()
        assert order("stop?now", b"{") == 200  # but a stop is one, whatever comes with it
        assert station.stop_now.is_set()
        # A page from elsewhere that has a name of its own point at this computer is told nothing,
        # and may start nothing. It may still stop the motors.
        other = {"Host": "evil.example:8770"}
        assert ask("GET", "state", other)[0] == 403
        assert post("start", {st.OURS: "page", **other}) == 403
        assert post("stop", other) == 200
        # Our own page comes from the dashboard's port, and a browser lets it read the answers
        # and send its orders only if it is told so. It is told so of no other page.
        page = {"Origin": f"http://localhost:{SITE}"}
        assert allowed("GET", "state", page) == page["Origin"]
        assert allowed("OPTIONS", "start", page) == page["Origin"]
        assert post("start", {st.OURS: "page", **page}) == 200
        for elsewhere in ("http://localhost:3000", "http://evil.example", "null"):
            page = {"Origin": elsewhere}
            assert ask("GET", "state", page)[0] == 403
            assert allowed("GET", "state", page) is None
            assert ask("OPTIONS", "start", page)[0] == 403
            assert post("start", {st.OURS: "page", **page}) == 403
            assert post("stop", page) == 200
        # The page can end the program, but not under a drone in the air.
        assert post("close", {}) == 403
        station.show(state=st.HOVERING, motors=True)
        assert post("close", {st.OURS: "page"}) == 409
        assert answering.is_alive()
        station.show(state=st.LANDED, motors=False)
        assert post("close", {st.OURS: "page"}) == 200
        answering.join(timeout=5)
        assert not answering.is_alive()
    finally:
        serving.shutdown()
        serving.server_close()


def a_setup(folder: Path, port: str, settings: str | None = READY) -> Path:
    """A setup file for a drone whose video is a recording and whose radio is this port."""
    video = folder / "video.nut"
    if not video.exists():
        recording(video, "bff")
    text = f"""
[video]
input = "{video}"
options = ["-stream_loop", "-1"]
frames_hz = 30.0
fields = "bff"
live = false
late_s = 0.03

[radio]
port = "{port}"
baud = 420000

[start]
north_m = 0.0
east_m = -2.0
heading_deg = 0.0
"""
    if settings is not None:
        (folder / "my-drone.txt").write_text(settings, encoding="utf-8")
        text = 'settings = "my-drone.txt"\n' + text
    path = folder / "my-drone.toml"
    path.write_text(text, encoding="utf-8")
    return path


def row(view: dict[str, Any], name: str) -> dict[str, Any]:
    """A line of the list before take-off, or one that fails if it isn't on the list."""
    nothing = {"name": name, "ok": False, "says": "", "fix": "", "waits": False}
    return next((r for r in view.get("checks") or [] if r["name"] == name), nothing)


@needs_ffmpeg
@pytest.mark.usefixtures("asides")
def test_the_real_thing_on_the_ground_as_far_as_that_goes(
    tmp_path, module, monkeypatch, pilots_work
):
    """A recording for the video and a serial line with a drone behind it. The recording shows no
    track, so for this test the drone needn't see one; and the rehearsal, which has tests of its
    own, is told what to say."""
    monkeypatch.setattr(st, "THINGS_TO_SEE", 0)
    monkeypatch.setattr(st, "RETRY_S", 0.3)
    monkeypatch.setattr(st.RemotePilot, "too_slow", lambda _: "")
    flown = Rehearsal(st.Plan(None, 0), 60, 60, 60)
    monkeypatch.setattr(st, "rehearse", lambda *_, **__: flown)
    logs, missing = tmp_path / "logs", tmp_path / "my-drone.toml"
    logs.mkdir()
    # How busy the machine is must not decide this test. So the radio is patient, and a frame may be
    # as late as it likes. And below, the detector only says again what it said of a black picture:
    # without a graphics card it needs longer for a picture than there is until the next one.
    choice = Choice(track="track1", limits=Limits(slow_s=math.inf))
    station = Station(choice, logs, missing, real_time=False, needs_page=False)
    station.start()
    try:
        # Nothing is there yet, and it says what to do first.
        view = wait_for(station, st.NOT_READY, and_also=lambda v: v.get("checks"))
        assert [r["name"] for r in view["checks"]] == ["Setup file"]
        assert "Copy real.example.toml" in view["why"]

        # A setup file, but no settings read off the drone and no radio module: the video is
        # shown all the same.
        a_setup(tmp_path, str(tmp_path / "ttyUSB0"), settings=None)
        view = wait_for(
            station, st.NOT_READY, 60, lambda v: v.get("checks") and row(v, "Video")["ok"]
        )
        assert view["picture"] > 0
        assert "diff all" in row(view, "Drone settings")["fix"]
        assert "Is the radio module plugged in" in row(view, "Radio module")["fix"]
        assert not row(view, "Drone")["ok"]
        assert row(view, "Rehearsal")["waits"]
        assert view["can"] == ["choose"]

        # The settings, with one that the pilot can't fly with.
        a_setup(tmp_path, str(tmp_path / "ttyUSB0"), READY.replace("feature TELEMETRY", ""))
        view = wait_for(
            station, st.NOT_READY, 60, lambda v: "elemetry" in row(v, "Drone settings")["fix"]
        )
        assert view["settings"] == ["telemetry is off: type feature TELEMETRY, then save"]

        # The module is plugged in, and the drone behind it answers.
        line = module()
        a_setup(tmp_path, line.port)
        view = check_room(station)
        assert all(r["ok"] for r in view["checks"])
        assert "4.2 V" in row(view, "Battery")["says"]
        assert "60 simulated drones hovered and landed" in row(view, "Rehearsal")["says"]
        assert view["health"]["received"] > 0

        assert station.bench
        sight = station.bench.pilot.sight
        with torch.no_grad():
            said = sight.detector(torch.zeros(1, 3, HEIGHT, WIDTH))
        sight.detector = lambda _pictures: said

        # It starts the motors. The recording shows nothing it knows, so it gives up at once,
        # says so, and opens the radio again by itself.
        station.order("start")
        over = wait_for(station, st.STOPPED, 60, lambda v: v.get("ended"))
        last = over["last"]
        assert last["why"] == "it can't see where it stands"
        assert max(b - a for a, b in pairwise(pilots_work)) < STALE_S
        assert "camera's angle" in last["look_at"]
        assert any(found["bad"] for found in last["findings"])
        assert any(armed for _, armed, _ in line.frames)
        assert not line.drone.armed
        assert last["film"].endswith(".mkv")
        assert (logs / last["film"]).exists()
        station.order("clear")
        check_room(station)
    finally:
        station.close()


def test_the_rehearsal_is_flown_once_and_says_what_it_found(tmp_path, monkeypatch, asides):
    calls = []

    def rehearse(plan, _course, _drone, n, conditions, place):
        calls.append((plan, n, conditions.measured_to, place))
        return Rehearsal(plan, n, 30, 30)

    monkeypatch.setattr(st, "rehearse", rehearse)
    setup = tmp_path / "my-drone.toml"
    setup.write_text(
        'settings = "my-drone.txt"\n' + EXAMPLE_SETUP.read_text(encoding="utf-8").split("\n", 7)[7],
        encoding="utf-8",
    )
    (tmp_path / "my-drone.txt").write_text(READY, encoding="utf-8")
    station = Station(Choice(track="track1"), tmp_path, setup, simulate=True, real_time=False)
    station.start()
    try:
        view = wait_for(
            station,
            st.NOT_READY,
            and_also=lambda v: v.get("checks") and not row(v, "Rehearsal")["waits"],
        )
        rehearsal = row(view, "Rehearsal")
        assert not rehearsal["ok"]
        assert rehearsal["says"].startswith("30 of 60 simulated drones hovered and landed")
        assert "well enough" in rehearsal["fix"]  # a hover is what would come first
        time.sleep(0.5)
        assert calls == [
            (st.Plan(None, 0, st.HOVER_S), preflight.REHEARSALS, None, (0.0, -2.0, 0.0))
        ]
        assert asides == ["rehearse"]
    finally:
        station.close()


def test_a_hover_among_pipes_tells_the_delay(tmp_path, monkeypatch, asides):
    video_late, sticks_late = 4, 4  # frames; the pilot expects 1.5 for the sticks
    late = partial(SimulatedAir65, video_late=video_late, sticks_late=sticks_late)
    monkeypatch.setattr(st, "SimulatedAir65", late)
    monkeypatch.setattr(st, "rehearse", lambda plan, *_, **__: Rehearsal(plan, 60, 60, 60))
    for name, value in {"COPIES": 40, "THROWS": 5, "KEPT": 8}.items():  # to be quick
        monkeypatch.setattr(fit, name, value)
    setup = tmp_path / "my-drone.toml"
    setup.write_text(EXAMPLE_SETUP.read_text(encoding="utf-8"), encoding="utf-8")
    (tmp_path / "my-drone.txt").write_text(READY, encoding="utf-8")
    circuits = Choice(track="track1")
    station = Station(circuits, tmp_path, setup, simulate=True, real_time=False, needs_page=False)
    station.start()
    try:
        fly_one(station)
        assert station.delay is None  # a stand-in's is no business of the real drone's file
        [log] = tmp_path.glob("*.jsonl")
        station.measure_delay(there(station.setup), log)
        measured = wait_for(
            station,
            st.LANDED,
            300,
            and_also=lambda v: (v["delay"] or {}).get("state") in ("done", "vague", "failed"),
        )["delay"]
    finally:
        station.close()
    assert asides[-1] == "delay_in"
    assert measured["state"] == "done"
    assert measured["loop_s"] == pytest.approx((video_late + sticks_late) * st.DT, abs=0.008)


def test_a_delay_is_only_written_if_the_hover_told_it(tmp_path):
    setup = tmp_path / "my-drone.toml"
    before = EXAMPLE_SETUP.read_text(encoding="utf-8")
    setup.write_text(before, encoding="utf-8")
    station = Station(Choice(), tmp_path, setup)
    station.delay = {"state": "vague", "loop_s": 0.0512}
    station.save_delay()
    assert setup.read_text(encoding="utf-8") == before
    station.delay = {"state": "done", "loop_s": 0.0512}
    station.save_delay()
    assert "\nloop_s = 0.0512" in setup.read_text(encoding="utf-8")
    assert (tmp_path / "my-drone.toml.before").read_text(encoding="utf-8") == before
    assert station.delay["state"] == "saved"
    station.delay = {"state": "done", "loop_s": 0.06}
    station.save_delay()
    assert "\nloop_s = 0.0600" in setup.read_text(encoding="utf-8")
    assert (tmp_path / "my-drone.toml.before").read_text(encoding="utf-8") == before
    station.simulate, station.delay = True, {"state": "done", "loop_s": 0.07}
    station.save_delay()  # it was simulated, so it says nothing about the real one
    assert "0.0700" not in setup.read_text(encoding="utf-8")


def test_a_log_that_just_stops_does_not_say_that_a_gate_ended_the_flight(tmp_path):
    with FlightLog(tmp_path / "2026-12-26_120000_race.jsonl") as log:
        log.event(1.0, "gate")
    flight = read(log.path)
    assert st.summary(flight)["ended"] == "cut short"
    assert "just stops" in st.diagnosis(flight)["happened"]
