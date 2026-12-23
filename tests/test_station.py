"""The ground station: what it works out, and whole flights of a simulated drone through it."""

import json
import threading
import time
from urllib.error import HTTPError
from urllib.request import Request, urlopen

import pytest

from air65 import station as st
from air65.flightlog import read
from air65.station import Choice, LapClock, Station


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
    assert choice.changed({"track": "track1"}).pipes
    for told in (
        {"track": "nowhere"},
        {"track": "track1", "find_gates": True},
        {"laps": 0},
        {"limits": {"video_s": 0}},
        {"limits": {"video_s": "soon"}},
    ):
        with pytest.raises(ValueError):
            choice.changed(told)


def until(station: Station, *states: str, seconds: float = 240, and_also=None) -> dict:
    """Asks, as the page does, until it is in one of these states."""
    end = time.monotonic() + seconds
    while time.monotonic() < end:
        view = station.look()
        if view["state"] in states and (and_also is None or and_also(view)):
            return view
        time.sleep(0.02)
    raise AssertionError(f"still {view['state']}: {view.get('why')}")


@pytest.fixture
def station(tmp_path, request):
    choice = Choice(laps=1).changed(getattr(request, "param", {}))
    made = Station(choice, tmp_path, real_time=False)
    made.start()
    yield made
    made.close()


def test_a_flight_from_the_checks_to_the_log(station, tmp_path):
    def only_the_room_is_left(view: dict) -> bool:
        return [c["name"] for c in view["checks"] if not c["ok"]] == ["Room"]

    # Its first word over the radio takes a moment.
    until(station, st.NOT_READY, seconds=30, and_also=only_the_room_is_left)
    station.order("start")  # which it must not obey yet
    station.order("room")
    assert "start" in until(station, st.READY)["can"]
    assert not list(tmp_path.glob("*.jsonl"))

    station.order("start")
    flying = until(station, st.RACING)
    assert flying["motors"]
    assert flying["can"] == ["stop", "land"]
    assert flying["video"]["rate"] > 40
    assert len(flying["trail"]) > 1
    json.dumps(st._clean(flying), allow_nan=False)  # noqa: SLF001

    over = until(station, st.LANDED, st.STOPPED, st.LINK_LOST)
    assert over["state"] == st.LANDED, over["why"]
    assert not over["motors"]
    assert over["can"] == ["clear"]
    assert len(over["laps"]) == 1
    assert over["passed"] > over["gates"]
    assert [e["what"] for e in over["events"]][-1].startswith("Connected")

    [told] = station.flights()
    assert told["ended"] == "landed"
    assert told["good"]
    assert told["laps"] == over["laps"]
    whole = station.flight(told["name"])
    assert whole["rows"][0]["s"] == told["laps"][0]
    assert len(whole["t"]) == len(whole["speed"]) == len(whole["path"])
    assert max(whole["speed"]) > 2

    station.order("clear")
    until(station, st.GETTING_READY, st.NOT_READY)
    assert not until(station, st.NOT_READY)["checks"][5]["ok"]  # the room has to be checked again


def test_stop_ends_a_flight_and_land_brings_it_down(station, tmp_path):
    until(station, st.NOT_READY)
    station.order("room")
    until(station, st.READY)
    station.order("start")
    until(station, st.RACING)
    station.order("land")
    assert until(station, st.LANDING, st.STOPPED)["state"] == st.LANDING
    station.order("stop")
    over = until(station, st.STOPPED, st.LANDED)
    assert over["state"] == st.STOPPED
    assert over["why"].startswith("You pressed Esc.")
    [path] = tmp_path.glob("*.jsonl")
    assert read(path).events[-1]["what"] == "stopped by hand"


def test_a_page_that_goes_away_ends_the_flight(station, monkeypatch):
    until(station, st.NOT_READY)
    station.order("room")
    until(station, st.READY)
    station.order("start")
    until(station, st.RACING)
    monkeypatch.setattr(st, "PAGE_GONE_S", 0.2)
    time.sleep(1.0)  # without asking
    over = until(station, st.STOPPED, st.LANDED, seconds=60)
    assert "stopped asking" in over["why"]


@pytest.mark.parametrize(
    "station", [{"draw": True}, {"draw": True, "track": "track1"}], indirect=True
)
def test_its_video_is_drawn_beside_the_flight_not_in_it(station):
    until(station, st.NOT_READY, seconds=120, and_also=lambda view: view["picture"] > 0)
    assert len(station.picture[1]) == 320 * 240 * 3
    assert max(station.picture[1]) > 60  # not black


@pytest.mark.parametrize("station", [{"track": "track1"}], indirect=True)
def test_it_gets_ready_among_pipes(station):
    view = until(station, st.NOT_READY)
    assert view["checks"][4]["says"].endswith("joints")
    scene = station.scene
    assert scene["pilot"] == "pipes"
    assert len(scene["gates"]) == 12
    assert scene["records"]
    assert len(scene["pipes"]) > 10


def test_what_the_page_is_served(tmp_path):
    waiting = Station(Choice(), tmp_path)  # never started, so no drone and no pilot
    with st.server(waiting, 0) as answering:
        threading.Thread(target=answering.serve_forever, daemon=True).start()
        at = f"http://127.0.0.1:{answering.server_address[1]}"

        def get(path: str) -> bytes:
            with urlopen(at + path) as answer:
                return answer.read()

        def post(path: str, headers: dict) -> int:
            try:
                with urlopen(Request(at + path, data=b"", headers=headers)) as answer:
                    return answer.status
            except HTTPError as error:
                return error.code

        assert b"<title>Ground station</title>" in get("/")
        assert get("/font")[:4] == b"wOF2"
        assert json.loads(get("/state"))["state"] == st.GETTING_READY
        assert json.loads(get("/flights")) == []
        assert get("/picture") == b""
        assert post("/nonsense", {st.OURS: "page"}) == 404
        # Another web page can't add our header, so it can stop the motors and nothing else.
        assert post("/start", {}) == 403
        assert post("/stop", {}) == 200
        assert waiting.stop_now.is_set()
        assert post("/room", {st.OURS: "page"}) == 200
        assert waiting.orders.get_nowait() == ("room", None)
        answering.shutdown()
