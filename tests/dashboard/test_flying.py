"""The ground station beside the dashboard: started from it, and looked at through it."""

import http.client
import json
import re
import threading
from collections.abc import Callable, Iterator
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import pytest

from air65.dashboard.dashboard import PAGE, Server
from air65.dashboard.flying import LOOKS


@dataclass
class Answer:
    status: int
    body: bytes

    def json(self) -> Any:
        return json.loads(self.body)


@pytest.fixture
def ask(board) -> Iterator[Callable[..., Answer]]:
    """Asks a dashboard that is served on a port that was free."""
    server = Server(0, board)
    threading.Thread(target=server.serve_forever, daemon=True).start()

    def asks(address: str, method: str = "GET", headers: dict[str, str] | None = None) -> Answer:
        asking = http.client.HTTPConnection("127.0.0.1", server.server_port, timeout=10)
        try:
            asking.request(method, address, headers=headers or {})
            reply = asking.getresponse()
            return Answer(reply.status, reply.read())
        finally:
            asking.close()

    yield asks
    server.shutdown()
    server.server_close()


def test_a_station_is_started_once_and_is_told_where_its_page_is(ask, station, until):
    assert ask("/state").json()["station"] == {
        "up": False,
        "port": station.port,
        "starting": False,
        "trouble": "",
    }
    assert ask("/station/state").status == 404
    assert ask("/station/start?kind=stand-in", "POST").status == 200
    until(station.up, "the station to run")
    assert station.told() == {"up": True, "port": station.port, "starting": False, "trouble": ""}
    first = json.loads(station.look("scene"))["pid"]
    assert station.start("stand-in")
    assert station.start("drone")
    told = ask("/station/state").json()
    assert told["pid"] == first
    assert told["argv"] == ["--simulate", "--port", str(station.port), "--site", str(station.site)]
    assert told["said_by"] == "test"  # it has the environment it was to get


def test_a_station_that_ends_says_why(ask, station, until):
    assert ask("/station/start?kind=drone", "POST").status == 200
    until(lambda: station.told()["trouble"], "it to end")
    assert station.told() == {
        "up": False,
        "port": station.port,
        "starting": False,
        "trouble": "no drone here",
    }
    assert ask("/station/start?kind=balloon", "POST").status == 404


def test_another_device_can_look_at_a_flight_and_do_nothing(ask, station, until):
    handed_on = {"X-Forwarded-For": "100.64.0.2"}
    assert ask("/station/start?kind=stand-in", "POST", headers=handed_on).status == 403
    assert not station.up()
    station.start("stand-in")
    until(station.up, "the station to run")
    for what in LOOKS:
        told = ask(f"/station/{what}?somebody", headers=handed_on).json()
        # The station counts only a page that names itself as watching over a flight.
        assert told["path"] == f"/{what}"
    for what in ("stop", "start", "land", "close"):
        assert ask(f"/station/{what}", "POST", headers=handed_on).status in {403, 404}
        assert ask(f"/station/{what}", headers=handed_on).status == 404
    for what in ("report", "flights", "../state", ""):
        assert ask(f"/station/{what}", headers=handed_on).status == 404


def test_many_who_look_ask_the_station_once(station, until, monkeypatch):
    monkeypatch.setitem(LOOKS, "state", 60.0)
    station.start("stand-in")
    until(station.up, "the station to run")
    assert {json.loads(station.look("state") or b"")["asked"] for _ in range(5)} == {1}


def test_the_page_knows_the_port_and_the_orders_of_the_station():
    code = "".join((PAGE / name).read_text("utf-8") for name in ("fly.js", "fly-screen.js"))
    station = Path(PAGE.parents[1] / "station" / "station.py").read_text(encoding="utf-8")
    known = re.search(r"known = \(([^)]+)\)", station)
    assert known
    orders = set(re.findall(r'"([\w-]+)"', known[1]))
    ordered = set(re.findall(r'(?:order\(|button\(|data-order=)"([a-z-]+)"', code))
    assert ordered == orders


@pytest.mark.parametrize("what", ["prefers-color-scheme", "localStorage"])
def test_fly_has_no_display_of_its_own(what):
    assert what not in (PAGE / "fly.js").read_text(encoding="utf-8")
