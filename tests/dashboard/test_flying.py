"""The ground station beside the dashboard: started from it, and looked at through it."""

import http.client
import json
import re
import threading
from collections.abc import Callable, Iterator
from dataclasses import dataclass
from typing import Any
from urllib.request import urlopen

import pytest

from air65.dashboard.dashboard import HANDED_ON, PAGE, Server
from air65.dashboard.flying import AFAR_ORDERS, LOOKS, MOST_TOLD, ORDERS, OURS

# What is told of a station that does not run, but for its port.
NONE = {"up": False, "starting": False, "ending": False, "trouble": ""}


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

    def asks(
        address: str,
        method: str = "GET",
        headers: dict[str, str] | None = None,
        body: bytes | None = None,
    ) -> Answer:
        asking = http.client.HTTPConnection("127.0.0.1", server.server_port, timeout=10)
        try:
            asking.request(method, address, body, headers or {})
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
        "ending": False,
        "trouble": "",
    }
    assert ask("/station/state").status == 404
    assert ask("/station/run?kind=stand-in", "POST").status == 200
    until(station.up, "the station to run")
    assert station.told() == NONE | {"up": True, "port": station.port}
    first = json.loads(station.look("scene"))["pid"]
    assert station.start("stand-in")
    assert station.start("drone")
    told = ask("/station/state").json()
    assert told["pid"] == first
    assert told["argv"] == ["--simulate", "--port", str(station.port), "--site", str(station.site)]
    assert told["said_by"] == "test"  # it has the environment it was to get


def test_a_station_that_no_longer_listens_is_ending_until_it_has_ended(ask, station, until):
    """After its last order the real station needs a second or two to end. A page said
    "Starting" of it meanwhile, as of all that runs without listening."""
    assert ask("/station/run?kind=stand-in", "POST").status == 200
    until(lambda: station.told()["up"], "the station to run")
    urlopen(f"http://127.0.0.1:{station.port}/end-slowly", timeout=5).close()
    until(lambda: not station.up(), "it to stop listening")
    assert ask("/state").json()["station"] == NONE | {"port": station.port, "ending": True}
    until(lambda: not station.told()["ending"], "it to end")
    assert station.told() == NONE | {"port": station.port}
    # The next one starts as any does.
    assert ask("/station/run?kind=stand-in", "POST").status == 200
    until(station.up, "the next station to run")
    assert not station.told()["ending"]


def test_a_station_that_ends_says_why(ask, station, until):
    assert ask("/station/run?kind=drone", "POST").status == 200
    until(lambda: station.told()["trouble"], "it to end")
    assert station.told() == NONE | {"port": station.port, "trouble": "no drone here"}
    assert ask("/station/run?kind=balloon", "POST").status == 404


def test_another_device_can_practise_and_only_that(ask, station, until):
    for handed_on in ({mark: "100.64.0.2"} for mark in HANDED_ON):
        for kind in ("drone", "", "balloon", "drone&kind=stand-in", "--setup"):
            address = f"/station/run?kind={kind}"
            assert ask(address, "POST", headers=handed_on).status == 403, kind
        assert ask("/make?run=p&circuit=track1", "POST", headers=handed_on).status == 403
    assert not station.up()
    assert not station.told()["starting"]
    handed_on = {"X-Forwarded-For": "100.64.0.2"}
    assert ask("/station/run?kind=stand-in", "POST", headers=handed_on).status == 200
    until(station.up, "the station to run")
    assert "--simulate" in json.loads(station.look("scene"))["argv"]
    # Once it runs, no order makes a real one of it.
    assert ask("/station/run?kind=drone", "POST", headers=handed_on).status == 403


def test_what_another_device_asks_reaches_the_station_marked_as_that(ask, station, until):
    handed_on = {"X-Forwarded-For": "100.64.0.2"}
    station.start("stand-in")
    until(station.up, "the station to run")
    for what in LOOKS:
        assert ask(f"/station/{what}", headers=handed_on).json()["afar"] == "1"
    for headers in (handed_on, {}):  # whoever it is that asks through here
        for what in ("state?phone", "flights", "flight?0001.jsonl", "report"):
            told = ask(f"/station/{what}", headers=headers).json()
            assert (told["path"].rstrip("?"), told["afar"]) == (f"/{what}", "1")
        for order in AFAR_ORDERS:
            page = {OURS: "page", **headers}
            told = ask(f"/station/{order}", "POST", page, b'{"page": "phone"}').json()
            assert (told["path"], told["afar"], told["ours"]) == (f"/{order}", "1", "page")
            assert told["body"] == '{"page": "phone"}'
    assert ask("/station/stop", "POST", headers=handed_on).json()["ours"] is None
    assert ask("/station/save-delay", "POST", headers=handed_on).status == 403
    for what in ("save-delay", "../state", "", "end"):
        assert ask(f"/station/{what}", headers=handed_on).status == 404
    long = b" " * (MOST_TOLD + 1)
    assert ask("/station/choose", "POST", handed_on, long).status == 413


def test_a_page_from_elsewhere_can_order_nothing(ask, station, until):
    station.start("stand-in")
    until(station.up, "the station to run")
    for what in ("run?kind=stand-in", "start", "stop"):
        elsewhere = {"Origin": "http://evil.example"}
        assert ask(f"/station/{what}", "POST", headers=elsewhere).status == 403


def test_many_who_look_ask_the_station_once(station, until, monkeypatch):
    monkeypatch.setitem(LOOKS, "state", 60.0)
    station.start("stand-in")
    until(station.up, "the station to run")
    assert {json.loads(station.look("state") or b"")["asked"] for _ in range(5)} == {1}


FLY = ("fly.js", "fly-screen.js", "fly-parts.js", "fly-menus.js")


def test_the_page_knows_the_orders_of_the_station():
    code = "".join((PAGE / name).read_text("utf-8") for name in FLY)
    ordered = set(re.findall(r'(?:order\(|button\(|data-order=)"([a-z-]+)"', code))
    assert ordered == ORDERS


@pytest.mark.parametrize("what", ["prefers-color-scheme", "localStorage"])
def test_fly_has_no_display_of_its_own(what):
    assert what not in (PAGE / "fly.js").read_text(encoding="utf-8")
