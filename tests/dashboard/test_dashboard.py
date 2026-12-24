"""The dashboard's own server: what it answers, whom it answers, and the command that starts it."""

import errno
import functools
import http.client
import json
import math
import os
import re
import select
import signal
import subprocess
import sys
import threading
from collections.abc import Callable, Iterator
from dataclasses import dataclass, replace
from pathlib import Path
from typing import Any
from urllib.parse import quote

import pytest

from air65.dashboard import machine
from air65.dashboard.dashboard import FRESH_S, KINDS, MOST_COMPARED, PAGE, Server, kept, serve
from air65.dashboard.machine import Seen, Training
from air65.dashboard.words import NONE
from air65.pilots.real import REAL
from air65.training.ppo import Budget, Progress, save_progress
from air65.training.train_circuit import Lesson
from shared import there

LESSON = Lesson(("track1",), updates=100)
TRACK1 = "RaceGOW 6, Track 1"
PLACES = "/make?kind=places&run=p&circuit=track1"
PATIENCE_S = 60.0  # for the command to start, or to end
COMMAND = (sys.executable, "-m", "air65", "dashboard")
SAYS = re.compile(r"http://localhost:(\d+) shows the trainings\. Ctrl-C ends it\.\n")
CTRL_C = pytest.param(
    signal.SIGINT,
    id="Ctrl-C",
    marks=pytest.mark.skipif(
        signal.getsignal(signal.SIGINT) == signal.SIG_IGN,
        reason="Ctrl-C is ignored here, and so by every program that is started from here",
    ),
)
# A program that asks a dashboard for all it can tell of the runs in one folder, and says whether
# that woke the card. It does not look at the machine, whose own trainings are no part of this.
ASKS_FOR_EVERYTHING = """
import sys
import time
from pathlib import Path

import torch

from air65.dashboard.dashboard import Dashboard
from air65.dashboard.jobs import Jobs
from air65.dashboard.machine import Machine

folder, kept = (Path(given) for given in sys.argv[1:])
board = Dashboard([folder], Machine(disk=folder), Jobs(kept))
now = time.time()
state = board.state(now)
for run in state["runs"]:
    board.run(run["key"], now)
    board.guide(run["key"], now)
board.pilots(now)
board.compare([], now)
print(len(state["runs"]), torch.cuda.is_initialized())
"""


@dataclass(frozen=True)
class Answer:
    status: int
    headers: http.client.HTTPMessage
    body: bytes

    @property
    def kind(self) -> str:
        return self.headers.get("Content-Type", "")

    def json(self) -> Any:
        return json.loads(self.body)


def asked(port: int, address: str, method: str = "GET", **headers: str) -> Answer:
    """What the dashboard on that port of this machine answers. Unless `headers` say otherwise,
    it is asked as by a program on this machine that is no page."""
    connection = http.client.HTTPConnection("127.0.0.1", port, timeout=PATIENCE_S)
    try:
        connection.request(method, address, headers=headers)
        reply = connection.getresponse()
        return Answer(reply.status, reply.headers, reply.read())
    finally:
        connection.close()


@pytest.fixture
def served(board) -> Iterator[Server]:
    """The dashboard of the runs that `left` leaves, served on a port that was free."""
    server = Server(0, board)
    serving = threading.Thread(target=server.serve_forever, daemon=True)
    serving.start()
    yield server
    server.shutdown()
    server.server_close()
    serving.join()


@pytest.fixture
def ask(served) -> Callable[..., Answer]:
    """Asks the served dashboard."""
    return functools.partial(asked, served.server_port)


@pytest.fixture
def running(left, tmp_path) -> Iterator[tuple[subprocess.Popen[str], int]]:
    """`air65 dashboard` itself, showing the runs that `left` leaves on a port that was free: the
    program, and its port."""
    told = ["--runs", str(left.folder), "--port", "0", "--kept", str(tmp_path / "kept")]
    with subprocess.Popen([*COMMAND, *told], stdout=subprocess.PIPE, text=True) as program:
        try:
            prints = there(program.stdout)  # it was started with a pipe to print into
            assert select.select([prints], [], [], PATIENCE_S)[0], "it said nothing"
            said = SAYS.fullmatch(prints.readline())
            assert said, "it did not say where it is"
            yield program, int(said[1])
        finally:
            program.kill()


def run_with_a_test(left, name: str = "p", **told: Any) -> Path:
    """Leaves a run whose pilot was tested on Track 1. Its pilot's file."""
    return left.run(name, replace(LESSON, **told), then=[left.test("track1", 870)])


def training(left, name: str, began: float) -> Training:
    """A program that is writing that run, and began then."""
    return Training(1, began, left.folder / f"{name}.log", left.folder / f"{name}.pt")


def test_the_page_and_every_file_of_it_are_served(ask):
    start = ask("/")
    assert (start.status, start.kind) == (200, "text/html; charset=utf-8")
    assert start.body == (PAGE / "index.html").read_bytes()
    assert start.headers["Cache-Control"] == "no-store"  # a browser never shows an old answer
    assert re.findall(r'(?:href|src)="([^"]+)"', start.body.decode()) == [
        "/page/style.css",
        "/page/main.js",
    ]
    files = [file for file in sorted(PAGE.iterdir()) if file.suffix in KINDS]
    assert {file.suffix for file in files} == set(KINDS)
    for file in files:
        answer = ask(f"/page/{file.name}")
        assert (answer.status, answer.kind) == (200, KINDS[file.suffix]), file.name
        assert answer.body == file.read_bytes()


def test_every_file_that_the_pages_code_asks_for_is_one_of_them(ask):
    named = set(re.findall(r"url\(([^)]+)\)", (PAGE / "style.css").read_text(encoding="utf-8")))
    for file in PAGE.glob("*.js"):
        named |= set(re.findall(r'from "\./([^"]+)"', file.read_text(encoding="utf-8")))
    assert {"Archivo.woff2", "screen.js", "draw.js"} <= named
    for name in sorted(named):
        assert ask(f"/page/{name}").status == 200, name


@pytest.mark.parametrize(
    "address",
    [
        "/page/package.json",  # it is in the page's folder, and no page asks for it
        "/page/nothing.js",
        "/page/sub/main.js",
        "/page/",
        "/page/../dashboard.py",
        "/dashboard.py",
        "/nowhere",
        PLACES,  # a flight is only made when it is asked for with POST
    ],
)
def test_nothing_else_is_served(ask, left, jobs, address):
    pilot = run_with_a_test(left)
    assert ask(address).status == 404
    assert jobs.state("places", pilot, "track1") == {"state": "none"}


def test_no_address_leads_out_of_the_pages_folder(ask, tmp_path):
    secret = tmp_path / "secret.txt"
    secret.write_text("not the page's", encoding="utf-8")
    up = os.path.relpath(secret, PAGE)
    for address in (f"/page/{secret}", f"/page/{up}", f"/page/{quote(up, safe='')}"):
        answer = ask(address)
        assert answer.status == 404, address
        assert b"not the page's" not in answer.body


@pytest.mark.parametrize(
    "headers",
    [
        {"Host": "evil.example"},
        {"Host": "evil.example:{port}"},
        {"Host": "localhost"},  # another port of this machine is another program's
        {"Origin": "http://evil.example"},
        {"Origin": "https://localhost:{port}"},
        {"Origin": "null"},  # as a page in a sandbox says
    ],
    ids=lambda headers: " ".join(headers.values()),
)
def test_a_page_of_another_site_is_told_nothing_and_has_nothing_made(
    ask, served, left, jobs, headers
):
    pilot = run_with_a_test(left)
    headers = {name: value.format(port=served.server_port) for name, value in headers.items()}
    for address in ("/", "/state", "/run?name=p", "/pilots", "/page/main.js"):
        answer = ask(address, **headers)
        assert answer.status == 403, address
        assert b"track1" not in answer.body
    assert ask(PLACES, "POST", **headers).status == 403
    assert jobs.state("places", pilot, "track1") == {"state": "none"}


@pytest.mark.parametrize("name", ["localhost", "127.0.0.1"])
def test_this_machines_own_page_is_answered_under_either_of_its_names(ask, served, name):
    here = f"{name}:{served.server_port}"
    assert ask("/state", Host=here).status == 200
    assert ask("/state", Host=here, Origin=f"http://{here}").status == 200
    assert ask("/", Host=here, Origin=f"http://127.0.0.1:{served.server_port}").status == 200


def test_it_prints_nothing_however_often_the_page_asks(ask, capfd):
    for address in ("/state", "/nowhere", "/page/main.js"):
        ask(address)
    assert capfd.readouterr() == ("", "")


def test_the_state_tells_every_screen_what_there_is(ask, left):
    run_with_a_test(left)
    left.run("q", LESSON, upto=20)
    answer = ask("/state")
    assert (answer.status, answer.kind) == (200, "application/json")
    assert answer.headers["Cache-Control"] == "no-store"
    state = answer.json()
    assert {run["key"]: run["state"] for run in state["runs"]} == {"p": "finished", "q": "stopped"}
    assert state["lead"] == state["runs"][0]["key"]  # nothing is running: the one heard from last
    assert state["folders"] == [str(left.folder)]
    assert (state["card_in_use"], state["race"]) == (False, None)
    assert {chip["name"] for chip in state["chips"]} >= {"Card", "Disk"}
    assert len(state["events"]) == 2


def test_with_no_runs_yet_every_question_still_has_an_answer(ask):
    state = ask("/state").json()
    assert (state["runs"], state["lead"], state["events"]) == ([], None, [])
    assert ask("/pilots").json()["groups"] == []
    assert ask("/compare").json()["runs"] == []
    assert ask("/guide").json()["name"] is None
    assert ask("/run?name=").status == 404


def test_a_run_is_asked_for_by_its_name(ask, left):
    run_with_a_test(left)
    told = ask("/run?name=p").json()
    assert (told["key"], told["state"], told["tag"]) == ("p", "finished", "100 updates, tested")
    assert list(told["flights"]) == ["track1"]
    assert ask("/run?name=nobody").status == 404
    assert ask("/run").status == 404


def test_two_runs_of_one_name_are_told_apart_by_where_they_are(ask, board, left):
    there = left.elsewhere("there")
    board.book.add(there.folder)
    left.run("p", LESSON, upto=20)
    there.run("p", LESSON, upto=40)
    assert {run["key"] for run in ask("/state").json()["runs"]} == {"p (here)", "p (there)"}
    assert ask(f"/run?name={quote('p (there)')}").json()["update"] == 35
    assert ask(f"/run?name={quote('p (here)')}").json()["update"] == 15
    assert ask("/run?name=p").status == 404


def test_a_number_that_is_none_reaches_the_page_as_nothing(ask, left):
    lines = [*(left.line(update) for update in range(5, 100, 5)), left.line(100, reward=math.nan)]
    left.log("p", lines)
    left.saved("p", LESSON, updates=100)
    answer = ask("/run?name=p")
    assert b"NaN" not in answer.body
    assert answer.json()["now"]["reward"] is None
    assert ask("/state").json()["runs"][0]["now"]["reward"] is None


def test_the_pilots_that_were_tested_are_listed(ask, left):
    run_with_a_test(left)
    left.run("untested", LESSON)
    table = ask("/pilots").json()
    assert set(table) == {"tracks", "race", "groups", "others", "rule"}
    assert [row["name"] for group in table["groups"] for row in group["rows"]] == ["p"]
    assert [track["circuit"] for track in table["tracks"]] == ["track1"]


def test_runs_are_compared_in_the_order_they_are_named_and_three_at_most(ask, left):
    for name, entropy in (("a", 0.01), ("b", 0.02), ("c", 0.03), ("d", 0.04)):
        left.run(name, replace(LESSON, entropy=entropy), upto=20)

    def compared(named: str) -> list[str]:
        return [run["key"] for run in ask(f"/compare?runs={named}").json()["runs"]]

    assert compared("c,a") == ["c", "a"]
    assert compared("b,b,nobody,d") == ["b", "d"]
    assert compared("d,c,b,a") == ["d", "c", "b"]
    (differs,) = ask("/compare?runs=c,a").json()["differs"]
    assert len(differs["values"]) == 2
    # With none named: the run to watch, and the ones that are told nearly the same.
    unnamed = compared("")
    assert (unnamed[0], len(unnamed)) == (ask("/state").json()["lead"], MOST_COMPARED)


def test_a_run_that_saved_its_settings_without_names_is_compared_like_any_other(ask, left):
    left.run("new", LESSON, upto=20)
    old = left.run("old", LESSON, upto=20)
    as_older_trainings_did = repr([Budget(updates=100), ("track1",), REAL, 16384])
    save_progress(old, Progress(as_older_trainings_did, {}, {}, 1e-4, 20, 40.0))
    unnamed, drones = ["16384", NONE], [NONE, "16,384"]  # of the old one, and of the new one
    for named, old_first in (("old,new", True), ("new,old", False)):
        answer = ask(f"/compare?runs={named}")
        assert answer.status == 200
        differs = {row["name"]: row["values"] for row in answer.json()["differs"]}
        assert differs["Saved without names"] == (unnamed if old_first else unnamed[::-1])
        assert differs["Drones flying at once"] == (drones if old_first else drones[::-1])


def test_the_guide_is_about_the_run_that_is_named_or_else_the_one_to_watch(ask, left):
    left.run("p", LESSON, upto=20)
    left.run("q", replace(LESSON, by_camera=True, unsure=-3.0), upto=20)
    lead = ask("/state").json()["lead"]
    plain, unsure = ask("/guide?name=p").json(), ask("/guide?name=q").json()
    assert (plain["name"], unsure["name"]) == ("p", "q")
    assert len(unsure["earns"]) == len(plain["earns"]) + 1  # doubt costs q points
    assert plain["network"]["layers"]  # read from the pilot it saved
    assert ask("/guide").json()["name"] == lead
    assert ask("/guide?name=nobody").json()["name"] == lead


def test_a_replay_is_served_by_the_key_that_the_screens_link_it_by(ask, left, replay_page):
    run_with_a_test(left)
    page = replay_page(left.folder / "show" / "race.html", TRACK1, ["p"])
    (linked,) = ask("/run?name=p").json()["replays"]
    assert linked["track"] == TRACK1
    answer = ask(f"/replay?page={linked['page']}")
    assert (answer.status, answer.kind) == (200, "text/html; charset=utf-8")
    assert answer.body == page.read_bytes()
    assert ask("/replay?page=0123456789abcdef").status == 404
    assert ask(f"/replay?page={quote(str(page))}").status == 404  # not by where it is
    assert ask("/replay").status == 404


def test_a_flight_is_made_when_a_screen_asks_and_shown_once_it_is_made(ask, left, stand_in, until):
    run_with_a_test(left)
    flying = {"name": "Flying for these screens", "value": "p on Track 1"}

    def places() -> dict[str, Any]:
        return ask("/run?name=p").json()["flights"]["track1"]["places"]

    assert places() == {"state": "none"}
    stand_in.will("wait")
    answer = ask(PLACES, "POST")
    assert (answer.status, answer.json()) == (200, {"asked": True})
    until(lambda: places().get("share") == 0.25, "its first word")
    assert flying in ask("/state").json()["machine"]
    assert ask(PLACES, "POST").status == 200  # asked for twice, and flown once

    stand_in.go()
    until(lambda: places()["state"] == "made", "the flight")
    assert (places()["drones"], places()["finished"]) == (400, 344)
    assert flying not in ask("/state").json()["machine"]
    assert stand_in.asked == ["places p track1"]


@pytest.mark.parametrize(
    "wanted",
    [
        "kind=rm&run=p&circuit=track1",
        "kind=places&run=nobody&circuit=track1",
        "kind=places&run=p&circuit=track2",  # it was not tested there
        "kind=places&run=p&circuit=../../elsewhere",
        "kind=places&run=gone&circuit=track1",
        "kind=places&run=untested&circuit=track1",
        "kind=places&run=p",
        "",
    ],
)
def test_no_flight_is_made_that_the_screens_do_not_offer(ask, left, jobs, wanted):
    pilot = run_with_a_test(left)
    run_with_a_test(left, "gone").unlink()  # the run is there, and its pilot's file is not
    left.run("untested", LESSON)
    assert ask(f"/make?{wanted}", "POST").status == 404
    assert jobs.state("places", pilot, "track1") == {"state": "none"}
    assert not jobs.kept.exists()


def test_closing_ends_the_flight_in_the_air(board, left, stand_in, until):
    pilot = run_with_a_test(left)
    stand_in.will("wait")
    assert board.make("places", "p", "track1", left.look()[1])
    until(lambda: board.jobs.making() and board.jobs.making().share == 0.25, "its first word")
    board.close()
    assert board.jobs.making() is None
    assert board.jobs.made("places", pilot) == []


def test_the_runs_are_read_again_only_once_they_are_no_longer_fresh(board, left):
    left.run("first", LESSON, upto=20)
    now = left.look()[1]
    assert [run.name for run in board.runs(now)] == ["first"]
    left.run("second", LESSON, upto=20)
    assert [run.name for run in board.runs(now + FRESH_S / 2)] == ["first"]
    assert {run.name for run in board.runs(now + FRESH_S)} == {"first", "second"}


def test_the_run_to_watch_is_the_running_one_that_began_last(board, left):
    for age_s, name in enumerate(("newest", "early", "late-b", "late-a")):
        log = left.run(name, LESSON, upto=20).with_suffix(".log")
        os.utime(log, (log.stat().st_mtime - age_s,) * 2)
    now = left.look()[1]
    assert board.state(now)["lead"] == "newest"  # none is running: the one heard from last

    # Those that began in the same minute are one batch, and its first by name is watched.
    began = {"early": 6000.0, "late-b": 7210.0, "late-a": 7230.0}
    board.machine.seen = Seen(trainings=[training(left, name, at) for name, at in began.items()])
    state = board.state(now + FRESH_S)
    assert (state["lead"], state["card_in_use"]) == ("late-a", True)
    assert {run["key"] for run in state["runs"] if run["alive"]} == set(began)


def test_a_training_that_runs_elsewhere_is_shown_without_being_told_where(board, left):
    left.run("here", LESSON, upto=20)
    there = left.elsewhere("there")
    there.run("wild", LESSON, upto=20)
    now = left.look()[1]
    assert [run["key"] for run in board.state(now)["runs"]] == ["here"]

    board.machine.seen = Seen(trainings=[training(there, "wild", now - 60.0)])
    state = board.state(now + FRESH_S)
    assert [(run["key"], run["alive"]) for run in state["runs"]] == [
        ("wild", True),
        ("here", False),
    ]
    assert state["lead"] == "wild"
    assert state["folders"] == [str(left.folder), str(there.folder)]
    assert "wild began" in [event["says"] for event in state["events"]]


def test_flights_are_kept_in_the_users_cache_unless_another_place_is_named(monkeypatch, tmp_path):
    monkeypatch.setenv("XDG_CACHE_HOME", str(tmp_path / "cache"))
    assert kept() == tmp_path / "cache" / "air65-dashboard"
    monkeypatch.setenv("HOME", str(tmp_path / "home"))
    monkeypatch.setenv("XDG_CACHE_HOME", "")  # as good as not there
    assert kept() == tmp_path / "home" / ".cache" / "air65-dashboard"
    monkeypatch.delenv("XDG_CACHE_HOME")
    assert kept() == tmp_path / "home" / ".cache" / "air65-dashboard"


def test_serving_looks_at_the_machine_until_the_server_is_closed(
    left, tmp_path, monkeypatch, until
):
    monkeypatch.setattr(machine, "card", lambda: None)  # the card need not be asked for this
    server = serve([tmp_path / "nowhere", left.folder], 0, tmp_path / "kept")
    try:
        board = server.dashboard
        assert board.machine.seen.at > 0  # it has looked before the first page asks
        assert (board.machine.disk, board.jobs.kept) == (left.folder, tmp_path / "kept")
        assert any(thread.name == "machine" for thread in threading.enumerate())
    finally:
        server.server_close()
    until(lambda: all(thread.name != "machine" for thread in threading.enumerate()), "its end")


def test_serving_on_a_port_that_is_taken_starts_nothing(served, left, tmp_path):
    with pytest.raises(OSError, match="in use") as refused:
        serve([left.folder], served.server_port, tmp_path / "kept")
    assert refused.value.errno == errno.EADDRINUSE
    assert all(thread.name != "machine" for thread in threading.enumerate())


def test_asking_for_everything_never_wakes_the_graphics_card(left, tmp_path, replay_page):
    run_with_a_test(left, by_camera=True)
    left.run("q", LESSON, upto=20)
    replay_page(left.folder / "show" / "race.html", TRACK1, ["p"])
    program = [sys.executable, "-c", ASKS_FOR_EVERYTHING, str(left.folder), str(tmp_path / "kept")]
    said = subprocess.run(program, capture_output=True, text=True, check=True, timeout=PATIENCE_S)
    assert said.stdout.split() == ["2", "False"]


@pytest.mark.parametrize("to_go", [CTRL_C, pytest.param(signal.SIGTERM, id="kill")])
def test_the_command_shows_the_runs_until_it_is_asked_to_go(running, left, to_go):
    program, port = running
    left.run("left-for-the-command", LESSON, upto=20)
    state = asked(port, "/state").json()
    # Among the runs, if a training is running on this machine, are those beside its own.
    assert "left-for-the-command" in [run["key"] for run in state["runs"]]
    assert state["folders"][0] == str(left.folder)
    assert asked(port, "/").status == 200
    program.send_signal(to_go)
    assert program.wait(timeout=PATIENCE_S) == 0


def test_the_command_says_so_if_its_port_is_taken(served, left, tmp_path):
    taken = str(served.server_port)
    told = ["--runs", str(left.folder), "--port", taken, "--kept", str(tmp_path / "kept")]
    ended = subprocess.run(
        [*COMMAND, *told], capture_output=True, text=True, check=False, timeout=PATIENCE_S
    )
    assert ended.returncode == 2
    assert f"port {taken} cannot be had: " in ended.stderr
    assert f"it is at http://localhost:{taken}" in ended.stderr
    assert "Traceback" not in ended.stderr
