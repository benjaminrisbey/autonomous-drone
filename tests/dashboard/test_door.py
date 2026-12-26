"""The door of a dashboard that stands on the internet: who is let in, and what others get."""

import http.client
import json
import threading

import pytest

from air65.dashboard.dashboard import Server
from air65.dashboard.door import COOKIE, FREE_TRIES, LINK_S, STAYS_S, Door, RefusedError
from air65.dashboard.runs import COPIED_S, Runs
from air65.dashboard.shown import events
from air65.training.train_circuit import Lesson

SITE, PASSWORD = "drone.example.com", "a long password"
SEEN_BY_ALL = ("site.css", "door.js", "Archivo.woff2", "favicon.ico", "apple-touch-icon.png")


class Clock:
    now = 1e9

    def __call__(self) -> float:
        return self.now


@pytest.fixture
def clock():
    return Clock()


@pytest.fixture
def door(tmp_path, clock):
    return Door(tmp_path / "door", clock)


@pytest.fixture
def ask(board, door):
    """Asks a dashboard with that door, as the program in front of it hands requests on."""
    board.book.copies = True
    server = Server(0, board, [SITE], door)
    answering = threading.Thread(target=server.serve_forever, daemon=True)
    answering.start()

    def asked(path, said=None, **headers):
        connection = http.client.HTTPConnection("127.0.0.1", server.server_port, timeout=20)
        told = {"Host": SITE, "X-Forwarded-For": "1.2.3.4"} | headers
        body = None if said is None else json.dumps(said)
        try:
            connection.request("GET" if said is None else "POST", path, body, told)
            answer = connection.getresponse()
            return answer.status, answer.headers, answer.read()
        finally:
            connection.close()

    yield asked
    server.shutdown()
    server.server_close()
    answering.join()


def test_a_password_is_chosen_once_with_a_link(door, clock):
    old, code = door.invite(), door.invite()
    for wrong in (old, "", "ä"):
        with pytest.raises(RefusedError, match="used already"):
            door.choose(wrong, PASSWORD)
    with pytest.raises(RefusedError, match="at least 10"):
        door.choose(code, "short")
    assert door.lets_in(door.choose(code, PASSWORD))
    with pytest.raises(RefusedError, match="used already"):
        door.choose(code, PASSWORD)
    late = door.invite()
    clock.now += LINK_S + 1
    with pytest.raises(RefusedError, match="too old"):
        door.choose(late, PASSWORD)
    assert door.lets_in(door.enter(PASSWORD, "home"))  # a link that nobody used changes nothing


def test_what_is_kept_does_not_hold_the_password_and_is_the_owners_alone(door):
    code = door.invite()
    assert code not in door.path.read_text()
    door.choose(code, PASSWORD)
    assert PASSWORD not in door.path.read_text()
    assert door.path.stat().st_mode & 0o777 == 0o600


def test_a_pass_ends_with_time_or_with_a_new_password(door, clock):
    first = door.choose(door.invite(), PASSWORD)
    clock.now += STAYS_S - 1
    assert door.lets_in(first)
    clock.now += 2
    assert not door.lets_in(first)
    second = door.enter(PASSWORD, "home")
    third = door.choose(door.invite(), "another password")
    assert door.lets_in(third) and not door.lets_in(second)


def test_no_made_up_pass_is_taken(door, clock):
    until, signed = door.choose(door.invite(), PASSWORD).split(".")
    later = f"{int(until) + 1}.{signed}"
    for shown in (
        None,
        "",
        ".",
        until,
        f"{until}.",
        later,
        f"{until}.{signed[:-1]}",
        "²." + signed,
    ):
        assert not door.lets_in(shown)
    assert not Door(door.path.parent / "empty", clock).lets_in(f"{until}.{signed}")


def test_who_guesses_has_to_wait_and_nobody_else(door, clock):
    door.choose(door.invite(), PASSWORD)
    for _ in range(FREE_TRIES):
        with pytest.raises(RefusedError, match="not the password"):
            door.enter("a guess", "somewhere")
    with pytest.raises(RefusedError, match="Wait 30 s"):
        door.enter(PASSWORD, "somewhere")
    assert door.enter(PASSWORD, "home")
    clock.now += 31
    with pytest.raises(RefusedError, match="not the password"):
        door.enter("a guess", "somewhere")
    with pytest.raises(RefusedError, match="Wait 60 s"):
        door.enter(PASSWORD, "somewhere")
    clock.now += 61
    assert door.enter(PASSWORD, "somewhere")


def test_a_stranger_sees_the_door_and_nothing_else(ask):
    status, headers, _ = ask("/")
    assert (status, headers["Location"]) == (303, "/door")
    assert b'type="password"' in ask("/door")[2]
    for name in SEEN_BY_ALL:
        assert ask(f"/page/{name}")[0] == 200
    for path in ("/state", "/run?name=x", "/flights/list", "/flights/drive", "/station/state"):
        assert ask(path)[0] == 401
    for path in ("/page/main.js", "/page/../door.py", "/nothing"):
        assert ask(path)[0] == 401
    for path in ("/station/run?kind=stand-in", "/station/stop", "/flights/fetch?id=x", "/make"):
        assert ask(path, {})[0] == 401


def test_whoever_has_the_password_sees_the_site(ask, door):
    status, headers, body = ask("/door", {"password": PASSWORD, "code": door.invite()})
    assert (status, body) == (200, b"{}")
    given, _, rules = headers["Set-Cookie"].partition("; ")
    assert given.startswith(f"{COOKIE}=")
    assert {"Path=/", "Secure", "HttpOnly", "SameSite=Lax"} <= set(rules.split("; "))
    state = json.loads(ask("/state", Cookie=given)[2])
    assert state["here"] is False and state["only_shows"] is True
    assert ask("/station/state", Cookie=given)[0] == 404
    assert ask("/station/run?kind=stand-in", {}, Cookie=given)[0] == 404
    assert ask("/", Cookie=given)[0] == 200
    assert ask("/make?kind=replay", {}, Cookie=given)[0] == 403
    assert json.loads(ask("/door", {"password": "a wrong one"})[2]) == {
        "why": "That is not the password."
    }
    assert "Set-Cookie" in ask("/door", {"password": PASSWORD})[1]


def test_it_answers_under_its_own_name_and_to_its_own_page_only(ask, door):
    given = f"{COOKIE}={door.choose(door.invite(), PASSWORD)}"
    for host in ("localhost", "127.0.0.1", "elsewhere.example.com"):
        assert ask("/state", Host=host, Cookie=given)[0] == 403
    assert ask("/state", Cookie=given, Origin="https://elsewhere.example.com")[0] == 403
    assert ask("/door", {"password": PASSWORD}, Origin="https://elsewhere.example.com")[0] == 403
    assert ask("/state", Cookie=given, Origin=f"https://{SITE}")[0] == 200


@pytest.mark.parametrize("said", [[], {}, {"password": "x" * 5000}, "text"])
def test_what_is_no_password_is_refused(ask, said):
    assert ask("/door", said)[0] == 400


def test_a_copy_of_a_training_that_was_just_written_is_not_called_stopped(left):
    left.run("half", Lesson(("track1",), updates=100), upto=60)
    now = left.look()[1]
    own, copies = Runs([left.folder]), Runs([left.folder], copies=True)
    assert own.look(now)[0].state(now) == "stopped"
    assert copies.look(now)[0].state(now) == "elsewhere"
    assert copies.look(now + COPIED_S)[0].state(now + COPIED_S) == "stopped"


def test_a_copy_says_when_its_training_began_and_that_it_finished(left):
    lesson = Lesson(("track1",), updates=100)
    left.run("new", lesson, upto=60, noted={})
    left.run("through", lesson, then=[left.test("track1", 982)])
    now = left.look()[1]
    runs = Runs([left.folder], copies=True).look(now)
    assert {run.name: run.state(now) for run in runs} == {"new": "elsewhere", "through": "finished"}
    said = [event["says"] for event in events(runs, now)]
    assert any(words.startswith("new began") for words in said)
    assert "through finished: 982 of 1,000 flew clean" in said
