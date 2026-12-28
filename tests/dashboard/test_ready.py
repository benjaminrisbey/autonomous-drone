"""The site on the internet: a server without torch shows what another computer worked out."""

import gzip
import http.client
import json
import os
import shutil
import socket
import subprocess
import sys

import numpy as np
import pytest

from a_run import a_run
from air65.dashboard import publish
from air65.dashboard.door import COOKIE, Door
from air65.dashboard.machine import Seen
from air65.dashboard.played import MARKS, Played
from air65.records.drive import Drive
from air65.training.train_circuit import Lesson
from air65.trials.ready import ONLY_SHOWS, READY, Ready, sheet_of
from air65.vision.camera import HEIGHT, WIDTH

SITE = "drone.example.com"
# The dashboard, where neither torch nor ffmpeg can be had.
BARE = """
import sys
sys.modules["torch"] = None
from air65.cli import main
sys.argv = ["air65", "dashboard", *sys.argv[1:]]
main()
"""


@pytest.fixture
def played(left, tmp_path):
    return Played([left.folder], tmp_path / "notes", Drive())


def test_a_flight_is_worked_out_once_and_goes_when_it_is_gone(played, keep, tmp_path, monkeypatch):
    first, _ = keep("one", a_run()), keep("two", a_run(9.0))
    out, told = tmp_path / READY, []
    work_out = played.told
    monkeypatch.setattr(played, "told", lambda run, **how: told.append(run) or work_out(run, **how))
    assert (played.make_ready(out), len(told)) == (2, 2)
    before = {path: path.stat().st_mtime_ns for path in out.iterdir()}
    assert len(before) == 6  # each with its way, and the list and the marks
    assert (played.make_ready(out), len(told)) == (2, 2)
    assert {path: path.stat().st_mtime_ns for path in out.iterdir()} == before
    os.utime(first / "run.json", (1, 1))
    assert (played.make_ready(out), len(told)) == (2, 3)
    (first / "run.json").unlink()
    assert (played.make_ready(out), len(list(out.iterdir()))) == (1, 4)


@pytest.mark.skipif(not shutil.which("ffmpeg"), reason="needs ffmpeg for the pictures")
def test_only_the_best_and_the_newest_flight_of_a_track_have_their_pictures(played, keep, tmp_path):
    seen, out = np.zeros((2, HEIGHT, WIDTH, 3), np.uint8), tmp_path / READY

    def flown(name, best_s, written):
        keep(name, a_run(best_s, written=written), seen=seen)

    def pictured():
        assert played.make_ready(out) == len(ready.listed())
        shown = set()
        for run in ready.listed():
            told = json.loads(gzip.decompress(ready.flight(run["key"])))
            assert bool(told["sheets"]) == (out / sheet_of(run["key"], 0)).is_file()
            if told["sheets"]:
                shown.add(run["best_s"])
        return shown

    ready = Ready(tmp_path)
    flown("best", 7.0, 100.0)
    flown("older", 9.0, 200.0)
    assert pictured() == {7.0, 9.0}
    flown("newer", 8.0, 300.0)
    assert pictured() == {7.0, 8.0}


def test_what_was_not_sent_is_not_there(tmp_path):
    ready = Ready(tmp_path)
    assert (ready.listed(), ready.latest()) == ([], None)
    (tmp_path / READY).mkdir()
    (tmp_path / "secret.json.gz").write_bytes(b"x")
    for key in ("", "../secret", "0" * 16):
        with pytest.raises(FileNotFoundError):
            ready.flight(key)
    with pytest.raises(FileNotFoundError):
        ready.room()
    with pytest.raises(ValueError, match=ONLY_SHOWS):
        ready.fetch("1")


@pytest.mark.skipif(not shutil.which("ffmpeg"), reason="needs ffmpeg for the pictures")
def test_the_site_shows_the_same_without_torch(left, played, keep, tmp_path, until):
    left.run("wild", Lesson(("track1",), updates=100), upto=60)
    pilot = left.saved("done", Lesson(("track1",)), updates=5)
    pilot.with_suffix(".log").write_text((left.folder / "wild.log").read_text(encoding="utf-8"))
    seen = np.zeros((40, HEIGHT, WIDTH, 3), np.uint8)
    keep("one", a_run(pictures=a_run()["pictures"] * 40), seen=seen)
    sent, notes = tmp_path / "sent", tmp_path / "notes"
    publish.gathered([left.folder], sent, notes, Seen(at=1e9))
    assert not list(sent.rglob(MARKS))
    door = Door(tmp_path / "door")
    cookie = f"{COOKIE}={door.choose(door.invite(), 'a long password')}"
    port = _free()
    asked = ["--runs", sent / "runs", "--port", port, "--kept", tmp_path / "kept"]
    asked += ["--door", tmp_path / "door", "--also-as", SITE]
    with subprocess.Popen([sys.executable, "-c", BARE, *map(str, asked)]) as site:

        def ask(address, **more):
            line = http.client.HTTPConnection("127.0.0.1", port, timeout=20)
            try:
                line.request("GET", address, headers={"Host": SITE, "Cookie": cookie} | more)
                reply = line.getresponse()
                return reply.status, reply.headers, reply.read()
            finally:
                line.close()

        def up():
            try:
                return ask("/door")[0] == 200
            except OSError:
                return False

        try:
            until(up, "the site")
            state = json.loads(ask("/state")[2])
            assert state["latest"] == json.loads(json.dumps(played.latest()))
            assert {run["name"] for run in state["runs"]} == {"wild", "done"}
            keys = [run["key"] for run in state["runs"]]
            pages = [f"/run?name={key}" for key in keys]
            pages += ["/", "/flights", "/pilots", f"/compare?runs={','.join(keys)}"]
            pages += [
                f"/flights/{part}" for part in ("tracks", "room", "room.bin", "drone", "drive")
            ]
            for page in pages:
                assert ask(page)[0] == 200, page
            (run,) = json.loads(ask("/flights/list")[2])
            assert [run] == json.loads(json.dumps(played.listed()))
            address = f"/flights/run?run={run['key']}"
            told = json.loads(ask(address)[2])
            (flown,) = played.playable()
            assert told == json.loads(json.dumps(played.told(flown, may_make=False)))
            assert ask(address, **{"Accept-Encoding": "gzip"})[1]["Content-Encoding"] == "gzip"
            for number, status in ((0, 200), (1, 200), (2, 404)):
                assert ask(f"/flights/sheet?run={run['key']}&n={number}")[0] == status
            assert ask("/flights/run?run=0")[0] == 404
            way = json.loads(ask(f"/flights/way?run={run['key']}")[2])
            assert way["laps"] == a_run()["laps"]
            assert ask("/flights/way?run=../flights")[0] == 404
        finally:
            site.terminate()


def _free() -> int:
    with socket.create_server(("127.0.0.1", 0)) as free:
        return free.getsockname()[1]
