"""Looking after the flight logs: filing them, copying them to Drive, and flying new pilots."""

import http.client
import json
import os
import sys
import threading
import time

import numpy as np
import pytest

from air65.dashboard import logbook
from air65.dashboard.dashboard import Dashboard, Server
from air65.dashboard.logbook import Copying, Drawing, Flying, Publishing
from air65.dashboard.machine import Machine
from air65.dashboard.played import Played
from air65.dashboard.publish import WHOLE_EVERY_S, PublishError, Site
from air65.dashboard.runs import Runs
from air65.pilots.real import REAL
from air65.records.drive import Drive, DriveError
from air65.records.flightlog import FlightLog, logs_in
from air65.training.train_circuit import Lesson
from air65.trials import playable, sheets
from air65.trials.backdrop import BACKDROP
from air65.trials.filing import file_away, put_back
from air65.trials.playable import flights
from air65.trials.score import Part, Verdict
from air65.vision.camera import HEIGHT, WIDTH
from google_drive import Google

NAME = "2026-12-25_14000{}_000_stand-in_drone0"


@pytest.fixture
def logs(left):
    """The folder of logs beside the runs."""
    return left.folder.parent / "logs"


@pytest.fixture
def fly(logs):
    """Leaves the log of a short flight, and what lies beside it, all of it `age_s` old."""

    def flown(number: int = 0, ended: str = "landed", age_s: float = 100, **about):
        told = {"source": "stand-in", "circuit": "track1", "policy": "swift", "stick_dt": 0.01}
        path = logs / f"{NAME.format(number)}.jsonl"
        with FlightLog(path, filter={"wait": 4, "expected": 5.5}, **told | about) as log:
            for i in range(20):
                log.frame(
                    i / 100,
                    "race",
                    0,
                    position=[i / 100, 0.0, -1.0],
                    velocity=[1.0, 0.0, 0.0],
                    attitude=[1.0, 0.0, 0.0, 0.0],
                    rate=[0.0, 0.0, 0.0],
                    sticks=[0.0, 0.0, 0.0, 0.5],
                    charge=0.9,
                    volts=4.0,
                    doubt=0.02,
                    next_gate=0,
                )
            log.event(0.2, ended, into="a gate", speed=1.0, position=[0.0, 0.0, -1.0])
        path.with_suffix(".mkv").write_bytes(b"film")
        for one in (path, path.with_suffix(".mkv")):
            os.utime(one, (time.time() - age_s, time.time() - age_s))
        return path

    return flown


def below(folder):
    return sorted(str(path.relative_to(folder)) for path in folder.rglob("*") if path.is_file())


def test_logs_are_filed_by_track_and_result_with_their_videos_and_keep_their_keys(left, logs, fly):
    fly(1)
    fly(2, "crash")
    fly(3, circuit=None)  # not round pipes
    fly(4, age_s=5)  # perhaps still in the air
    before = {run.path.name: run.key for run in flights([left.folder])}
    assert len(file_away(logs)) == 2
    track = "RaceGOW 6, Track 1"
    one, two, three, four = (NAME.format(i) for i in (1, 2, 3, 4))
    assert below(logs) == sorted(
        f"{name}{ending}"
        for name in (f"{track}/Passed/{one}", f"{track}/Failed/{two}", three, four)
        for ending in (".jsonl", ".mkv")
    )
    assert {run.path.name: run.key for run in flights([left.folder])} == before
    assert [path.stem for path in logs_in(logs)] == [one, two, three, four]
    assert file_away(logs) == []
    assert put_back(logs) == 4  # two logs and their videos
    assert {path.parent for path in logs_in(logs)} == {logs}


def test_each_log_is_copied_once_with_its_video(tmp_path, logs, fly):
    google, kept = Google(), tmp_path / "kept"
    drive = Drive(google.signed_in(tmp_path), google.send)
    fly(1)
    fly(2, circuit=None)
    file_away(logs)
    assert Copying(logs, kept, drive).copy() == 4
    there = {one.name: one for one in drive.files()}
    assert there.keys() == {f"{NAME.format(i)}{end}" for i in (1, 2) for end in (".jsonl", ".mkv")}
    first = there[f"{NAME.format(1)}.jsonl"]
    assert first.folders == ("RaceGOW 6, Track 1", "Passed")
    assert "swift" in first.about and "landed" in first.about
    assert there[f"{NAME.format(2)}.jsonl"].folders == ("Other flights",)
    assert Copying(logs, kept, drive).copy() == 0
    # What it noted may be lost: then it sees what is there.
    assert Copying(logs, tmp_path / "new", drive).copy() == 0
    # What was deleted in Drive stays deleted.
    google.files.clear()
    assert Copying(logs, kept, drive).copy() == 0


def test_without_a_network_the_copies_wait(tmp_path, logs, fly):
    google = Google()
    fly(1)
    assert Copying(logs, tmp_path / "kept", Drive(tmp_path / "none", google.send)).copy() == 0
    copying = Copying(logs, tmp_path / "kept", Drive(google.signed_in(tmp_path), google.send))
    google.up = False
    with pytest.raises(DriveError):
        copying.copy()
    google.up = True
    assert copying.copy() == 2  # with its video


def test_only_the_newest_pilot_and_later_ones_fly_and_each_track_once(tmp_path, left, logs):
    lesson = Lesson(circuits=("track1",), updates=100, by_camera=True, conditions=REAL)
    tests = [left.test("track1", 900), left.test("track2", 900)]
    left.run("old", lesson, then=tests)
    os.utime(left.folder / "old.log", (time.time() - 1000, time.time() - 1000))
    left.run("new", lesson, then=tests)
    program = tmp_path / "fly.py"
    program.write_text(
        "import sys, pathlib\n"
        "told = sys.argv\n"
        "folder = pathlib.Path(told[told.index('--log') + 1])\n"
        "(folder / 'flown.jsonl').write_text(' '.join(told[1:]))\n",
        encoding="utf-8",
    )
    runs, now = Runs([left.folder]), time.time()
    flying = Flying(logs, tmp_path / "kept", (sys.executable, str(program)))
    due = flying.due(runs.look(now), now)
    assert [(run.name, circuit) for run, circuit in due] == [("new", "track1"), ("new", "track2")]
    flying.fly(*due[0])
    told = (logs / "flown.jsonl").read_text(encoding="utf-8")
    assert "new.pt --simulate --circuit track1" in told
    again = Flying(logs, tmp_path / "kept")
    assert [circuit for _, circuit in again.due(runs.look(now), now)] == ["track2"]


def test_only_the_best_and_the_newest_flight_of_a_track_are_drawn_and_only_once(
    tmp_path, left, logs, fly, monkeypatch, capsys
):
    points = {1: 80.0, 2: 80.0, 3: 10.0, 4: 0.0, 5: 0.0, 6: 0.0}  # the first two are as good

    def judged(run):
        number = int(run.path.stem.split("_")[1][-1])
        return Verdict(True, "", (Part("Speed", "", points[number], 100),))

    monkeypatch.setattr(playable, "verdict", judged)
    for number in (1, 2, 3):
        fly(number)
    fly(4, source="real")
    fly(5, "crash", circuit="track2", source="real")  # nobody may make up what a real one saw
    for film in logs.glob("*.mkv"):
        film.unlink()
    for i in range(1, 6):  # as if a minute lay between each two
        path = logs / f"{NAME.format(i)}.jsonl"
        lines = path.read_text(encoding="utf-8").splitlines(keepends=True)
        start = json.loads(lines[0]) | {"written": f"2026-12-25T14:0{i}:00.000+00:00"}
        path.write_text("".join([json.dumps(start) + "\n", *lines[1:]]), encoding="utf-8")
    drawn = []

    def pictures(told, _room):
        drawn.append(told["written"])
        yield from np.zeros((40, HEIGHT, WIDTH, 3), np.uint8)

    monkeypatch.setattr(sheets, "redrawn", pictures)
    played = Played([left.folder], tmp_path / "kept", Drive(tmp_path / "none"))
    drawing = Drawing(played)
    assert not drawing.look()  # there is no room to draw them in
    (left.folder / BACKDROP).write_bytes(b"a room")
    (logs / f"{NAME.format(4)}.jsonl").unlink()
    while drawing.look():
        pass
    minutes = [time.gmtime(written).tm_min for written in drawn]
    assert sorted(minutes) == [2, 3]
    assert not Drawing(played).look()
    # One that can't be drawn is tried once.
    fly(6)
    (logs / f"{NAME.format(6)}.mkv").unlink()
    monkeypatch.setattr(sheets, "jpeg", failing)
    monkeypatch.setattr(sheets, "sheet", failing)
    assert drawing.look()
    assert not drawing.look()
    assert "can't draw" in capsys.readouterr().out


def failing(*_: object):
    raise OSError("the disk is full")


@pytest.fixture
def page(left, jobs, station, tmp_path):
    """Asks a dashboard with a Drive, as another device does."""
    google = Google()
    drive = Drive(google.signed_in(tmp_path), google.send)
    board = Dashboard([left.folder], Machine(disk=left.folder), jobs, station, drive)
    server = Server(0, board, ["pc"])
    answering = threading.Thread(target=server.serve_forever, daemon=True)
    answering.start()

    def ask(method: str, path: str):
        connection = http.client.HTTPConnection("127.0.0.1", server.server_port, timeout=60)
        try:
            connection.request(method, path, headers={"Host": "pc", "X-Forwarded-For": "phone"})
            return json.loads(connection.getresponse().read())
        finally:
            connection.close()

    yield ask, google, drive
    server.shutdown()
    server.server_close()
    answering.join()


def test_a_log_from_drive_plays_and_the_copy_on_this_machine_comes_first(page, tmp_path, logs, fly):
    ask, google, drive = page
    path = fly(1)
    Copying(logs, tmp_path / "kept", drive).copy()
    (told,) = ask("GET", "/flights/drive")["flights"]
    (listed,) = ask("GET", "/flights/list")
    assert told["key"] == listed["key"]
    path.rename(tmp_path / path.name)  # now it is in Drive only
    assert ask("GET", "/flights/list") == []
    (told,) = ask("GET", "/flights/drive")["flights"]
    assert told["key"] is None
    brought = ask("POST", f"/flights/fetch?id={told['id']}")["key"]
    assert brought == listed["key"]
    assert ask("GET", f"/flights/run?run={brought}")["pilot"] == "swift"
    google.up = False
    assert "reached" in ask("GET", "/flights/drive")["why"]
    assert "reached" in ask("POST", f"/flights/fetch?id={told['id']}")["why"]
    assert len(ask("GET", "/flights/list")) == 1  # the page goes on without Drive


def test_all_goes_to_the_site_at_first_and_then_every_few_minutes(tmp_path, monkeypatch):
    clock, sent, down = [1000.0], [], [True]

    def publish(*_, whole):
        sent.append(whole)
        if down[0]:
            raise PublishError("no network")
        return 1

    monkeypatch.setattr(logbook, "publish", publish)
    monkeypatch.setattr(logbook, "site", lambda: Site("there:"))
    monkeypatch.setattr(logbook.time, "monotonic", lambda: clock[0])
    publishing = Publishing(tmp_path)
    publishing.look()
    down[0] = False
    for later in (30.0, 30.0, WHOLE_EVERY_S - 60.0, 30.0, 30.0):
        clock[0] += later
        publishing.look()
    # What didn't get through is tried again at once.
    assert sent == [True, True, False, False, True, False]
