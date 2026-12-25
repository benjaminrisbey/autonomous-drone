"""The page of the best run: which runs it is offered, how its film is sent, and what its code
works out from a run."""

import http.client
import json
import math
import os
import re
import shutil
import subprocess
import threading
import time
from typing import Any
from urllib.parse import quote

import numpy as np
import pytest
import torch

from air65.dashboard.best_runs import best_runs
from air65.dashboard.dashboard import PAGE, Server
from air65.physics import quat
from air65.records.flightlog import FlightLog
from air65.tracks.circuit import about
from air65.vision.camera import HEIGHT, WIDTH, Lens
from betaflight_writer import FIELDS, NAMES, OVER, headers, packed

FILM = bytes(range(256)) * 4
NODE = shutil.which("node")
needs_node = pytest.mark.skipif(NODE is None, reason="needs Node, to run the page's code")
# Asks the page's own code what it makes of a run at some moments.
WORKS_OUT = """
import {readFileSync} from "node:fs";
import {pathToFileURL} from "node:url";

const [page, given] = process.argv.slice(2);
const {Run} = await import(pathToFileURL(`${page}/best-run.js`).href);
const {told, times, points, pose} = JSON.parse(readFileSync(given, "utf8"));
const run = new Run(told);
console.log(JSON.stringify({
  laps: times.map(t => run.laps(t)),
  passed: times.map(t => run.passed(t)),
  pictures: times.map(t => run.picture(t)),
  states: times.map(t => run.state(t)),
  seen: run.see(points, pose),
}));
"""


def a_run(best_s: float | None = 8.1, **changed) -> dict[str, Any]:
    """Two laps of two gates, a second each, along a line."""
    k = 260
    gate = [0 if i < 10 or 60 <= i < 110 or i >= 160 else 1 for i in range(k)]
    return {
        "pilot": "swift",
        "track": about("track1") | {"gates": 2},
        "best_s": best_s,
        "laps": [1.0, 0.5],
        "drones": 1000,
        "finished": 900,
        "written": 1_800_000_000.0,
        "crossings": [0.1, 1.1, 1.6],
        "dt": 0.01,
        "lens": vars(Lens()),
        "film": {"hz": 60, "wide": 1536, "high": 768, "lines": 180, "pictures": 150},
        "rows": {
            "position": [[i / 100, 0, -1] for i in range(k)],
            "attitude": [[1, 0, 0, 0] if i % 2 else [-1, 0, 0, 0] for i in range(k)],
            "velocity": [[1, 0, 0]] * k,
            "air": [0.2] * k,
            "gate": gate,
            "picture": [-1 if i < 5 else 0 for i in range(k)],
        },
        "pictures": [{"at": 1, "came": 5, "marks": [[1, 2, 0], [3, 4, 1], [5, 6, 2]]}],
    } | changed


@pytest.fixture
def keep(left):
    """Keeps a run as `air65 best-run` does."""

    def kept(name: str, told: dict[str, Any], film: bytes | None = FILM):
        folder = left.folder / "best" / name
        folder.mkdir(parents=True)
        (folder / "run.json").write_text(json.dumps(told), encoding="utf-8")
        if film is not None:
            (folder / "run.mp4").write_bytes(film)
        return folder

    return kept


@pytest.fixture
def ask(board):
    """Asks a dashboard that is served on a port that was free."""
    server = Server(0, board)
    answering = threading.Thread(target=server.serve_forever, daemon=True)
    answering.start()

    def asked(address: str, **headers: str):
        connection = http.client.HTTPConnection("127.0.0.1", server.server_port, timeout=20)
        try:
            connection.request("GET", address, headers=headers)
            reply = connection.getresponse()
            return reply.status, reply.headers, reply.read()
        finally:
            connection.close()

    yield asked
    server.shutdown()
    server.server_close()
    answering.join()


def test_the_quickest_run_comes_first_and_half_a_run_not_at_all(left, keep):
    keep("slow", a_run(9.0))
    keep("quick", a_run(8.0))
    (keep("being-written", a_run()) / "run.json").write_text('{"pilot": "sw', encoding="utf-8")
    keep("of-another-kind", {"pilot": "swift"})
    assert [run.path.name for run in best_runs([left.folder])] == ["quick", "slow"]


def test_the_menu_is_told_of_the_run_that_was_written_last(ask, keep):
    assert json.loads(ask("/state")[2])["latest"] is None
    for age_s, name, told in ((300, "new", a_run(9.0)), (900, "old", a_run(8.0)), (0, "half", {})):
        written = time.time() - age_s
        os.utime(keep(name, told) / "run.json", (written, written))
    latest = json.loads(ask("/state")[2])["latest"]
    assert (latest["pilot"], latest["best_s"]) == ("swift", 9.0)
    assert set(latest) == {"pilot", "track", "best_s"}


def test_the_page_is_told_of_the_runs_and_not_where_they_are(ask, keep, left):
    assert json.loads(ask("/best/runs")[2]) == []
    keep("one", a_run())
    status, _, body = ask("/best/runs")
    assert status == 200
    assert str(left.folder) not in body.decode()
    (run,) = json.loads(body)
    assert (run["pilot"], run["best_s"], run["laps"]) == ("swift", 8.1, 2)
    assert json.loads(ask(f"/best/run?run={run['key']}")[2]) == a_run()
    assert json.loads(ask("/state")[2])["best"] is True
    assert ask("/best")[2] == (PAGE / "best.html").read_bytes()


def test_kept_runs_are_no_trainings(ask, keep):
    keep("one", a_run())
    assert json.loads(ask("/state")[2])["runs"] == []


@pytest.mark.parametrize(
    ("asked", "status", "part"),
    [
        (None, 200, FILM),
        ("bytes=0-", 206, FILM),
        ("bytes=100-199", 206, FILM[100:200]),
        ("bytes=1000-9999", 206, FILM[1000:]),
        ("bytes=-24", 206, FILM[-24:]),
        ("bytes=1024-", 416, b""),
        ("bytes=9-3", 416, b""),
        ("bytes=-", 416, b""),
        ("lines=1-2", 416, b""),
    ],
)
def test_a_browser_gets_the_part_of_the_film_that_it_asks_for(ask, keep, asked, status, part):
    keep("one", a_run())
    (run,) = json.loads(ask("/best/runs")[2])
    headers = {"Range": asked} if asked else {}
    got, told, body = ask(f"/best/film?run={run['key']}", **headers)
    assert (got, body) == (status, part)
    if status == 206:
        first = FILM.index(part) if len(part) > 256 or len(part) == len(FILM) else None
        said = re.fullmatch(r"bytes (\d+)-(\d+)/1024", told["Content-Range"])
        assert said
        assert int(said[2]) - int(said[1]) + 1 == len(part)
        assert first is None or int(said[1]) == first


def test_a_run_without_a_film_can_be_played_and_an_unknown_one_not(ask, keep):
    keep("one", a_run(), film=None)
    (run,) = json.loads(ask("/best/runs")[2])
    assert ask(f"/best/run?run={run['key']}")[0] == 200
    assert ask(f"/best/film?run={run['key']}")[0] == 404
    for address in ("/best/run?run=0", "/best/film?run=0", "/best/run", "/best/film"):
        assert ask(address)[0] == 404


@pytest.fixture
def work_out(tmp_path):
    """What the page's code makes of a run."""
    script, given = tmp_path / "works-out.mjs", tmp_path / "given.json"
    script.write_text(WORKS_OUT, encoding="utf-8")

    def worked_out(**asked):
        given.write_text(json.dumps(asked), encoding="utf-8")
        done = subprocess.run(
            [NODE or "node", script, PAGE, given], check=True, capture_output=True, timeout=60
        )
        return json.loads(done.stdout)

    return worked_out


LOOKING = {"position": [0.0, 0.0, -1.0], "attitude": [1.0, 0.0, 0.0, 0.0]}


@needs_node
def test_the_page_knows_how_the_laps_stand(work_out):
    told = work_out(told=a_run(), times=[0, 0.7, 1.3, 2.0], points=[], pose=LOOKING)
    laps = told["laps"]
    assert [(lap["lap"], lap["over"]) for lap in laps] == [
        (0, False),
        (1, False),
        (2, False),
        (3, True),
    ]
    assert laps[1]["now"] == pytest.approx(0.6)
    assert (laps[2]["last"], laps[3]["last"], laps[3]["best"]) == (1.0, 0.5, 0.5)
    assert laps[3]["three"] is None  # there are only two
    # Gate 2 is passed 0.5 s into the first lap, and gate 1 begins it.
    assert told["passed"][1] == [None, pytest.approx(0.5)]
    assert told["passed"][2] == [None, None]
    before, seen, *_ = told["pictures"]
    assert before is None
    assert (seen["found"], seen["missed"], seen["mistaken"]) == (1, 1, 1)
    assert (seen["age"], seen["late"]) == (pytest.approx(0.69), pytest.approx(0.04))


@needs_node
def test_a_turn_that_is_written_in_two_ways_is_no_turn(work_out):
    told = work_out(told=a_run(), times=[0.105], points=[], pose=LOOKING)
    (state,) = told["states"]
    assert [abs(x) for x in state["attitude"]] == [1, 0, 0, 0]
    assert state["position"] == pytest.approx([0.105, 0, -1])


@needs_node
def test_the_page_sees_a_point_where_the_camera_does(work_out):
    torch.manual_seed(0)
    lens = Lens(158.0, 0.05, WIDTH / 2 + 3, HEIGHT / 2 - 2, 25.0)
    turned = torch.nn.functional.normalize(torch.tensor([0.9, 0.1, -0.2, 0.3]), dim=0)
    place, points = torch.tensor([0.3, -0.2, -1.1]), torch.randn(60, 3) * 2
    body = quat.rotate_inverse(turned.expand(60, 4), points - place)
    spot, inside = lens.pixels(body[None])
    run = a_run(lens=vars(lens))
    pose = {"position": place.tolist(), "attitude": turned.tolist()}
    told = work_out(told=run, times=[], points=points.tolist(), pose=pose)
    compared = 0
    for (x, y), seen, ok in zip(spot[0].tolist(), told["seen"], inside[0].tolist(), strict=True):
        if ok:
            compared += 1
            # The film shows 180 of the camera's lines, and twice as many columns.
            assert seen["x"] * 360 + (WIDTH - 360) / 2 == pytest.approx(x, abs=0.1)
            assert seen["y"] * 180 + (HEIGHT - 180) / 2 == pytest.approx(y, abs=0.1)
            assert seen["ahead"] > 0
    assert compared > 5
    assert math.isfinite(sum(seen["x"] + seen["y"] for seen in told["seen"]))


def test_the_page_has_every_part_that_its_code_asks_for():
    page = (PAGE / "best.html").read_text(encoding="utf-8")
    code = (PAGE / "best.js").read_text(encoding="utf-8")
    ids = set(re.findall(r'id="([\w-]+)"', page + code))
    asked = set(re.findall(r'(?:\$|say|fill|stick)\("([\w-]+)"', code))
    assert len(asked) > 30
    assert asked <= ids
    assert '<meta name="darkreader-lock">' in page


def test_the_pages_style_has_rules_only_for_what_it_has():
    style = (PAGE / "best.css").read_text(encoding="utf-8")
    sheet = re.sub(r"/\*.*?\*/", "", style, flags=re.DOTALL)
    heads = [head for head in re.findall(r"([^{}]+)\{", sheet) if not head.strip().startswith("@")]
    classes = {name for head in heads for name in re.findall(r"\.([a-z]\w*)", head)}
    files = ("best.html", "best.js", "blackbox.js")
    used = set(re.findall(r"\w+", "".join((PAGE / name).read_text("utf-8") for name in files)))
    assert classes - used == set()


@pytest.fixture
def log(left):
    """A log beside the runs of a drone that flies from gate 1 on, and what else is changed."""

    def written(name: str = "one", **changed: Any):
        about = {"source": "real", "circuit": "track1", "policy": "swift", "stick_dt": 0.01}
        told = {"wait": 4, "expected": 5.5}
        with FlightLog(
            left.folder.parent / "logs" / f"{name}.jsonl", filter=told, **about | changed
        ) as log:
            for i in range(100):
                if i % 2:
                    seen = [[100.0, 90.0, 0, 0, 0.9], [1.0, 2.0, 0, 0, 0.2]]
                    log.picture(i / 100, seen, 1, taken=i / 100 - 0.04)
                log.frame(
                    i / 100,
                    "race",
                    int(i >= 50),
                    position=[i / 100, 0.0, -1.0],
                    velocity=[1.0, 0.0, 0.0],
                    attitude=[1.0, 0.0, 0.0, 0.0],
                    sticks=[0.0, 0.0, 0.0, i / 100],
                    charge=0.9,
                    volts=4.0,
                    doubt=0.02,
                    next_gate=int(i >= 50),
                )
            log.event(1.0, "landed")
        return log.path

    return written


def test_a_logged_flight_is_played_from_where_it_believed_it_was(ask, log):
    log()
    (listed,) = json.loads(ask("/best/runs")[2])
    assert (listed["kind"], listed["source"], listed["ended"]) == ("log", "Real", "landed")
    told = json.loads(ask(f"/best/run?run={listed['key']}")[2])
    rows = told["rows"]
    # What it believed in a frame was so 40 ms before, and its sticks are those of that moment.
    assert rows["position"][20][0] == pytest.approx(0.24)
    assert rows["sticks"][20][3] == pytest.approx(0.2)
    assert told["crossings"] == [pytest.approx(0.46)]
    assert rows["gate"][45:47] == [0, 1]
    assert "was" not in rows  # nobody knows where a real drone was
    picture = told["pictures"][rows["picture"][20]]
    assert (picture["at"], picture["came"], picture["fitted"]) == (15, 19, 1)
    assert picture["marks"] == [[100.0, 90.0, 0]]
    assert told["film"] is None
    assert ask(f"/best/film?run={listed['key']}")[0] == 404


def test_logs_that_the_page_cannot_play_are_left_out(ask, log, left):
    log("gates", circuit=None)
    (left.folder.parent / "logs" / "half.jsonl").write_text('{"kind": "sta', encoding="utf-8")
    assert json.loads(ask("/best/runs")[2]) == []


@pytest.mark.skipif(shutil.which("ffmpeg") is None, reason="needs ffmpeg")
def test_the_video_of_a_flight_is_made_ready_only_for_this_machine(ask, log):
    path = log()
    raw = ("-f", "rawvideo", "-pix_fmt", "rgb24", "-s", f"{WIDTH}x{HEIGHT}", "-r", "60")
    pictures = b"".join(bytes([10 * i]) * (WIDTH * HEIGHT * 3) for i in range(20))
    subprocess.run(
        ["ffmpeg", "-loglevel", "error", *raw, "-i", "-", str(path.with_suffix(".mkv"))],
        input=pictures,
        check=True,
    )
    with path.open("a", encoding="utf-8") as more:
        for i in range(20):
            more.write(json.dumps({"kind": "film", "number": i, "taken": i / 60}) + "\n")
    (listed,) = json.loads(ask("/best/runs")[2])
    run, film = (f"/best/{what}?run={listed['key']}" for what in ("run", "film"))
    away = {"X-Forwarded-For": "somewhere"}
    assert json.loads(ask(run, **away)[2])["film"] is None
    assert ask(film, **away)[0] == 404
    assert json.loads(ask(run)[2])["film"]["lines"] == 160
    status, _, body = ask(film)
    assert status == 200
    assert body[4:8] == b"ftyp"
    assert ask(film, **away)[2] == body  # once it is there, everybody may look
    assert sorted(file.suffix for file in path.parent.iterdir()) == [".jsonl", ".mkv"]


@needs_node
def test_a_logged_flight_that_ends_within_a_lap_has_not_finished(work_out):
    run = a_run(kind="log", crossings=[0.1, 1.1], laps=[1.0], best_laps=None, best_s=None)
    told = work_out(told=run, times=[2.0], points=[], pose=LOOKING)
    (laps,) = told["laps"]
    assert (laps["lap"], laps["over"], laps["last"]) == (2, False, 1.0)
    assert laps["now"] == pytest.approx(0.9)


def test_the_flights_of_a_blackbox_file_are_played_beside_the_simulator(ask, left):
    logs = left.folder.parent / "logs"
    logs.mkdir()
    count = 1000
    rows = np.zeros((count, len(FIELDS)), dtype=int)
    rows[:, NAMES.index("time")] = np.arange(count) * 2000
    rows[:, NAMES.index("setpoint[3]")] = 400
    rows[:, NAMES.index("vbatLatest")] = 400
    for i in range(4):
        rows[:, NAMES.index(f"motor[{i}]")] = 900
    flight = headers() + b"".join(packed(rows)) + OVER
    (logs / "LOG00001.BFL").write_bytes(flight + flight)
    first, second = json.loads(ask("/best/runs")[2])
    assert (first["kind"], first["number"], second["number"]) == ("blackbox", 1, 2)
    assert json.loads(ask("/state")[2])["best"] is True
    told = json.loads(ask(f"/best/run?run={second['key']}")[2])
    assert (told["number"], told["damaged"], told["seconds"]) == (2, 0, 2.0)
    assert (
        len(told["rows"]["sim_rate"]) == len(told["rows"]["rate"]) == len(told["rows"]["position"])
    )
    assert ask(f"/best/film?run={second['key']}")[0] == 404
    assert [file.name for file in logs.iterdir()] == ["LOG00001.BFL"]


def test_a_blackbox_file_with_nothing_in_it_can_be_listed_but_not_played(ask, left):
    logs = left.folder.parent / "logs"
    logs.mkdir()
    (logs / "LOG00002.BBL").write_bytes(headers())
    (listed,) = json.loads(ask("/best/runs")[2])
    assert ask(f"/best/run?run={listed['key']}")[0] == 404


@pytest.fixture
def send(board):
    """Sends a log to a dashboard as its page does."""
    server = Server(0, board)
    answering = threading.Thread(target=server.serve_forever, daemon=True)
    answering.start()

    def sent(name: str, data: bytes, **headers: str):
        connection = http.client.HTTPConnection("127.0.0.1", server.server_port, timeout=60)
        try:
            connection.request("POST", f"/best/open?name={quote(name)}", data, headers)
            reply = connection.getresponse()
            return reply.status, reply.read()
        finally:
            connection.close()

    yield sent
    server.shutdown()
    server.server_close()
    answering.join()


def test_a_log_opened_on_the_page_plays_and_is_kept_apart_from_the_runs(send, ask, log, left):
    ours = log().read_bytes()
    before = sorted(left.folder.parent.rglob("*"))
    rows = np.zeros((600, len(FIELDS)), dtype=int)
    rows[:, NAMES.index("time")] = np.arange(600) * 2000
    short, long = (headers() + b"".join(packed(rows[:n])) + OVER for n in (90, 600))
    status, body = send("../../my flight.TXT", short + long)
    assert status == 200
    box = json.loads(ask(f"/best/run?run={json.loads(body)['key']}")[2])
    assert (box["kind"], box["number"], box["file"]) == ("blackbox", 2, "my flight.bbl")
    again = json.loads(send("again.jsonl", ours)[1])["key"]
    assert json.loads(ask(f"/best/run?run={again}")[2])["kind"] == "log"
    assert sorted(left.folder.parent.rglob("*")) == before


def test_what_is_no_log_is_told_and_not_kept(send, ask):
    assert "neither" in json.loads(send("photo.jpg", b"\xff\xd8 nothing of ours")[1])["why"]
    assert "no flight" in json.loads(send("LOG1.BBL", headers())[1])["why"]
    assert "MB" in json.loads(send("empty.bbl", b"")[1])["why"]
    assert json.loads(ask("/best/runs")[2]) == []


def test_only_a_page_on_this_machine_opens_logs(send):
    assert send("one.bbl", headers(), **{"X-Forwarded-For": "somewhere"})[0] == 403
    assert send("one.bbl", headers(), Origin="http://elsewhere.example")[0] == 403
