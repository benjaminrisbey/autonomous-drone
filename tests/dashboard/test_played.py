"""The page of flights: which it is offered, what it is sent of them, and what its code works out
from one."""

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

from a_run import a_run
from air65.dashboard.dashboard import PAGE, Server
from air65.dashboard.ways import MOST, way
from air65.physics import quat
from air65.records.debrief import _laps
from air65.records.flightlog import FlightLog, read
from air65.trials import logged_run
from air65.trials.playable import best_runs
from air65.trials.sheets import EACH
from air65.vision.camera import HEIGHT, WIDTH, Lens
from betaflight_writer import FIELDS, NAMES, OVER, headers, packed
from drawn import answer, faults

NODE = shutil.which("node")
needs_ffmpeg = pytest.mark.skipif(shutil.which("ffmpeg") is None, reason="needs ffmpeg")
needs_node = pytest.mark.skipif(NODE is None, reason="needs Node, to run the page's code")
# Asks the page's own code what it makes of a run at some moments.
WORKS_OUT = """
import {readFileSync} from "node:fs";
import {pathToFileURL} from "node:url";

const [page, given] = process.argv.slice(2);
const from = name => import(pathToFileURL(`${page}/${name}.js`).href);
const [{Run, quickly}, {aboard, see}] = [await from("flight"), await from("look")];
const [{ordered}, {found}] = [await from("order"), await from("finding")];
const {told, times, points, pose, list, asked} = JSON.parse(readFileSync(given, "utf8"));
const run = new Run(told);
console.log(JSON.stringify({
  laps: times.map(t => run.laps(t)),
  passed: times.map(t => run.passed(t)),
  pictures: times.map(t => run.picture(t)),
  states: times.map(t => run.state(t)),
  seen: see(aboard(pose, told.lens, 2, 180), points),
  steps: times.map(t => [run.step(t, -1), run.step(t, 1), run.filled(t)]),
  further: times.map(t => [-1, 1].map(way => {
    let single = t;
    for (let i = 0; i < 3; i++) single = run.step(single, way);
    return [run.step(t, 3 * way), single];
  })),
  fine: [run.step(.5, 7, true), run.step(.5, -7, true), run.step(0, -7, true)],
  paces: [false, true].map(fine => [0, .5, 1.5, 9].map(held => quickly(held, fine))),
  text: run.text,
  homing: times.map(t => run.homing(t)),
  homeward: run.homeward,
  listed: (asked ?? []).map(({by, turned, ...sift}) =>
    ordered(found(list, sift, track => `Track ${track}`), by, turned).map(r => r.key)),
}));
"""


# Asks for the views that stay in one place: how near to the picture's edge the track comes there.
STAYS = """
import {readFileSync} from "node:fs";
import {pathToFileURL} from "node:url";

const [page, given] = process.argv.slice(2);
const from = name => import(pathToFileURL(`${page}/${name}.js`).href);
const [{Run}, {Viewpoint, see}, {within}] = [
  await from("flight"), await from("look"), await from("scene"),
];
const {told, room} = JSON.parse(readFileSync(given, "utf8"));
const run = new Run(told), places = told.track.joints;
const near = new Uint16Array(room.pieces[0] * room.pieces[1] + room.pieces[1]).fill(65535);
const edge = looked => Math.max(...see(looked, places).map(p =>
  p.ahead > 0 ? Math.max(Math.abs(p.x - .5), Math.abs(p.y - .5)) * 2 : 9));
const views = ["Above", "Trackside"].flatMap(name => [1.5, .6].map(shape => {
  const point = new Viewpoint(name);
  point.watch(places);
  point.inside = within(room, near);
  const [first, later] = [0, 1].map(t =>
    point.from(run.state(t), told.lens, run.back(t), shape, .1));
  const stays = String(first.eye) === String(later.eye);
  point.nearer(.25);
  const out = point.from(run.state(0), told.lens, run.back(0), shape, .1);
  return {eye: first.eye, stays, edge: edge(first), out: out.eye, small: edge(out)};
}));
console.log(JSON.stringify({views, known: told.pictures.map((_, i) => run.known(i))}));
"""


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
    assert json.loads(ask("/flights/list")[2]) == []
    keep("one", a_run())
    status, _, body = ask("/flights/list")
    assert status == 200
    assert str(left.folder) not in body.decode()
    (run,) = json.loads(body)
    assert (run["pilot"], run["best_s"], run["laps"]) == ("swift", 8.1, 2)
    told = json.loads(ask(f"/flights/run?run={run['key']}")[2])
    kept = a_run()["rows"]
    assert {name: told["rows"][name] for name in kept} == kept
    assert {name: told[name] for name in a_run() if name != "rows"} == {
        name: value for name, value in a_run().items() if name != "rows"
    }
    verdict = told["verdict"]
    assert (run["points"], run["passed"]) == (verdict["points"], verdict["passed"])
    assert sum(part["points"] or 0 for part in verdict["parts"]) == pytest.approx(
        verdict["points"], abs=1
    )
    assert ask("/flights")[2] == (PAGE / "flights.html").read_bytes()


def test_kept_runs_are_no_trainings(ask, keep):
    keep("one", a_run())
    assert json.loads(ask("/state")[2])["runs"] == []


def shades(count: int) -> np.ndarray:
    """So many pictures, each of one grey that is lighter than that of the one before."""
    greys = np.arange(count, dtype=np.uint8) * 4 + 20
    return np.broadcast_to(greys[:, None, None, None], (count, HEIGHT, WIDTH, 3)).copy()


def greys(sheet: bytes) -> list[int]:
    """The grey in the middle of each picture of a sheet."""
    raw = ("-f", "rawvideo", "-pix_fmt", "gray", "-")
    done = subprocess.run(
        ["ffmpeg", "-loglevel", "error", "-i", "-", *raw],
        input=sheet,
        check=True,
        capture_output=True,
    )
    whole = np.frombuffer(done.stdout, np.uint8).reshape(6 * HEIGHT, 6 * WIDTH)
    return whole[HEIGHT // 2 :: HEIGHT, WIDTH // 2 :: WIDTH].flatten().tolist()


@needs_ffmpeg
def test_the_pictures_of_a_run_come_on_sheets(ask, keep):
    keep("one", a_run(pictures=a_run()["pictures"] * 40), seen=shades(40))
    (run,) = json.loads(ask("/flights/list")[2])
    told = json.loads(ask(f"/flights/run?run={run['key']}")[2])
    assert told["sheets"] == {"count": 40, "across": 6, "down": 6}
    first, second = (ask(f"/flights/sheet?run={run['key']}&n={n}") for n in (0, 1))
    assert first[1]["Content-Type"] == "image/jpeg"
    assert greys(first[2]) == pytest.approx([20 + 4 * i for i in range(EACH)], abs=3)
    assert greys(second[2])[:5] == pytest.approx([164, 168, 172, 176, 0], abs=3)
    for number in ("2", "-1", "x", ""):
        assert ask(f"/flights/sheet?run={run['key']}&n={number}")[0] == 404


def test_a_run_without_pictures_can_be_played_and_an_unknown_one_not(ask, keep):
    keep("one", a_run())
    (run,) = json.loads(ask("/flights/list")[2])
    assert json.loads(ask(f"/flights/run?run={run['key']}")[2])["sheets"] is None
    assert ask(f"/flights/sheet?run={run['key']}&n=0")[0] == 404
    for address in ("/flights/run?run=0", "/flights/sheet?run=0&n=0", "/flights/run"):
        assert ask(address)[0] == 404


def test_the_room_and_the_drone_are_there_without_any_file(ask):
    room = json.loads(ask("/flights/room")[2])
    assert room["name"] is None
    status, _, numbers = ask("/flights/room.bin")
    assert (status, len(numbers) > 0) == (200, True)
    drone = np.frombuffer(ask("/flights/drone")[2], "<f4").reshape(-1, 9)
    assert len(drone) % 3 == 0
    assert np.linalg.norm(drone[:, 3:6], axis=1) == pytest.approx(1, abs=0.01)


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
def test_the_views_that_stay_show_the_whole_track_and_go_out_of_the_room_when_asked_to(tmp_path):
    script, given = tmp_path / "stays.mjs", tmp_path / "given.json"
    script.write_text(STAYS, encoding="utf-8")
    # A room whose walls are all 3 m from its middle, 1 m above the floor.
    room = {"pieces": [18, 36], "spot": [0, 0, -1], "turn": 0.4, "size": 1.5, "most": 0.5}
    lens, joints = Lens(), np.array(a_run()["track"]["joints"])
    looking = {"position": [-1.5, 0.0, -0.5], "attitude": [1.0, 0.0, 0.0, 0.0]}
    told = a_run(kind="log")
    told["rows"].update({name: [at] * 260 for name, at in looking.items()})
    # It found the joint in the middle of what its camera sees, and something that is none.
    spots, inside = lens.pixels(
        torch.tensor(joints - looking["position"], dtype=torch.float32)[None]
    )
    middle = torch.tensor([WIDTH / 2, HEIGHT / 2])
    first = int((spots[0] - middle).norm(dim=1).where(inside[0], torch.inf).argmin())
    x, y = spots[0, first].tolist()
    told["pictures"] = [{"at": 0, "came": 4, "marks": [[x + 2, y], [x + 40, y + 60]]}]
    given.write_text(json.dumps({"told": told, "room": room}), encoding="utf-8")
    done = subprocess.run(
        [NODE or "node", script, PAGE, given], check=True, capture_output=True, timeout=60
    )
    answer = json.loads(done.stdout)
    for view in answer["views"]:
        assert view["stays"]
        assert 0.4 < view["edge"] < 1
        assert math.dist(view["eye"], (0, 1, 0)) < 3
        # Further off, one looks from outside of the room, and sees more round the track.
        assert math.dist(view["out"], (0, 1, 0)) > 4
        assert view["small"] < 0.6 * view["edge"]
    ((*found,),) = answer["known"]
    assert joints[first].tolist() in found and len(found) < inside.sum()


COMPARES = """
import {readFileSync} from "node:fs";
const {Run} = await import("file://" + process.argv[2] + "/flight.js");
const {quick, slow, log} = Object.fromEntries(Object.entries(
  JSON.parse(readFileSync(process.argv[3], "utf8"))).map(([name, told]) => [name, new Run(told)]));
console.log(JSON.stringify({
  stages: [quick, log].map(run => run.stages.map(s => [s.name, s.from, s.to])),
  causes: log.causes.map(c => [c.says, c.at]), failed: [quick.failed, log.failed],
  late: [0, 15, 30].map(i => log.late(i)),
  through: slow.through, beside: [0, .5, 2.55].map(t => quick.beside(t, slow)),
  ahead: [0, .7, 1.7].map(t => quick.ahead(t, slow)), behind: slow.ahead(2, quick),
}));
"""


@needs_node
def test_a_flight_says_what_went_wrong_and_stands_beside_another(tmp_path):
    log = a_run(
        kind="log",
        planned=2,
        ended="crashed",
        verdict={"passed": False, "reason": "it hit a pipe"},
        events=[[2.0, "the pilot hangs"], [0.05, "too long ago"]],
    )
    phases = ["look"] * 10 + ["race"] * 160 + ["landing"] * 90
    log["rows"] |= {"phase": phases, "link": [90] * 210 + [40] * 50, "picture": [0] * 260}
    log["pictures"][0]["at"] = 0
    log["rows"] |= {"doubt": [0.05] * 150 + [0.2] * 110, "air": [0.2] * 250 + [0.0] * 10}
    flights = {"quick": a_run(), "slow": a_run(crossings=[0.3, 1.5, 2.2]), "log": log}
    (tmp_path / "given.json").write_text(json.dumps(flights), encoding="utf-8")
    told = answer(tmp_path, COMPARES, str(tmp_path / "given.json"))
    quick, logged = told["stages"]
    laps = [["Lap 1", 0.1, 1.1], ["Lap 2", 1.1, 1.6]]
    assert quick == [["race", 0, 0.1], *laps, ["race", 1.6, pytest.approx(2.59)]]
    assert logged[0] == ["look", 0, 0.1] and logged[1:3] == laps
    assert logged[-1] == ["landing", 1.7, pytest.approx(2.59)]
    assert told["failed"] == [False, True]
    assert told["late"] == [0, 1, 2]
    # The first one is the likeliest cause. How it ended is said once, and last.
    assert told["causes"] == [
        ["Video 2.59 s late", 0.1],
        ["20 cm unsure of its place", 1.5],
        ["The pilot hangs", 2],
        ["Weak radio link", pytest.approx(2.1)],
        ["Touched a pipe", pytest.approx(2.59)],
    ]
    # Both are held against each other from the start of their race on, gate by gate.
    assert told["through"] == pytest.approx([0.3, 0.8, 1.3])
    assert told["beside"] == pytest.approx([0, 0.3, 2.35])
    assert told["ahead"] == [None, pytest.approx(0.3), pytest.approx(0.3)]
    assert told["behind"] == pytest.approx(-0.3)


@needs_node
def test_after_its_laps_a_logged_flight_flies_back_to_where_it_stood(work_out):
    phase = ["race"] * 200 + ["flying back"] * 30 + ["landing"] * 30
    told = a_run(kind="log", planned=2, ending={"what": "landed"}, ended="landed", events=[])
    told["rows"] |= {"phase": phase, "doubt": [0.01] * 260, "believed": told["rows"]["position"]}
    told["home"] = {"at": [2.0, 1.0], "facing": [0.0, 1.0]}
    answer = work_out(told=told, times=[1.3, 1.8, 2.2, 2.5], points=[], pose=LOOKING)
    assert answer["homing"] == [False, False, True, True]
    assert [laps["over"] for laps in answer["laps"]] == [False, True, True, True]
    assert answer["laps"][3]["now"] == 0.5  # The last lap's time stands still.
    assert answer["homeward"] == pytest.approx(2.0)
    says = [word["says"] for word in answer["text"]]
    assert "Lap 2 took 0.50 s, the last one" in says and not any("Lap 3" in s for s in says)
    # Fewer laps than planned are no finish, and an older log doesn't say where it stood.
    told |= {"planned": 3, "home": None}
    answer = work_out(told=told, times=[2.2], points=[], pose=LOOKING)
    assert not answer["laps"][0]["over"] and answer["homing"] == [False]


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
            # It looks at 180 of the camera's lines, and twice as many columns.
            assert seen["x"] * 360 + (WIDTH - 360) / 2 == pytest.approx(x, abs=0.1)
            assert seen["y"] * 180 + (HEIGHT - 180) / 2 == pytest.approx(y, abs=0.1)
            assert seen["ahead"] > 0
    assert compared > 5
    assert math.isfinite(sum(seen["x"] + seen["y"] for seen in told["seen"]))


@needs_node
def test_steps_go_to_what_was_recorded_and_tell_what_was_not(work_out):
    run = a_run()
    run["rows"]["picture"] = [-1] * 5 + [0] * 5 + [1] * 250
    run["pictures"] *= 2
    told = work_out(told=run, times=[0.07, 0.103], points=[], pose=LOOKING)
    assert told["steps"] == [
        [pytest.approx(0.05), pytest.approx(0.1), 0],
        [pytest.approx(0.1), pytest.approx(2.59, abs=0.02), 3],
    ]


@needs_node
def test_the_text_tells_what_happened_in_order(work_out):
    run = a_run(ended="landed", events=[[0.3, "video lost"]])
    run["rows"]["air"][80:90] = [0.04] * 4 + [0.012] + [0.04] * 5
    text = work_out(told=run, times=[], points=[], pose=LOOKING)["text"]
    assert [line["at"] for line in text] == sorted(line["at"] for line in text)
    says = [line["says"] for line in text]
    assert {"Lap 1 begins", "Video lost", "1.2 cm from a pipe", "Through gate 2"} <= set(says)
    assert says[-1] == "End: landed"


@needs_node
def test_a_logs_joints_are_held_against_those_that_should_be_there(work_out):
    run = a_run(kind="log")
    # From three metres in front of the track, where the camera has it in the picture.
    run["rows"]["position"] = [[-3, 0, -0.5]] * len(run["rows"]["position"])
    pose = {"position": run["rows"]["position"][1], "attitude": [1.0, 0.0, 0.0, 0.0]}
    joints = run["track"]["joints"]
    seen = work_out(told=run, times=[], points=joints, pose=pose)["seen"]
    # The page's camera of `seen` looks at 180 lines and twice as many columns.
    there = [
        (s["x"] * 360 + (WIDTH - 360) / 2, s["y"] * 180 + (HEIGHT - 180) / 2)
        for s in seen
        if s["ahead"] > 0
    ]
    there = [(x, y) for x, y in there if 5 < x < WIDTH - 5 and 5 < y < HEIGHT - 5]
    assert len(there) > 1
    (x, y), *_ = there
    far = next(
        [a, b]
        for a in range(10, WIDTH, 20)
        for b in range(10, HEIGHT, 20)
        if all(math.hypot(a - x, b - y) > 20 for x, y in there)
    )
    run["pictures"] = [{"at": 1, "came": 5, "marks": [[x + 2, y - 2, 0], [*far, 0]]}]
    (picture,) = work_out(told=run, times=[0.5], points=[], pose=LOOKING)["pictures"]
    near = sum(math.hypot(a - x, b - y) < 12 for a, b in there)
    assert (picture["found"], picture["mistaken"]) == (1, 1)
    assert picture["missed"] >= len(there) - near


@needs_node
def test_the_list_is_filtered_and_in_the_order_that_is_asked_for(work_out):
    def flight(key, points, best_s, at, passed=True, track="one"):
        told = {"key": key, "points": points, "most": 100 if points else 0, "best_s": best_s}
        return told | {"at": at, "passed": passed, "track": track, "pilot": "swift"}

    flights = [
        flight("a", 70, 9.0, 1) | {"kind": "run"},
        flight("b", 80, 8.5, 2, track="two") | {"kind": "log", "simulated": False},
        flight("c", 20, 8.0, 3, passed=False)
        | {"kind": "log", "simulated": True, "reason": "It hit a pipe"},
        flight("d", None, None, 4, passed=None) | {"kind": "blackbox"},
    ]
    all_of_them = {"only": "", "within": "", "find": "", "by": "score", "turned": False}
    asked = [
        all_of_them,
        all_of_them | {"turned": True},
        all_of_them | {"by": "time"},
        all_of_them | {"by": "date"},
        all_of_them | {"only": "end=pipe"},
        all_of_them | {"only": "track=two"},
        all_of_them | {"only": "track=two~track=one"},
        all_of_them | {"find": "TWO"},
        all_of_them | {"only": "flown=real"},
        all_of_them | {"only": "flown=sim"},
        all_of_them | {"only": "flown=sim~track=two"},
        all_of_them | {"within": "score=50:"},
        all_of_them | {"within": "score=50:~laps=:8.5"},
    ]
    told = work_out(told=a_run(), times=[], points=[], pose=LOOKING, list=flights, asked=asked)
    # What has no score or time comes last, however the list is turned.
    listed = ["".join(keys) for keys in told["listed"]]
    assert listed[:4] == ["bacd", "cabd", "cbad", "dcba"]
    # Of one kind any will do, but every kind that is asked for has to be met, and what has no
    # score or time keeps no limit of it.
    assert listed[4:] == ["c", "b", "bacd", "b", "bd", "ac", "", "ba", "b"]


@needs_node
def test_a_track_that_is_ticked_is_shown_alone_and_the_next_one_with_it(tmp_path):
    asks = """
const {chosen, toggled} = await import("file://" + process.argv[2] + "/sieve.js");
let only = "flown=sim";
console.log(JSON.stringify(process.argv.slice(3).map(track => {
  only = toggled(only, "track", track);
  return chosen(only).map(([kind, word]) => `${kind} ${word}`);
})));
"""
    pressed = ["two", "a = b", "two", "a = b"]
    # What is ticked of another kind stays, and a name may have the signs that hold it together.
    expected = [["track two"], ["track two", "track a = b"], ["track a = b"], []]
    assert answer(tmp_path, asks, *pressed) == [["flown sim", *some] for some in expected]


@needs_node
def test_the_tracks_stand_by_season_and_are_found_among_all_of_them(tmp_path):
    asks = """
const {groups, marked, seasonOf} = await import("file://" + process.argv[2] + "/tracks.js");
const of = (season, number) => ({id: `${season}-${number}`, maker: "RaceGOW", season, number,
  title: `RaceGOW ${season}, Track ${number}`});
const own = title => ({id: title, title, maker: "own", season: null, number: null});
const all = [of(6, 2), own("Orbit"), of(5, 1), {id: "x", title: "No <track>"}, of(6, 1),
  own("Box")];
const names = some => some.map(t => t.id);
console.log(JSON.stringify({
  groups: groups(all).map(([id, name, some]) => [id, name, names(some)]),
  seasons: ["5-1", "Box", "x", "gone"].map(id => seasonOf(all, id)),
  marked: [["5"], ["mine"], ["gone"], ["6", "track 1"], ["6", "MINE"], ["6", " "], ["6", "zz"]]
    .map(([season, find]) => names(marked(all, {season, find}))),
  none: marked([], {season: "6"}),
}));
"""
    told = answer(tmp_path, asks)
    newest = ["6-1", "6-2"]
    assert told["groups"] == [
        ["6", "Season 6", newest],
        ["5", "Season 5", ["5-1"]],
        ["mine", "Mine", ["Orbit", "Box"]],
        ["others", "Others", ["x"]],
    ]
    assert told["seasons"] == ["5", "mine", "others", ""]
    # While something is typed it is looked for in every season.
    assert told["marked"] == [
        *(["5-1"], ["Orbit", "Box"], newest),
        *(["6-1", "5-1"], ["Orbit", "Box"], newest, []),
    ]
    assert told["none"] == []


@needs_node
def test_each_track_has_a_best_flight_and_a_newest_one(tmp_path):
    asks = """
const {standing} = await import("file://" + process.argv[2] + "/order.js");
const {best, newest} = standing(JSON.parse(process.argv[3]));
console.log(JSON.stringify([[...best], [...newest]]));
"""

    def flight(key, track, points, at):
        return {"key": key, "track": track, "at": at, "points": points, "most": 100 * (points > 0)}

    flights = [
        flight("a", "one", 90, 1),
        flight("b", "one", 90, 2),  # as good as the one before, and later
        flight("c", "one", 20, 3),
        flight("d", "two", 70, 5),  # both
        flight("e", "two", 60, 4),
        flight("f", "three", 0, 6),  # nothing to score, so only the newest
    ]
    assert answer(tmp_path, asks, json.dumps(flights)) == [["b", "d"], ["c", "d", "f"]]
    assert answer(tmp_path, asks, "[]") == [[], []]


@needs_node
def test_every_track_has_a_drawing_of_its_own(tmp_path, ask):
    asks = """
import {readFileSync} from "node:fs";
const {lines, drawings, drawing, poster} =
  await import("file://" + process.argv[2] + "/drawings.js");
const tracks = JSON.parse(readFileSync(process.argv[3], "utf8"));
console.log(JSON.stringify({
  drawn: drawings(tracks), used: Object.keys(tracks).map(drawing),
  lines: Object.values(tracks).map(lines), posters: Object.values(tracks).map(poster),
}));
"""
    tracks = ask("/flights/tracks")[2]
    (tmp_path / "tracks.json").write_bytes(tracks)
    told = answer(tmp_path, asks, str(tmp_path / "tracks.json"))
    assert faults(told["drawn"]) == []
    symbols = re.findall(r'<symbol id="([^"]+)".*?</symbol>', told["drawn"])
    assert symbols == [re.findall(r'href="#([^"]+)"', used)[0] for used in told["used"]]
    pictures = re.findall(r"<path.*?(?=</symbol>)", told["drawn"])
    assert len(set(pictures)) == len(json.loads(tracks)) == len(symbols) == len(set(symbols))
    # The way that is flown tells apart those that stand on the same pipes.
    assert told["drawn"].count("--way") == len(symbols)
    for drawn in told["lines"]:
        places = [float(x) for x in re.findall(r"-?[\d.]+", "".join(drawn.values()))]
        assert (min(places) >= 0, max(places) <= 37) == (True, True)
    assert len(set(told["posters"])) == len(symbols)
    for drawn in told["posters"]:
        assert faults(drawn) == []
        wide, high = map(float, re.findall(r'viewBox="0 0 (\d+) (\d+)"', drawn)[0])
        assert wide <= 220 and high <= 160
        drew = " ".join(re.findall(r' d="([^"]+)"', drawn))
        for x, y in re.findall(r"(-?[\d.]+) (-?[\d.]+)", drew):
            assert 0 < float(x) < wide and 0 < float(y) < high


@needs_node
def test_a_step_that_is_held_runs_on_ever_quicker_and_leaves_none_out(work_out):
    told = work_out(told=a_run(), times=[0, 0.05, 1, 2.5], points=[], pose=LOOKING)
    assert all(at_once == one_by_one for both in told["further"] for at_once, one_by_one in both)
    assert told["fine"] == pytest.approx([0.507, 0.493, 0])
    for slow, quicker, full, later in told["paces"]:
        assert 0 < slow < quicker < full == later


def test_the_page_has_every_part_that_its_code_asks_for():
    page = (PAGE / "flights.html").read_text(encoding="utf-8")
    code = (PAGE / "flights.js").read_text(encoding="utf-8")
    ids = set(re.findall(r'id="([\w-]+)"', page + code))
    asked = set(re.findall(r'(?:\$|say|fill|stick)\("([\w-]+)"', code))
    assert len(asked) > 30
    assert asked <= ids
    assert '<meta name="darkreader-lock">' in page
    assert asked >= {"found", "power", "thinks"}  # what a flight can't be debugged without


def test_the_style_has_rules_only_for_what_the_site_has():
    sheets = "".join(sheet.read_text("utf-8") for sheet in PAGE.glob("*.css"))
    sheet = re.sub(r"/\*.*?\*/", "", sheets, flags=re.DOTALL)
    heads = [head for head in re.findall(r"([^{}]+)\{", sheet) if not head.strip().startswith("@")]
    classes = {name for head in heads for name in re.findall(r"\.([a-z][\w-]*)", head)}
    files = [*PAGE.glob("*.html"), *PAGE.glob("*.js")]
    used = set(re.findall(r"[\w-]+", "".join(file.read_text("utf-8") for file in files)))
    # Behind these stands the name of a column of the runs, of a menu of Fly, and how many rows.
    made = ("c-", "of-", "rows-")
    assert {name for name in classes - used if not name.startswith(made)} == set()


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
                    rate=[0.0, 0.0, 1.0],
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
    (listed,) = json.loads(ask("/flights/list")[2])
    assert (listed["kind"], listed["source"], listed["ended"]) == ("log", "Real", "landed")
    told = json.loads(ask(f"/flights/run?run={listed['key']}")[2])
    rows = told["rows"]
    # What it believed in a frame was so 40 ms before, and its sticks are those of that moment.
    assert rows["position"][20][0] == pytest.approx(0.24)
    assert rows["sticks"][20][3] == pytest.approx(0.2)
    assert len(rows["motors"]) == len(rows["asked"]) == len(rows["position"])
    assert rows["turned"][20] == pytest.approx([0, 0, 57.3])
    assert told["crossings"] == [pytest.approx(0.46)]
    assert rows["gate"][45:47] == [0, 1]
    assert "was" not in rows  # nobody knows where a real drone was
    picture = told["pictures"][rows["picture"][20]]
    assert (picture["at"], picture["came"], picture["fitted"]) == (15, 19, 1)
    assert picture["marks"] == [[100.0, 90.0, 0]]
    assert told["sheets"] is None
    assert told["hall"] is None  # and nobody wrote down where it was
    assert told["events"] == [[1.0, "landed"]]


def test_the_way_of_a_flight_is_told_in_few_points(ask, log, keep):
    log()
    keep("one", a_run())
    runs = {run["kind"]: run["key"] for run in json.loads(ask("/flights/list")[2])}
    status, headers, body = ask(f"/flights/way?run={runs['log']}")
    told = json.loads(body)
    assert (status, headers["Cache-Control"]) == (200, "private, max-age=86400")
    # Every 50 ms, from where it began to where it ended.
    assert told["way"][:2] == [[0.04, 0, -1], [0.09, 0, -1]]
    assert told["way"][-1] == [0.99, 0, -1]
    assert told["speeds"] == [1.0] * len(told["way"])
    assert (told["seconds"], told["passed"], told["laps"]) == (0.99, 1, [])
    kept = json.loads(ask(f"/flights/way?run={runs['run']}")[2])
    assert (kept["laps"], kept["crossings"]) == ([1.0, 0.5], [0.1, 1.1, 1.6])
    assert ask("/flights/way?run=0")[0] == ask("/flights/way")[0] == 404


def test_the_way_of_a_long_flight_has_no_more_points_and_loses_no_peak():
    many = 60_000
    fast = [[9.0 if i == 777 else 1.0, 0, 0] for i in range(many)]
    rows = {"position": [[i, 0, 0] for i in range(many)], "velocity": fast}
    told = way({"rows": rows, "dt": 0.01, "crossings": [], "laps": []})
    assert len(told["way"]) == len(told["speeds"]) <= MOST + 1
    assert max(told["speeds"]) == 9.0
    assert told["way"][-1] == [many - 1, 0, 0]


def test_logs_that_the_page_cannot_play_are_left_out(ask, log, left):
    log("gates", circuit=None)
    (left.folder.parent / "logs" / "half.jsonl").write_text('{"kind": "sta', encoding="utf-8")
    assert json.loads(ask("/flights/list")[2]) == []


@needs_ffmpeg
def test_the_video_of_a_flight_is_made_ready_only_for_this_machine_and_in_step(ask, log):
    path = log()
    raw = ("-f", "rawvideo", "-pix_fmt", "rgb24", "-s", f"{WIDTH}x{HEIGHT}", "-r", "50")
    subprocess.run(
        ["ffmpeg", "-loglevel", "error", *raw, "-i", "-", str(path.with_suffix(".mkv"))],
        input=shades(50).tobytes(),
        check=True,
    )
    with path.open("a", encoding="utf-8") as more:
        for i in range(50):
            more.write(json.dumps({"kind": "film", "number": i, "taken": i / 50}) + "\n")
    (listed,) = json.loads(ask("/flights/list")[2])
    run, sheet = f"/flights/run?run={listed['key']}", f"/flights/sheet?run={listed['key']}&n=0"
    away = {"X-Forwarded-For": "somewhere"}
    assert json.loads(ask(run, **away)[2])["sheets"] is None
    assert ask(sheet, **away)[0] == 404
    told = json.loads(ask(run)[2])
    assert told["sheets"]["count"] == 50
    status, _, body = ask(sheet)
    assert status == 200
    # Each picture that the network got is the one of the video that was taken last by then.
    # Before the video's first picture there is none.
    taken = [i / 100 - 0.04 for i in range(1, 100, 2)][:EACH]
    then = [20 + 4 * int(t * 50 + 1e-3) if t >= 0 else 0 for t in taken]
    assert greys(body) == pytest.approx(then, abs=4)
    assert ask(sheet, **away)[2] == body  # once it is there, everybody may look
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
    first, second = json.loads(ask("/flights/list")[2])
    assert (first["kind"], first["number"], second["number"]) == ("blackbox", 1, 2)
    told = json.loads(ask(f"/flights/run?run={second['key']}")[2])
    assert (told["number"], told["damaged"], told["seconds"]) == (2, 0, 2.0)
    assert (
        len(told["rows"]["sim_rate"]) == len(told["rows"]["rate"]) == len(told["rows"]["position"])
    )
    assert [file.name for file in logs.iterdir()] == ["LOG00001.BFL"]


def test_a_blackbox_file_with_nothing_in_it_can_be_listed_but_not_played(ask, left):
    logs = left.folder.parent / "logs"
    logs.mkdir()
    (logs / "LOG00002.BBL").write_bytes(headers())
    (listed,) = json.loads(ask("/flights/list")[2])
    assert ask(f"/flights/run?run={listed['key']}")[0] == 404


@pytest.fixture
def send(board):
    """Sends a log to a dashboard as its page does."""
    server = Server(0, board)
    answering = threading.Thread(target=server.serve_forever, daemon=True)
    answering.start()

    def sent(name: str, data: bytes, **headers: str):
        connection = http.client.HTTPConnection("127.0.0.1", server.server_port, timeout=60)
        try:
            connection.request("POST", f"/flights/open?name={quote(name)}", data, headers)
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
    box = json.loads(ask(f"/flights/run?run={json.loads(body)['key']}")[2])
    assert (box["kind"], box["number"], box["file"]) == ("blackbox", 2, "my flight.bbl")
    again = json.loads(send("again.jsonl", ours)[1])["key"]
    assert json.loads(ask(f"/flights/run?run={again}")[2])["kind"] == "log"
    assert sorted(left.folder.parent.rglob("*")) == before


def test_what_is_no_log_is_told_and_not_kept(send, ask):
    assert "neither" in json.loads(send("photo.jpg", b"\xff\xd8 nothing of ours")[1])["why"]
    assert "no flight" in json.loads(send("LOG1.BBL", headers())[1])["why"]
    assert "MB" in json.loads(send("empty.bbl", b"")[1])["why"]
    assert json.loads(ask("/flights/list")[2]) == []


def test_only_a_page_on_this_machine_opens_logs(send):
    assert send("one.bbl", headers(), **{"X-Forwarded-For": "somewhere"})[0] == 403
    assert send("one.bbl", headers(), Origin="http://elsewhere.example")[0] == 403


def test_the_way_back_through_gate_1_is_no_lap(left):
    """Two laps of two gates were planned, and it comes through gate 1 once more after them."""
    path = left.folder.parent / "logs" / "back.jsonl"
    about = {"source": "stand-in", "circuit": "track1", "policy": "swift", "stick_dt": 0.01}
    told = {"wait": 0, "expected": 5.5}
    with FlightLog(path, filter=told, laps=2, **about) as log:
        log.map(0.0, [[0.5, 0.0, -1.0, 0.0], [1.0, 0.0, -1.0, 0.0]])
        for i in range(400):
            passed = min(i // 50, 7)  # gate 1 at 0.5, 1.5, 2.5 and 3.5 s
            log.frame(
                i / 100,
                "race" if i < 260 else "flying back",
                passed,
                position=[i / 100, 0.0, -1.0],
                velocity=[1.0, 0.0, 0.0],
                attitude=[1.0, 0.0, 0.0, 0.0],
                rate=[0.0, 0.0, 0.0],
                sticks=[0.0, 0.0, 0.0, 0.5],
                charge=0.9,
                volts=4.0,
                doubt=0.02,
                next_gate=passed % 2,
            )
        log.event(4.0, "landed")
    flown = logged_run.told(path)
    assert flown["crossings"] == [0.5, 1.5, 2.5]
    assert flown["laps"] == [1.0, 1.0]
    assert logged_run.summary(path)["laps"] == 2
    assert _laps(read(path)) == [1.0, 1.0]
