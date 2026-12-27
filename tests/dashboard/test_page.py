"""Every screen, drawn by the page's own code from what a dashboard answers."""

import json
import os
import re
import time
from collections.abc import Callable, Sequence
from dataclasses import replace
from pathlib import Path
from typing import Any

import numpy as np
import pytest

from air65.clusters.record import FINISHED, RUNNING, WAITING
from air65.clusters.site import Site
from air65.dashboard import shown
from air65.dashboard.dashboard import FRESH_S, PAGE, Dashboard
from air65.dashboard.gauges import WHY
from air65.dashboard.machine import Card, Machine, Seen, Training
from air65.dashboard.past import Went
from air65.dashboard.pilots import VERDICTS, records, standard_pilot
from air65.dashboard.publish import gathered
from air65.dashboard.runs import STATES
from air65.dashboard.words import clean
from air65.pilots.real import Conditions
from air65.training.train_circuit import Lesson
from air65.trials.details import Details
from drawn import BROWSER, NODE, answer, faults, measured, read
from shared import there

pytestmark = pytest.mark.skipif(NODE is None, reason="needs Node, to run the page's code")

TABS = ("now", "runs", "pilots", "compare")
RADIO = Conditions(video_frames=(4, 8), stick_frames=(1, 3))
LESSON = Lesson(("track1", "track2"), made_up=500, updates=100, conditions=RADIO, by_camera=True)
TRACK1 = "RaceGOW 6, Track 1"
LAPTOP = Site("Laptop", "somewhere", "/scratch/air65", {"time": "04:00:00"})
# Asks the page's own code for the screen of each of some models, as main.js holds them.
DRAWS = """
import {readFileSync} from "node:fs";
import {pathToFileURL} from "node:url";

const [page, given] = process.argv.slice(2);
const {screen} = await import(pathToFileURL(`${page}/screen.js`).href);
const models = Object.entries(JSON.parse(readFileSync(given, "utf8")));
const screens = models.map(([name, model]) => [name, screen(model)]);
console.log(JSON.stringify(Object.fromEntries(screens)));
"""
PATCHES = Path(__file__).with_name("patches.mjs")  # asks it to change one screen into another
# What an element of a screen can be marked with for main.js, which acts on a click or a choice,
# and measures the room that a drawing has.
MARKS = {"tab", "watch", "pick", "make", "fit", "settings", "copy"}
MARKS |= {"measure", "beside", "view"}  # of the numbers of a run and their chart
MARKS |= {"across", "slot", "drop"}  # of the runs that are held against each other
MARKS |= {"sort", "tick"}  # of the list of runs
MARKS |= {"more", "read"}  # of a number that has details, and of curves that are read
MARKS |= {"seek", "computer"}  # of what a narrow window has no room for in its menu
CHOICE = r'<option value="([\w ]*)"( selected)?>([^<]+)</option>'  # of a drop-down
# And with what patch.js knows a part again that has no other name of its own.
KNOWN = {"keep", "row", "than"}
# Asks the menu where its links lead: with what a browser keeps, and with one that keeps nothing.
LEADS = """
import {pathToFileURL} from "node:url";

const [page] = process.argv.slice(2);
const {PARTS, leads, parts} = await import(pathToFileURL(`${page}/parts.js`).href);
const {TABS} = await import(pathToFileURL(`${page}/parts.js`).href);
const refuse = () => { throw new Error("this browser keeps nothing"); };
const held = new Map();
const keeping = {
  getItem: name => held.get(name) ?? null,
  setItem: (name, at) => held.set(name, at),
};
console.log(JSON.stringify({
  menus: PARTS.map(([id]) => parts(id)),
  tabs: TABS.map(([id]) => [id, parts("training", {tab: id})]),
  led: [
    leads("training", "flights", "/#tab=runs&run=q", keeping),
    leads("flights", "training", "/flights#run=r", keeping),
    leads("training", "flights", "/#", keeping),
    leads("flights", "fly", "/flights#", keeping),
  ],
  refused: leads("training", "fly", "/#", {getItem: refuse, setItem: refuse}),
}));
"""

# Asks the menu what it says when these are told to it, and what it then looks like.
TELLS = """
import {readFileSync} from "node:fs";
import {pathToFileURL} from "node:url";

const [page, given] = process.argv.slice(2);
const {parts, tells} = await import(pathToFileURL(`${page}/parts.js`).href);
const drawn = ({on, shut, keys, ...heard}) => {
  const told = tells(heard);
  return [told, parts(on, {told, shut, keys, state: heard.state})];
};
const asked = Object.entries(JSON.parse(readFileSync(given, "utf8")));
console.log(JSON.stringify(Object.fromEntries(asked.map(([name, told]) => [name, drawn(told)]))));
"""

# Asks for what each of some runs was told, all of it and what was tried with it.
TOLD = """
import {readFileSync} from "node:fs";
import {pathToFileURL} from "node:url";

const [page, given] = process.argv.slice(2);
const {settings} = await import(pathToFileURL(`${page}/now.js`).href);
const runs = JSON.parse(readFileSync(given, "utf8"));
console.log(JSON.stringify(runs.map(run => [settings(run, ""), settings(run, "tried")])));
"""

# Asks for the line of the computer's numbers in the menu, and for all of them, of some states.
COMPUTER = """
import {readFileSync} from "node:fs";
import {pathToFileURL} from "node:url";

const [page, given] = process.argv.slice(2);
globalThis.document = {addEventListener() {}};
const {computer, numbers} = await import(pathToFileURL(`${page}/computer.js`).href);
const states = JSON.parse(readFileSync(given, "utf8"));
console.log(JSON.stringify(states.map(state => [computer(state), numbers(state)])));
"""

# Asks it for charts of dots, narrow and wide, each with a line to beat somewhere in it.
BEATS = """
import {pathToFileURL} from "node:url";

const [page] = process.argv.slice(2);
const {scatter} = await import(pathToFileURL(`${page}/draw.js`).href);
const dots = [{x: 8, y: 50}, {x: 16, y: 100}], drawn = [];
for (const w of [318, 348, 570, 900]) {
  for (let x = 8; x <= 16; x += 0.25) {
    const lines = [{x, says: "Best human 12.47"}];
    drawn.push([w, scatter({w, h: 300, dots, lines, xName: "", yName: ""})]);
  }
}
console.log(JSON.stringify(drawn));
"""

# Asks it for charts of curves of some shapes. The watched one ends on its way or with the others,
# which go on beside it, and two places say something. Each is drawn with room and with little.
AMONG = """
import {pathToFileURL} from "node:url";

const [page] = process.argv.slice(2);
const {chart} = await import(pathToFileURL(`${page}/draw.js`).href);
const every = Array.from({length: 101}, (_, i) => i), drawn = [];
const shapes = [() => 0, x => x / 50, x => 2 - x / 50, x => 1 + Math.sin(x / 8)];
const marks = [{x: 40, says: "It costs more from here"}, {x: 50, says: "Steps shrink from here"}];
for (const [w, h] of [[786, 348], [600, 240]]) {
  for (const shape of shapes) {
    for (const end of [10, 30, 50, 70, 90, 100]) {
      const curve = (name, xs, off) => ({name, xs, ys: xs.map(x => shape(x) + off)});
      const others = [0, 0.1, -1.5].map((off, i) => curve(`q${i}`, every, off));
      const lines = [curve("own", every.slice(0, end + 1), 0), ...others];
      drawn.push([w, chart({w, h, lines, xMax: 100, marks})]);
    }
  }
}
console.log(JSON.stringify(drawn));
"""

# Asks it for charts of a crowd of dots, of which some have names and one of those a ring.
CROWDS = """
import {pathToFileURL} from "node:url";

const [page] = process.argv.slice(2);
const {scatter} = await import(pathToFileURL(`${page}/draw.js`).href);
const drawn = [];
let seed = 1;
const some = (from, to) => from + (to - from) * ((seed = seed * 48271 % 2147483647) / 2147483647);
for (const w of [348, 570, 700]) {
  for (let crowd = 0; crowd < 20; crowd++) {
    const dots = Array.from({length: 30}, (_, i) => ({
      x: some(9, 12), y: some(60, 95), ring: i === 0, name: i < 4 ? `pilot${i}` : "",
    }));
    const lines = [{x: 9.5, says: "Somebody 9.50"}, {x: 10.67, says: "Best human 10.67"}];
    drawn.push(scatter({w, h: 350, dots, lines, xName: "", yName: ""}));
  }
}
console.log(JSON.stringify(drawn));
"""

# Asks it for how the clock over the runs goes on, and for how it shows a time.
CLOCK = """
import {pathToFileURL} from "node:url";

const [page] = process.argv.slice(2);
const {reads, faces} = await import(pathToFileURL(`${page}/airtime.js`).href);
const told = {s: 1000, a_second: 100}, year = 365.25 * 86400;
console.log(JSON.stringify({
  goes: [0, 1500, 60000].map(since => reads(told, since)),
  showed: [900, 1100, 90000].map(showed => reads(told, 0, showed)),
  over: reads({s: 1000, a_second: 0}, 5000, 1100),
  faces: [86400 + 5, year, 24 * year + 102 * 86400 + 7 * 3600 + 41 * 60 + 59].map(faces),
}));
"""


def model(
    board, now: float, tab: str, watch: str = "", here: bool = True, **more: Any
) -> dict[str, Any]:
    """What main.js holds when it draws a screen: the state, what was chosen, and the answers
    that the screen needs, each as it reaches the page. With `here` false it is the page of
    another device than the dashboard's own."""
    picks: dict[str, Any] = {"tab": tab, "watch": watch, "across": "update", "compare": []}
    picks |= dict.fromkeys(("measure", "beside", "view", "track", "show", "at", "find", "sort"), "")
    held = {"tab": tab, "state": board.state(now, here), "watch": watch, "picks": picks}
    held |= {"sizes": {}} | dict.fromkeys(("run", "pilots", "compare")) | more
    return json.loads(json.dumps(clean(held), allow_nan=False))


def flew(left, on_track1: int, on_track2: int) -> list[str]:
    """The lines of a pilot's tests, on both tracks and on made-up ones."""
    return [
        left.test("track1", on_track1, run_s=9.26),
        left.test("track2", on_track2, run_s=10.62),
        left.test("unseen", 610),
    ]


@pytest.fixture
def draw(tmp_path) -> Callable[[dict[str, dict[str, Any]]], dict[str, str]]:
    """Draws screens with the page's own code: of models by any names, the screens by those
    names."""

    def draw(models: dict[str, dict[str, Any]]) -> dict[str, str]:
        given = tmp_path / "models.json"
        given.write_text(json.dumps(models), encoding="utf-8")
        return answer(tmp_path, DRAWS, str(given))

    return draw


@pytest.fixture
def evening(board, left, stand_in, until) -> float:
    """Leaves an evening's trainings, in every state a run can be in, with flights of their
    pilots in every state a flight can be in. Two of them kept a journal: sure10, which is over,
    and wild, which is learning. The time it is."""
    sure0 = left.run("sure0", LESSON, then=flew(left, 863, 874))
    left.run("sure3", replace(LESSON, unsure=-3.0), then=flew(left, 866, 878))
    sure10 = left.run("sure10", replace(LESSON, unsure=-10.0), then=flew(left, 872, 853), noted={})
    left.run("faster", replace(LESSON, carry_on=sure0, updates=50), then=flew(left, 840, 830))
    left.run("early", replace(LESSON, entropy=0.02), upto=20)
    left.log("old", [left.line(5), left.line(10)])  # and nothing saved beside it
    error = ['  File "ppo.py", line 287, in learn', "torch.OutOfMemoryError: CUDA out of memory."]
    left.log("broke", [left.line(5), left.line(10), "Traceback (most recent call last):", *error])
    left.saved("broke", LESSON, updates=10)
    left.log("checks", ["by hand: " + left.test("track2", 700)])  # tests that ended no training
    left.standard_pilot(sure10)

    left.run("wild", replace(LESSON, hard=True), upto=60, noted={})
    left.run("flat", replace(LESSON, carry_on=sure0, updates=2000), upto=700)
    left.run("through", replace(LESSON, standing=0.5))  # all its updates, and no test yet
    left.run("silent", replace(LESSON, discount=0.99), upto=40)
    left.log("fresh", [])
    then = time.time()
    os.utime(left.folder / "silent.log", (then - 400.0, then - 400.0))
    running = ("wild", "flat", "through", "silent", "fresh")
    board.machine.seen = Seen(
        trainings=[
            Training(pid, then - 900.0, left.folder / f"{name}.log", left.folder / f"{name}.pt")
            for pid, name in enumerate(running, start=1)
        ]
    )

    def flown(name: str, circuit: str, state: str) -> None:
        pilot = left.folder / f"{name}.pt"
        assert board.make(name, circuit, then)
        until(lambda: board.jobs.state(pilot, circuit)["state"] == state, f"it to be {state}")

    flown("sure10", "track1", "made")
    stand_in.will("crash")
    flown("sure0", "track2", "failed")
    stand_in.will("wait")
    flown("sure3", "track1", "making")
    flown("sure3", "track2", "waiting")
    until(lambda: board.jobs.making().share == 0.25, "its first word")
    return time.time()


@pytest.fixture
def machines(left, evening) -> float:
    """Leaves beside that evening's what was fetched of two other machines: a cluster, and a
    laptop that has not been heard from for long. The time at which the runs are read again."""
    cluster = left.within("machines/cluster")
    cluster.run("far0", replace(LESSON, seed=1), upto=60)
    cluster.run("far1", replace(LESSON, seed=2), then=flew(left, 880, 860))
    (cluster.folder / "far0.card").write_text("97, 14000, 40960, 61, 250.3, A Card\n")
    cluster.fetched({"far0": RUNNING, "far1": FINISHED, "far2": (WAITING, "no card is free")})
    laptop = left.within("machines/laptop")
    laptop.run("lost", replace(LESSON, seed=3), upto=60)
    laptop.fetched({"lost": RUNNING}, LAPTOP, ago_s=3000.0)
    return evening + FRESH_S


@pytest.fixture
def screens(board, machines, draw) -> dict[str, str]:
    """Every screen of that evening: Now of each run by "now NAME", with its curves in place of
    its tests by "curves NAME", and Pilots, Compare and all the runs."""
    now = machines
    state = board.state(now)
    assert {run["state"] for run in state["runs"]} == STATES.keys()
    models = {
        "pilots": model(board, now, "pilots", state["lead"], pilots=board.pilots(now)),
        "compare": model(board, now, "compare", state["lead"], compare=board.compare([], now)),
        "runs": model(board, now, "runs", state["lead"]),
    }
    three = board.compare(["sure10", "sure0", "faster"], now)
    models["compare three"] = model(board, now, "compare", state["lead"], compare=three)
    for key in (run["key"] for run in state["runs"]):
        detail = board.run(key, now)
        models[f"now {key}"] = model(board, now, "now", key, run=detail)
        models[f"curves {key}"] = json.loads(json.dumps(models[f"now {key}"]))
        models[f"curves {key}"]["picks"]["view"] = "curves"
    return draw(models)


def test_no_screen_of_any_run_has_a_slip_in_it(screens):
    assert len(screens) == 4 + 2 * 16
    assert {name: faults(screen) for name, screen in screens.items() if faults(screen)} == {}
    for name, screen in screens.items():
        assert screen.startswith('<div class="top"><h1>Training</h1>'), name


def test_the_page_listens_for_every_mark_that_a_screen_carries(screens):
    marks = set().union(*(read(screen).marks for screen in screens.values()))
    assert marks == MARKS | KNOWN
    listens = "".join(
        (PAGE / f"{name}.js").read_text("utf-8")
        for name in ("main", "details", "reading", "heading", "computer")
    )
    # By its own name, or in main.js as one of what a press does or a change is of.
    ways = r"data-{0}\b|dataset\.{0}\b|^  {0}: .*=>|\b{0}\b[^}}\n]*}} = el\.dataset"
    for mark in sorted(MARKS):
        assert re.search(ways.format(mark), listens, re.MULTILINE), mark


def test_the_menu_leads_to_every_part_of_the_site_and_back_to_where_it_was_left(tmp_path):
    asked = answer(tmp_path, LEADS)
    links = r'<a class="it part( on)?" href="([^"]+)" data-part="(\w+)"[^>]*><svg.*?</svg>(\w+)'
    for i, menu in enumerate(asked["menus"]):
        found = re.findall(links, menu)
        assert [name for *_, name in found] == ["Training", "Flights", "Fly"]
        assert [bool(on) for on, *_ in found] == [j == i for j in range(3)]
        assert menu.count('aria-current="page"') == 1
        assert re.findall(r'data-tab="(\w+)"', menu) == list(TABS)  # which any page leads to
    # Of the screens of Training the open one is marked.
    assert tuple(name for name, _ in asked["tabs"]) == TABS
    for name, menu in asked["tabs"]:
        assert faults(menu) == [], name
        open_one = r'<a class="it tab on" href="/#tab=(\w+)" data-tab="\1" aria-current="page">'
        assert re.findall(open_one, menu) == [name]
    # A part that was never open is entered at its own address, and any other where it was left.
    assert asked["led"] == [None, "/#tab=runs&run=q", "/flights#run=r", None]
    assert asked["refused"] is None


def test_each_block_of_the_menu_says_what_goes_on_in_its_part(board, left, tmp_path):
    left.run("p", LESSON, upto=20)
    state = json.loads(json.dumps(clean(board.state(left.look()[1])), allow_nan=False))
    (run,) = state["runs"]
    goes = {"runs": [run | {"alive": True, "state": "learning", "share": 0.209, "left": "9 min"}]}
    flight = {"pilot": "<swift>", "track": TRACK1, "best_s": 8.094}
    slow = {"pilot": "none, a slow", "track": TRACK1, "best_s": None}
    air = {"state": "slow lap", "motors": True, "volts": 4.3, "why": "Flying slowly. Gate 5 next."}
    keys = '<button data-order="stop">Stop</button>'
    asked: dict[str, dict[str, Any]] = {
        "first": {"on": "training"},
        "learns": {"on": "fly", "state": state | goes | {"latest": flight}},
        "practised": {"on": "fly", "state": state | {"latest": slow}},
        "nothing": {"on": "flights", "state": state | {"runs": [], "latest": None}},
        "air": {"on": "training", "state": state, "station": air, "shut": True, "keys": keys},
        "silent": {"on": "training", "state": state, "station": air, "gone": True, "keys": keys},
        "down": {"on": "fly", "state": state, "station": air | {"motors": False}},
    }
    given = tmp_path / "told.json"
    given.write_text(json.dumps(asked), encoding="utf-8")
    drawn = answer(tmp_path, TELLS, str(given))
    assert {name: faults(menu) for name, (_, menu) in drawn.items() if faults(menu)} == {}
    says = {
        name: {part: (told.get("big"), told.get("small")) for part, told in blocks.items()}
        for name, (blocks, _) in drawn.items()
    }
    assert set(says["first"].values()) == {(None, None)}
    assert says["learns"]["training"] == ("20 %", "p, 9 min left")
    assert says["air"]["training"] == ("Idle", "Last: p")
    assert says["learns"]["flights"] == ("8.09 s", f"Latest: <swift>, {TRACK1}")
    assert says["practised"]["flights"] == ("", f"Latest: slow lap, {TRACK1}")
    assert "Latest: &lt;swift&gt;" in drawn["learns"][1]
    assert says["learns"]["fly"] == ("No drone", "")
    assert says["nothing"]["training"] == ("None yet", "No trainings found")
    assert says["nothing"]["flights"] == ("None yet", "No flights found")
    assert says["air"]["fly"] == ("Slow lap", "Gate 5 next, 4.30 V")
    assert says["silent"]["fly"] == ("No answer", "Its flight ends by itself")
    assert says["down"]["fly"] == ("Slow lap", "Motors off, 4.30 V")
    # The stop is there whenever it is asked for, and Flights says that it waits for the landing.
    for name in ("air", "silent"):
        assert drawn[name][1].count(keys) == 1, name
    assert '<b class="warn">Slow lap</b><span class="q">4.30 V</span>' in drawn["air"][1]
    assert "after landing" in drawn["air"][1]
    assert "after landing" not in drawn["down"][1]


def test_a_number_of_the_machine_has_all_there_is_to_say_of_it_under_it(board, left, tmp_path):
    left.run("p", LESSON, upto=20)
    now = left.look()[1]
    card = Card("GeForce", busy=0.9, used_mb=7000, total_mb=8000, heat_c=61.0, watts=None)
    busy = Went([0.9, 0.9, 0.9, 0.9, 0.9], now - 240, 1.0, now, now - 240)
    heat = Went([50.0, 61.0, None, 60.0, 61.0], now - 240, 61.0, now, now - 240)
    seen = Seen(at=now, card=card, memory_gb=(20.0, 48.0), disk_gb=(800.0, 1000.0))
    board.machine.seen = replace(seen, went={"Card": busy, "Card heat": heat})
    told = json.loads(json.dumps(clean(board.state(now)), allow_nan=False))
    older = json.loads(json.dumps(told))  # what a program said that had no more to say
    for chip in older["chips"]:
        del chip["more"]
    given = tmp_path / "states.json"
    given.write_text(json.dumps([told, older, told | {"chips": []}]), encoding="utf-8")
    (line, all_of_it), (_, bare), (none, _) = answer(tmp_path, COMPUTER, str(given))
    for drawn in (line, all_of_it, bare):
        assert faults(drawn) == []
    # In the menu stands how busy the card is and how warm, and a mark where something is wrong.
    assert '<span class="hot">90 %</span> <span class="">61 °C</span>' in line
    assert 'title="Card memory: 88 % full"' in line
    assert none == ""  # as on a site on the internet
    # Behind it is each number, of which a press shows more, and the yellow one says why it is.
    looks = {"Card": "", "Card memory": "warn", "Card heat": "", "Memory": "", "Disk": ""}
    named = (
        r'<details class="gauge" data-gauge="([\w ]+)"><summary><span>\1</span><b class="(\w*)">'
    )
    assert dict(re.findall(named, all_of_it)) == dict(re.findall(named, bare)) == looks
    panels = all_of_it.split("<details")[1:]
    assert [WHY["Card memory", "y"] in panel for panel in panels] == [False, True] + [False] * 3
    assert "<span>Graphics card</span><b>GeForce</b>" in panels[0]
    # The curve of the heat has a gap where nothing was known of it.
    curve = there(re.search(r'<path d="([^"]+)" fill="none" stroke="var\(--yellow\)"', all_of_it))
    assert [part.count(" ") for part in curve[1].split("M")] == [0, 2, 2]
    assert "Last hour" not in bare


def test_another_device_is_shown_every_flight_and_offered_none(board, evening, draw):
    now = evening
    models = {}
    for here in (True, False):
        for key, track in (("sure0", "track1"), ("sure0", "track2"), ("sure3", "track1")):
            told = model(board, now, "now", key, here, run=board.run(key, now))
            told["picks"]["track"] = track
            models[f"{key} {track} {here}"] = told
    drawn = draw(models)
    assert {name: faults(screen) for name, screen in drawn.items() if faults(screen)} == {}
    crashes = {
        name: screen.split('<section class="p crashes">')[1].split("</section>")[0]
        for name, screen in drawn.items()
    }
    # sure0 has none yet on one track, and failed on the other: its own machine offers both.
    assert 'data-make="track1">Find where they crash</button>' in crashes["sure0 track1 True"]
    assert "Try again</button>" in crashes["sure0 track2 True"]
    assert "the pilot would not fly" in crashes["sure0 track2 True"]
    # Another device is told of the same, and why it can't ask for one.
    assert "data-make" not in "".join(crashes[name] for name in crashes if name.endswith("False"))
    assert "Only on the dashboard's own computer" in crashes["sure0 track1 False"]
    assert "Failed" in crashes["sure0 track2 False"]
    assert crashes["sure3 track1 True"] == crashes["sure3 track1 False"]
    assert "Being flown" in crashes["sure3 track1 False"]


def test_the_site_is_dark_and_nothing_else():
    assert "color-scheme:dark" in (PAGE / "site.css").read_text(encoding="utf-8")
    for file in PAGE.iterdir():
        if file.suffix in {".html", ".css", ".js"}:
            code = file.read_text(encoding="utf-8")
            assert not re.search("prefers-color-scheme|data-display|dataset.display", code), file


def test_the_now_screen_says_what_a_run_is_doing_in_each_state(screens):
    banners = {
        "fresh": "Starting",
        "wild": "Learning",
        "flat": "Levelling off",
        "through": "Testing",
        "sure10": "Finished",
        "early": "Stopped early",
        "old": "Ended",
        "silent": "Stalled",
        "broke": "Failed",
        "far2": "Waiting",
        "lost": "Out of touch",
    }
    for name, banner in banners.items():
        assert re.search(rf'<span class="cut \w+">{banner}\b', screens[f"now {name}"]), name
    # Beside it stand all the runs in groups, the bad ones of each first told by their colour.
    groups = re.findall(
        r'<div class="group"><span>(\w+)</span><span>(\d+)</span>', screens["now wild"]
    )
    assert groups == [("Learning", "7"), ("Waiting", "1"), ("Finished", "8")]
    assert "<h2>Checks</h2>" in screens["now wild"]
    assert "No numbers yet" in screens["now fresh"]
    assert "no card is free" in screens["now far2"]
    assert '<h2 class="cut" title="' in screens["now broke"]
    assert ">OutOfMemoryError</h2>" in screens["now broke"]
    assert "<b>torch.OutOfMemoryError: CUDA out of memory.</b>" in screens["now broke"]
    finished = screens["now sure10"]
    assert "<h2>Tests</h2>" in finished and "<h2>Is it better?</h2>" in finished
    # In place of its tests it shows its curves, as one that learns does.
    assert "<h2>Tests</h2>" not in screens["curves sure10"]
    assert 'data-pick="measure"' in screens["curves sure10"]


def test_a_tested_run_offers_follows_and_shows_its_pilots_flights(board, evening, screens, draw):
    made, others = screens["now sure10"], screens["now sure3"]
    assert "53 of 400, most before gate 2" in made
    assert "86 in 100 clean, in its test 87, 3 gave up" in made
    assert 'data-pick="track" aria-label="Track"><option value="track1" selected>' in made
    assert "Being flown" in others and "25 % of its laps, for " in others
    on_track2 = {}
    for key in ("sure10", "sure3", "sure0"):
        told = model(board, evening, "now", key, run=board.run(key, evening))
        told["picks"]["track"] = "track2"
        on_track2[key] = told
    drawn = draw(on_track2)
    assert 'data-make="track2">Find where they crash</button>' in drawn["sure10"]
    assert "Waiting its turn" in drawn["sure3"]
    assert "the pilot would not fly" in drawn["sure0"]
    assert re.search(r'data-make="track2">.*?Try again</button>', drawn["sure0"])
    # One without a test has none of it, and every run stands in the table.
    assert "Where they crash" not in screens["now wild"] + screens["now early"]
    assert screens["runs"].count('data-row="') == 16  # a log of tests is none


def test_the_other_screens_hold_runs_against_each_other_and_explain(screens):
    pilots = screens["pilots"]
    assert '<div class="n1 cut">cam9</div>' in pilots
    assert ", made by sure10</p>" in pilots
    assert ">Standard</span>" in pilots
    for record in records("track1"):  # an upright line in the chart, and its time over the table
        assert f"Best human {record['s']:.2f} s" in pilots
    assert pilots.count(">Best human</div>") == len(records("track1"))
    assert pilots.count('<div class="whose">') == 5  # sure0, sure3, sure10, faster and far1
    assert "<span>by hand, S6 Track 2</span><b>700 of 1,000</b>" in pilots

    three = screens["compare three"]
    assert three.count('<select data-slot="') == 3
    assert three.count('<div class="slot"><label>') == 3  # so that the whole box opens its list
    assert "<h2>What differs</h2>" in three
    assert "<h2>Is it better?</h2>" in three
    assert "than sure10" in three


def test_a_run_that_keeps_a_journal_shows_how_its_learning_goes(screens):
    learning, over = screens["now wild"], screens["now sure10"]
    # The curves to choose from are of two groups: what it prints, and the numbers of its learning.
    flying, inner = '<optgroup label="Flying">', '<optgroup label="Learning">'
    assert f'{flying}<option value="reward" selected>Reward</option>' in learning
    assert f'{inner}<option value="change">Change</option>' in learning
    assert learning.count('<div class="chk') == 7
    for check in ("Updates are gentle", "The judge foresees"):
        assert f"<span>{check}</span>" in learning

    # The curves of its learning stand under those of its flying, and where its drones crash.
    assert (
        over.index("Where they crash") < over.index("Through the run") < over.index("How it learnt")
    )
    assert "Judge's error</span>" in over

    three = screens["compare three"]  # of which the first, sure10, kept a journal
    assert flying in three
    assert three.count(">Change<") == 1  # one to choose: the table holds what a training prints

    for name in ("now flat", "curves sure3", "now sure3", "compare"):  # runs that kept none
        for said in (flying, "How it learnt"):
            assert said not in screens[name], (name, said)
    assert screens["now flat"].count('<div class="chk') == 5


def test_what_a_run_was_told_and_what_it_left_stand_in_a_drawer(board, machines, tmp_path):
    names = {run["name"]: run["key"] for run in board.state(machines)["runs"]}
    told = [board.run(names[name], machines) for name in ("sure10", "far0", "far2", "old")]
    given = tmp_path / "runs.json"
    given.write_text(json.dumps(clean(told)), encoding="utf-8")
    drawn = answer(tmp_path, TOLD, str(given))
    assert [faults(screen) for pair in drawn for screen in pair] == [[]] * 8
    (own, tried), (far, _), (waits, _), (old, _) = drawn
    assert "Where it came from</h2>" in own
    assert "<span>Its code</span><b>commit 0abc123</b>" in own
    assert "air65 train-circuit --out runs/p.pt --updates 3000<button" in own
    assert re.search(r'title="Its journal of the learning">sure10.journal</span>', own)
    # Of its settings those can be asked for alone that its sister runs don't share.
    assert "Other than its sister runs (5)</option>" in own
    told_all, tried_alone = (one.split("Where it came from")[0] for one in (own, tried))
    assert tried_alone.count('<div class="kv') == 5 < told_all.count('<div class="kv')
    assert "<span>A metre of doubt where it is costs</span>" in tried_alone
    # One on another machine says what became of it there, and one that waits how it was sent.
    assert '<h2>Cluster</h2><span class="s">fetched ' in far
    assert 'data-copy="command"' in waits
    assert "It saved no settings" in old


def test_a_verdict_reads_on_to_the_pilot_it_was_held_against(board, evening, draw):
    now = evening
    detail = board.run("sure10", now)
    row = detail["result"]["against"][0]
    verdicts = {
        kind: dict(zip(("word", "look", "than"), told, strict=True))
        for kind, told in VERDICTS.items()
    }
    rows = [row | {"judged": row["judged"] | verdict} for verdict in verdicts.values()]
    detail["result"]["against"] = [*rows, row | {"judged": None}]  # the last flew no track of its
    three = board.compare(["sure10", "sure0", "faster"], now)
    three["judged"] = [three["judged"][0] | verdicts["unlike"], None]
    drawn = draw(
        {
            "now": model(board, now, "now", "sure10", run=detail),
            "compare": model(board, now, "compare", "sure10", compare=three),
        }
    )
    first = r'<span class="flag \w">([^<]+)</span></div><p class="q s than">(\w+) <b'
    then = r'<summary><span class="flag \w">([^<]+)</span><span class="long" title="[^"]*">(\w+) <b'
    assert re.findall(first, drawn["now"]) + re.findall(then, drawn["now"]) == [
        ("Better", "than"),
        ("Worse", "than"),
        ("Mixed", "against"),
        ("No real difference", "from"),
        ("Tested differently", "from"),
        ("Cannot be told", "against"),
        ("Not comparable", "with"),
    ]
    assert "than sure10</span>" in drawn["compare"]
    flags = re.findall(
        r'<b class="long">(\w+)</b></span><span class="flag n">([^<]+)<', drawn["compare"]
    )
    assert flags == [("sure0", "Tested differently"), ("faster", "Not comparable")]


def test_what_was_chosen_on_a_screen_is_what_it_draws(board, evening, draw):
    now = evening
    models = {
        "now": model(board, now, "now", "wild", run=board.run("wild", now)),
        "pilots": model(board, now, "pilots", "wild", pilots=board.pilots(now)),
        "compare": model(board, now, "compare", "wild", compare=board.compare([], now)),
    }
    models["inner"] = json.loads(json.dumps(models["now"]))
    models["now"]["picks"]["measure"] = "crashes"
    models["inner"]["picks"]["measure"] = "foreseen"  # one of its journal's numbers
    models["pilots"]["picks"]["track"] = "track2"
    models["compare"]["picks"]["across"] = "hours"
    drawn = draw(models)
    assert '<option value="wild" selected>wild, learning</option>' in drawn["now"]
    assert '<option value="crashes" selected>' in drawn["now"]
    assert '<option value="foreseen" selected>Foreseen</option>' in drawn["inner"]
    assert "higher is better</span></div>" in drawn["inner"]
    assert 'stroke="var(--accent)" stroke-width="2.2"' in drawn["inner"]  # its curve
    assert 'data-measure="crashes" aria-pressed="true"' in drawn["now"]
    assert '<option value="track2" selected>' in drawn["pilots"]
    assert '<button data-across="hours" aria-pressed="true">' in drawn["compare"]
    assert {name: faults(screen) for name, screen in drawn.items() if faults(screen)} == {}


def test_a_training_that_got_a_little_slower_is_drawn_a_little_lower(board, left, draw):
    left.run("p", replace(LESSON, updates=10), then=flew(left, 863, 874))
    now = left.look()[1]
    detail = board.run("p", now)
    detail["series"]["speed"] = [0.6, 0.6, 0.5]  # its three lines: a sixth slower at the last
    models = {
        "curves": model(board, now, "now", "p", run=detail),
        "speed": model(board, now, "now", "p", run=detail),
        "gates": model(board, now, "now", "p", run=detail),
    }
    models["speed"]["picks"]["view"] = models["gates"]["picks"]["view"] = "curves"
    models["speed"]["picks"]["measure"] = "speed"
    models["gates"]["picks"]["measure"] = "gates"
    drawn = draw(models)
    # Through the run, its speed is a curve 48 high: from 4 at the top to 44 at nothing.
    small = drawn["curves"].split('data-read="speed">')[1]
    curve = there(re.search(r'<path d="([^"]*)" fill="none" stroke="var\(--second\)"', small))[1]
    assert curve.startswith("M0.0 4.0L")
    assert curve.endswith(" 10.7")
    # And its chart reaches down to nothing, which the chart of another number does not.
    nothing = r'<div class="lab" style="left:0;top:\d+px">0</div>'
    assert re.search(nothing, drawn["speed"])
    assert not re.search(nothing, drawn["gates"])


def line_of(says: str, screen: str) -> int:
    """How far down its chart the words at a mark stand."""
    return int(there(re.search(rf';top:(\d+)px">{re.escape(says)}</div>', screen))[1])


def test_what_the_marks_of_a_training_say_can_all_be_read(board, left, draw):
    long = replace(LESSON, updates=3000)
    scratch = left.run("scratch", long, upto=20)
    left.run("on", replace(long, carry_on=scratch), upto=20)
    now = left.look()[1]
    names = ("scratch", "on")
    drawn = draw({name: model(board, now, "now", name, run=board.run(name, now)) for name in names})
    # From scratch a crash costs more as a training goes. That makes three marks, too close for
    # what they say to stand in one line: each stands a line lower than the one before it.
    grows, shrink = "A crash costs more from here", "Steps and trying out shrink from here"
    full = "A crash costs the full 5 points"
    tops = [line_of(says, drawn["scratch"]) for says in (grows, shrink, full)]
    assert tops == [16, 33, 50]
    for says in (grows, shrink, full):  # and the marks on its bar say it to a pointer
        assert f'title="{says}"></s>' in drawn["scratch"]
    # One that goes on from a pilot has the one mark.
    assert line_of(shrink, drawn["on"]) == 16
    assert f'title="{shrink}"></s>' in drawn["on"]


def choices(screen: str, pick: str) -> list[tuple[str, str, str]]:
    """What the drop-down of that choice offers."""
    inside = screen.split(f'data-pick="{pick}"')[1].split("</select>", maxsplit=1)[0]
    return re.findall(CHOICE, inside)


def test_the_list_of_runs_shows_those_that_are_asked_for_in_the_order_that_is(board, evening, draw):
    asked: dict[str, dict[str, str]] = {
        "all": {},
        "running": {"show": "running"},
        "cut short": {"show": "cut"},
        "finished, by name": {"show": "finished", "sort": "name"},
        "by what flew clean": {"show": "finished", "sort": "clean"},
        "by the time left": {"sort": "time"},
        "found": {"find": "finished SURE1"},
        "not found": {"find": "sure10 stalled"},
    }
    every = model(board, evening, "runs")
    drawn = draw({name: every | {"picks": every["picks"] | picks} for name, picks in asked.items()})
    assert {name: faults(screen) for name, screen in drawn.items() if faults(screen)} == {}
    rows = {name: re.findall(r'data-row="(\w+)"', drawn[name]) for name in drawn}
    running = ["flat", "fresh", "silent", "through", "wild"]
    assert (len(rows["all"]), rows["all"][:5]) == (12, running)
    assert rows["running"] == running
    assert set(rows["cut short"]) == {"early", "old", "broke"}
    assert rows["finished, by name"] == ["faster", "sure0", "sure3", "sure10"]
    assert rows["by what flew clean"] == ["sure3", "sure0", "sure10", "faster"]
    assert set(rows["by the time left"][:2]) == {"flat", "wild"}  # the two that are learning
    assert (rows["found"], rows["not found"]) == (["sure10"], [])
    # Each choice says how many runs it shows, and the heads which one the order is by.
    assert choices(drawn["running"], "show") == [
        ("", "", "All states"),
        ("running", " selected", "Running (5)"),
        ("finished", "", "Finished (4)"),
        ("cut", "", "Cut short (3)"),
    ]
    assert 'Runs</h1><span class="q">5 of 12</span>' in drawn["running"]
    assert 'Runs</h1><span class="q">4 of 12</span>' in drawn["finished, by name"]
    pressed = r'data-sort="(\w+)" aria-pressed="true"'
    assert re.findall(pressed, drawn["finished, by name"]) == ["name"]
    assert re.findall(pressed, drawn["all"]) == []
    assert 'value="finished SURE1"' in drawn["found"]
    assert "No run is like that" in drawn["not found"]
    assert "data-anew>Show all 12</button>" in drawn["not found"]


def test_the_screens_say_which_machine_a_training_is_on(screens):
    far, here = screens["now far0"], screens["now wild"]
    panel = '<section class="p machine"><div class="h"><h2>{}</h2></div>'
    assert panel.format("Cluster") in far and panel.format("Computer") in here
    assert "<span>Its card</span><b>A Card, 97 % busy, 61 °C</b>" in far
    assert "Its card" not in here
    for screen in (far, here):  # the others are counted under either
        assert "<span>Cluster</span><b>1 running, 1 waiting, fetched " in screen
        assert "<span>Laptop</span><b>1 running, no word since " in screen
        for name, machine in (("far0", "Cluster"), ("lost", "Laptop")):  # and so in the list
            assert f'<b>{name}</b> <span class="s">{machine}</span></span>' in screen
    assert ">on Cluster, fetched " in far
    assert re.search(r'title="on Cluster, [^"]+, seed 2">on Cluster</span>', screens["runs"])


def test_the_list_of_runs_can_be_of_one_machine(board, machines, draw):
    every = model(board, machines, "runs")
    asked = {"": {}, "here": {"at": "here"}, "cluster": {"at": "on Cluster"}}
    asked |= {"both": {"at": "on Cluster", "show": "waiting"}, "typed": {"find": "laptop"}}
    drawn = draw({name: every | {"picks": every["picks"] | picks} for name, picks in asked.items()})
    assert {name: faults(screen) for name, screen in drawn.items() if faults(screen)} == {}
    rows = {name: re.findall(r'data-row="(\w+)"', drawn[name]) for name in drawn}
    assert (len(rows[""]), len(rows["here"])) == (16, 12)
    assert rows["cluster"] == ["far0", "far2", "far1"]
    assert (rows["both"], rows["typed"]) == (["far2"], ["lost"])
    # Each choice counts what it would show of what the other drop-down leaves.
    assert choices(drawn["both"], "show") == [
        ("", "", "All states"),
        ("running", "", "Running (1)"),
        ("waiting", " selected", "Waiting (1)"),
        ("finished", "", "Finished (1)"),
    ]
    assert choices(drawn["both"], "at") == [
        ("", "", "Everywhere"),
        ("here", "", "This machine (0)"),
        ("on Cluster", " selected", "Cluster (1)"),
        ("on Laptop", "", "Laptop (0)"),
    ]


def test_a_clock_over_the_runs_says_how_long_all_their_drones_have_flown(
    board, machines, screens, draw
):
    every = model(board, machines, "runs")
    told, older = every["state"]["flown"], json.loads(json.dumps(every))
    del older["state"]["flown"]  # a program from before it could tell that
    for run in older["state"]["runs"]:
        del run["flown"], run["flown_s"]
    drawn = draw({"now": every, "later": every | {"flown": told["s"] + 86400}, "older": older})
    assert {name: faults(screen) for name, screen in drawn.items() if faults(screen)} == {}
    units = r"<div><b>([\d,]+)</b><span>(days|hours|minutes|seconds)</span></div>"
    shown = {name: re.findall(units, screen) for name, screen in drawn.items()}
    assert [unit for _, unit in shown["now"]] == ["days", "hours", "minutes", "seconds"]
    assert int(shown["later"][0][0]) == int(shown["now"][0][0]) + 1  # it goes on by itself
    assert f"{told['drones']:,} drones in the air add {told['adds']} every second" in drawn["now"]
    assert shown["older"] == []
    # Of a run that is open there is its own.
    assert "<span>Flown so far</span><b>6 days</b>" in screens["now sure0"]
    assert "drones in the air" not in screens["now sure0"]
    # And the table has it of each.
    assert '<div class="c c-flown"><span class="q">6 days</span></div>' in drawn["now"]
    in_order = draw({"most": every | {"picks": every["picks"] | {"sort": "flown"}}})["most"]
    assert re.findall(r'data-row="(\w+)"', in_order)[0] == "flat"


def test_the_clock_goes_on_between_two_answers_and_never_back_by_a_little(tmp_path):
    clock = answer(tmp_path, CLOCK)
    assert clock["goes"] == [1000, 1150, 2000]  # and stands ten seconds after the last answer
    # Where it showed a little more it waits. A lot more was of runs that are gone.
    assert clock["showed"] == [1000, 1100, 1000]
    assert clock["over"] == 1000
    assert clock["faces"] == [
        [["1", "day"], ["00", "hours"], ["00", "minutes"], ["05", "seconds"]],
        [["1", "year"], ["0", "days"], ["00", "hours"], ["00", "minutes"]],
        [["24", "years"], ["102", "days"], ["07", "hours"], ["41", "minutes"]],
    ]


def test_without_other_machines_nothing_is_said_of_any(board, evening, draw):
    now = evening
    told = model(board, now, "now", "wild", run=board.run("wild", now))
    older = json.loads(json.dumps(told))  # what a program said that knew of no other machine
    del older["state"]["machines"], older["run"]["place"]
    for run in older["state"]["runs"]:
        del run["machine"], run["waits"]
    lists = {name: one | {"tab": "runs"} for name, one in (("list", told), ("older list", older))}
    drawn = draw({"now": told, "older": older} | lists)
    assert {name: faults(screen) for name, screen in drawn.items() if faults(screen)} == {}
    assert (drawn["now"], drawn["list"]) == (drawn["older"], drawn["older list"])
    assert 'data-pick="at"' not in drawn["list"] and "Waiting" not in drawn["list"]


def test_of_the_trainings_that_run_the_ones_in_trouble_are_listed_first(board, left, draw):
    names = [f"p{number}" for number in range(2, 6)]
    for name in names:
        left.run(name, LESSON, upto=20)
    now = left.look()[1]
    logs = [left.folder / f"{name}.log" for name in names]
    os.utime(logs[2], (now - 900.0, now - 900.0))
    writing = [Training(1, now - 1e4, log, log.with_suffix(".pt")) for log in logs[1:]]
    board.machine.seen = Seen(trainings=writing)
    drawn = draw({"now": model(board, now, "now", "p5", run=board.run("p5", now))})["now"]
    assert re.findall(r'<button class="pick[^"]*" data-watch="(\w+)"', drawn) == [
        "p4",
        "p3",
        "p5",
        "p2",
    ]
    assert "p5, learning</option>" in drawn and "p4, stalled</option>" in drawn


def test_beside_a_runs_curve_stand_those_of_its_sisters_and_one_can_be_picked(board, left, draw):
    left.run("p", LESSON, upto=40)
    left.run("q", replace(LESSON, hard=True), upto=60)
    now = left.look()[1]
    alone = board.run("p", now)
    sister = alone["beside"][0]
    beside = [sister | {"name": f"q{number}", "key": f"q{number}"} for number in range(4)]
    told = model(board, now, "now", "p", run=alone | {"beside": beside})
    other = json.loads(json.dumps(told))
    other["picks"]["beside"] = "q2"
    drawn = draw({"first": told, "third": other})
    for screen, which in ((drawn["first"], "q0"), (drawn["third"], "q2")):
        # Over the chart is its own name, and those of the others to press.
        assert '<i class="dot" style="background:var(--accent)"></i>p</b>' in screen
        assert re.findall(r'data-beside="(\w+)"', screen) == ["q0", "q1", "q2", "q3"]
        assert re.findall(r'data-beside="(\w+)" aria-pressed="true"', screen) == [which]
        # Its curve is drawn last, over the picked one's, and those are over the rest.
        chart = screen.split('data-fit="curve"')[1]
        drew = re.findall(r'stroke="var\(--(\w+)\)" stroke-width="[\d.]+" stroke-linejoin', chart)
        assert drew == ["faint"] * 3 + ["quiet", "accent"]


def test_every_list_that_scrolls_keeps_its_place_when_its_screen_is_drawn_again(screens):
    # The page is changed every two seconds into what its screen says then. A list stays where it
    # was scrolled because it is known again, by the name it is marked with.
    for name, screen in screens.items():
        lists = re.findall(r'<div class="scroll[ "]', screen)
        kept = re.findall(r'<div class="scroll[^"]*"[^>]* data-keep="([a-z]+)"', screen)
        assert len(kept) == len(lists), name
        assert len(set(kept)) == len(kept), (name, kept)


def test_with_no_runs_every_screen_says_so(board, left, draw):
    now = time.time()
    answers = {
        "pilots": board.pilots(now),
        "compare": board.compare([], now),
    }
    drawn = draw({tab: model(board, now, tab, **answers) for tab in TABS})
    assert {tab: faults(screen) for tab, screen in drawn.items() if faults(screen)} == {}
    assert "No trainings found" in drawn["now"]
    assert f"Nothing in {left.folder} yet" in drawn["now"]
    assert "No runs yet" in drawn["runs"]
    assert "No pilot has been tested yet" in drawn["pilots"]
    assert "No standard pilot yet" in drawn["pilots"]
    assert "No runs to compare yet" in drawn["compare"]


def test_the_card_is_not_called_free_while_something_else_computes_on_it(board, left, draw):
    left.run("p", LESSON, upto=20)
    now = left.look()[1]
    models = {name: model(board, now, "now", "p", run=board.run("p", now)) for name in "ab"}
    models["b"]["state"]["card_in_use"] = True
    drawn = draw(models)
    assert faults(drawn["b"]) == []
    elsewhere = "Something else uses the card"
    assert elsewhere not in drawn["a"] and elsewhere in drawn["b"]


def test_a_screen_says_when_an_answer_no_longer_comes(board, left, draw):
    left.run("p", LESSON, upto=20)
    now = left.look()[1]
    told = model(board, now, "now", "p", run=board.run("p", now))
    lost = told | {"state": told["state"] | {"lost": True}}
    drawn = draw({"told": told, "lost": lost})
    assert {name: faults(screen) for name, screen in drawn.items() if faults(screen)} == {}
    since = f"No answer since {told['state']['time']}. Trying again</div>"
    assert since in drawn["lost"] and since not in drawn["told"]


def test_a_pilot_that_was_tested_in_other_conditions_is_shown_with_what_differs(board, left, draw):
    wide = replace(LESSON, conditions=replace(RADIO, camera_off_deg=2.0))
    sure = left.run("sure", LESSON, then=flew(left, 863, 874))
    left.run("wide", replace(wide, carry_on=sure, updates=50), then=flew(left, 700, 690))
    now = left.look()[1]
    two = board.compare(["sure", "wide"], now)
    drawn = draw(
        {
            "now": model(board, now, "now", "wide", run=board.run("wide", now)),
            "compare": model(board, now, "compare", "wide", compare=two),
        }
    )
    assert {name: faults(screen) for name, screen in drawn.items() if faults(screen)} == {}
    # Far fewer of its drones finished. It is not called worse for that: no verdict is drawn,
    # and under what stands in its place each pilot has a line of its own.
    known = f"camera angle known to {RADIO.camera_off_deg:g}°"
    for screen in drawn.values():
        verdicts = screen.split("Is it better?</h2>")[1].split("</section>")[0]
        assert re.findall(r'class="flag (\w)">([^<]+)<', verdicts) == [("n", "Tested differently")]
        lines = re.findall(r'<p class="q s">(\w+): ([^<]+)</p>', verdicts)
        assert lines == [("wide", "camera angle known to 2°"), ("sure", known)]


def test_a_pilot_that_was_tested_on_none_of_the_first_tracks_says_on_which_it_was(
    board, left, draw
):
    left.run("starter", LESSON, then=[left.test("box", 900), left.test("clover", 880)])
    left.run("racer", LESSON, then=flew(left, 863, 874))  # the newest, so its tracks come first
    now = left.look()[1]
    held = model(board, now, "pilots", pilots=board.pilots(now))
    far = held | {"picks": held["picks"] | {"track": "clover"}}
    drawn = draw({"first": held, "far": far})
    for screen in drawn.values():
        assert faults(screen) == []
        table = screen.split("</section>")[0]
        rows = {
            name: table.split(f">{name}</button>")[1].split('<div class="tr')[0]
            for name in ("racer", "starter")
        }
        assert "Tested on" not in rows["racer"]
        assert 'style="--over:3" title="Tested on Box, Clover' in rows["starter"]
    # A phone has only the column of the chosen track, so there it stands in that one.
    told = {name: screen.count("only-on chosen") for name, screen in drawn.items()}
    assert told == {"first": 1, "far": 0}


def test_a_drawing_is_made_to_the_room_it_has(board, evening, draw):
    curve = model(board, evening, "now", "wild", run=board.run("wild", evening))
    drawn = draw(
        {
            "not measured": curve,
            "wide": curve | {"sizes": {"curve": {"w": 900, "h": 400}}},
            "narrow": curve | {"sizes": {"curve": {"w": 340, "h": 260}}},
            "none": curve | {"sizes": {"curve": {"w": 20, "h": 0}}},
        }
    )
    assert {name: faults(screen) for name, screen in drawn.items() if faults(screen)} == {}
    said = '<div class="chart" style="width:{}px;height:{}px">'
    assert said.format(660, 416) in drawn["not measured"]
    assert said.format(900, 400) in drawn["wide"]
    assert said.format(340, 260) in drawn["narrow"]
    assert said.format(660, 416) in drawn["none"]
    # A narrow one keeps its room for the curves. What its marks say is told on the bar, so that
    # nothing is lost with the words on it.
    shrinks = "Steps and trying out shrink from here</div>"
    assert shrinks in drawn["wide"]
    assert shrinks not in drawn["narrow"]
    assert 'title="Steps and trying out shrink from here"></s>' in drawn["narrow"]


def test_the_words_of_a_line_to_beat_stay_between_the_edges_of_its_chart(tmp_path):
    words = r'<div class="lab good over" style="(left|right):(\d+)px;[^>]*>([^<]+)<'
    charts = answer(tmp_path, BEATS)
    assert len(charts) == 4 * 33
    for width, chart in charts:
        ((side, at, says),) = re.findall(words, chart)
        long = 7 * len(says)
        start = int(at) if side == "left" else width - int(at) - long
        assert 40 <= start <= width - 14 - long, (width, side, at)


def covered(boxes: Sequence[tuple[float, float, float, str]]) -> list[tuple[str, str]]:
    """Which words cover others. Of each it is told where they start, their top, how long they
    are and what they say."""
    return [
        (says, other)
        for number, (x, y, long, says) in enumerate(boxes)
        for x2, y2, long2, other in boxes[number + 1 :]
        if x < x2 + long2 and x2 < x + long and abs(y - y2) < 14
    ]


def test_the_words_of_a_chart_stand_clear_of_its_curves_and_of_each_other(tmp_path):
    # They had a soft shadow instead, of which an extension that darkens pages made a glow.
    assert "text-shadow" not in (PAGE / "style.css").read_text(encoding="utf-8")
    words = r'<div class="lab over" style="(left|right):(\d+)px;([^"]*)">([^<]+)<'
    charts = answer(tmp_path, AMONG)
    assert len(charts) == 2 * 4 * 6
    for width, chart in charts:
        paths = re.findall(r'<path d="M([^"]+)" stroke="[^"]*" stroke-width', chart)
        curves = [np.array([p.split() for p in path.split("L")], dtype=float) for path in paths]
        assert len(curves) == 4
        boxes = []
        for side, at, more, says in re.findall(words, chart):
            top, long = int(there(re.search(r"top:(\d+)px", more))[1]), 6 * len(says)
            start = int(at) if side == "left" else width - int(at) - long
            boxes.append((start, top, long, says))
            for curve in curves:
                runs = np.interp(np.arange(start, start + long), *curve.T, left=-99, right=-99)
                crossed = np.any((runs > top + 2) & (runs < top + 14))
                # With little room there may be no place that is clear of them all.
                assert not crossed or width == 600, (says, top)
        assert [says for *_, says in boxes] == ["It costs more from here", "Steps shrink from here"]
        assert covered(boxes) == []


def test_the_names_in_a_crowd_of_dots_cover_none_of_them_and_no_other_words(tmp_path):
    words = r'<div class="lab( own|| good over)" style="(left|right):(\d+)px;top:(\d+)px">'
    words += r"([a-zB][^<]+)<"
    charts, names = answer(tmp_path, CROWDS), []
    assert len(charts) == 60
    for chart in charts:
        width = int(there(re.search(r'style="width:(\d+)px', chart))[1])
        dots = [(float(x), float(y)) for x, y in re.findall(r'cx="([\d.]+)" cy="([\d.]+)"', chart)]
        boxes = []
        for look, side, at, top, says in re.findall(words, chart):
            long = 6 * len(says)
            start = int(at) if side == "left" else width - int(at) - long
            boxes.append((start, int(top), long, says))
            over = [
                dot
                for dot in dots
                if start - 6 < dot[0] < start + long + 6 and -4 < dot[1] - int(top) < 20
            ]
            # Where the crowd leaves no place at all, the ringed one's name is over a dot.
            assert not over or (look, says) == (" own", "pilot0"), (width, says, top)
        assert covered(boxes) == []
        names += [says for *_, says in boxes if says.startswith("pilot")]
    assert names.count("pilot0") == 60  # the one with the ring is always named
    assert len(names) > 2 * 60


def test_dark_reader_is_asked_to_leave_the_page_as_it_is():
    # That browser extension darkens pages. This one is dark by itself, and the extension
    # leaves a page alone that has this in its head: its CONTRIBUTING.md says so.
    head = (PAGE / "index.html").read_text(encoding="utf-8").split("</head>")[0]
    assert '<meta name="darkreader-lock">' in head


def test_the_page_is_changed_into_what_a_screen_says_and_keeps_what_stays(screens, tmp_path):
    given = tmp_path / "screens.json"
    given.write_text(json.dumps(screens), encoding="utf-8")
    patched = answer(tmp_path, PATCHES.read_text(encoding="utf-8"), str(given))
    # From any screen to the next, and back, the page ends up saying just what that screen says.
    assert patched["tried"] == 2 * len(screens)
    assert patched["wrong"] == []
    # A screen with other numbers in it changes them, and makes nothing anew.
    assert patched["numbers"] == {"says": True, "new": 0}
    # Lines that change their order are moved: each is the element that it was.
    assert patched["order"] == {"says": True, "new": 0, "same": True}
    # A list to choose from that is open is left as it is. Any other says what is chosen now,
    # also after someone chose from it.
    assert patched["open"] == {"left": True, "rest": True}
    assert patched["value"] == "flat"
    # So is what is being typed, until it is done.
    assert patched["typed"] == {"left": "cra", "rest": True, "cleared": ""}


def test_the_style_sheets_have_rules_only_for_what_the_page_has():
    sheet = "".join((PAGE / f"{name}.css").read_text("utf-8") for name in ("site", "style", "fly"))
    heads = re.findall(r"([^{}]+)\{", re.sub(r"/\*.*?\*/", "", sheet, flags=re.DOTALL))
    classes = {
        name
        for head in heads
        if not head.strip().startswith("@")
        for name in re.findall(r"\.([a-z][\w-]*)", head)
    }
    files = [PAGE / "index.html", *sorted(PAGE.glob("*.js"))]
    code = "".join(path.read_text(encoding="utf-8") for path in files)
    assert len(classes) > 100
    # The columns of the list of runs have theirs put together: c-state from "state".
    columns = {f"c-{key}" for key in re.findall(r'\{key: "(\w+)", name:', code)}
    assert classes - set(re.findall(r"[\w-]+", code)) - columns == set()


CARD = Card("GeForce", busy=0.9, used_mb=7000, total_mb=8000, heat_c=61.0, watts=None)


def test_the_numbers_are_those_of_the_machine_that_the_run_is_on(board, machines, draw):
    now = machines
    board.machine.seen = replace(board.machine.seen, card=CARD)
    keys = {key.rpartition("/")[2]: key for key in (run["key"] for run in board.state(now)["runs"])}
    models = {
        name: model(board, now, "now", keys[name], run=board.run(keys[name], now))
        for name in ("wild", "far0", "lost")
    }
    drawn = draw(models)
    here, far, lost = (
        screen.split('<section class="p machine">')[1].split("</section>")[0]
        for screen in drawn.values()
    )
    assert '<span>Card memory</span><b class="warn">88 % full</b>' in here
    assert '<span>Card memory</span><b class="">34 % full</b>' in far
    assert "A Card, 97 % busy" in far and "Card memory" not in lost


def test_a_site_on_the_internet_tells_what_the_computer_at_home_would(
    board, left, evening, draw, tmp_path
):
    left.standard_pilot(left.folder / "sure10.pt")
    seen = replace(board.machine.seen, at=evening, card=CARD, memory_gb=(9.0, 48.0))
    gathered([left.folder], tmp_path / "out", tmp_path / "notes", seen)
    there = Dashboard([tmp_path / "out/runs"], Machine(tmp_path), board.jobs, board.station)
    there.book.copies = True
    now = evening + FRESH_S
    models = {
        key: model(there, now, "now", key, run=there.run(key, now)) for key in ("sure10", "wild")
    }
    over, runs = draw(models).values()
    for screen in (over, runs):
        assert not faults(screen)
    assert "<h2>Tests</h2>" in over and "data-make" not in over
    assert " left</b>" in runs
    for name in ("Card memory", "Memory", "Disk"):
        assert f"<span>{name}</span>" in runs
    assert "<h2>Checks</h2>" in runs and "Card has room" in runs


def test_only_firefox_is_told_of_its_own_scroll_bar():
    """The others draw ours, and would stop if they were told of the standard's slim one."""
    for path in PAGE.glob("*.css"):
        for line in path.read_text(encoding="utf-8").splitlines():
            if "scrollbar-color:" in line or "scrollbar-width:thin" in line:
                assert line.startswith("@supports (-moz-appearance:none)"), path.name


# Asks for the rows behind the boxes of each of some tracks.
BEHIND = """
import {readFileSync} from "node:fs";
import {pathToFileURL} from "node:url";

const [page, given] = process.argv.slice(2);
const {details} = await import(pathToFileURL(`${page}/details.js`).href);
console.log(JSON.stringify(JSON.parse(readFileSync(given, "utf8")).map(details)));
"""


def behind(tmp_path: Path, tracks: Sequence[Any]) -> list[list[dict[str, str]]]:
    """What each box of each track says more, by the names of its rows."""
    given = tmp_path / "tracks.json"
    given.write_text(json.dumps(clean(tracks)), encoding="utf-8")
    boxes = answer(tmp_path, BEHIND, str(given))
    return [[{row["name"]: row["value"] for row in box} for box in track] for track in boxes]


def test_behind_each_number_of_a_test_stands_more_of_it(left, tmp_path):
    more = Details(
        "track1",
        25,
        12,
        5,
        9,
        9.31,
        9.72,
        11.2,
        10.667,
        965,
        [2.9, 2.8, 2.8],
        True,
        7,
        12.31,
        False,
    )
    left.standard_pilot(left.run("usual", LESSON, then=[left.test("track1", 980, run_s=9.4)]))
    then = [left.test("track1", 970, run_s=9.5), str(more), left.test("track2", 0, run_s=np.inf)]
    left.run("mine", LESSON, then=then)
    runs, _ = left.look()
    race = there(standard_pilot([left.folder], runs))
    by = {run.name: run for run in runs}
    tracks = there(shown.result(by["mine"], runs, race))["tracks"]
    (flew, middle, fastest, best), nobody = behind(tmp_path, tracks)
    usual = f"Against {race.name}, standard pilot"
    assert flew == {
        "Finished": "97.0 %",
        "Didn't finish": "30",
        "Crashed": "25",
        "Lost their way": "5",
        "In their first lap": "12",
        "Most on the way to": "gate 5, 9 of them",
        usual: "9.8 in 100 more",
    }
    assert middle == {
        "On average": "3.17 s a lap",
        "Against the best human": "1.17 s faster",
        "Faster than the best human": "965 of 970",
        "Half of them took": "9.31 to 9.72 s",
        "The slowest took": "11.20 s",
        usual: "0.24 s slower",
    }
    assert fastest["Its laps"] == "2.90, 2.80, 2.80 s"
    assert fastest["That drone"] == "flew all 10 laps"
    assert fastest["Against the middle drone"] == "1.00 s faster"
    assert (best["Which lap"], best["Top speed in it"]) == ("7 of 10", "12.3 m/s")
    assert best["That drone"] == "didn't finish"
    assert best["Best human, on average"] == "3.56 s a lap"
    # Nothing is made up for a test that nobody finished, or that saved no details.
    assert nobody[0] == {"Finished": "0.0 %", "Didn't finish": "1,000"}
    assert nobody[1] == nobody[2] == {}

    # The standard pilot isn't held against itself, nor against one that was tested otherwise.
    own = there(shown.result(by["usual"], runs, race))["tracks"]
    assert [track["standard"] for track in own] == [None]
    left.run("easier", replace(LESSON, conditions=Conditions()), then=then)
    runs, _ = left.look()
    easier = next(run for run in runs if run.name == "easier")
    assert [t["standard"] for t in there(shown.result(easier, runs, race))["tracks"]] == [None] * 2


# Which parts of each screen print over each other, and which rows hold more than they are high.
OVERLAPS = """
const app = document.getElementById("app"), found = {};
for (const [name, screen] of Object.entries(SCREENS)) {
  app.innerHTML = screen;
  const parts = [...app.querySelectorAll(".p")].map(part => [part, part.getBoundingClientRect()]);
  found[name] = parts.flatMap(([one, a], i) => parts.slice(i + 1)
    .filter(([other, b]) => !one.contains(other)
      && Math.min(a.right, b.right) - Math.max(a.left, b.left) > 1
      && Math.min(a.bottom, b.bottom) - Math.max(a.top, b.top) > 1)
    .map(([other]) => `${one.className} and ${other.className}`));
  const over = row => [...row.children].some(cell => cell.scrollHeight > row.clientHeight + 1);
  found[name].push(...[...app.querySelectorAll(".tr")].filter(over).map(row => row.textContent));
}
document.title = JSON.stringify(found);
"""


@pytest.mark.skipif(BROWSER is None, reason="needs Chrome to lay the screens out")
@pytest.mark.parametrize("window", ["500,844", "834,1112", "1200,768", "1920,1080"])
def test_no_part_of_a_screen_prints_over_another(screens, tmp_path, window):
    long = json.dumps(screens).replace("sure", "overnight1-tilted-weaker-motor-late-video-sure")
    script = OVERLAPS.replace("SCREENS", long.replace("</", "<\\/"))
    found = measured(tmp_path, window, '<main class="scr" id="app"></main>', script)
    assert found == {name: [] for name in json.loads(long)}
