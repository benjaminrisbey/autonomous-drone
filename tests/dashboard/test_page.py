"""Every screen, drawn by the page's own code from what a dashboard answers."""

import itertools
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
from air65.tracks import layouts
from air65.training.train_circuit import Lesson
from air65.trials.details import Details
from drawn import BROWSER, NODE, answer, faults, measured, narrow, panel, read, window, words
from shared import there

pytestmark = pytest.mark.skipif(NODE is None, reason="needs Node, to run the page's code")

TABS = ("now", "pilots")
PAGES = (*TABS, "flights", "fly")
SHEETS = ("site", "style", "flying", "fly")
RADIO = Conditions(video_frames=(4, 8), stick_frames=(1, 3))
LESSON = Lesson(("track1", "track2"), made_up=500, updates=100, conditions=RADIO, by_camera=True)
TRACK1 = "RaceGOW 6, Track 1"
LAPTOP = Site("Laptop", "somewhere", "/scratch/air65", {"time": "04:00:00"})
TICKED = ("sure10", "sure0", "faster")  # the pilots that are held against each other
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
# Asks what the dialog of tracks holds for a screen: as it opens, and with words looked for.
PICKS = """
import {readFileSync} from "node:fs";
import {pathToFileURL} from "node:url";

const [page, given] = process.argv.slice(2);
const from = name => import(pathToFileURL(`${page}/${name}.js`).href);
const [{picking}, {picker}, {seasonOf}] =
  await Promise.all(["pilots", "track-picker", "tracks"].map(from));
const dialogs = Object.entries(JSON.parse(readFileSync(given, "utf8"))).map(([name, model]) => {
  const {all, chosen, told} = picking(model);
  const at = {mark: chosen, season: seasonOf(all, chosen) || "", find: ""};
  const drawn = find => picker({all, chosen, at: {...at, find}, ...told});
  return [name, {chosen, opens: drawn(""), found: drawn("2")}];
});
console.log(JSON.stringify(Object.fromEntries(dialogs)));
"""
PATCHES = Path(__file__).with_name("patches.mjs")  # asks it to change one screen into another
# What an element of a screen can be marked with for main.js, which acts on a click or a choice,
# and measures the room that a drawing has.
MARKS = {"tab", "watch", "pick", "make", "fit", "settings", "copy"}
MARKS |= {"measure", "view"}  # of a run and its chart
MARKS |= {"moment", "menu"}  # of which numbers of it there are, and of those without a tab
MARKS |= {"look", "open"}  # of how the pilots are shown, and of the box that opens the tracks
MARKS |= {"sift", "within", "anew"}  # of what narrows them
MARKS |= {"only", "free", "forget"}  # and of what there would be without each of that
MARKS |= {"pilot", "tick", "line"}  # of a pilot: its name, its tick and its dot among the others
MARKS |= {"of", "track"}  # of the wall of tests
MARKS |= {"part", "drop", "clear"}  # of the pilots that are ticked, and of what is shown of them
MARKS |= {"more", "read"}  # of a number that has details, and of what is read off a chart
CHOICE = r'<option value="([\w ]*)"( selected)?>([^<]+)</option>'  # of a drop-down
# And with what patch.js knows a part again that has no other name of its own, and with what
# choices.js reads of a choice: how many it would leave.
KNOWN = {"keep", "row", "n"}
# Asks the menu where its links lead: with what a browser keeps, and with one that keeps nothing.
LEADS = """
import {pathToFileURL} from "node:url";

const [page] = process.argv.slice(2);
const {PAGES, leads, parts} = await import(pathToFileURL(`${page}/parts.js`).href);
const refuse = () => { throw new Error("this browser keeps nothing"); };
const held = new Map();
const keeping = {
  getItem: name => held.get(name) ?? null,
  setItem: (name, at) => held.set(name, at),
};
console.log(JSON.stringify({
  menus: PAGES.map(([id]) => parts(id)),
  hosted: parts("now", {flies: false}),
  led: [
    leads("pilots", "flights", "/#tab=pilots&pilot=q", keeping),
    leads("flights", "pilots", "/flights#run=r", keeping),
    leads("pilots", "flights", "/#", keeping),
    leads("flights", "fly", "/flights#", keeping),
  ],
  refused: leads("now", "fly", "/#", {getItem: refuse, setItem: refuse}),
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
  return [told, parts(on, {told, shut, keys})];
};
const asked = Object.entries(JSON.parse(readFileSync(given, "utf8")));
console.log(JSON.stringify(Object.fromEntries(asked.map(([name, told]) => [name, drawn(told)]))));
"""

# Asks for each part of what is told of each of some runs: all its settings, those that were tried
# with it, where it came from and what it wrote.
TOLD = """
import {readFileSync} from "node:fs";
import {pathToFileURL} from "node:url";

const [page, given] = process.argv.slice(2);
const {settings} = await import(pathToFileURL(`${page}/now.js`).href);
const runs = JSON.parse(readFileSync(given, "utf8"));
const parts = ["", "tried", "origin", "output"];
console.log(JSON.stringify(runs.map(run => parts.map(part => settings(run, part)))));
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

# Runs what makes the site light or black, with a browser that has only what that needs, and says
# after each of the things that happen there what was chosen and whether the site is black.
THEMED = """
import {readFileSync} from "node:fs";

const page = process.argv[2], heard = {}, found = [], kept = new Map();
const hears = (type, does) => { heard[type] = does; }, root = {dataset: {}, black: false};
root.classList = {toggle: (_, on) => { root.black = on; }};
const system = {matches: false, addEventListener: hears};
const found_out = () => found.push([root.dataset.colours, root.black]);
Object.assign(globalThis, {
  matchMedia: () => system, addEventListener: hears, dispatchEvent: () => {},
  localStorage: {getItem: key => kept.get(key) ?? null, setItem: (...some) => kept.set(...some)},
  document: {documentElement: root, querySelector: () => null, addEventListener: hears},
});
const press = theme => heard.click({target: {closest: () => ({dataset: {theme}})}});
const elsewhere = newValue => heard.storage({key: [...kept.keys()][0], newValue});
new Function(readFileSync(`${page}/theme.js`, "utf8"))();
found_out();
for (const happens of [
  () => { system.matches = true; heard.change(); }, () => press("light"), () => heard.change(),
  () => press("system"), () => elsewhere("black"),
  () => { system.matches = false; elsewhere("pink"); },
]) { happens(); found_out(); }
console.log(JSON.stringify(found));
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
  faces: [600, 86400 + 5, year, 24 * year + 102 * 86400 + 7 * 3600 + 41 * 60 + 59].map(faces),
}));
"""


def model(
    board, now: float, tab: str, watch: str = "", here: bool = True, **more: Any
) -> dict[str, Any]:
    """What main.js holds when it draws a screen: the state, what was chosen, and the answers
    that the screen needs, each as it reaches the page. With `here` false it is the page of
    another device than the dashboard's own."""
    picks: dict[str, Any] = {"tab": tab, "watch": watch, "across": "update", "compare": []}
    picks |= dict.fromkeys(("view", "measure", "beside", "moment", "than", "track", "pilot"), "")
    picks |= dict.fromkeys(("find", "only", "within", "look", "order", "part"), "")
    held = {"tab": tab, "state": board.state(now, here), "watch": watch, "picks": picks}
    held |= {"sizes": {}, "end": ""} | dict.fromkeys(
        ("run", "pilots", "pilot", "compare", "tracks")
    )
    held |= more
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
    its tests by "curves NAME", and Pilots: on one track by "pilots", on all tracks, over time,
    narrowed down and to none, and with three of them ticked, by "pilots" and what it shows."""
    now = machines
    state = board.state(now)
    assert {run["state"] for run in state["runs"]} == STATES.keys()
    told = board.pilots(now)
    few = {"only": "state=finished", "within": "clean=65:"}
    none = {"only": "state=failed", "within": "clean=65:", "find": "sure"}
    shows = {"": {}, " all": {"look": "all"}, " time": {"look": "time"}}
    shows |= {" narrowed": few, " narrowed all": few | {"look": "all"}, " none": none}
    models = {}
    for name, picks in shows.items():
        models[f"pilots{name}"] = model(board, now, "pilots", state["lead"], pilots=told)
        models[f"pilots{name}"]["picks"] |= picks
    three = board.compare(list(TICKED), now)
    ticked = {"ticked": {}, "ticked all": {"look": "all"}, "learning": {"part": "learning"}}
    ticked |= {"marked": {"pilot": "faster"}, "ticked time": {"look": "time", "pilot": "faster"}}
    for name, picks in ticked.items():
        held = model(board, now, "pilots", state["lead"], pilots=told, compare=three)
        held["picks"] |= {"compare": list(TICKED)} | picks
        models[f"pilots {name}"] = held
    for key in (run["key"] for run in state["runs"]):
        detail = board.run(key, now)
        models[f"now {key}"] = model(board, now, "now", key, run=detail)
        models[f"curves {key}"] = json.loads(json.dumps(models[f"now {key}"]))
        models[f"curves {key}"]["picks"]["view"] = "curves"
    for name, shows in (("wild", "now wild"), ("sure10", "curves sure10")):
        models[f"learning {name}"] = json.loads(json.dumps(models[shows]))
        models[f"learning {name}"]["picks"]["moment"] = "inner"
    return draw(models)


def test_no_screen_of_any_run_has_a_slip_in_it(screens):
    assert len(screens) == 11 + 2 * 16 + 2
    assert sum(name.startswith("pilots") for name in screens) == 11
    assert {name: faults(screen) for name, screen in screens.items() if faults(screen)} == {}
    for name, screen in screens.items():
        page = name.split()[0].replace("curves", "now").replace("learning", "now")
        assert screen.startswith(f'<div class="page {page}'), name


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
        name = re.sub(r"-(\w)", lambda after: after[1].upper(), mark)  # as a script reads it
        assert re.search(ways.format(name), listens, re.MULTILINE), mark


def test_the_menu_leads_to_every_page_of_the_site_and_back_to_where_it_was_left(tmp_path):
    asked = answer(tmp_path, LEADS)
    links = r'<a class="it( on)?" href="([^"]+)" data-page="(\w+)"[^>]*><b><i>(\d)</i>(\w+)</b>'
    for i, menu in enumerate(asked["menus"]):
        assert faults(menu) == []
        found = re.findall(links, menu)
        assert [page for _, _, page, *_ in found] == list(PAGES)
        assert [name for *_, name in found] == ["Now", "Pilots", "Flights", "Fly"]
        assert [int(key) for *_, key, _ in found] == [1, 2, 3, 4]  # each wears its key
        assert [bool(on) for on, *_ in found] == [j == i for j in range(4)]
        assert menu.count('aria-current="page"') == 1
    assert 'data-page="fly"' not in asked["hosted"]  # where nothing can be flown
    # A page that was never open is entered at its own address, and any other where it was left.
    assert asked["led"] == [None, "/#tab=pilots&pilot=q", "/flights#run=r", None]
    assert asked["refused"] is None


def test_each_block_of_the_menu_says_what_goes_on_on_its_page(board, left, tmp_path):
    left.run("p", LESSON, upto=20)
    state = json.loads(json.dumps(clean(board.state(left.look()[1])), allow_nan=False))
    (run,) = state["runs"]
    goes = {"runs": [run | {"alive": True, "state": "learning", "share": 0.209, "left": "9 min"}]}
    flight = {"pilot": "<swift>", "track": TRACK1, "best_s": 8.094}
    slow = {"pilot": "none, a slow", "track": TRACK1, "best_s": None}
    air = {"state": "slow lap", "motors": True, "volts": 4.3, "why": "Flying slowly. Gate 5 next."}
    keys = '<button data-order="stop">Stop</button>'
    asked: dict[str, dict[str, Any]] = {
        "first": {"on": "now"},
        "learns": {"on": "fly", "state": state | goes | {"latest": flight}},
        "practised": {"on": "fly", "state": state | {"latest": slow}},
        "nothing": {"on": "flights", "state": state | {"runs": [], "latest": None}},
        "air": {"on": "now", "state": state, "station": air, "shut": True, "keys": keys},
        "silent": {"on": "now", "state": state, "station": air, "gone": True, "keys": keys},
        "down": {"on": "fly", "state": state, "station": air | {"motors": False}},
        "comes": {"on": "fly", "state": state | {"station": {"up": True}}},
        "goes": {"on": "fly", "state": state | {"station": {"starting": True}}, "left": True},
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
    assert says["learns"]["now"] == ("20 %", "p, 9 min left")
    assert says["air"]["now"] == ("Idle", "Last: p")
    assert says["learns"]["flights"] == ("8.09 s", f"Latest: <swift>, {TRACK1}")
    assert says["practised"]["flights"] == ("", f"Latest: slow lap, {TRACK1}")
    assert "Latest: &lt;swift&gt;" in drawn["learns"][1]
    assert says["learns"]["pilots"] == ("0", "0 tested, 1 trained")
    assert says["nothing"]["pilots"] == ("None yet", "Nothing trained yet")
    assert says["learns"]["fly"] == ("No drone", "")
    assert says["nothing"]["now"] == ("None yet", "No trainings found")
    assert says["nothing"]["flights"] == ("None yet", "No flights found")
    assert says["air"]["fly"] == ("Slow lap", "Gate 5 next, 4.30 V")
    assert says["silent"]["fly"] == ("No answer", "Its flight ends by itself")
    assert says["down"]["fly"] == ("Slow lap", "Motors off, 4.30 V")
    assert says["comes"]["fly"] == ("Starting", "The ground station")
    # One that was let go from this page is gone at once, though its program still ends.
    assert says["goes"]["fly"] == ("No drone", "")
    # The stop is there whenever it is asked for, and Flights says that it waits for the landing.
    for name in ("air", "silent"):
        assert drawn[name][1].count(keys) == 1, name
    assert "|Slow lap|4.30 V|Gate 5 next|Stop|" in words(drawn["air"][1])
    assert ">on landing</span>" in drawn["air"][1] and "Opens after landing" in drawn["air"][1]
    assert "landing" not in drawn["down"][1]


# Each thing a ground station can say of its drone, as the page has a word for it.
SAID = """
import {pathToFileURL} from "node:url";

const {STATES} = await import(pathToFileURL(`${process.argv[2]}/parts.js`).href);
console.log(JSON.stringify(Object.keys(STATES)));
"""

# And the word that the page has for each.
WORDS = """
import {pathToFileURL} from "node:url";

const {STATES} = await import(pathToFileURL(`${process.argv[2]}/parts.js`).href);
console.log(JSON.stringify(STATES));
"""

# How much wider each plate of the menu is than the name on it, whether what stands under the name
# is cut off, and by how much it stands out of the plate. A plate leans: where the words under the
# name are, its sides are further left than at its top. The first has a straight left side and the
# last a straight right one.
OF_A_PLATE = """
const all = part => { const whole = document.createRange(); whole.selectNodeContents(part);
  return whole.getBoundingClientRect(); };
const ofPlate = plate => {
  const [name, under] = [plate.querySelector("b"), plate.querySelector("span")];
  const box = plate.getBoundingClientRect(), word = all(under);
  const lean = parseFloat(getComputedStyle(plate).getPropertyValue("--lean"));
  const low = (word.top + word.height / 2 - box.top) / box.height;
  const from = box.left + (plate.previousElementSibling ? lean * (1 - low) : 0);
  const to = box.right - (plate.nextElementSibling ? lean * low : 0);
  return {page: plate.dataset.page, says: under.textContent, spare: box.width - all(name).width,
    cut: under.scrollWidth > under.clientWidth + 1,
    out: under.textContent ? Math.max(from - word.left, word.right - to) : 0};
};
"""
PLATES = f"""
const menus = MENUS.map(menu => `<div class="along">${{menu}}</div>`);
document.getElementById("heading").innerHTML = menus.join("");
{OF_A_PLATE}
document.title = JSON.stringify([...document.querySelectorAll(".parts [data-page]")].map(ofPlate));
"""

# The bar at the top and the menu as the page itself draws them of each of some things to tell: how
# wide the page is then, where the plate with "?" ends and where the bar's own room does, which of
# the computer's numbers are in sight, and of each plate of the menu what OF_A_PLATE measures.
BARS = f"""
import {{tell}} from "./heading.js";
{OF_A_PLATE}
document.title = JSON.stringify(TOLD.map(told => {{
  tell(told);
  const bar = document.querySelector(".along");
  const numbers = [...bar.querySelectorAll(".number")];
  const seen = numbers.filter(one => one.getBoundingClientRect().width);
  const room = bar.getBoundingClientRect().right - parseFloat(getComputedStyle(bar).paddingRight);
  return {{window: innerWidth, page: document.documentElement.scrollWidth, ends: room,
    keys: Math.ceil(bar.querySelector("[data-keys]").getBoundingClientRect().right),
    numbers: seen.map(one => one.firstElementChild.textContent),
    plates: [...bar.querySelectorAll(".parts [data-page]")].map(ofPlate)}};
}}));
"""


@pytest.mark.skipif(BROWSER is None, reason="needs Chrome to lay the menu out")
@pytest.mark.parametrize("wide", [360, 390, 430])
def test_on_a_phone_every_name_in_the_menu_stays_inside_its_plate(board, left, tmp_path, wide):
    """Four plates share a phone's width. One leans by 9 px, has a line of 2 px at each side and
    lies 6 px over the one before: a name that leaves it less than 18 px touches its edges."""
    left.run("p", LESSON, upto=20)
    state = json.loads(json.dumps(clean(board.state(left.look()[1])), allow_nan=False))
    flight = {"pilot": "swift", "track": TRACK1, "best_s": 8.094}
    many = [state["runs"][0] | {"tests": [{}]}] * 1234  # as many pilots as were ever tested
    asked = {
        "full": {"on": "pilots", "state": state | {"runs": many, "latest": flight}},
        "none": {"on": "now", "state": state | {"runs": [], "latest": None}},
    }
    given = tmp_path / "told.json"
    given.write_text(json.dumps(asked), encoding="utf-8")
    menus = [menu for _, menu in answer(tmp_path, TELLS, str(given)).values()]
    plates = _plates(tmp_path, wide, menus)
    assert [plate["page"] for plate in plates] == 2 * list(PAGES)
    assert {plate["says"] for plate in plates} >= {"None yet", "No drone", "1,234", "8.09 s"}
    for plate in plates:
        assert plate["spare"] >= 18 and not plate["cut"], plate


def _plates(folder: Path, wide: int, menus: list[str]) -> list[dict[str, Any]]:
    """What PLATES measures of these menus on a phone as wide as this."""
    script = PLATES.replace("MENUS", json.dumps(menus).replace("</", "<\\/"))
    # Chrome's window is never as narrow as a phone: the menu, which is fixed to the window's foot,
    # is held by a box of the phone's width instead.
    phone = f'<header id="heading" style="width:{wide}px;height:740px;transform:scale(1)"></header>'
    return measured(folder, "500,844", phone, script)


@pytest.mark.skipif(BROWSER is None, reason="needs Chrome to lay the menu out")
@pytest.mark.parametrize("wide", [360, 390, 430])
def test_on_a_phone_the_menu_says_all_of_what_goes_on(board, left, tmp_path, wide):
    """Under each name stands what goes on there, and for a drone in the air that is the reason to
    look at the menu at all. "Getting ready" read "Getting re" there, and nothing longer than
    "No drone" had room. Now the menu says of a drone the word that Fly's own plate says, and each
    plate has the room for the longest thing it can say."""
    left.run("p", LESSON, upto=20)
    state = json.loads(json.dumps(clean(board.state(left.look()[1])), allow_nan=False))
    silent = state | {"runs": [state["runs"][0] | {"alive": True, "state": "out of touch"}]}
    said = answer(tmp_path, SAID)
    assert len(said) > 10
    asked = {
        f"{one}, {motors}": {"on": "now", "state": silent, "station": {"state": one} | motors}
        for one in said
        for motors in ({"motors": True, "volts": 3.87, "why": "It was told to."}, {"motors": False})
    }
    asked["no answer"] = {"on": "pilots", "state": state, "station": {"motors": True}, "gone": True}
    asked["starting"] = {"on": "pilots", "state": state | {"station": {"starting": True}}}
    # While motors run Flights waits, and says so in the place of its newest flight.
    in_the_air = {"state": "racing", "motors": True, "volts": 3.87, "why": "It was told to."}
    asked["flights waits"] = {"on": "fly", "state": state, "station": in_the_air, "shut": True}
    given = tmp_path / "told.json"
    given.write_text(json.dumps(asked), encoding="utf-8")
    told = answer(tmp_path, TELLS, str(given))
    words = {heard["fly"]["big"] for heard, _ in told.values()}
    assert words >= {"Loading", "Looking", "Flying back", "Stopped", "No answer", "Starting"}
    assert all(len(word) < 12 for word in words), words  # none is the station's own long name
    plates = _plates(tmp_path, wide, [menu for _, menu in told.values()])
    assert {plate["says"] for plate in plates} >= words | {"No contact", "on landing"}
    for plate in plates:
        assert not plate["cut"] and plate["out"] <= 0, plate


CHIPS = [
    {"name": "Card", "value": "100 % busy", "look": "g"},
    {"name": "Card heat", "value": "66 °C", "look": "g"},
    {"name": "Card memory", "value": "84 % full", "look": "g"},
    {"name": "Disk", "value": "1,814 GB free", "look": "g"},
]


@pytest.mark.skipif(BROWSER is None, reason="needs Chrome to lay the page out")
@pytest.mark.parametrize("wide", [320, 335, 349, 359, 360, 390])
def test_on_the_narrowest_phones_the_bar_and_the_menu_stay_inside_the_window(
    board, left, tmp_path, wide
):
    """A page is as wide as its window and no wider, down to 320 px: on one of 320 px the bar at
    the top was 14 px wider with three of the computer's numbers, so that the page could be
    pushed aside and the plate with "?" lay outside. Under 350 px the menu said "No contac" and
    "on landin". Narrower than 360 px the bar now has two numbers, the first and the motors, and
    the menu smaller letters, by which the longest thing a plate can say is whole."""
    left.run("p", LESSON, upto=20)
    state = json.loads(json.dumps(clean(board.state(left.look()[1])), allow_nan=False))
    state |= {"chips": CHIPS, "time": "13:21:05"}
    silent = state | {"runs": [state["runs"][0] | {"alive": True, "state": "out of touch"}]}
    said = answer(tmp_path, WORDS)
    back = next(name for name, (word, *_) in said.items() if word == "Flying back")
    in_the_air = {"state": back, "motors": True, "volts": 3.87, "why": "It was told to."}
    asked = [
        {"on": "now", "state": silent, "station": in_the_air, "shut": True},
        {"on": "flights", "state": state, "station": None, "shut": False},
    ]
    script = BARS.replace("TOLD", json.dumps(asked).replace("</", "<\\/"))
    flags = ("--allow-file-access-from-files",)  # the page's own code is read from its folder
    found = narrow(tmp_path, wide, 740, '<header id="heading"></header>', script, flags=flags)
    longest = {"No contact", "on landing", "Flying back"}
    assert {plate["says"] for plate in found[0]["plates"]} >= longest
    for bar in found:
        assert bar["window"] == wide and bar["page"] == wide, bar
        assert bar["keys"] <= wide - 8, bar  # the bar keeps 8 px to the window's side
        assert [plate["page"] for plate in bar["plates"]] == list(PAGES)
        for plate in bar["plates"]:
            assert plate["spare"] >= 18 and not plate["cut"] and plate["out"] <= 0, plate
        assert bar["numbers"] == (["Card", "Motors"] if wide < 360 else ["Card", "Heat", "Motors"])


@pytest.mark.skipif(BROWSER is None, reason="needs Chrome to lay the page out")
@pytest.mark.parametrize("wide", [760, 1400, 1920, 2560])
def test_the_bar_ends_where_the_panels_under_it_end_however_wide_the_window(
    board, left, tmp_path, wide
):
    """What the bar says of the computer stands at its right end with the plate "?", in line with
    the panels under it. The field to search in grows to 460 px and no further: on a window of
    1920 px the 160 px that were left over lay to the right of "?", so that the bar seemed to end
    early, and where the computer's numbers are not shown "?" stood beside the search. What is
    left over now lies between the search and what the bar says."""
    left.run("p", LESSON, upto=20)
    state = json.loads(json.dumps(clean(board.state(left.look()[1])), allow_nan=False))
    state |= {"chips": CHIPS, "time": "13:21:05"}
    asked = [
        {"on": page, "state": state, "station": None, "shut": False} for page in ("now", "fly")
    ]
    script = BARS.replace("TOLD", json.dumps(asked).replace("</", "<\\/"))
    flags = ("--allow-file-access-from-files",)  # the page's own code is read from its folder
    bars = measured(
        tmp_path, window(wide, 900), '<header id="heading"></header>', script, flags=flags
    )
    assert len(bars) == 2
    for bar in bars:
        assert bar["page"] <= bar["window"], bar
        assert abs(bar["keys"] - bar["ends"]) <= 1, bar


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
    # In the menu stand a few of them, and that of which something is wrong has another colour.
    assert "|Card|90 %|Heat|61 °C|Memory|88 %|Disk|" in words(line)
    assert re.findall(r'class="number \w+ near"><span>([^<]+)<', line) == ["Memory"]
    assert 'title="Card memory: 88 % full"' in line
    assert none == ""  # as on a site on the internet
    # Behind it is each number, of which a press shows more, and the yellow one says why it is.
    looks = {"Card": "", "Card memory": "warn", "Card heat": "", "Memory": "", "Disk": ""}
    named = r'data-gauge="([\w ]+)"><summary><span>\1</span>.*?<b class="(|warn|bad)"><b'
    assert dict(re.findall(named, all_of_it)) == dict(re.findall(named, bare)) == looks
    panels = all_of_it.split("<details")[1:]
    assert [WHY["Card memory", "y"] in panel for panel in panels] == [False, True] + [False] * 3
    assert "|Graphics card|GeForce|" in words(panels[0])
    # The curve of the heat has a gap where nothing was known of it.
    curve = there(re.search(r'<path d="([^"]+)" fill="none" stroke="var\(--orange\)"', all_of_it))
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
    crashes = {name: panel(screen, "crashes") for name, screen in drawn.items()}
    # sure0 has none yet on one track, and failed on the other: its own machine offers both.
    assert 'data-make="track1"' in crashes["sure0 track1 True"]
    assert "|Fly it|" in words(crashes["sure0 track1 True"])
    assert "|Try again|" in words(crashes["sure0 track2 True"])
    assert "the pilot would not fly" in crashes["sure0 track2 True"]
    # Another device is told of the same, and why it can't ask for one.
    assert "data-make" not in "".join(crashes[name] for name in crashes if name.endswith("False"))
    assert "Only on the dashboard's own computer" in crashes["sure0 track1 False"]
    assert "The flight failed" in crashes["sure0 track2 False"]
    assert crashes["sure3 track1 True"] == crashes["sure3 track1 False"]
    assert "Being flown" in crashes["sure3 track1 False"]


def test_the_site_is_light_or_black_as_the_system_is_until_something_else_is_chosen(tmp_path):
    site = (PAGE / "site.css").read_text(encoding="utf-8")
    assert "color-scheme:light" in site and re.search(r"\.black\{[^}]*color-scheme:dark", site)
    for file in PAGE.iterdir():
        if file.suffix in {".html", ".css", ".js"} and file.name != "theme.js":  # one place says so
            assert "prefers-color-scheme" not in file.read_text(encoding="utf-8"), file
        if file.suffix == ".html":  # before anything is drawn, so that it never flashes white
            head = file.read_text(encoding="utf-8").split("</head>")[0]
            assert '<script src="/page/theme.js"></script>' in head, file
    assert answer(tmp_path, THEMED) == [
        ["system", False],  # nothing is kept, and the system is light
        ["system", True],  # it gets dark there
        ["light", False],
        ["light", False],  # the system changes nothing any more
        ["system", True],
        ["black", True],  # chosen in another window
        ["system", False],  # and what is no choice there is none
    ]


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
        plate = there(re.search(r'<section class="plate".*?</section>', screens[f"now {name}"]))[0]
        assert words(plate).startswith(f"|{banner}|{name}|"), name
    # Beside it stand all the runs in groups, those that learn first.
    groups = re.findall(
        r'<div class="group"><span>([\w ]+)</span><span>(\d+)</span>', screens["now wild"]
    )
    assert groups == [
        ("Learning", "7"),
        ("Waiting", "1"),
        ("Finished", "5"),
        ("Cut short", "2"),
        ("Failed", "1"),
    ]
    assert panel(screens["now wild"], "healthy")
    assert "No numbers yet" in screens["now fresh"]
    assert "no card is free" in screens["now far2"]
    assert re.search(r"\|Sent\|\w+ \d\d:\d\d\|", words(panel(screens["now far2"], "what")))
    broke = words(panel(screens["now broke"], "broke"))
    assert broke.endswith("|Out of memory|CUDA out of memory.|")
    assert "|torch.OutOfMemoryError: CUDA out of memory.|" in words(
        panel(screens["now broke"], "lines")
    )
    finished = screens["now sure10"]
    assert panel(finished, "tests") and panel(finished, "better")
    # In place of its tests it shows its curves, as one that learns does.
    assert not panel(screens["curves sure10"], "tests")
    assert 'data-measure="reward" aria-pressed="true"' in screens["curves sure10"]


def test_a_tested_run_offers_follows_and_shows_its_pilots_flights(board, evening, screens, draw):
    made, others = screens["now sure10"], screens["now sure3"]
    assert "53 of 400, most on the way to gate 2" in made
    assert "86 in 100 clean, in its test 87, 3 gave up" in made
    assert 'data-pick="track" aria-label="Track"><option value="track1" selected>' in made
    assert "|25 % of its laps|for " in words(panel(others, "crashes")) and "Being flown" in others
    on_track2 = {}
    for key in ("sure10", "sure3", "sure0"):
        told = model(board, evening, "now", key, run=board.run(key, evening))
        told["picks"]["track"] = "track2"
        on_track2[key] = told
    drawn = draw(on_track2)
    assert 'data-make="track2"' in drawn["sure10"]
    # While a flight is being asked for, its button says so, and that of no other track does.
    asked = draw({on: on_track2["sure10"] | {"asked": on} for on in ("track2", "track1")})
    assert 'data-make="track2" aria-busy="true"' in asked["track2"]
    assert "aria-busy" not in asked["track1"] and "aria-busy" not in drawn["sure10"]
    assert "Waits its turn" in panel(drawn["sure3"], "crashes")
    assert "the pilot would not fly" in drawn["sure0"]
    assert "|Try again|" in words(panel(drawn["sure0"], "crashes"))
    # One without a test has none of it, and every training has its card on Pilots.
    assert not panel(screens["now wild"], "crashes") and not panel(screens["now early"], "crashes")
    assert len(cards(screens["pilots"])) == 16  # a log of tests is none


def cards(screen: str) -> dict[str, str]:
    """What stands on each card of Pilots, by the key of its training and in their order."""
    found = {}
    for card in re.split(r'<div class="pc(?=[ "])', screen)[1:]:
        marks, _, holds = card.partition(">")
        found[there(re.search(r'data-row="([^"]+)"', marks))[1]] = holds.split("</p></div>")[0]
    return found


def plate_of(screen: str) -> str:
    """The plate at the top left of a screen, which says what it is about."""
    return there(re.search(r'<section class="plate".*?</section>', screen))[0]


def test_each_training_has_a_card_that_says_how_its_pilot_flew_the_track(screens):
    pilots = screens["pilots"]
    assert pilots.startswith('<div class="page pilots as-one"')
    found = cards(pilots)
    keys = list(found)
    # Those that are at it or wait stand first. Then come those that flew the track, the cleanest
    # first and each with its place among them, and then the rest.
    at_it = {"fresh", "through", "flat", "wild", "far0", "silent", "lost", "far2"}
    assert (set(keys[:8]), keys[8:13]) == (at_it, ["far1", "sure10", "sure3", "sure0", "faster"])
    assert set(keys[13:]) == {"broke", "old", "early"}
    places = [re.findall(r'<i class="place">(\d*)</i>', found[key]) for key in keys]
    assert places == [[""]] * 8 + [[str(place)] for place in range(1, 6)] + [[""]] * 3
    # A card says the two things that count there: how many of its drones flew clean, and how
    # long three laps took, beside the best human's.
    said = words(found["sure10"])
    assert said.startswith("|2|sure10|Standard|87.2|% flew clean|9.26|s, three laps|1.41 s faster|")
    assert "|all 3 tracks|77.8 %|" in said
    assert 'title="872 of 1,000 flew clean"' in found["sure10"]
    assert words(found["faster"]).endswith("|today, from sure0|")  # what it went on from
    # One that has no result says why, in the words that Now has for what it is doing.
    why = {key: re.findall(r'<p class="pc-none">([^<]+)</p>', one) for key, one in found.items()}
    assert why["sure10"] == []
    assert (why["fresh"], why["through"]) == (["Starting"], ["Being tested"])
    assert re.fullmatch(r"Still learning, 55 %, tested in \d+ \w+", why["wild"][0])
    assert (why["silent"], why["lost"]) == (["Stalled at 35 %"], ["Out of touch at 55 %"])
    assert (why["far2"], why["broke"]) == (["Waits for its turn"], ["Failed"])
    assert (why["old"], why["early"]) == (["Cut short"], ["Cut short at 15 %"])
    # The standard pilot is marked until another is: its card stands out, and the plate and the
    # panel beside the cards are of it.
    assert re.findall(r'<div class="pc on" data-row="(\w+)"', pilots) == ["sure10"]
    assert re.findall(r'data-pilot="(\w+)" aria-current="true"', pilots) == ["sure10"]
    assert words(plate_of(pilots)) == "|sure10|Standard|77.8 %|Fly uses it|"
    beside = panel(pilots, "pilot")
    assert "|S6 Track 1|87.2 %|9.26 s|human 10.67|" in words(beside)
    assert "|On S6 Track 1|128 of 1,000 didn't finish|" in words(beside)
    assert words(beside).endswith("|Open training|Flights|")
    assert 'data-watch="sure10"' in beside and 'href="/flights#pilot=sure10"' in beside
    assert "|5 tested, 16 trained|" in words(pilots)


def test_a_pilot_that_is_marked_stands_beside_the_others_with_all_of_its_tests(screens):
    marked = screens["pilots marked"]
    assert re.findall(r'<div class="pc on[^"]*" data-row="(\w+)"', marked) == ["faster"]
    # It is held against the standard pilot. That one flies under a name of its own, and is
    # called here by the training that made it: the card that wears "Standard".
    assert words(plate_of(marked)) == "|faster|Worse|76.0 %|fewer finish or slower against sure10|"
    beside = panel(marked, "pilot")
    assert words(beside).startswith("|Pilot|Worse|Flew clean|is sure10|S6 Track 1|84.0 %|")
    assert '<s style="left:87.2%"></s>' in beside  # where that one is, on the bar of each track
    assert "|Goes on from|sure0|" in words(beside)
    assert "|On S6 Track 1|160 of 1,000 didn't finish|" in words(beside)


def test_a_training_without_a_test_says_on_pilots_what_now_says_of_it(board, machines, draw):
    told = model(board, machines, "pilots", pilots=board.pilots(machines))
    asked = ("silent", "wild", "far2", "broke")
    drawn = draw({key: told | {"picks": told["picks"] | {"pilot": key}} for key in asked})
    assert {name: faults(screen) for name, screen in drawn.items() if faults(screen)} == {}
    plates = {key: plate_of(screen) for key, screen in drawn.items()}
    assert words(plates["silent"]).startswith("|silent|Stalled|35 %|Silent for ")
    assert 'class="state red"' in plates["silent"]
    assert "It should print every 10 s." in plates["silent"]  # why, for a pointer that rests on it
    assert words(plates["wild"]) == "|wild|Learning|55 %|Update 55 of 100|"
    assert words(plates["far2"]) == "|far2|Waiting|No numbers yet, on Cluster|"
    assert words(plates["broke"]).startswith("|broke|Failed|10 %|")
    for key in asked:  # its training can be opened, and there are no flights of it to look at
        beside = panel(drawn[key], "pilot")
        assert f'data-watch="{key}"' in beside and "/flights#pilot=" not in beside
    assert "|Stalled at 35 %|" in words(panel(drawn["silent"], "pilot"))


def test_a_detector_has_a_card_that_says_that_nothing_flies_it(board, evening, draw):
    told = model(board, evening, "pilots", pilots=board.pilots(evening))
    over = {"kind": "detector", "state": "finished", "banner": "Finished", "look": "g"}
    for run in told["state"]["runs"]:  # one that finds the joints of the pipes: it is no pilot
        run.update(over if run["key"] == "old" else {"kind": run["kind"]})
        run.update({"kind": "detector"} if run["key"] == "wild" else {})
    drawn = draw({key: told | {"picks": told["picks"] | {"pilot": key}} for key in ("old", "wild")})
    assert {name: faults(screen) for name, screen in drawn.items() if faults(screen)} == {}
    found = cards(drawn["old"])
    assert "|A detector: it is not flown|" in words(found["old"])
    assert re.search(r"\|Still learning, 55 %, \d+ \w+ left\|", words(found["wild"]))
    assert "|Not tested|" not in words(found["old"]) and "tested in" not in found["wild"]
    assert words(plate_of(drawn["old"])).startswith("|old|Detector|")
    assert words(panel(drawn["old"], "pilot")).startswith("|Detector|Finished|")


def test_on_all_tracks_every_test_stands_in_a_wall_under_the_best_human(screens):
    every = screens["pilots all"]
    assert every.startswith('<div class="page pilots as-all"')
    wall = panel(every, "pilots-of").partition('<div class="scroll table wall"')[2]
    heads = re.findall(r'<button class="c[^"]*" data-track="(\w+)" aria-pressed="(\w+)"', wall)
    assert heads == [("track1", "true"), ("track2", "false"), ("unseen", "false")]
    best = [f"{records(track)[0]['s']:.2f} s" for track in ("track1", "track2")]
    assert f"|Best human, three laps|{best[0]}|{best[1]}|\u2013|" in words(wall)
    # Every test stands behind its number: of sure0, sure3, sure10, faster and far1, which were
    # all tested alike, and of the one that was tested by hand.
    rows = re.findall(r'<div class="tr[^"]*" data-row="(\w+)"><div class="whose">', wall)
    assert sorted(rows) == ["far1", "faster", "sure0", "sure10", "sure3"]
    assert wall.count('<button class="test ') == 5 * 3 + 1
    groups = re.findall(
        r'<div class="group"><span class="cut">([^<]+)</span><span>(\d)</span>', wall
    )
    assert [(says.split(",")[0], n) for says, n in groups] == [
        ("Flies by its camera", "5"),
        ("Tested by hand", "1"),
    ]
    assert "|sure10|Standard|" in words(wall)
    # A test that ended no training is no training: nothing marks it, and it has no tick.
    by_hand = wall.split("Tested by hand")[1]
    assert "data-tick" not in by_hand and "data-pilot" not in by_hand
    assert re.findall(r'<button class="test \w+" data-track="(\w+)"', by_hand) == ["track2"]
    assert words(by_hand).startswith("|1|by hand|\u2013|70.0|9.50|")  # it flew the second only
    # While something narrows the pilots it is not shown, for it is none of them.
    few = screens["pilots narrowed all"]
    assert "Tested by hand" not in few and few.count('<button class="test ') == 5 * 3
    assert "|5 of 16: Finished, 65 % and up|" in words(few)


def test_over_time_each_training_is_drawn_with_the_way_that_led_to_it(screens):
    over, other = screens["pilots time"], screens["pilots ticked time"]
    assert over.startswith('<div class="page pilots as-time"')
    story = panel(over, "pilots-of")
    # Each training has a dot to be pressed, but for one that waits: it has not been anywhere.
    dots = re.findall(r'class="dot-of" data-line="([^"]+)"', story)
    assert len(dots) == 15 and "far2" not in dots
    assert "|The line of sure10|" in words(story) and "|never tested|" in words(story)
    # Under them is the way to the marked one, step by step. One from scratch is its only step.
    steps = r'<button class="leg( on)?" data-pilot="(\w+)"'
    assert re.findall(steps, story) == [(" on", "sure10")]
    says = "|The way to sure10, step by step|what was new in each, and what it gave on S6 Track 1."
    assert says + " Best human 10.67 s|sure10|today|87.2|%|9.26 s|" in words(story)
    assert "|j|k|along its way|" in words(story)
    # faster went on from sure0. Its step says what that gave: fewer flew clean, in the same time.
    way = panel(other, "pilots-of")
    assert re.findall(steps, way) == [("", "sure0"), (" on", "faster")]
    step = way.split('data-pilot="faster" aria-current="true">')[1].split("</button>")[0]
    assert words(step) == "|faster|today|84.0|%|\u22122.3|9.26 s|0.00|no new settings|"
    assert '<b class="bad">\u22122.3</b>' in step


def test_the_pilots_that_are_ticked_are_held_against_each_other_under_the_others(screens):
    assert not panel(screens["pilots"], "held-of")  # nothing is ticked there
    three = screens["pilots ticked"]
    box = panel(three, "held-of")
    # Each has a number and a colour, and says what it did on the track that is shown.
    name = (
        r'<button data-pilot="(\w+)" aria-pressed="(\w+)" title="\1: ([^"]+)"><b class="no (\w+)">'
    )
    assert re.findall(name, box) == [
        ("sure10", "true", "87.2 % flew clean, three laps in 9.26 s", "lilac"),
        ("sure0", "false", "86.3 % flew clean, three laps in 9.26 s", "lime"),
        ("faster", "false", "84.0 % flew clean, three laps in 9.26 s", "cyan"),
    ]
    assert "|On S6 Track 1|1|sure10|87.2|%|9.26|s|2|sure0|86.3|%|" in words(box)
    # Each can be unticked alone, and all of them at once.
    assert re.findall(r'class="untick" data-drop="(\w+)"', box) == list(TICKED)
    assert box.count("data-clear") == 1
    # Of a setting that they don't share each value stands once, with the numbers of those
    # that have it.
    assert "|A metre of doubt where it is costs|1|10 points a second|2|3|nothing|" in words(box)
    assert "|3 settings differ, all else is the same|" in words(box)
    # Their cards stay where they stand, and wear the same numbers and colours.
    assert list(cards(three)) == list(cards(screens["pilots"]))
    worn = (
        r'<div class="pc(?: on)? held (\w+)" data-row="(\w+)"><div class="pc-top"><b class="no \1">'
    )
    assert set(re.findall(worn, three)) == {
        ("lilac", "sure10"),
        ("lime", "sure0"),
        ("cyan", "faster"),
    }
    ticks = r'data-tick="(\w+)" aria-label="Compare \1" checked>'
    assert sorted(re.findall(ticks, three)) == sorted(TICKED)
    # So do their rows in the wall, and the box stands under each of the three looks.
    in_the_wall = re.findall(ticks + r'<b class="no (\w+)">', screens["pilots ticked all"])
    assert set(in_the_wall) == {("sure10", "lilac"), ("sure0", "lime"), ("faster", "cyan")}
    for look in ("all", "time"):
        assert panel(screens[f"pilots ticked {look}"], "held-of").count("data-drop") == 3, look
    # The one that is marked stands out among them.
    on = r'<span class="held-one on"><button data-pilot="(\w+)"'
    assert re.findall(on, panel(screens["pilots marked"], "held-of")) == ["faster"]
    # In place of what differs: how they learned, curve over curve, by update or by the hour.
    learning = panel(screens["pilots learning"], "held-of")
    assert 'data-part="learning" aria-pressed="true"' in learning
    assert 'data-fit="curves" data-read="curves"' in learning
    assert re.findall(r'<select data-pick="(\w+)"', learning) == ["measure", "across"]
    assert [key for key, on, _ in re.findall(CHOICE, learning) if on] == ["reward", "update"]


def test_the_box_of_the_ticked_waits_for_an_answer_that_is_of_just_those(board, evening, draw):
    now = evening
    told = model(board, now, "pilots", pilots=board.pilots(now))
    two = told["picks"] | {"compare": ["sure10", "sure0"]}
    alone = told["picks"] | {"compare": ["sure10"]}
    models = {
        "no answer yet": told | {"picks": two},
        "of others": told | {"picks": two, "compare": board.compare(["sure10", "faster"], now)},
        "of these": told | {"picks": two, "compare": board.compare(["sure10", "sure0"], now)},
        "one is gone": told | {"picks": two | {"compare": ["sure10", "gone", "sure0"]}},
        "alone": told | {"picks": alone, "compare": board.compare(["sure10"], now)},
    }
    models["alone, what differs"] = models["alone"] | {"picks": alone | {"part": "differs"}}
    drawn = {name: panel(screen, "held-of") for name, screen in draw(models).items()}
    assert {name: faults(box) for name, box in drawn.items() if faults(box)} == {}
    # After a tick the page is drawn before the dashboard has answered. The names are there at
    # once, and what is said of them when the answer is of just them.
    for name in ("no answer yet", "of others", "one is gone"):
        assert re.findall(r'data-drop="(\w+)"', drawn[name]) == ["sure10", "sure0"], name
        assert drawn[name].endswith('<div class="in"></div></section>'), name
        assert not re.search(r"\d settings? differ", words(drawn[name])), name
    assert "|1 setting differs, all else is the same|" in words(drawn["of these"])
    # One alone shows how it learned: two are needed to differ.
    assert 'data-part="learning" aria-pressed="true"' in drawn["alone"]
    assert "|Tick a second pilot, " in words(drawn["alone, what differs"])


def test_a_run_that_keeps_a_journal_shows_how_its_learning_goes(screens):
    learning, over = screens["now wild"], screens["curves sure10"]
    kept = ["change", "foreseen", "held", "miss", "pull"]
    for screen in (learning, over):
        # What it prints stands over the chart, and under "More" and in a panel what it learns by.
        assert re.findall(r'<button data-measure="(\w+)"', screen)[:5] == [
            "reward",
            "gates",
            "crashes",
            "gave_up",
            "speed",
        ]
        # The numbers of this moment stand below, and in their place on demand what it learns by.
        assert '<button data-moment="inner" aria-pressed="false">Learning' in panel(
            screen, "moment"
        )
    for name in ("learning wild", "learning sure10"):
        learns = panel(screens[name], "moment")
        assert re.findall(r'class="tile learnt \w+" data-measure="(\w+)"', learns) == kept
        assert "|Judge's error|" in words(learns)
    healthy = panel(learning, "healthy")
    assert healthy.count('<div class="check') == 7
    for check in ("Updates are gentle", "The judge foresees"):
        assert f"|{check}|" in words(healthy)

    three = panel(screens["pilots learning"], "held-of")  # of which sure10 kept a journal
    assert "|Judge's error|" in words(three)
    for name in ("now flat", "curves sure3", "pilots ticked"):  # nothing of a journal there
        assert "Judge's error" not in screens[name], name
    assert panel(screens["now flat"], "healthy").count('<div class="check') == 5


def test_what_a_run_was_told_and_what_it_left_stand_in_a_drawer(board, machines, tmp_path):
    names = {run["name"]: run["key"] for run in board.state(machines)["runs"]}
    told = [board.run(names[name], machines) for name in ("sure10", "far0", "far2", "old")]
    told.append(board.run("faster", machines))
    given = tmp_path / "runs.json"
    given.write_text(json.dumps(clean(told)), encoding="utf-8")
    drawn = answer(tmp_path, TOLD, str(given))
    assert [faults(screen) for parts in drawn for screen in parts] == [[]] * 20
    (own, tried, origin, output), far, waits, old, faster = drawn
    assert "|Its code|commit 0abc123|" in words(origin)
    assert "|air65 train-circuit --out runs/p.pt --updates 3000|" in words(own)
    assert re.search(r'title="Its journal of the learning">sure10.journal</span>', output)
    # Of its settings those can be asked for alone that its sister runs don't share.
    assert "33 settings, of which 5 are its own" in own
    assert (tried.count('<div class="tr tried">'), tried.count('<div class="tr">')) == (5, 0)
    assert own.count('<div class="tr">') == 33 - 5
    assert "|A metre of doubt where it is costs|10 points a second|" in words(tried)
    # Beside each stands what the run that it went on from was told.
    assert "|Setting|faster|sure0|" in words(faster[0])
    assert "|Updates to do|50|100|" in words(faster[0])
    # One on another machine says what became of it there, and one that waits how it was sent.
    assert "|Runs on|gpu04|" in words(far[2])
    assert 'data-copy="command"' in waits[0]
    assert "It saved no settings" in old[0]


def test_a_verdict_is_one_word_and_says_against_which_run(board, evening, draw):
    now = evening
    detail = board.run("sure10", now)
    row = detail["result"]["against"][0]
    said = {"better": "Yes", "worse": "No", "mixed": "Mixed", "same": "Same"}
    said |= {"unlike": "Unlike", "unknown": "Unknown"}
    assert said.keys() == VERDICTS.keys()
    models = {}
    for kind in said:
        held = row | {"judged": row["judged"] | {"verdict": kind}}
        told = detail | {"result": detail["result"] | {"against": [held]}}
        models[kind] = model(board, now, "now", "sure10", run=told)
    alone = detail | {"result": detail["result"] | {"against": [row | {"judged": None}]}}
    models["alone"] = model(board, now, "now", "sure10", run=alone)  # that flew no track of its
    # Pilots says it of each against the standard pilot: in the wall, and of the marked one.
    for kind in said:
        judged = json.loads(json.dumps(clean(board.pilots(now))))
        rows = [row for group in judged["groups"] for row in group["rows"]]
        next(row for row in rows if row["key"] == "sure3")["against"]["verdict"] = kind
        models[f"wall {kind}"] = model(board, now, "pilots", pilots=judged)
        models[f"wall {kind}"]["picks"] |= {"look": "all", "pilot": "sure3"}
    drawn = draw(models)
    assert {name: faults(screen) for name, screen in drawn.items() if faults(screen)} == {}
    for kind, word in said.items():
        better = words(panel(drawn[kind], "better"))
        assert better.startswith(f"|Better?|against {row['name']}|{word}|"), kind
    assert "|None|No track in common|" in words(panel(drawn["alone"], "better"))
    walls = {"better": "Better", "worse": "Worse", "mixed": "Mixed", "same": "Same"}
    for kind in said:  # where no verdict can be given, none is drawn
        screen = drawn[f"wall {kind}"]
        whose = screen.split('data-row="sure3"><div class="whose">')[1].split('<div class="c')[0]
        flags = re.findall(r'<span class="flag \w+">(\w+)</span>', whose)
        assert flags == ([walls[kind]] if kind in walls else []), kind
        assert words(plate_of(screen)).startswith(f"|sure3|{walls.get(kind, 'Other test')}|"), kind


def test_up_to_eight_pilots_are_ticked_and_a_ninth_has_to_wait(board, machines, draw):
    now = machines
    told = model(board, now, "pilots", pilots=board.pilots(now))
    keys = [run["key"] for run in told["state"]["runs"]]
    eight = told["picks"] | {"compare": keys[:8]}
    drawn = draw(
        {
            "cards": told | {"picks": eight},
            "wall": told | {"picks": eight | {"look": "all", "compare": keys[-8:]}},
            "seven": told | {"picks": eight | {"compare": keys[:7]}},
        }
    )
    assert {name: faults(screen) for name, screen in drawn.items() if faults(screen)} == {}
    tick = r'data-tick="([^"]+)" aria-label="[^"]+"( checked)?( disabled title="Up to 8 at once")?>'
    for name, some in (("cards", keys[:8]), ("wall", keys[-8:])):
        ticks = re.findall(tick, drawn[name])
        assert len(ticks) == (16 if name == "cards" else 5), name
        assert {key for key, on, _ in ticks if on} == set(some) & {key for key, *_ in ticks}, name
        # With eight there is no room for a ninth: the others can't be ticked, and say why.
        assert all(bool(on) != bool(full) for _, on, full in ticks), name
        assert re.findall(r'data-drop="([^"]+)"', drawn[name]) == some, name
    assert "disabled" not in "".join(full for *_, full in re.findall(tick, drawn["seven"]))
    # Each wears its number, in the order that they were ticked in.
    numbers = re.findall(r'<b class="no (\w+)">(\d)</b><b class="cut">', drawn["cards"])
    assert [n for _, n in numbers] == list("12345678")
    assert len({colour for colour, _ in numbers}) == 8


def test_the_pilots_are_shown_in_one_of_three_ways_and_a_box_opens_the_tracks(screens):
    way = r'<button data-look="(\w*)" aria-pressed="(\w+)">([\w ]+)</button>'
    box = '<button class="choice slim first" data-open="tracks" aria-haspopup="dialog">'
    shown = {"pilots": "", "pilots all": "all", "pilots time": "time"}
    says = {}
    for name, look in shown.items():
        assert screens[name].startswith(f'<div class="page pilots as-{look or "one"}"'), name
        head = panel(screens[name], "pilots-of").split('<div class="narrow"')[0]
        found = re.findall(way, head)
        assert [word for *_, word in found] == ["One track", "All tracks", "Over time"], name
        assert [key for key, on, _ in found if on == "true"] == [look], name
        # One box says the track that is shown and opens all there are. The wall has every
        # track: there its headings choose.
        assert (box in head) == (look != "all"), name
        assert ("|Track|S6 Track 1|T|" in words(head)) == (look != "all"), name
        says[name] = there(re.search(r'<span class="h-says cut">([^<]+)</span>', head))[1]
        # An order is chosen where they stand in one: on one track.
        assert ('id="pick-order"' in screens[name]) == (look == ""), name
    assert says == {
        "pilots": "the cleanest first",
        "pilots all": "flew clean in %, and three laps in seconds",
        "pilots time": "each training goes on from an earlier one",
    }


def test_the_dialog_of_tracks_says_of_each_who_flew_it(board, evening, tmp_path):
    first = model(board, evening, "pilots", pilots=board.pilots(evening))
    other = first | {"picks": first["picks"] | {"track": "track2", "pilot": "faster"}}
    given = tmp_path / "models.json"
    given.write_text(json.dumps({"first": first, "other": other}), encoding="utf-8")
    dialogs = answer(tmp_path, PICKS, str(given))
    # It opens on the track that is shown: the first that the standard pilot flew, or the chosen.
    assert {name: told["chosen"] for name, told in dialogs.items()} == {
        "first": "track1",
        "other": "track2",
    }
    poster = r'<button class="poster (\w+)" data-track="(\w+)" aria-pressed="(\w+)"( data-marked)?'
    for name, told in dialogs.items():
        opens, found = told["opens"], told["found"]
        # The one in use is pressed, marked and says so; each of the others says who flew it.
        posters = re.findall(poster, opens)
        pressed = [(track, bool(mark)) for _, track, on, mark in posters if on == "true"]
        assert pressed == [(told["chosen"], True)], name
        assert len({colour for colour, *_ in posters}) == len(posters) <= 6, name
        assert opens.count('<i class="big chosen">Chosen</i>') == 1, name
        assert " tested" in words(opens), name
        # What it holds: its name, the seasons, a field to look in, what shuts it, and the keys.
        assert opens.startswith('<header><h2 class="big">'), name
        assert re.search(r'<button data-season="\w+" aria-pressed="true">', opens), name
        assert 'id="t-find"' in opens and "data-shut" in opens, name
        assert 'data-picks="' + told["chosen"] + '"' in opens and "|Keep it|" in words(opens), name
        assert "|h|j|k|l|move|Enter|pick|" in words(opens), name
        # Words that are looked for leave those that have them, of any season.
        assert "|1 found|" in words(found) and 'data-track="track2"' in found, name
        assert not re.search(r'data-season="\w+" aria-pressed="true"', found), name
        assert faults(opens) == [] and faults(found) == [], name
    # Beside the posters stands the best human's time on the track, and the marked pilot's.
    assert "|Best human|12.47|faster|10.62|" in words(dialogs["other"]["opens"])
    assert "|Pilots tested on it|4|Cleanest|sure3, 87.8 %|" in words(dialogs["other"]["opens"])


# Opens the dialog of tracks on a season of ten, with the page's own code, and reads what its foot
# says of those that are out of sight: as it opens, and once its list was moved to its end. A
# poster of which less than half is in sight counts as out of sight. A browser tells of a move with
# its next picture, which a page that is only read never gets: here the list is told of it by hand.
RESTS = """
import {choosing} from "./track-picker.js";
import {dialog} from "./dialogs.js";
const tracks = Array.from({length: 10}, (_, i) => ({id: `t${i + 1}`, number: i + 1, season: 1,
  title: `Season 1, Track ${i + 1}`, short: `S1 T${i + 1}`, gates: 12}));
const box = dialog("f-tracks", "Tracks");
choosing(box, {known: () => tracks, chosen: () => "t1", picked() {}}).open();
const list = box.querySelector(".posters");
const told = () => {
  const edge = list.getBoundingClientRect().bottom, at = one => one.getBoundingClientRect();
  return {says: box.querySelector("[data-rest]").textContent, shown: list.children.length,
    under: [...list.children].filter(one => at(one).top > edge - at(one).height / 2).length};
};
const opens = told();
list.scrollTop = list.scrollHeight;
list.dispatchEvent(new Event("scroll"));
document.title = JSON.stringify({opens, moved: told()});
"""


@pytest.mark.skipif(BROWSER is None, reason="needs Chrome to lay the dialog out")
@pytest.mark.parametrize(("window", "under"), [("1280,800", 2), ("1000,768", 4), ("500,844", 0)])
def test_the_dialog_of_tracks_says_how_many_lie_under_what_is_in_sight(tmp_path, window, under):
    """A season can have more tracks than a window shows at once. The foot says how many more
    there are, as the dialog of flights does, and no longer once they have come into sight."""
    # The page's own code is read from its folder, which a page that is a file may not do unasked.
    found = measured(tmp_path, window, "", RESTS, flags=("--allow-file-access-from-files",))
    opens, moved = found["opens"], found["moved"]
    assert opens["shown"] == 10
    assert opens["under"] > 0 and opens["says"] == f"{opens['under']} more", found
    assert under in (0, opens["under"]), found  # how many, where the window says so
    assert moved["under"] == 0 and moved["says"] == "", found


# Opens the dialog of tracks on two seasons of ten with the last track of the first in use, moves
# its list to the top again and then to its end, and presses the other season. Each time: which
# poster is marked, by how much it reaches out of the list above and under it, and how far the
# list is moved.
STAYS = """
import {choosing} from "./track-picker.js";
import {dialog} from "./dialogs.js";
const tracks = Array.from({length: 20}, (_, i) => ({id: `t${i + 1}`, number: i % 10 + 1,
  season: i < 10 ? 1 : 2, title: `Season ${i < 10 ? 1 : 2}, Track ${i % 10 + 1}`,
  short: `S${i < 10 ? 1 : 2} T${i % 10 + 1}`, gates: 12}));
const box = dialog("f-tracks", "Tracks");
choosing(box, {known: () => tracks, chosen: () => "t10", picked() {}}).open();
const list = () => box.querySelector(".posters");
const told = () => {
  const frame = list().getBoundingClientRect(), on = box.querySelector("[data-marked]");
  const at = on.getBoundingClientRect();
  return {marked: on.dataset.track, above: Math.round(frame.top - at.top),
    under: Math.round(at.bottom - frame.bottom), moved: Math.round(list().scrollTop),
    says: box.querySelector("[data-rest]").textContent,
    seasons: box.querySelectorAll("[data-season]").length};
};
const opens = told();
list().scrollTop = list().scrollHeight;
box.querySelector("[data-season]:not([aria-pressed=true])").click();
document.title = JSON.stringify({opens, other: told()});
"""


@pytest.mark.skipif(BROWSER is None, reason="needs Chrome to lay the dialog out")
@pytest.mark.parametrize("page", [(1000, 768), (1400, 790)])
def test_the_dialog_of_tracks_keeps_the_marked_track_in_sight(tmp_path, page):
    """The track in use can lie under what a window shows of its season, and the list stays where
    it was moved to when another season's posters are drawn in it: the dialog opened without its
    marked track, and another season began at its end. Now it opens with the track in use in
    sight, and another season begins at its top."""
    flags = ("--allow-file-access-from-files",)  # the page's own code is read from its folder
    found = measured(tmp_path, window(*page), "", STAYS, flags=flags)
    opens, other = found["opens"], found["other"]
    assert opens["seasons"] == 2 and opens["marked"] == "t10"
    assert opens["moved"] > 0 and opens["above"] <= 0 and opens["under"] <= 1, found
    assert opens["says"] == "", "the last of ten is marked: none lies under it"
    assert other["marked"] == "t11" and other["moved"] == 0 and other["above"] <= 0, found
    assert other["says"].endswith(" more"), found


def test_what_is_not_well_stands_there_before_the_checks_are_opened(board, machines, draw):
    told = model(board, machines, "now", "wild", run=board.run("wild", machines))
    ill = json.loads(json.dumps(told))
    ill["run"]["checks"][0] |= {"ok": False, "name": "Card too hot", "value": "86 °C"}
    drawn = draw({"well": told, "ill": ill})
    well, bad = (words(panel(drawn[name], "healthy")) for name in ("well", "ill"))
    assert well.startswith(f"|Checks|All {len(told['run']['checks'])} well|")
    assert bad.startswith("|Checks|1 to look at|") and bad.endswith("|Card too hot|86 °C|")


def test_a_track_counts_once_in_how_many_are_better_and_worse(board, evening, draw):
    now = evening
    detail = board.run("sure10", now)
    row = detail["result"]["against"][0]
    some = {"better": (1, 0), "faster": (0, 1), "worse": (-1, 0), "both": (1, -1), "same": (0, 0)}
    one = row["judged"]["tracks"][0]
    tracks = [one | {"circuit": name, "finish": f, "speed": s} for name, (f, s) in some.items()]
    held = row | {"judged": row["judged"] | {"tracks": tracks}}
    told = detail | {"result": detail["result"] | {"against": [held]}}
    drawn = draw({"now": model(board, now, "now", "sure10", run=told)})["now"]
    better = words(panel(drawn, "better"))
    assert "|2 tracks better|" in better and "|1 worse, 1 mixed|" in better


def test_the_wall_of_pilots_is_in_the_order_of_a_track_that_was_chosen(board, evening, draw):
    now = evening
    told = board.pilots(now)
    first = told["groups"][0]["rows"]
    track = next(iter(first[0]["tracks"]))
    models = {name: model(board, now, "pilots", pilots=told) for name in ("as told", "sorted")}
    for name, held in models.items():
        held["picks"] |= {"look": "all", "track": track if name == "sorted" else ""}

    def share(row: dict[str, Any]) -> float:
        return row["tracks"][track]["share"] if track in row["tracks"] else -1.0

    def mean(row: dict[str, Any]) -> float:
        return sum(test["share"] for test in row["tracks"].values()) / len(row["tracks"])

    by = {"as told": mean, "sorted": share}  # until one is chosen, the cleanest over all tracks
    assert [row["key"] for row in sorted(first, key=mean)] != [
        row["key"] for row in sorted(first, key=share)
    ]
    for name, screen in draw(models).items():
        assert faults(screen) == []
        rows = re.findall(r'class="whole" data-pilot="([^"]+)"', panel(screen, "pilots-of"))
        those = sorted(first, key=by[name], reverse=True)
        assert rows[: len(first)] == [row["key"] for row in those], name
        # The heading of the track that they are in the order of says so, with an arrow.
        head = there(
            re.search(rf'data-track="{track}" aria-pressed="true"[^>]*>([^<]+)(<svg)?', screen)
        )
        assert bool(head[2]) == (name == "sorted"), name


def test_the_run_that_one_is_held_against_can_be_chosen(board, evening, draw):
    told = model(board, evening, "now", "sure10", run=board.run("sure10", evening))
    other = told | {"picks": told["picks"] | {"than": "sure0"}}
    drawn = draw({"first": told, "other": other})
    for name, key in (("first", "sure3"), ("other", "sure0")):
        better = panel(drawn[name], "better")
        assert [key for key, on, _ in re.findall(CHOICE, better) if on] == [key]


def test_what_was_chosen_on_a_screen_is_what_it_draws(board, evening, draw):
    now = evening
    models = {
        "now": model(board, now, "now", "wild", run=board.run("wild", now)),
        "pilots": model(board, now, "pilots", "wild", pilots=board.pilots(now)),
    }
    models["inner"] = json.loads(json.dumps(models["now"]))
    models["now"]["picks"]["measure"] = "crashes"
    models["inner"]["picks"] |= {"measure": "foreseen", "moment": "inner"}  # one of its journal's
    models["pilots"]["picks"] |= {"track": "track2", "look": "time", "pilot": "sure3"}
    models["held"] = model(board, now, "pilots", compare=board.compare(list(TICKED), now))
    models["held"]["picks"] |= {"compare": list(TICKED), "across": "hours", "part": "learning"}
    models["held"]["picks"] |= {"measure": "gates", "order": "name", "find": "sure"}
    drawn = draw(models)
    marked = r'<button class="pick on" data-watch="(\w+)"'
    assert re.findall(marked, drawn["now"]) == ["wild"]
    assert "|Crashes|" in words(panel(drawn["now"], "curve"))[:9]
    assert 'data-measure="crashes" aria-pressed="true"' in drawn["now"]
    # One of the numbers of its journal has no tab of its own. "More" is lit and keeps its name, so
    # that the tabs stay where they are: the chart's head and the menu's pressed line say which.
    assert '<summary class="on">More<svg' in drawn["inner"]
    assert '<button data-measure="foreseen" aria-pressed="true">' in drawn["inner"]
    assert "|Foreseen|" in words(panel(drawn["inner"], "curve"))[:12]
    assert (
        'class="tile learnt cyan on" data-measure="foreseen" aria-pressed="true"' in drawn["inner"]
    )
    # On Pilots: how they are shown, the track in the box that opens all tracks, and the pilot.
    assert '<button data-look="time" aria-pressed="true">' in drawn["pilots"]
    assert "|Track|S6 Track 2|T|" in words(drawn["pilots"])
    assert words(plate_of(drawn["pilots"])).startswith("|sure3|")
    assert re.findall(r'class="leg on" data-pilot="(\w+)"', drawn["pilots"]) == ["sure3"]
    # And of those that are ticked: what is shown of them, of which number, along what.
    box = panel(drawn["held"], "held-of")
    assert 'data-part="learning" aria-pressed="true"' in box
    assert [key for key, on, _ in re.findall(CHOICE, box) if on] == ["gates", "hours"]
    assert 'value="sure"' in drawn["held"]
    order = there(
        re.search(r'<select id="pick-order" data-pick="order">.*?</select>', drawn["held"])
    )
    assert [key for key, on, _ in re.findall(CHOICE, order[0]) if on] == ["name"]
    assert {name: faults(screen) for name, screen in drawn.items() if faults(screen)} == {}


def test_a_training_that_got_a_little_slower_is_drawn_a_little_lower(board, left, draw):
    left.run("p", replace(LESSON, updates=10), then=flew(left, 863, 874))
    now = left.look()[1]
    detail = board.run("p", now)
    detail["series"]["speed"] = [0.6, 0.6, 0.5]  # its three lines: a sixth slower at the last
    models = {name: model(board, now, "now", "p", run=detail) for name in ("speed", "gates")}
    for name, told in models.items():
        told["picks"] |= {"view": "curves", "measure": name}
    drawn = draw(models)
    # In its tile each column is as high as the number is: at the last five sixths of the others.
    small = panel(drawn["speed"], "moment").split('data-measure="speed"')[1].split("</button>")[0]
    stacks = there(re.search(r"<svg.*?</svg>", small))[0]
    assert "fill" in stacks
    # And its chart reaches down to nothing, which the chart of another number does not.
    nothing = r'<div class="lab r" style="right:\d+px;top:\d+px">0</div>'
    assert re.search(nothing, panel(drawn["speed"], "curve"))
    assert not re.search(nothing, panel(drawn["gates"], "curve"))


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
    # From scratch a crash costs more as a training goes. That makes three marks, and
    # where two are too close for one line, what the second says stands a line lower.
    grows, shrink = "A crash costs more from here", "Steps and trying out shrink from here"
    full = "A crash costs the full 5 points"
    tops = [line_of(says, drawn["scratch"]) for says in (grows, shrink, full)]
    assert tops[:2] == [16, 33]
    for says in (grows, shrink, full):  # and the marks themselves say it to a pointer
        assert f"<title>{says}</title>" in drawn["scratch"]
    # One that goes on from a pilot has the one mark.
    assert line_of(shrink, drawn["on"]) == 16
    assert f"<title>{shrink}</title>" in drawn["on"]


def test_with_nothing_learning_the_list_on_now_is_narrowed_by_what_is_typed(board, left, draw):
    """The page that says that nothing learns drew its list without the words in the field: they
    stood there, and every pilot stayed listed."""
    left.run("early", LESSON)
    left.run("late", replace(LESSON, seed=1))
    then = time.time()
    os.utime(left.folder / "early.log", (then - 3600.0, then - 3600.0))
    state = board.state(then)
    told = model(board, then, "now", run=board.run(state["lead"], then))
    told["picks"]["watch"] = ""
    typed = {"nothing": "", "a name": "early", "no name": "zzzz"}
    asked = {of: told | {"picks": told["picks"] | {"find": find}} for of, find in typed.items()}
    drawn = draw(asked)
    assert {of: faults(screen) for of, screen in drawn.items() if faults(screen)} == {}
    assert all("Nothing learns now" in screen for screen in drawn.values())
    lists = {of: panel(screen, "list") for of, screen in drawn.items()}
    listed = {of: re.findall(r'data-watch="([^"]+)"', part) for of, part in lists.items()}
    assert sorted(listed["nothing"]) == ["early", "late"]
    assert (listed["a name"], listed["no name"]) == (["early"], [])
    assert "|1 of 2|" in words(lists["a name"])
    assert "|No pilot is like that|" in words(lists["no name"])


def choices(screen: str, mark: str, of: str) -> list[tuple[str, str, bool]]:
    """What a drop-down over the list of runs offers: each choice with how many runs it would
    leave and whether it is the one that is chosen."""
    box = there(re.search(rf'<select id="pick-[\w-]+" data-{mark}="{of}">(.*?)</select>', screen))
    options = r'<option value="([^"]*)"( selected)? data-n="(\d+)">'
    return [(word, n, bool(on)) for word, on, n in re.findall(options, box[1])]


def test_the_cards_are_of_the_pilots_that_are_asked_for_in_the_order_that_is(board, evening, draw):
    asked: dict[str, dict[str, str]] = {
        "all": {},
        "learning": {"only": "state=learning"},
        "one kind": {"only": "group=Racing"},
        "finished, by name": {"only": "state=finished", "order": "name"},
        "the fastest": {"only": "state=finished", "order": "fast"},
        "the newest": {"order": "new"},
        "found": {"find": "finished SURE1"},
        "most of its drones": {"within": "clean=65:"},
        "a limit of its own": {"within": "clean=86.5:"},
        "on the other track": {"within": "clean=86.5:", "track": "track2"},
        "not found": {"find": "sure10 stalled"},
    }
    every = model(board, evening, "pilots", pilots=board.pilots(evening))
    for run in every["state"]["runs"]:
        if run["key"] == "faster":  # the one that fewest flew clean of is the quickest
            run["tests"][0]["run_s"] = 9.0
        if run["key"] == "old":  # and of all, this one was heard of last
            run["heard_at"] += 3600.0
    drawn = draw({name: every | {"picks": every["picks"] | picks} for name, picks in asked.items()})
    assert {name: faults(screen) for name, screen in drawn.items() if faults(screen)} == {}
    rows = {name: list(cards(screen)) for name, screen in drawn.items()}
    running = {"flat", "fresh", "silent", "through", "wild"}
    # Those that are at it come first, then those that flew the track, the cleanest first.
    assert (len(rows["all"]), set(rows["all"][:5])) == (12, running)
    assert rows["all"][5:9] == ["sure10", "sure3", "sure0", "faster"]
    assert set(rows["learning"]) == running
    assert set(rows["one kind"]) == {"fresh", "old"}
    assert rows["finished, by name"] == ["faster", "sure0", "sure3", "sure10"]
    assert rows["the fastest"] == ["faster", "sure10", "sure3", "sure0"]
    assert rows["the newest"][0] == "old"
    assert (rows["found"], rows["not found"]) == (["sure10"], [])
    # "Flew clean" is of the track that is shown, as the cards are.
    assert rows["most of its drones"] == ["sure10", "sure3", "sure0", "faster"]
    assert rows["a limit of its own"] == ["sure10", "sure3"]
    assert rows["on the other track"] == ["sure3", "sure0"]
    # What narrows them stands in one row over the cards. Each choice says how many it would
    # leave, and the box of one that narrows is marked.
    assert choices(drawn["learning"], "sift", "state") == [
        ("", "12", False),
        ("learning", "5", True),
        ("waiting", "0", False),
        ("finished", "4", False),
        ("cut", "2", False),
        ("failed", "1", False),
    ]
    kinds = [("", "5", True), ("Racing", "1", False), ("Unseen tracks", "4", False)]
    assert choices(drawn["learning"], "sift", "group") == kinds  # of what the state leaves
    marked = r'<div class="picker set"><label for="pick-[\w-]+">([^<]+)</label>'
    assert re.findall(marked, drawn["learning"]) == ["State"]
    assert re.findall(marked, drawn["all"]) == re.findall(marked, drawn["the newest"]) == []
    assert ("data-anew" in drawn["all"], "data-anew" in drawn["learning"]) == (False, True)
    assert "|4 tested, 12 trained|" in words(drawn["all"])
    assert "|5 of 12: Learning|" in words(drawn["learning"])
    # A number narrows in a few steps. A limit that is none of them, as an older address may
    # have it, is one more choice.
    steps = [("", "12", True), ("95:", "0", False), ("80:", "4", False), ("65:", "4", False)]
    assert choices(drawn["all"], "within", "clean")[:4] == steps
    assert choices(drawn["a limit of its own"], "within", "clean")[-1] == ("86.5:", "2", True)
    assert "|86.5 % and up|" in words(drawn["a limit of its own"])
    assert 'value="finished SURE1"' in drawn["found"]
    # The order is a drop-down of its own, and the head of the cards says it in words.
    order = r'<select id="pick-order" data-pick="order">.*?<option value="(\w*)" selected>([^<]+)<'
    by = {name: there(re.search(order, drawn[name])).groups() for name in drawn}
    assert by["all"] == ("", "Cleanest")
    assert by["the fastest"] == ("fast", "Fastest")
    assert by["finished, by name"] == ("name", "By name")
    says = r'<span class="h-says cut">([^<]+)</span>'
    assert there(re.search(says, drawn["the fastest"]))[1] == "the fastest first"
    # The place of each is its place among all that flew the track, whatever narrows them.
    places = re.findall(r'<i class="place">(\d*)</i>', drawn["a limit of its own"])
    assert places == ["1", "2"]
    assert re.findall(r'<i class="place">(\d*)</i>', drawn["the fastest"]) == ["1", "2", "3", "4"]
    # Where none is like that, it says how many there would be without each thing asked.
    assert "|No pilot is like that|Without|“sure10 stalled”|12 left|" in words(drawn["not found"])
    assert "|Show all 12|" in words(drawn["not found"])


def test_where_no_pilot_is_like_that_each_thing_asked_can_be_taken_back(screens):
    none = screens["pilots none"]
    assert cards(none) == {}
    asked = none.partition("none-like")[2]
    taken_back = re.findall(r'<button class="without \w+" data-(\w+)', asked)
    assert taken_back == ["only", "free", "forget"]
    said = "|Without|Failed|4 left|Without|65 % and up|still none|Without|“sure”|still none|"
    assert said in words(asked)
    assert "|Show all 16|" in words(asked)
    assert words(plate_of(none)) == "|0|pilots found|of 16|"
    assert "No pilot is marked" in panel(none, "pilot")
    # The drop-downs stay, to choose something else at once.
    assert choices(none, "sift", "state")[-1] == ("failed", "0", True)
    few = screens["pilots narrowed"]
    assert list(cards(few)) == ["far1", "sure10", "sure3", "sure0", "faster"]


def test_the_screens_say_which_machine_a_training_is_on(screens, board, machines, draw):
    far, here = screens["now far0"], screens["now wild"]
    place = words(panel(far, "place"))
    assert place.startswith("|Cluster|fetched ") and not panel(here, "place")
    assert "|Its card|A Card, 97 % busy, 61 °C|" in place
    for screen in (far, here):  # the others are counted under either
        others = words(panel(screen, "machines"))
        assert "|Cluster|1 running, 1 waiting, fetched " in others
        assert "|Laptop|1 running, no word since " in others
        runs = panel(screen, "list")
        for name, machine in (("far0", "Cluster"), ("lost", "Laptop")):  # and so in the list
            row = runs.split(f'data-watch="{name}"')[1].split("</button>")[0]
            assert re.search(rf"\|{name}\|[^|]*, {machine}\|", words(row)), name
    assert "|On|Cluster|" in words(panel(far, "what"))
    # Pilots says it of the one that is marked.
    told = model(board, machines, "pilots", pilots=board.pilots(machines))
    drawn = draw(
        {key: told | {"picks": told["picks"] | {"pilot": key}} for key in ("far1", "sure0")}
    )
    assert "|On|Cluster|" in words(panel(drawn["far1"], "pilot"))
    assert "|On|This computer|" in words(panel(drawn["sure0"], "pilot"))


def test_the_pilots_can_be_those_of_one_machine(board, machines, draw):
    every = model(board, machines, "pilots", pilots=board.pilots(machines))
    asked = {"": {}, "here": {"only": "on=This computer"}, "cluster": {"only": "on=Cluster"}}
    asked |= {"both": {"only": "on=Cluster~state=waiting"}, "typed": {"find": "laptop"}}
    drawn = draw({name: every | {"picks": every["picks"] | picks} for name, picks in asked.items()})
    assert {name: faults(screen) for name, screen in drawn.items() if faults(screen)} == {}
    rows = {name: list(cards(screen)) for name, screen in drawn.items()}
    assert (len(rows[""]), len(rows["here"])) == (16, 12)
    assert (rows["cluster"][:2], rows["cluster"][2:]) == (["far0", "far2"], ["far1"])
    assert (rows["both"], rows["typed"]) == (["far2"], ["lost"])
    # Each choice counts what it would show of what the other drop-downs leave.
    assert choices(drawn["both"], "sift", "state") == [
        ("", "3", False),
        ("learning", "1", False),
        ("waiting", "1", True),
        ("finished", "1", False),
        ("cut", "0", False),
        ("failed", "0", False),
    ]
    places = [("", "1", False), ("This computer", "0", False), ("Cluster", "1", True)]
    assert choices(drawn["both"], "sift", "on")[:3] == places


def test_a_run_says_how_long_its_drones_have_flown(board, machines, screens, draw):
    every = model(board, machines, "pilots", pilots=board.pilots(machines))
    older = json.loads(json.dumps(every))
    del older["state"]["flown"]  # a program from before it could tell that
    for run in older["state"]["runs"]:
        del run["flown"], run["flown_s"]
    drawn = draw({"older": older})
    assert faults(drawn["older"]) == []
    assert "|Flown so far|6 days|" in words(panel(screens["now sure0"], "what"))
    # And Pilots says it of the one that is marked, where it is told.
    assert "|Flown|6 days|" in words(panel(screens["pilots"], "pilot"))
    assert "|Flown|" not in words(panel(drawn["older"], "pilot"))


def test_the_clock_goes_on_between_two_answers_and_never_back_by_a_little(tmp_path):
    clock = answer(tmp_path, CLOCK)
    assert clock["goes"] == [1000, 1150, 2000]  # and stands ten seconds after the last answer
    # Where it showed a little more it waits. A lot more was of runs that are gone.
    assert clock["showed"] == [1000, 1100, 1000]
    assert clock["over"] == 1000
    assert clock["faces"] == [
        [["0", "days"]],
        [["1", "day"]],
        [["1", "year"], ["0", "days"]],
        [["24", "years"], ["102", "days"]],
    ]


def test_without_other_machines_nothing_is_said_of_any(board, evening, draw):
    now = evening
    told = model(board, now, "now", "wild", run=board.run("wild", now))
    older = json.loads(json.dumps(told))  # what a program said that knew of no other machine
    del older["state"]["machines"], older["run"]["place"]
    for run in older["state"]["runs"]:
        del run["machine"], run["waits"]
    lists = {name: one | {"tab": "pilots"} for name, one in (("list", told), ("older list", older))}
    drawn = draw({"now": told, "older": older} | lists)
    assert {name: faults(screen) for name, screen in drawn.items() if faults(screen)} == {}
    assert (drawn["now"], drawn["list"]) == (drawn["older"], drawn["older list"])
    assert 'data-sift="on"' not in drawn["list"], "all runs are alike in it, so it narrows nothing"
    assert not panel(drawn["now"], "machines")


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
        # Over the chart is what it does now, and what the picked one did at the same update.
        offered = re.findall(CHOICE, panel(screen, "curve"))
        assert [key for key, *_ in offered] == ["q0", "q1", "q2", "q3"]
        assert [key for key, on, _ in offered if on] == [which]
        # Its curve is drawn last, over the picked one's, and those are over the rest.
        chart = screen.split('data-fit="curve"')[1].split("</svg>")[0]
        drew = re.findall(r'stroke="([^"]+)" stroke-width="[\d.]+" stroke-linejoin', chart)
        assert drew[-1] == "url(#by-height)"
        assert drew[-2] == "var(--lilac)" and "var(--lilac)" not in drew[:-2]


def test_every_list_that_scrolls_keeps_its_place_when_its_screen_is_drawn_again(screens):
    # The page is changed every two seconds into what its screen says then. A list stays where it
    # was scrolled because it is known again, by the name it is marked with.
    for name, screen in screens.items():
        lists = re.findall(r'<div class="scroll[ "]', screen)
        kept = re.findall(r'<div class="scroll[^"]*"[^>]* data-keep="([a-z-]+)"', screen)
        assert len(kept) == len(lists), name
        assert len(set(kept)) == len(kept), (name, kept)


def test_while_nothing_trains_now_tells_how_the_week_went(board, left, draw):
    left.run("sure", LESSON, then=flew(left, 863, 874))
    left.run("last", replace(LESSON, unsure=-3.0), then=flew(left, 866, 878))
    now = left.look()[1]
    models = {name: model(board, now, "now", run=board.run("last", now)) for name in ("a", "b")}
    models["b"]["picks"]["watch"] = models["b"]["watch"] = "last"
    models["b"]["state"]["card_in_use"] = models["a"]["state"]["card_in_use"] = True
    drawn = draw(models)
    assert {name: faults(screen) for name, screen in drawn.items() if faults(screen)} == {}
    quiet = words(panel(drawn["a"], "week"))
    assert "|Trainings|2 ended|" in quiet
    for screen in drawn.values():  # and what else computes is said on either
        assert "Something else uses the card" in screen
    assert set(re.findall(r'data-watch="(\w+)"', drawn["a"])) == {"sure", "last"}
    # The one that is asked for is shown with its tests instead.
    assert not panel(drawn["b"], "week") and "Finished" in drawn["b"]


FAMILY = """
const {family, tree} = await import("file://" + process.argv[2] + "/family.js");
const run = (name, parent, more = {}) => ({key: name, name, parent, machine: null, tests: [],
  tries: [], heard: "1 May, 10:00", heard_at: 1e9, group: "Racing", alive: false, waits: false,
  state: "finished", ...more});
const flew = share => ({tests: [{share}]});
const runs = [run("one", null, flew(.7)), run("two", "one", {...flew(.9), heard_at: 1.0001e9}),
  run("two", "one", {key: "far/two", machine: "Cluster", heard_at: 1.0002e9}),
  run("three", "two", {alive: true, state: "learning", heard_at: 1.0003e9}),
  run("self", "self"), run("orphan", "gone"), run("next", "three", {waits: true})];
const up = tree(runs);
const size = {w: 900, h: 300, groups: {Racing: "indigo"}, race: "two"};
console.log(JSON.stringify({
  lines: runs.map(r => up(r).map(o => o.key)),
  drawn: family({...size, runs, seen: runs, on: runs[3]}),
  none: family({...size, runs: [], seen: [], on: null}),
}));
"""


def test_the_runs_are_drawn_with_those_they_go_on_from(tmp_path):
    told = answer(tmp_path, FAMILY)
    lines = {line[0]: line[1:] for line in told["lines"]}
    # Of two with one name it is the one on the same machine, and no line goes round for ever.
    assert lines["three"] == ["two", "one"] and lines["far/two"] == ["one"]
    assert (lines["self"], lines["orphan"]) == ([], [])
    assert faults(told["drawn"]) == []
    # Each has a place to be pressed, but for one that waits, which has not been anywhere yet.
    dots = re.findall(r'class="dot-of" data-line="([^"]+)"', told["drawn"])
    assert dots == ["one", "two", "far/two", "three", "self", "orphan"]
    assert ">three</b>" in told["drawn"], "the marked one says its name"
    assert told["none"] == ""


# A training whose line climbs steeply right after its first two runs, which have long names.
STEEP = """
const {family} = await import("file://" + process.argv[2] + "/family.js");
const run = (name, parent, share, days) => ({key: name, name, parent, machine: null,
  tests: [{share}], tries: [], heard: "1 May, 10:00", heard_at: 1e9 + 86400 * days,
  group: "Racing", alive: false, waits: false, state: "finished"});
const runs = [run("one-track-alone", null, .41, 0),
  run("two-tracks-then", "one-track-alone", .62, .4), run("wild4", "two-tracks-then", .8, 1.2),
  run("wild10", "wild4", .93, 3), run("wild29", "wild10", .985, 8)];
console.log(JSON.stringify(family({w: 1060, h: 290, groups: {Racing: "indigo"}, race: "wild10",
  runs, seen: runs, on: runs[4]})));
"""
# Which names of a chart have a line of that width run through them, and all the names.
CROSSED = """
const names = [...document.querySelectorAll(".chart>.lab:not(.c,.r), .chart>.tagged")];
const lines = [...document.querySelectorAll('.chart path[stroke-width="3"]')].filter(
  line => line.getAttribute("d").includes("C"));
const crossed = names.filter(name => {
  const box = name.getBoundingClientRect();
  return lines.some(line => {
    const at = line.getBoundingClientRect().left - line.getBBox().x;
    const up = line.getBoundingClientRect().top - line.getBBox().y;
    for (let far = 0; far <= line.getTotalLength(); far += 2) {
      const {x, y} = line.getPointAtLength(far);
      if (x + at > box.left && x + at < box.right && y + up > box.top && y + up < box.bottom)
        return true;
    }
    return false;
  });
});
const said = crossed.map(name => name.textContent);
document.title = JSON.stringify([said, names.length, lines.length]);
"""


@pytest.mark.skipif(BROWSER is None, reason="needs Chrome to lay the names out")
def test_no_name_lies_on_the_line_of_the_marked_training(tmp_path):
    """Where the line climbs steeply out of a run, the name over that run lay across it."""
    chart = answer(tmp_path, STEEP)
    assert faults(chart) == []
    crossed, names, lines = measured(tmp_path, "1200,800", chart, CROSSED)
    assert (names, lines) == (5, 4), "each run of the line has its name"
    assert crossed == []


# The marked run with another on every side of it, and its line coming down to it from the left.
CROWDED = """
const {family} = await import("file://" + process.argv[2] + "/family.js");
const run = (name, parent, share, days) => ({key: name, name, parent, machine: null,
  tests: [{share}], tries: [], heard: "1 May, 10:00", heard_at: 1e9 + 86400 * days,
  group: "Racing", alive: false, waits: false, state: "finished"});
const around = [[.081, .07], [.081, .127], [.081, -.0764], [.081, -.127], [.325, 0],
  [-.325, -.0318], [-.325, .0445]];
const runs = [run("track1", null, .41, 0), run("wild22", "track1", .93, 3.6),
  run("calm-wide-s6", "wild22", .75, 4),
  ...around.map(([days, share], i) => run("bold-near-s" + i, "wild22", .75 + share, 4 + days)),
  run("wild29", "wild22", .985, 8)];
console.log(JSON.stringify(family({w: 1060, h: 290, groups: {Racing: "indigo"}, race: "wild29",
  runs, seen: runs, on: runs[2]})));
"""
# Which names of a chart lie over another name, and where the plate of the marked one stands
# from the middle of its run: across and down.
OVERLAID = """
const names = [...document.querySelectorAll(".chart>.lab:not(.c,.r), .chart>.tagged")];
const box = part => part.getBoundingClientRect();
const over = names.flatMap((one, i) => names.slice(i + 1).filter(other => {
  const a = box(one), b = box(other);
  return a.left < b.right - 1 && b.left < a.right - 1
    && a.top < b.bottom - 1 && b.top < a.bottom - 1;
}).map(other => one.textContent + " on " + other.textContent));
const plate = document.querySelector(".chart>.tagged"), of = box(plate);
const mark = box(document.querySelector(`.chart>.dot-of[data-line="${plate.textContent}"]`));
const away = [Math.max(of.left - mark.left, mark.left - of.right, 0),
  Math.max(of.top - mark.top, mark.top - of.bottom, 0)];
const leads = document.querySelectorAll('.chart path[stroke-width="1.500"][d*="L"]').length;
document.title = JSON.stringify([over, away, leads]);
"""


@pytest.mark.skipif(BROWSER is None, reason="needs Chrome to lay the names out")
def test_among_many_runs_the_name_of_the_marked_one_keeps_off_its_line(tmp_path):
    """With a run on every side of it the marked one had its name over itself whatever lay
    there: across the line that comes down to it. It stands off now, where it covers nothing,
    and a thin line leads from it to its run."""
    chart = answer(tmp_path, CROWDED)
    assert faults(chart) == []
    crossed, names, lines = measured(tmp_path, "1200,800", chart, CROSSED)
    assert (crossed, lines) == ([], 2)
    assert names >= 3, "the marked one, the one it comes from and the standard pilot"
    over, (across, down), leads = measured(tmp_path, "1200,800", chart, OVERLAID)
    assert over == []
    assert across == 0 and 30 < down < 60, "under its run or over it, a little way off"
    assert leads == 1


# The marked run with another in every near place, its name under it at the end of a thin line,
# and beside that line a run from scratch whose name would stand over itself: across the line.
LED = """
const {family} = await import("file://" + process.argv[2] + "/family.js");
const run = (name, parent, share, days) => ({key: name, name, parent, machine: null,
  tests: [{share}], tries: [], heard: "1 May, 10:00", heard_at: 1e9 + 86400 * days,
  group: "Racing", alive: false, waits: false, state: "finished"});
const beside = [[.0812, .0795], [-.2437, -.1114], [.1625, -.0159], [-.1625, -.0159], [0, .1591]];
const runs = [run("track1", null, .41, 0), run("wild22", "track1", .93, 3.6),
  run("one", "wild22", .75, 4),
  ...beside.map(([days, share], i) => run("bold-near-s" + i, "wild22", .75 + share, 4 + days)),
  run("stands-alone", null, .6164, 4.325), run("wild29", "wild22", .985, 8)];
console.log(JSON.stringify(family({w: 1060, h: 290, groups: {Racing: "indigo"}, race: "wild29",
  runs, seen: runs, on: runs[2]})));
"""
# Which names the thin line from the plate of the marked one runs through, and all the names.
THROUGH = """
const names = [...document.querySelectorAll(".chart>.lab:not(.c,.r)")];
const leads = [...document.querySelectorAll('.chart path[stroke-width="1.500"][d*="L"]')];
const through = names.filter(name => {
  const box = name.getBoundingClientRect();
  return leads.some(line => {
    const to = line.getScreenCTM();
    for (let far = 0; far <= line.getTotalLength(); far += 1) {
      const at = line.getPointAtLength(far), x = to.a * at.x + to.e, y = to.d * at.y + to.f;
      if (x > box.left && x < box.right && y > box.top && y < box.bottom) return true;
    }
    return false;
  });
});
const said = name => name.textContent;
document.title = JSON.stringify([through.map(said), names.map(said), leads.length]);
"""


@pytest.mark.skipif(BROWSER is None, reason="needs Chrome to lay the names out")
def test_no_name_stands_on_the_thin_line_that_leads_to_the_marked_one(tmp_path):
    """The names that follow the marked one's kept off its thick line only: one of them stood
    across the thin line that leads from the plate to its run."""
    chart = answer(tmp_path, LED)
    assert faults(chart) == []
    through, names, leads = measured(tmp_path, "1200,800", chart, THROUGH)
    assert leads == 1, "the name of the marked one stands off, at the end of a thin line"
    assert "stands-alone" in names, "it has a place of its own"
    assert through == []


def test_with_no_runs_every_screen_says_so(board, left, draw):
    now = time.time()
    answers = {"pilots": board.pilots(now), "compare": board.compare([], now)}
    models = {tab: model(board, now, tab, **answers) for tab in TABS}
    for look in ("all", "time"):
        models[f"pilots {look}"] = model(board, now, "pilots", **answers)
        models[f"pilots {look}"]["picks"]["look"] = look
    drawn = draw(models)
    assert {tab: faults(screen) for tab, screen in drawn.items() if faults(screen)} == {}
    assert "No trainings found" in drawn["now"]
    assert f"|Looked in|{left.folder}|" in words(drawn["now"])
    for name in ("pilots", "pilots all", "pilots time"):
        assert "|0|trainings|The card is free|Nothing trained yet|" in words(drawn[name]), name
        assert "|air65 train-circuit --out runs/first.pt|" in words(drawn[name]), name


def test_while_no_pilot_has_been_tested_each_way_to_show_them_says_so(board, left, draw):
    left.run("p", LESSON, upto=20)
    left.run("q", replace(LESSON, seed=1), upto=40)
    now = left.look()[1]
    models = {look: model(board, now, "pilots", pilots=board.pilots(now)) for look in ("", "all")}
    models["time"] = model(board, now, "pilots")  # before the dashboard has answered
    for look, told in models.items():
        told["picks"]["look"] = look
    drawn = draw(models)
    assert {look: faults(screen) for look, screen in drawn.items() if faults(screen)} == {}
    said = "none is tested yet: a training is tested when it ends"
    for look, screen in drawn.items():
        assert f'<span class="h-says cut">{said}</span>' in screen, look
        assert "data-open" not in screen, "there is no track to choose"
        assert "|0 tested, 2 trained|" in words(screen), look
    # Each has its card, which says how far it came.
    found = cards(drawn[""])
    assert sorted(found) == ["p", "q"]
    assert words(found["p"]).startswith("|p|Cut short at 15 %|")
    assert words(found["q"]).startswith("|q|Cut short at 35 %|")
    assert "No pilot has been tested yet" in drawn["all"]
    # Over time they have their dots, and the way to the marked one says the same of each step.
    assert len(re.findall(r'class="dot-of" data-line="(\w+)"', drawn["time"])) == 2
    step = drawn["time"].split('<button class="leg on"')[1].split("</button>")[0]
    assert re.search(r"\|Cut short at \d5 %\|", words(step))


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
    left.standard_pilot(sure)
    now = left.look()[1]
    pilots = model(board, now, "pilots", "wide", pilots=board.pilots(now))
    pilots["picks"] |= {"look": "all", "pilot": "wide"}
    drawn = draw(
        {"now": model(board, now, "now", "wide", run=board.run("wide", now)), "pilots": pilots}
    )
    assert {name: faults(screen) for name, screen in drawn.items() if faults(screen)} == {}
    # Far fewer of its drones finished. It is not called worse for that: no verdict is drawn,
    # and under what stands in its place each pilot has a line of its own.
    known = f"camera angle known to {RADIO.camera_off_deg:g}°"
    differs = f"|wide: camera angle known to 2°|sure: {known}|"
    better = words(panel(drawn["now"], "better"))
    assert better.startswith("|Better?|against sure|Unlike|") and differs in better
    # In the wall of Pilots the two stand apart, each under how it was tested.
    wall = panel(drawn["pilots"], "pilots-of").partition('<div class="scroll table wall"')[2]
    groups = re.findall(r'<div class="group"><span class="cut">([^<]+)</span><span>1</span>', wall)
    assert (
        len(groups) == 2 and ["camera angle known to 2°" in how for how in groups].count(True) == 1
    )
    assert re.findall(r'<span class="flag \w+">(\w+)</span>', wall) == ["Standard"]
    plate = plate_of(drawn["pilots"])
    assert words(plate).startswith("|wide|Other test|66.6 %|")
    assert "camera angle known to 2°" in plate  # under its name: how it was tested


def test_a_pilot_that_was_tested_on_none_of_the_first_tracks_says_on_which_it_was(
    board, left, draw
):
    left.run("starter", LESSON, then=[left.test("box", 900), left.test("clover", 880)])
    left.run("racer", LESSON, then=flew(left, 863, 874))  # the newest, so its tracks come first
    now = left.look()[1]
    models = {look: model(board, now, "pilots", pilots=board.pilots(now)) for look in ("", "all")}
    models["all"]["picks"]["look"] = "all"
    drawn = draw(models)
    assert {look: faults(screen) for look, screen in drawn.items() if faults(screen)} == {}
    heads, *lines = panel(drawn["all"], "pilots-of").split('<div class="whose">')
    tracks = re.findall(r'data-track="(\w+)"', heads)
    assert tracks[:2] == ["track1", "track2"] and {"box", "clover"} < set(tracks)
    # Each has a place under every track, with a dash where it did not fly.
    rows = {there(re.search(r'data-pilot="(\w+)"', line))[1]: line for line in lines}
    flown = {name: re.findall(r'data-of="(\w+)"', line) for name, line in rows.items()}
    assert flown == {"racer": ["track1", "track2", "unseen"], "starter": ["box", "clover"]}
    for name, line in rows.items():
        assert line.count(">\u2013</div>") == len(tracks) - len(flown[name])
    # On one track, the card of the one that was not tested there says where it was.
    found = cards(drawn[""])
    assert "|1|racer|86.3|% flew clean|" in words(found["racer"])
    assert "|No test on this track. Tested on Box, Clover|" in words(found["starter"])


STEPS = r'<button class="leg( on| beyond)?" data-pilot="(\w+)"'  # of the way to a pilot


def test_the_way_to_a_pilot_stays_when_one_of_its_steps_is_marked(board, evening, draw):
    told = model(board, evening, "pilots", pilots=board.pilots(evening))
    told["picks"]["look"] = "time"
    asked = {
        "its end": ("faster", ""),
        "a step of it": ("sure0", "faster"),  # the way led to faster when sure0 was marked on it
        "another": ("sure10", "faster"),  # which is no step of that way
        "gone": ("sure0", "no more"),
    }
    drawn = draw(
        {
            name: told | {"end": end, "picks": told["picks"] | {"pilot": pilot}}
            for name, (pilot, end) in asked.items()
        }
    )
    assert {name: faults(screen) for name, screen in drawn.items() if faults(screen)} == {}
    ways = {name: re.findall(STEPS, screen) for name, screen in drawn.items()}
    assert ways["its end"] == [("", "sure0"), (" on", "faster")]
    # The row of steps is the same, so that the one beside the marked one stays under the hand.
    assert ways["a step of it"] == [(" on", "sure0"), ("", "faster")]
    for name in ("its end", "a step of it"):
        said = words(drawn[name])
        assert "|The line of faster|" in said and "|The way to faster, step by step|" in said, name
    assert words(plate_of(drawn["a step of it"])).startswith("|sure0|")  # the rest is of the marked
    assert ways["another"] == [(" on", "sure10")] and "|The way to sure10, " in words(
        drawn["another"]
    )
    assert ways["gone"] == [(" on", "sure0")]


def test_a_long_way_shows_seven_steps_and_leads_on_to_the_others(board, evening, draw):
    told = model(board, evening, "pilots", pilots=board.pilots(evening))
    runs = told["state"]["runs"]
    for before, run in itertools.pairwise(runs):
        run["parent"] = before["name"]  # each went on from the one before it: a way of twelve
    keys = [run["key"] for run in runs]
    assert len(keys) == 12
    look = told["picks"] | {"look": "time"}
    drawn = draw(
        {
            "the last": told | {"picks": look | {"pilot": keys[11]}},
            "an early one": told | {"end": keys[11], "picks": look | {"pilot": keys[2]}},
            "the first": told | {"end": keys[11], "picks": look | {"pilot": keys[0]}},
        }
    )
    assert {name: faults(screen) for name, screen in drawn.items() if faults(screen)} == {}
    ways = {name: re.findall(STEPS, screen) for name, screen in drawn.items()}
    plain = [("", key) for key in keys]
    # Its last seven, and a block that says how many came before: a press goes one step back.
    assert ways["the last"] == [(" beyond", keys[4]), *plain[5:11], (" on", keys[11])]
    assert "|+5|earlier|" in words(drawn["the last"])
    # From an earlier one on, the marked one is the first of the seven.
    early = [(" beyond", keys[1]), (" on", keys[2]), *plain[3:9], (" beyond", keys[9])]
    assert ways["an early one"] == early
    assert "|+2|earlier|" in words(drawn["an early one"])
    assert "|+3|later|" in words(drawn["an early one"])
    assert ways["the first"] == [(" on", keys[0]), *plain[1:7], (" beyond", keys[7])]
    assert "earlier" not in words(panel(drawn["the first"], "pilots-of").partition("legs-of")[2])
    for name in ways:
        assert "|The way to " + runs[11]["name"] + ", step by step|" in words(drawn[name]), name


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
    assert said.format(836, 350) in drawn["not measured"]
    assert said.format(900, 400) in drawn["wide"]
    assert said.format(340, 260) in drawn["narrow"]
    assert said.format(836, 350) in drawn["none"]
    # A narrow one keeps its room for the curves. What its marks say they still tell a pointer.
    shrinks = "Steps and trying out shrink from here</div>"
    assert shrinks in drawn["wide"]
    assert shrinks not in drawn["narrow"]
    assert "<title>Steps and trying out shrink from here</title>" in drawn["narrow"]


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
    words = r'<div class="lab( own clear|| good over)" style="(left|right):(\d+)px;top:(\d+)px">'
    words += r"([a-zB][^<]+)<"
    charts, names = answer(tmp_path, CROWDS), []
    assert len(charts) == 60
    for chart in charts:
        width = int(there(re.search(r'style="width:(\d+)px', chart))[1])
        # A dot is a slanted plate, drawn from its upper left corner.
        drawn = re.findall(r'<path d="M([\d.]+) ([\d.]+)h([\d.]+)l', chart)
        dots = [(float(x) + 0.35 * float(w), float(y) + float(w) / 2) for x, y, w in drawn]
        assert dots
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
            assert not over or (look, says) == (" own clear", "pilot0"), (width, says, top)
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
    # What the page's own code drew into a box stays, though the box itself is told anew.
    assert patched["own"] == {"left": "<CANVAS ></>", "room": "small"}
    # A menu that is open stays open, and where it was put.
    assert patched["opened"] == {"stays": True, "where": "top:20px", "rest": True}


def test_the_style_sheets_have_rules_only_for_what_the_page_has():
    sheet = "".join((PAGE / f"{name}.css").read_text("utf-8") for name in SHEETS)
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
    # The columns of the table of flights have theirs put together: c-score from "score".
    # And so are the menus of Fly, of-limits from "limits", and the rows of its gates.
    kinds = ("c", "of", "rows")
    made = {f"{kind}-{key}" for key in re.findall(r"\w+", code) for kind in kinds}
    assert classes - set(re.findall(r"[\w-]+", code)) - made == set()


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
    here, far, lost = (words(panel(screen, "card")) for screen in drawn.values())
    assert here == "|"  # for those of this computer stand in the menu of every page
    assert "|Busy|97|%|" in far and "|Memory|34|%|" in far
    assert "|Memory|" not in lost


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
    assert panel(over, "tests") and "data-make" not in over
    how_far = words(panel(runs, "far"))  # which alone says when it ends, and says it once
    ends = re.search(r"\|Ends\|(\d\d:\d\d)\|", how_far)
    assert ends and f"|{ends[1]}|Tests|" in how_far
    assert "Ends" not in words(runs).replace(how_far, "")
    assert "|Card has room|" in words(panel(runs, "healthy"))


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


# Of each card that has a mark for each track: how many marks, and by how much they end before the
# words beside them. First as the window lays the cards out, then with each as narrow as it gets.
STRIPS = """
document.getElementById("app").innerHTML = SCREEN;
const box = part => part.getBoundingClientRect();
const rows = () => [...document.querySelectorAll(".pc-every:has(i)")];
const room = row => {
  const ends = [...row.querySelectorAll("i")].map(mark => box(mark).right);
  return [ends.length, Math.round(box(row.children[1]).left - Math.max(...ends))];
};
const found = [rows().map(room)];
const narrow = "flex:none;width:260px;grid-template-columns:244px";
document.querySelector(".grid-of").style.cssText = narrow;
found.push(rows().map(room));
document.title = JSON.stringify(found);
"""


@pytest.mark.skipif(BROWSER is None, reason="needs Chrome to lay the cards out")
@pytest.mark.parametrize("window", ["390,844", "1000,768", "1280,790", "1920,1080"])
def test_the_marks_of_a_pilots_tracks_end_before_the_words_beside_them(
    board, left, draw, tmp_path, window
):
    """A pilot that was tested on every track of the seasons has a mark for each on its card.
    With five cards side by side they ran into "all 39 tracks": so many stand as one strip."""
    tracks = layouts.names()[:39]
    tests = [left.test(track, 700 + 5 * i, run_s=9.3) for i, track in enumerate(tracks)]
    left.run("few", LESSON, then=flew(left, 863, 874))
    left.run("every", replace(LESSON, circuits=tuple(tracks)), then=tests)
    now = left.look()[1]
    screen = draw({"": model(board, now, "pilots", pilots=board.pilots(now))})[""]
    assert faults(screen) == []
    assert screen.count('<span class="many">') == 1, "only the one with more than 16"
    script = STRIPS.replace("SCREEN", json.dumps(screen).replace("</", "<\\/"))
    for cards_ in measured(tmp_path, window, '<main class="scr" id="app"></main>', script):
        assert sorted(count for count, _ in cards_) == [3, 39]
        assert all(room >= 4 for _, room in cards_), cards_


# How much of the window's height the box of the ticked pilots takes: as the page is, and where the
# page is drawn half as large again, as shell.js has it in a large window.
SHARE = """
const box = document.querySelector(".held-of");
const share = () => Math.round(100 * box.getBoundingClientRect().height / innerHeight);
const found = [share()];
document.documentElement.style.setProperty("--larger", "1.5");
found.push(share());
document.title = JSON.stringify(found);
"""


@pytest.mark.skipif(BROWSER is None, reason="needs Chrome to lay the box out")
def test_the_box_of_the_ticked_takes_no_more_of_a_window_that_is_drawn_larger(tmp_path):
    """It took 29 % of the window as the page counts it, which in a large window was 45 % of what
    is seen: one row of cards was left over it."""
    body = '<main class="scr"><section class="p stage held-of"></section></main>'
    assert measured(tmp_path, window(1900, 1300), body, SHARE) == [29, 29]


# What stands on the card of each of the newest runs when nothing learns: the parts that reach out
# of it, the columns of its tests that are in sight, what each is called and which names are cut.
NEWEST = """
document.getElementById("app").innerHTML = SCREEN;
const box = part => part.getBoundingClientRect();
const seen = part => getComputedStyle(part).display !== "none" && box(part).width > 0;
document.title = JSON.stringify([...document.querySelectorAll(".lately")].map(card => {
  const edge = box(card), heaps = card.querySelector(".heaps"), room = box(heaps);
  const first = one => box(one).top < room.bottom - 1;  // later lines of columns are out of sight
  const columns = seen(heaps) ? [...heaps.children].filter(first) : [];
  const parts = [...card.querySelectorAll(".who>*, .spark")].filter(seen).concat(columns);
  const out = ({left, right, bottom}) =>
    left < edge.left - 1 || right > edge.right + 1 || bottom > edge.bottom + 1;
  const names = columns.map(one => one.querySelector(".cut")), who = card.querySelector(".who");
  return {
    out: parts.filter(part => out(box(part))).length,
    halves: columns.filter(one => box(one).right > room.right + 1).length,
    names: names.map(name => name.textContent),
    cut: names.filter(name => name.scrollWidth > name.clientWidth + 1).length,
    spark: !!card.querySelector(".spark") && seen(card.querySelector(".spark")),
    title: who.scrollWidth <= who.clientWidth + 1,
  };
}));
"""


@pytest.mark.skipif(BROWSER is None, reason="needs Chrome to lay the screen out")
@pytest.mark.parametrize("window", ["390,844", "1000,768", "1150,790", "1920,1080"])
def test_the_newest_runs_stand_whole_on_their_cards_when_nothing_learns(
    board, left, draw, tmp_path, window
):
    """However narrow the window is, a card holds all that it shows: no column of a test is cut
    in half, each is called by its own track, and a long name is shortened and not cut off."""
    tracks = ("track1", "track2", "track3", "track4", "track5", "season5-track1")
    tests = [left.test(track, 900 - 40 * i, run_s=9.26) for i, track in enumerate(tracks)]
    left.run("early", replace(LESSON, circuits=tracks))  # all its updates, and no test
    name = "overnight1-tilted-weaker-motor-late-video-sure"
    left.run(name, replace(LESSON, circuits=tracks, seed=1), then=tests)
    then = time.time()
    os.utime(left.folder / "early.log", (then - 3600.0, then - 3600.0))
    state = board.state(then)
    told = model(board, then, "now", run=board.run(state["lead"], then))
    told["picks"]["watch"] = ""
    screen = draw({"quiet": told})["quiet"]
    assert "Nothing learns now" in screen
    script = NEWEST.replace("SCREEN", json.dumps(screen).replace("</", "<\\/"))
    tested, untested = measured(tmp_path, window, '<main class="scr" id="app"></main>', script)
    for card in (tested, untested):
        assert (card["out"], card["halves"], card["cut"], card["title"]) == (0, 0, 0, True), card
    names = tested["names"]
    assert names == ["S6 T1", "S6 T2", "S6 T3", "S6 T4", "S6 T5", "S5 T1"][: len(names)]
    assert len(names) >= (5 if window.startswith(("390", "1000", "1920")) else 2)
    # A run without a test has its curve alone, on a phone too, where the others have their tests.
    assert untested["names"] == [] and untested["spark"]
    assert tested["spark"] == (not window.startswith("390"))
