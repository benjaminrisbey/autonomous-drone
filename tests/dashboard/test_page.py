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
from drawn import BROWSER, NODE, answer, faults, measured, narrow, panel, read, window, words
from shared import there

pytestmark = pytest.mark.skipif(NODE is None, reason="needs Node, to run the page's code")

TABS = ("now", "runs", "pilots", "compare")
PAGES = (*TABS, "flights", "fly")
SHEETS = ("site", "style", "flying", "fly")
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
# Asks what the dialog of tracks holds for a screen: as it opens, and with words looked for.
PICKS = """
import {readFileSync} from "node:fs";
import {pathToFileURL} from "node:url";

const [page, given] = process.argv.slice(2);
const from = name => import(pathToFileURL(`${page}/${name}.js`).href);
const [compare, pilots, {picker}, {seasonOf}] =
  await Promise.all(["compare", "pilots", "track-picker", "tracks"].map(from));
const dialogs = Object.entries(JSON.parse(readFileSync(given, "utf8"))).map(([name, model]) => {
  const {all, chosen, told} = model.picks.tab === "pilots"
    ? pilots.picking(model, compare.everyTrack(model)) : compare.picking(model);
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
MARKS |= {"moment"}  # and of which numbers of it there are
MARKS |= {"across", "add", "drop", "lift", "clear"}  # of the pilots that are compared
MARKS |= {"part", "season", "kind"}  # and of what is shown of them
MARKS |= {"line", "tick", "sort", "column", "menu"}  # of the list of runs
MARKS |= {"sift", "within", "anew"}  # of what narrows it
MARKS |= {"only", "free", "forget"}  # and of what there would be without each of that
MARKS |= {"pilot", "of", "track"}  # of the wall of tests
MARKS |= {"more", "read"}  # of a number that has details, and of what is read off a chart
MARKS |= {"open"}  # of a box that opens what there is to choose from
CHOICE = r'<option value="([\w ]*)"( selected)?>([^<]+)</option>'  # of a drop-down
# And with what patch.js knows a part again that has no other name of its own, and with what
# choices.js reads of a choice: how many it would leave.
KNOWN = {"keep", "row", "one", "n"}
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
    leads("runs", "flights", "/#tab=runs&run=q", keeping),
    leads("flights", "runs", "/flights#run=r", keeping),
    leads("runs", "flights", "/#", keeping),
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
    picks |= dict.fromkeys(("measure", "beside", "than", "view", "track", "pilot"), "")
    picks |= dict.fromkeys(("find", "only", "within", "row", "sort", "columns"), "")
    picks |= dict.fromkeys(("moment", "lift", "season", "seek", "kind", "learned", "order"), "")
    picks["part"] = "results"
    held = {"tab": tab, "state": board.state(now, here), "watch": watch, "picks": picks}
    held |= {"sizes": {}} | dict.fromkeys(("run", "pilots", "compare", "tracks")) | more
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
    its tests by "curves NAME", and Pilots, Compare and all the runs, also narrowed down, and
    to none."""
    now = machines
    state = board.state(now)
    assert {run["state"] for run in state["runs"]} == STATES.keys()
    models = {
        "pilots": model(board, now, "pilots", state["lead"], pilots=board.pilots(now)),
        "compare": model(board, now, "compare", state["lead"], compare=board.compare([], now)),
        "runs": model(board, now, "runs", state["lead"]),
    }
    few = {"only": "state=finished", "within": "clean=65:", "sort": "clean"}
    none = {"only": "state=failed", "within": "clean=65:", "find": "sure"}
    for name, picks in (("runs narrowed", few), ("runs none", none)):
        models[name] = json.loads(json.dumps(models["runs"]))
        models[name]["picks"] |= picks
    three = board.compare(["sure10", "sure0", "faster"], now)
    parts = {"three": {}, "all": {"track": "all"}, "lifted": {"lift": "faster"}}
    parts |= {part: {"part": part} for part in ("learning", "numbers")}
    for name, picks in parts.items():
        told = model(board, now, "compare", state["lead"], compare=three)
        told["picks"] |= picks
        models[f"compare {name}"] = told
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
    assert len(screens) == 10 + 2 * 16 + 2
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
        assert [int(key) for *_, key, _ in found] == [1, 2, 3, 4, 5, 6]  # each wears its key
        assert [bool(on) for on, *_ in found] == [j == i for j in range(6)]
        assert menu.count('aria-current="page"') == 1
    assert 'data-page="fly"' not in asked["hosted"]  # where nothing can be flown
    # A page that was never open is entered at its own address, and any other where it was left.
    assert asked["led"] == [None, "/#tab=runs&run=q", "/flights#run=r", None]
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
    assert says["learns"]["runs"] == ("1", "1 run")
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
    """Six plates share a phone's width. One leans by 9 px, has a line of 2 px at each side and
    lies 6 px over the one before: a name that leaves it less than 18 px touches its edges, as
    Compare's did."""
    left.run("p", LESSON, upto=20)
    state = json.loads(json.dumps(clean(board.state(left.look()[1])), allow_nan=False))
    flight = {"pilot": "swift", "track": TRACK1, "best_s": 8.094}
    asked = {
        "full": {"on": "compare", "state": state | {"latest": flight}, "compared": 3},
        "none": {"on": "now", "state": state | {"runs": [], "latest": None}},
    }
    given = tmp_path / "told.json"
    given.write_text(json.dumps(asked), encoding="utf-8")
    menus = [menu for _, menu in answer(tmp_path, TELLS, str(given)).values()]
    plates = _plates(tmp_path, wide, menus)
    assert [plate["page"] for plate in plates] == 2 * list(PAGES)
    assert {plate["says"] for plate in plates} >= {"None yet", "No drone", "3 pilots", "8.09 s"}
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
    asked["no answer"] = {"on": "runs", "state": state, "station": {"motors": True}, "gone": True}
    asked["starting"] = {"on": "runs", "state": state | {"station": {"starting": True}}}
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
    # One without a test has none of it, and every run stands in the table.
    assert not panel(screens["now wild"], "crashes") and not panel(screens["now early"], "crashes")
    assert screens["runs"].count('data-row="') == 16  # a log of tests is none


def test_the_other_screens_hold_runs_against_each_other_and_explain(screens):
    pilots = screens["pilots"]
    assert "|Made by|sure10, " in words(panel(pilots, "pilot"))
    wall = words(panel(pilots, "wall"))
    assert "|sure10|Standard|" in wall
    best = [f"{records(track)[0]['s']:.2f} s" for track in ("track1", "track2")]
    assert f"|Best human, three laps|{best[0]}|{best[1]}|" in wall
    # Every test stands behind its number: of sure0, sure3, sure10, faster and far1.
    assert len(re.findall(r'<div class="tr[^"]*"><div class="whose">', pilots)) == 5
    assert pilots.count('<button class="test ') == 5 * 3
    assert "|by hand, S6 Track 2|700 of 1,000 flew clean|" in words(panel(pilots, "others"))

    three = screens["compare three"]
    assert re.findall(r'class="off" data-drop="(\w+)"', three) == ["sure10", "sure0", "faster"]
    # Of a setting that they don't share each value stands once, with the numbers of those
    # that have it.
    assert "|A metre of doubt where it is costs|1|10 points a second|2|3|nothing|" in words(
        panel(three, "what-differs")
    )
    # Each against the first, on the track that is chosen and over all of them.
    share = r"\|[\d.]+\|[\d.]+ s\|[\d.]+ s (?:faster|slower)\|(?:[\d.]+ s|\u2013)\|"
    alone = words(panel(three, "part-of"))
    assert re.search(
        rf"\|1\|sure10{share}the first\|2\|sure0{share}[+\u2212]?[\d.]+\|3\|faster", alone
    )
    assert "|1|sure10|the first|" in words(panel(screens["compare all"], "part-of"))
    assert "|2|sure0|Same|" in words(panel(screens["compare all"], "part-of"))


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

    three = screens["compare learning"]  # of which the first, sure10, kept a journal
    assert "|Judge's error|" in words(three)
    for name in ("now flat", "curves sure3", "compare"):  # runs that kept none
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
    three = board.compare(["sure10", "sure0", "faster"], now)
    three["judged"] = [three["judged"][0] | {"verdict": "unknown", "word": "Cannot be told"}, None]
    models["compare"] = model(board, now, "compare", "sure10", compare=three)
    models["compare"]["picks"]["part"] = "numbers"
    drawn = draw(models)
    assert {name: faults(screen) for name, screen in drawn.items() if faults(screen)} == {}
    for kind, word in said.items():
        better = words(panel(drawn[kind], "better"))
        assert better.startswith(f"|Better?|against {row['name']}|{word}|"), kind
    assert "|None|No track in common|" in words(panel(drawn["alone"], "better"))
    against = words(panel(drawn["compare"], "part-of")).split("|Against|1|")[1]
    assert against == "the first|Cannot be told|No verdict|"


def test_pilots_are_found_sifted_and_ordered_beside_those_that_are_compared(board, evening, draw):
    three = board.compare(["sure10", "sure0", "faster"], evening)
    asked = {
        "all": {},
        "typed": {"seek": "sure"},
        "named": {"order": "name"},
        "learned": {"learned": "nowhere"},
        "kind": {"kind": "Slow"},
    }
    models = {name: model(board, evening, "compare", compare=three) for name in asked}
    for name, picks in asked.items():
        models[name]["picks"] |= picks
    drawn = {name: panel(screen, "list") for name, screen in draw(models).items()}
    found = {name: re.findall(r'data-one="(\w+)"', told) for name, told in drawn.items()}
    # Those that are compared come first, each with its number, whatever the others are sifted by.
    chosen = ["sure10", "sure0", "faster"]
    for name in ("all", "named", "learned", "kind"):
        assert found[name][:3] == chosen, name
    assert found["learned"] == chosen and found["kind"] == chosen
    assert found["named"][3:] == sorted(found["all"][3:])
    # One that isn't takes a press to join them, and what is typed finds either.
    assert re.findall(r'data-add="(\w+)"', drawn["all"]) == found["all"][3:]
    assert set(found["typed"]) == {"sure10", "sure0", "sure3"}
    # With eight there is no room for a ninth.
    eight = three | {
        "runs": [run | {"key": f"r{i}"} for i, run in enumerate(three["runs"] * 3)][:8]
    }
    told = model(board, evening, "compare", compare=eight)
    added = re.findall(r'data-add="\w+"( disabled)?', draw({"full": told})["full"])
    assert added and set(added) == {" disabled"}


def test_a_track_of_all_can_be_chosen_to_compare_pilots_on(screens):
    chosen, every = screens["compare three"], screens["compare all"]
    track = panel(chosen, "track-of")
    # One box says the track that is chosen and opens all there are. Beside it: one track, or all.
    assert '<button class="choice first" data-open="tracks" aria-haspopup="dialog">' in track
    assert "|Track|S6 Track 1|T|" in words(track)
    way = r'<button data-track="(\w+)" aria-pressed="(\w+)">([\w ]+)</button>'
    one, each = "One track", "All tracks"
    assert re.findall(way, track) == [("track1", "true", one), ("all", "false", each)]
    # The ones beside it are a press away, and there is none before the first.
    assert 'data-track="track2" aria-label="The next track: S6 Track 2"' in track
    assert ' disabled aria-label="The track before"' in track
    assert "|12|gates, best human|10.67 s|, flown by|" in words(track)
    all_of = panel(every, "track-of")
    assert "|Track|All 3 tracks|T|" in words(all_of) and "|3|tracks, by season|" in words(all_of)
    assert re.findall(way, all_of) == [("track1", "false", one), ("all", "true", each)]
    assert "The next track" not in all_of
    assert panel(every, "part-of").count('<span class="test ') == 3 * 2
    # One that is pressed stands out, and can be opened.
    assert 'data-watch="faster"' in panel(screens["compare lifted"], "list")
    assert '<div class="tr on cyan">' in panel(screens["compare lifted"], "part-of")


def test_the_dialog_of_tracks_says_of_each_who_flew_it(board, evening, tmp_path):
    three = board.compare(["sure10", "sure0", "faster"], evening)
    models = {
        "compare": model(board, evening, "compare", compare=three),
        "pilots": model(board, evening, "pilots", pilots=board.pilots(evening)),
    }
    given = tmp_path / "models.json"
    given.write_text(json.dumps(models), encoding="utf-8")
    dialogs = answer(tmp_path, PICKS, str(given))
    poster = r'<button class="poster (\w+)" data-track="(\w+)" aria-pressed="(\w+)"( data-marked)?'
    for name, says in (("compare", "3 of 3 flew it"), ("pilots", " tested")):
        told = dialogs[name]
        opens, found = told["opens"], told["found"]
        # The one in use is pressed, marked and says so; each of the others says who flew it.
        posters = re.findall(poster, opens)
        pressed = [(track, bool(mark)) for _, track, on, mark in posters if on == "true"]
        assert pressed == [(told["chosen"], True)], name
        assert len({colour for colour, *_ in posters}) == len(posters) <= 6, name
        assert opens.count('<i class="big chosen">Chosen</i>') == 1, name
        assert says in words(opens), name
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
    models["sorted"]["picks"]["track"] = track

    def share(row: dict[str, Any]) -> float:
        return row["tracks"][track]["share"] if track in row["tracks"] else -1.0

    for name, screen in draw(models).items():
        assert faults(screen) == []
        rows = re.findall(r'class="whole" data-pilot="([^"]+)"', panel(screen, "wall"))
        those = first if name == "as told" else sorted(first, key=share, reverse=True)
        assert rows[: len(first)] == [row.get("key") or row["name"] for row in those]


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
        "compare": model(board, now, "compare", "wild", compare=board.compare([], now)),
    }
    models["inner"] = json.loads(json.dumps(models["now"]))
    models["now"]["picks"]["measure"] = "crashes"
    models["inner"]["picks"] |= {"measure": "foreseen", "moment": "inner"}  # one of its journal's
    models["pilots"]["picks"]["track"] = "track2"
    models["compare"]["picks"] |= {"across": "hours", "part": "learning"}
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
    assert "|Track|S6 Track 2|T|" in words(drawn["pilots"])  # in the box that opens all tracks
    assert '<button data-across="hours" aria-pressed="true">' in drawn["compare"]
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


def choices(screen: str, mark: str, of: str) -> list[tuple[str, str, bool]]:
    """What a drop-down over the list of runs offers: each choice with how many runs it would
    leave and whether it is the one that is chosen."""
    box = there(re.search(rf'<select id="pick-[\w-]+" data-{mark}="{of}">(.*?)</select>', screen))
    options = r'<option value="([^"]*)"( selected)? data-n="(\d+)">'
    return [(word, n, bool(on)) for word, on, n in re.findall(options, box[1])]


def test_the_list_of_runs_shows_those_that_are_asked_for_in_the_order_that_is(board, evening, draw):
    asked: dict[str, dict[str, str]] = {
        "all": {},
        "learning": {"only": "state=learning"},
        "one kind": {"only": "group=Racing"},
        "finished, by name": {"only": "state=finished", "sort": "name"},
        "by what flew clean": {"only": "state=finished", "sort": "clean"},
        "the other way round": {"only": "state=finished", "sort": "clean turned"},
        "by the time left": {"sort": "time"},
        "found": {"find": "finished SURE1"},
        "most of its drones": {"within": "clean=65:"},
        "a limit of its own": {"within": "clean=77.5:"},
        "not found": {"find": "sure10 stalled"},
    }
    every = model(board, evening, "runs")
    drawn = draw({name: every | {"picks": every["picks"] | picks} for name, picks in asked.items()})
    assert {name: faults(screen) for name, screen in drawn.items() if faults(screen)} == {}
    rows = {name: re.findall(r'data-row="(\w+)"', drawn[name]) for name in drawn}
    running = ["flat", "fresh", "silent", "through", "wild"]
    assert (len(rows["all"]), rows["all"][:5]) == (12, running)
    assert rows["learning"] == running
    assert set(rows["one kind"]) == {"fresh", "old"}
    assert rows["finished, by name"] == ["faster", "sure0", "sure3", "sure10"]
    assert rows["by what flew clean"] == ["sure3", "sure0", "sure10", "faster"]
    assert rows["the other way round"] == rows["by what flew clean"][::-1]
    assert set(rows["by the time left"][:2]) == {"flat", "wild"}  # the two that are learning
    assert (rows["found"], rows["not found"]) == (["sure10"], [])
    assert set(rows["most of its drones"]) == {"sure10", "sure0", "sure3", "faster"}
    assert set(rows["a limit of its own"]) == {"sure10", "sure0", "sure3"}
    # What narrows them stands in one row over the table. Each choice says how many runs it would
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
    assert re.findall(marked, drawn["all"]) == []
    assert "|5|runs found|of 12|Learning|" in words(drawn["learning"])
    assert ("data-anew" in drawn["all"], "data-anew" in drawn["learning"]) == (False, True)
    assert "|12 of 12|" in words(drawn["all"])
    assert "|5 of 12|" in words(drawn["learning"])
    # A number narrows in a few steps. A limit that is none of them, as an older address may
    # have it, is one more choice.
    steps = [("", "12", True), ("95:", "0", False), ("80:", "0", False), ("65:", "4", False)]
    assert choices(drawn["all"], "within", "clean")[:4] == steps
    assert choices(drawn["a limit of its own"], "within", "clean")[-1] == ("77.5:", "3", True)
    assert "|77.5 % and up|" in words(drawn["a limit of its own"])
    # The heading of a column says that the order is by it: as they come, by when.
    pressed = r'data-sort="(\w+)" aria-pressed="true"'
    assert re.findall(pressed, drawn["finished, by name"]) == ["name"]
    assert re.findall(pressed, drawn["all"]) == ["time"]
    assert 'value="finished SURE1"' in drawn["found"]
    # A phone has no headings to press, so there the order is a drop-down of its own.
    order = r'<select id="pick-sort" data-pick="sort">.*?<option value="([\w ]*)" selected>([^<]+)<'
    by = {name: there(re.search(order, drawn[name])).groups() for name in drawn}
    assert by["all"] == ("", "Newest first")
    assert by["by what flew clean"] == ("clean", "Cleanest first")
    assert by["by the time left"] == ("time", "By when")
    # Where none is like that, it says how many there would be without each thing asked.
    assert "|No run is like that|Without|“sure10 stalled”|12 left|" in words(drawn["not found"])
    assert "|Show all 12|" in words(drawn["not found"])


def test_where_no_run_is_like_that_each_thing_asked_can_be_taken_back(screens):
    none = screens["runs none"]
    assert re.findall(r'data-row="(\w+)"', none) == []
    asked = none.partition("none-like")[2]
    taken_back = re.findall(r'<button class="without \w+" data-(\w+)', asked)
    assert taken_back == ["only", "free", "forget"]
    said = "|Without|Failed|4 left|Without|65 % and up|still none|Without|“sure”|still none|"
    assert said in words(asked)
    assert "|Show all 16|" in words(asked)
    assert "|0|runs found|of 16|Failed, 65 % and up, “sure”|" in words(none)
    # The drop-downs stay, to choose something else at once.
    assert choices(none, "sift", "state")[-1] == ("failed", "0", True)
    few = screens["runs narrowed"]
    assert re.findall(r'data-row="(\w+)"', few) == ["sure3", "far1", "sure0", "sure10", "faster"]


def test_the_screens_say_which_machine_a_training_is_on(screens):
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
    row = screens["runs"].split('data-row="far0"')[1].split('data-row="')[0]
    assert "|Cluster|" in words(row)


def test_the_list_of_runs_can_be_of_one_machine(board, machines, draw):
    every = model(board, machines, "runs")
    asked = {"": {}, "here": {"only": "on=This computer"}, "cluster": {"only": "on=Cluster"}}
    asked |= {"both": {"only": "on=Cluster~state=waiting"}, "typed": {"find": "laptop"}}
    drawn = draw({name: every | {"picks": every["picks"] | picks} for name, picks in asked.items()})
    assert {name: faults(screen) for name, screen in drawn.items() if faults(screen)} == {}
    rows = {name: re.findall(r'data-row="(\w+)"', drawn[name]) for name in drawn}
    assert (len(rows[""]), len(rows["here"])) == (16, 12)
    assert rows["cluster"] == ["far0", "far2", "far1"]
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
    every = model(board, machines, "runs")
    older = json.loads(json.dumps(every))
    del older["state"]["flown"]  # a program from before it could tell that
    for run in older["state"]["runs"]:
        del run["flown"], run["flown_s"]
    table = every | {"picks": every["picks"] | {"columns": "flown", "sort": "flown"}}
    drawn = draw({"older": older, "table": table})
    assert {name: faults(screen) for name, screen in drawn.items() if faults(screen)} == {}
    assert "|Flown so far|6 days|" in words(panel(screens["now sure0"], "what"))
    # And the table has it of each, where it is asked for.
    row = drawn["table"].split('data-row="sure0"')[1].split('data-row="')[0]
    assert '<div class="c c-flown">6 days</div>' in row
    assert re.findall(r'data-row="(\w+)"', drawn["table"])[0] == "flat"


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
    lists = {name: one | {"tab": "runs"} for name, one in (("list", told), ("older list", older))}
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
    assert "|Runs|2 ended|" in quiet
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


def test_with_no_runs_every_screen_says_so(board, left, draw):
    now = time.time()
    answers = {
        "pilots": board.pilots(now),
        "compare": board.compare([], now),
    }
    drawn = draw({tab: model(board, now, tab, **answers) for tab in TABS})
    assert {tab: faults(screen) for tab, screen in drawn.items() if faults(screen)} == {}
    assert "No trainings found" in drawn["now"]
    assert f"|Looked in|{left.folder}|" in words(drawn["now"])
    assert "No runs yet" in drawn["runs"]
    assert "No pilot has been tested yet" in drawn["pilots"]
    assert "Nothing to compare yet" in drawn["compare"]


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
    differs = f"|wide: camera angle known to 2°|sure: {known}|"
    better = words(panel(drawn["now"], "better"))
    assert better.startswith("|Better?|against sure|Unlike|") and differs in better
    results = words(panel(drawn["compare"], "part-of"))
    assert (
        "|Tested differently than|1|2|wide|" in results
        and "|wide|camera angle known to 2°|" in results
    )


def test_a_pilot_that_was_tested_on_none_of_the_first_tracks_says_on_which_it_was(
    board, left, draw
):
    left.run("starter", LESSON, then=[left.test("box", 900), left.test("clover", 880)])
    left.run("racer", LESSON, then=flew(left, 863, 874))  # the newest, so its tracks come first
    now = left.look()[1]
    screen = draw({"pilots": model(board, now, "pilots", pilots=board.pilots(now))})["pilots"]
    assert faults(screen) == []
    heads, *lines = panel(screen, "wall").split('<div class="whose">')
    tracks = re.findall(r'data-track="(\w+)"', heads)
    assert tracks[:2] == ["track1", "track2"] and {"box", "clover"} < set(tracks)
    # Each has a place under every track, with a dash where it did not fly.
    rows = {there(re.search(r'data-pilot="(\w+)"', line))[1]: line for line in lines}
    flown = {name: re.findall(r'data-of="(\w+)"', line) for name, line in rows.items()}
    assert flown == {"racer": ["track1", "track2", "unseen"], "starter": ["box", "clover"]}
    for name, line in rows.items():
        assert line.count(">\u2013</div>") == len(tracks) - len(flown[name])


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
    # The columns of the list of runs have theirs put together: c-state from "state".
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
