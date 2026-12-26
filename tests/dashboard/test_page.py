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
from air65.dashboard.pilots import VERDICTS, race_window, records
from air65.dashboard.publish import gathered
from air65.dashboard.runs import STATES
from air65.dashboard.words import clean
from air65.pilots.real import Conditions
from air65.training.train_circuit import Lesson
from air65.trials.details import Details
from drawn import NODE, answer, faults, read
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
MARKS = {"tab", "watch", "run", "measure", "track", "across", "slot", "make", "circuit", "fit"}
MARKS |= {"menu"}  # of the machine's numbers
MARKS |= {"show", "at", "sort"}  # of the list of runs
MARKS |= {"more"}  # of a number that has details
KEEPS = "keep"  # and what a list that scrolls is marked with, for patch.js to know it again
# Asks the menu where its links lead: with what a browser keeps, and with one that keeps nothing.
LEADS = """
import {pathToFileURL} from "node:url";

const [page] = process.argv.slice(2);
const {PARTS, leads, parts} = await import(pathToFileURL(`${page}/parts.js`).href);
const {TABS, tabs} = await import(pathToFileURL(`${page}/top.js`).href);
const refuse = () => { throw new Error("this browser keeps nothing"); };
const held = new Map();
const keeping = {
  getItem: name => held.get(name) ?? null,
  setItem: (name, at) => held.set(name, at),
};
console.log(JSON.stringify({
  menus: PARTS.map(([id]) => parts(id)),
  tabs: TABS.map(([id]) => [id, parts("training", {inside: tabs(id)})]),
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
const drawn = ({on, shut, keys, inside, ...heard}) => {
  const told = tells(heard);
  return [told, parts(on, {told, shut, keys, inside})];
};
const asked = Object.entries(JSON.parse(readFileSync(given, "utf8")));
console.log(JSON.stringify(Object.fromEntries(asked.map(([name, told]) => [name, drawn(told)]))));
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
    picks |= dict.fromkeys(("run", "measure", "track", "show", "at", "find", "sort"), "")
    if more.get("chosen"):
        picks["run"] = more["chosen"]["key"]
    held = {"tab": tab, "state": board.state(now, here), "watch": watch, "still": False}
    held |= {"picks": picks, "menu": ""}
    held |= dict.fromkeys(("run", "chosen", "pilots", "compare")) | more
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
def evening(board, left, stand_in, replay_page, until) -> float:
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
    left.race_window(sure10)
    replay_page(left.folder / "show" / "race.html", TRACK1, ["sure10", "sure3"])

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

    def flown(kind: str, name: str, circuit: str, state: str) -> None:
        pilot = left.folder / f"{name}.pt"
        assert board.make(kind, name, circuit, then)
        until(lambda: board.jobs.state(kind, pilot, circuit)["state"] == state, f"it to be {state}")

    flown("places", "sure10", "track1", "made")
    stand_in.will("crash")
    flown("replay", "sure3", "track2", "failed")
    stand_in.will("wait")
    flown("places", "sure3", "track1", "making")
    flown("places", "sure3", "track2", "waiting")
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
    """Every screen of that evening: Now and Runs of each run by "now NAME" and so on, and
    Pilots, Compare and all the runs."""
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
        models[f"runs {key}"] = model(board, now, "runs", key, chosen=detail)
    return draw(models)


def test_no_screen_of_any_run_has_a_slip_in_it(screens):
    assert len(screens) == 4 + 2 * 16
    assert {name: faults(screen) for name, screen in screens.items() if faults(screen)} == {}
    for name, screen in screens.items():
        assert screen.startswith('<header class="readings"><label class="meta watch">'), name


def test_the_page_listens_for_every_mark_that_a_screen_carries(screens):
    marks = set().union(*(read(screen).marks for screen in screens.values()))
    assert marks == MARKS | {KEEPS}
    listens = "".join(
        (PAGE / f"{name}.js").read_text("utf-8") for name in ("main", "details", "fly")
    )
    for mark in sorted(MARKS):
        assert f"data-{mark}" in listens or f"dataset.{mark}" in listens, mark


def test_the_menu_leads_to_every_part_of_the_site_and_back_to_where_it_was_left(tmp_path):
    asked = answer(tmp_path, LEADS)
    links = r'<a class="part( on)?" href="([^"]+)" data-part="(\w+)"[^>]*>(\w+)</a>'
    for i, menu in enumerate(asked["menus"]):
        found = re.findall(links, menu)
        assert [name for *_, name in found] == ["Training", "Flights", "Fly"]
        assert [bool(on) for on, *_ in found] == [j == i for j in range(3)]
        assert menu.count('aria-current="page"') == 1
    # The block of Training holds the names of its screens, with the open one marked.
    assert tuple(name for name, _ in asked["tabs"]) == TABS
    for name, menu in asked["tabs"]:
        assert faults(menu) == [], name
        assert re.findall(r'<button class="tab on" data-tab="(\w+)"', menu) == [name]
        assert re.findall(r'data-tab="(\w+)"', menu) == list(TABS)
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
    assert says["practised"]["flights"] == ("No time", f"Latest: slow lap, {TRACK1}")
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
    assert "after landing" in drawn["air"][1]
    assert "after landing" not in drawn["down"][1]


def test_a_number_of_the_machine_has_all_there_is_to_say_of_it_under_its_box(board, left, draw):
    left.run("p", LESSON, upto=20)
    now = left.look()[1]
    card = Card("GeForce", busy=0.9, used_mb=7000, total_mb=8000, heat_c=61.0, watts=None)
    heat = Went([50.0, 61.0, None, 60.0, 61.0], now - 240, 61.0, now, now - 240)
    seen = Seen(at=now, card=card, memory_gb=(20.0, 48.0), disk_gb=(800.0, 1000.0))
    board.machine.seen = replace(seen, went={"Card heat": heat})
    told = model(board, now, "now", "p", run=board.run("p", now))
    older = json.loads(json.dumps(told))  # what a program said that had no more to say
    for chip in older["state"]["chips"]:
        del chip["more"]
    drawn = draw(
        {
            "shut": told,
            "pressed": told | {"menu": "Card heat"},
            "picture": told | {"still": True},
            "older": older,
        }
    )
    assert {name: faults(screen) for name, screen in drawn.items() if faults(screen)} == {}
    box = r'<div class="gauge( on)?"><button class="chip (\w)" data-menu="([\w ]+)" aria-expanded='
    looks = {"Card": "n", "Card memory": "y", "Card heat": "g", "Memory": "g", "Disk": "g"}
    assert re.findall(box, drawn["shut"]) == [("", look, name) for name, look in looks.items()]
    assert [name for on, _, name in re.findall(box, drawn["pressed"]) if on] == ["Card heat"]
    assert 'data-menu="Card heat" aria-expanded="true"' in drawn["pressed"]
    assert 'aria-expanded="true"' not in drawn["shut"]
    # Each has its panel, shown or not, and the yellow one says why it is.
    panels = drawn["shut"].split('<div class="tip" role="group" aria-label="More about: ')[1:]
    assert [panel.split('"')[0] for panel in panels] == list(looks)
    assert [WHY["Card memory", "y"] in panel for panel in panels] == [False, True] + [False] * 3
    # The curve of the heat has a gap where nothing was known of it.
    curve = there(re.search(r'<path d="([^"]+)" fill="none" stroke="var\(--ink\)"', panels[2]))[1]
    assert [part.count(" ") for part in curve.split("M")] == [0, 2, 2]
    # In a picture nothing can be pressed, and an older program had the numbers alone.
    for name in ("picture", "older"):
        assert drawn[name].count('<div class="gauge"><div class="chip ') == len(looks), name
        assert 'class="tip"' not in drawn[name], name


def test_another_device_is_shown_every_flight_and_offered_none(board, evening, draw):
    now = evening
    models = {}
    for here in (True, False):
        for key in ("sure0", "sure3", "sure10"):
            chosen = board.run(key, now)
            models[f"{key} {here}"] = model(board, now, "runs", key, here, chosen=chosen)
    drawn = draw(models)
    assert {name: faults(screen) for name, screen in drawn.items() if faults(screen)} == {}
    for key in ("sure0", "sure3", "sure10"):
        own, other = drawn[f"{key} True"], drawn[f"{key} False"]
        # What is made, being made or failed is shown to both alike: only the buttons are not.
        assert "data-make" not in other, key
        for says in ('href="/replay?page=', "Being flown</div>", "Waiting its turn</div>"):
            assert other.count(says) == own.count(says), (key, says)
        assert other.count(">Failed</div>") == own.count(">Failed</div>"), key
    # sure0 has no flight yet: its own machine offers both kinds, another device is told why not.
    assert drawn["sure0 True"].count('data-make="replay"') == 2
    assert drawn["sure0 True"].count('data-make="places"') == 2
    assert drawn["sure0 False"].count("Not made yet") == 4
    asked_there = "Only on the dashboard's own computer."
    assert asked_there in drawn["sure0 False"] and asked_there not in drawn["sure0 True"]
    assert ">Try again</button>" in drawn["sure3 True"]
    assert "Try again" not in drawn["sure3 False"]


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
        assert re.search(rf'<div class="st( m)?">{banner}</div>', screens[f"now {name}"]), name
    tally = "1 stalled, 2 learning, 1 levelling off, 1 starting, 1 testing, 1 out of touch"
    assert f"Training now<span>{tally}</span>" in screens["now wild"]
    assert "<span>Graphics card</span><b>In use</b>" in screens["now wild"]
    assert "Is it healthy?" in screens["now wild"]
    assert "No numbers yet." in screens["now fresh"]
    assert "The error it ended with" in screens["now broke"]
    assert "torch.OutOfMemoryError: CUDA out of memory." in screens["now broke"]
    finished = screens["now sure10"]
    assert "How its pilot did" in finished
    assert "Is it better?" in finished
    assert re.search(r'<a class="pl" href="/replay\?page=[0-9a-f]{16}" target="_blank"', finished)
    assert "In the race window</span><b>cam9</b>" in finished


def test_the_runs_screen_offers_follows_and_shows_a_pilots_flights(screens):
    made, others = screens["runs sure10"], screens["runs sure3"]
    assert "53 of 400 crashed, most on the way to gate 2." in made
    assert "344 flew clean, 86 in 100. Its test: 87 in 100. 3 gave up." in made
    assert 'data-make="places" data-circuit="track2">Find where they crash</button>' in made
    assert 'data-make="replay" data-circuit="track2">Make one</button>' in made
    assert 'title="the pilot would not fly">Failed</div>' in others
    assert 'data-make="replay" data-circuit="track2">Try again</button>' in others
    assert "Being flown</div><span>25 % of its laps, for " in others
    assert "Waiting its turn" in others
    assert "Tested once its training is over." in screens["runs wild"]
    assert "Its log has no tests." in screens["runs early"]
    assert "It saved no settings." in screens["runs old"]
    assert "16 found" in screens["runs"]  # a log of tests is none


def test_the_other_screens_hold_runs_against_each_other_and_explain(screens):
    pilots = screens["pilots"]
    assert '<div class="big">cam9</div>' in pilots
    assert "the pilot that the training sure10 made" in pilots
    assert ">Race window</div>" in pilots
    for record in records("track1"):  # an upright line in the chart, with its time beside it
        who = record["who"].split(" (")[0]
        assert f">{who} {record['s']:.2f}</div>" in pilots
    assert pilots.count('role="link"') == 5  # sure0, sure3, sure10, faster and far1 were tested
    assert "<b>by hand</b>" in pilots

    three = screens["compare three"]
    assert three.count('<select data-slot="') == 3
    assert "They were told" in three
    assert "Is it better?" in three
    assert "than sure10" in three


def test_a_run_that_keeps_a_journal_shows_how_its_learning_goes(screens):
    learning, over = screens["now wild"], screens["runs sure10"]
    # Its buttons stand in two rows: what it prints, and the numbers of its learning.
    flying = '<div class="k">Flying</div><div class="seg">'
    inner = '<div class="k">Learning</div><div class="seg">'
    assert f'{flying}<button class="on" data-measure="reward">Reward</button>' in learning
    assert f'{inner}<button class="" data-measure="change">Change</button>' in learning
    assert learning.count('<div class="chk') == 7
    for check in ("Updates are gentle", "The judge foresees"):
        assert f"<b>{check}</b>" in learning

    # The curves of its learning stand under its tests and where its drones crash.
    assert over.index("Where they crash<span>") < over.index("How it learnt")
    assert "Judge's error</b>" in over
    assert "Where it came from</div>" in over
    assert "<span>Its code</span><b>commit 0abc123</b>" in over
    assert "air65 train-circuit --out runs/p.pt --updates 3000</div>" in over
    assert "<span>Its journal of the learning</span><b>sure10.journal, " in over

    three = screens["compare three"]  # of which the first, sure10, kept a journal
    assert flying in three
    assert three.count(">Change<") == 1  # a button: the table holds what a training prints

    for name in ("now flat", "runs sure3", "compare"):  # runs that kept none
        for said in ("Flying</div>", "How it learnt", "Where it came from"):
            assert said not in screens[name], (name, said)
    assert screens["now flat"].count('<div class="chk') == 5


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
    said = r'<div class="than"><div class="flag \w">([^<]+)</div><div>(\w+) <b'
    assert re.findall(said, drawn["now"]) == [
        ("Better", "than"),
        ("Worse", "than"),
        ("Mixed", "against"),
        ("No real difference", "from"),
        ("Tested differently", "from"),
        ("Cannot be told", "against"),
        ("Not comparable", "with"),
    ]
    assert "Tested differently</div><div>from sure10</div>" in drawn["compare"]
    assert "Cannot be told</div><div>against sure10</div>" in drawn["compare"]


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
    assert '<option value="wild" selected>wild · running</option>' in drawn["now"]
    assert '<button class="on" data-measure="crashes">' in drawn["now"]
    assert '<button class="on" data-measure="foreseen">' in drawn["inner"]
    assert '">Foreseen<span>higher is better</span></div>' in drawn["inner"]
    assert 'stroke="var(--ink)" stroke-width="3"' in drawn["inner"]  # its curve, in ink
    assert '<button class="on" data-track="track2">' in drawn["pilots"]
    assert '<button class="on" data-across="hours">' in drawn["compare"]
    assert {name: faults(screen) for name, screen in drawn.items() if faults(screen)} == {}


def test_a_training_that_got_a_little_slower_is_drawn_a_little_lower(board, left, draw):
    left.run("p", LESSON, upto=20)
    now = left.look()[1]
    detail = board.run("p", now)
    detail["series"]["speed"] = [0.6, 0.6, 0.5]  # its three lines: a sixth slower at the last
    models = {
        "runs": model(board, now, "runs", "p", chosen=detail),
        "speed": model(board, now, "now", "p", run=detail),
        "gates": model(board, now, "now", "p", run=detail),
    }
    models["speed"]["picks"]["measure"] = "speed"
    models["gates"]["picks"]["measure"] = "gates"
    drawn = draw(models)
    # Through the run, its speed is the blue curve, 40 high: from 4 at the top to 36 at nothing.
    blue = re.escape('fill="none" stroke="var(--blue-text)"')  # a line, so the blue of text
    curve = there(re.search(rf'<path d="([^"]*)" {blue}', drawn["runs"]))[1]
    assert curve.startswith("M0.0 4.0L")
    assert curve.endswith(" 9.3")
    # And its chart reaches down to nothing, which the chart of another number does not.
    nothing = r'<div class="lab" style="right:\d+px;top:\d+px">0</div>'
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
    # what they say to stand in one line: the middle one stands a line lower.
    grows, shrink = "A crash costs more from here", "Steps and trying out shrink from here"
    full = "A crash costs the full 5 points"
    tops = [line_of(says, drawn["scratch"]) for says in (grows, shrink, full)]
    assert tops == [16, 33, 16]
    for says in (grows, shrink, full):  # and the marks on its bar say it to a pointer
        assert f'title="{says}"></s>' in drawn["scratch"]
    # One that goes on from a pilot has the one mark.
    assert line_of(shrink, drawn["on"]) == 16
    assert f'title="{shrink}"></s>' in drawn["on"]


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
    rows = {name: re.findall(r'class="pick" data-run="(\w+)"', drawn[name]) for name in drawn}
    running = ["flat", "fresh", "silent", "through", "wild"]
    assert (len(rows["all"]), rows["all"][:5]) == (12, running)
    assert rows["running"] == running
    assert set(rows["cut short"]) == {"early", "old", "broke"}
    assert rows["finished, by name"] == ["faster", "sure0", "sure3", "sure10"]
    assert rows["by what flew clean"] == ["sure3", "sure0", "sure10", "faster"]
    assert set(rows["by the time left"][:2]) == {"flat", "wild"}  # the two that are learning
    assert (rows["found"], rows["not found"]) == (["sure10"], [])
    # Each button says how many runs it shows, and the heads which one the order is by.
    button = r'<button class="(\w*)" data-show="(\w*)">([^<]+)<i> (\d+)<'
    buttons = re.findall(button, drawn["running"])
    assert buttons == [
        ("", "", "All", "12"),
        ("on", "running", "Running", "5"),
        ("", "finished", "Finished", "4"),
        ("", "cut", "Cut short", "3"),
    ]
    assert "Runs<span>5 of 12</span>" in drawn["running"]
    assert "Runs<span>4 of 12</span>" in drawn["finished, by name"]
    assert re.findall(r'on" data-sort="(\w+)"', drawn["finished, by name"]) == ["name"]
    assert re.findall(r'on" data-sort="(\w+)"', drawn["all"]) == []
    assert 'value="finished SURE1"' in drawn["found"]
    assert "No run is like that." in drawn["not found"]


def test_the_screens_say_which_machine_a_training_is_on(screens):
    far, here = screens["now far0"], screens["now wild"]
    panel = '<div class="p machine"><div class="h">{}'
    assert panel.format("Cluster<span>") in far and panel.format("This machine</div>") in here
    assert "<span>Its card</span><b>A Card, 97 % busy, 61 °C</b>" in far
    assert "Its card" not in here
    for screen in (far, here):  # the others are counted under either
        assert "<span>Cluster</span><b>1 running, 1 waiting, fetched " in screen
        assert "<span>Laptop</span><b>1 running, no word since " in screen
    assert re.search(r"Update 55 of 100, on Cluster</div>", far)
    assert 'data-tab="runs" data-show="waiting">1 waits in a queue</button>' in here
    assert "Its machine<span>Cluster, fetched " in screens["runs far0"]
    assert "Sent there with</div>" in screens["runs far2"]
    assert "Its machine" not in screens["runs wild"]
    assert re.search(r"far1</b> &nbsp;on Cluster, [^<]+, seed 2<", screens["runs"])


def test_the_list_of_runs_can_be_of_one_machine(board, machines, draw):
    every = model(board, machines, "runs")
    asked = {"": {}, "here": {"at": "here"}, "cluster": {"at": "on Cluster"}}
    asked |= {"both": {"at": "on Cluster", "show": "waiting"}, "typed": {"find": "laptop"}}
    drawn = draw({name: every | {"picks": every["picks"] | picks} for name, picks in asked.items()})
    assert {name: faults(screen) for name, screen in drawn.items() if faults(screen)} == {}
    rows = {name: re.findall(r'class="pick" data-run="(\w+)"', drawn[name]) for name in drawn}
    assert (len(rows[""]), len(rows["here"])) == (16, 12)
    assert rows["cluster"] == ["far0", "far2", "far1"]
    assert (rows["both"], rows["typed"]) == (["far2"], ["lost"])
    # Each button counts what it would show of what the other row of them leaves.
    button = r'<button class="(\w*)" data-(?:show|at)="([\w ]*)">([^<]+)<i> (\d+)<'
    buttons = re.findall(button, drawn["both"])
    assert buttons == [
        ("", "", "All", "3"),
        ("", "running", "Running", "1"),
        ("on", "waiting", "Waiting", "1"),
        ("", "finished", "Finished", "1"),
        ("", "", "Everywhere", "1"),
        ("", "here", "This machine", "0"),
        ("on", "on Cluster", "Cluster", "1"),
        ("", "on Laptop", "Laptop", "0"),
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
    assert "Simulated flying time" not in drawn["older"] and shown["older"] == []
    # Beside a run that is open there is the list alone, and what is said is of that run.
    assert "Simulated flying time" not in screens["runs sure0"]
    assert '<div class="k">Flown, all drones together</div>' in screens["runs sure0"]
    # The table has it of each run, and so has the line of one that is over where there is none.
    assert '<div class="c c-flown fig">6 days</div>' in drawn["now"]
    assert '<div class="cut last">Flew 6 days, finished ' in drawn["now"]
    in_order = draw({"most": every | {"picks": every["picks"] | {"sort": "flown"}}})["most"]
    assert re.findall(r'class="pick" data-run="(\w+)"', in_order)[0] == "flat"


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
    assert "data-at" not in drawn["list"] and "Waiting" not in drawn["list"]


def test_more_trainings_at_once_than_a_few_have_a_line_each_and_the_bad_ones_first(
    board, left, draw
):
    names = [f"p{number}" for number in range(2, 6)]
    for name in names:
        left.run(name, LESSON, upto=20)
    now = left.look()[1]
    logs = [left.folder / f"{name}.log" for name in names]
    os.utime(logs[2], (now - 900.0, now - 900.0))

    def at_once(count: int) -> dict[str, Any]:
        writing = [Training(1, now - 1e4, log, log.with_suffix(".pt")) for log in logs[-count:]]
        board.machine.seen = Seen(trainings=writing)
        return model(board, now + 2 * FRESH_S * count, "now", "p5", run=board.run("p5", now))

    drawn = draw({"few": at_once(3), "many": at_once(4)})
    rows = {name: re.findall(r'data-watch="(\w+)"', drawn[name]) for name in drawn}
    assert rows == {"few": ["p4", "p3", "p5"], "many": ["p4", "p2", "p3", "p5"]}
    assert '<div class="p training">' in drawn["few"]
    assert "3 on the graphics card" in drawn["few"]
    assert '<div class="p training many">' in drawn["many"]
    assert "<span>1 stalled, 3 learning</span>" in drawn["many"]
    # The button leads to all of them in the table.
    table = 'data-tab="runs" data-show="running">All 4 in a table</button>'
    assert [table in drawn[name] for name in ("few", "many")] == [False, True]


def test_among_many_curves_only_the_watched_one_has_its_name_at_its_end(board, left, draw):
    left.run("p", LESSON, upto=40)
    left.run("q", replace(LESSON, hard=True), upto=60)
    now = left.look()[1]
    alone = board.run("p", now)
    sister = alone["beside"][0]
    beside = [sister | {"name": f"q{number}", "key": f"q{number}"} for number in range(9)]
    few = model(board, now, "now", "p", run=alone | {"beside": beside[:4]})
    many = model(board, now, "now", "p", run=alone | {"beside": beside})
    drawn = draw({"few": few, "many": many})
    ends = {name: re.findall(r'<div class="lab e[^>]*>(\w+)</div>', drawn[name]) for name in drawn}
    assert sorted(ends["few"]) == ["p", "q0", "q1", "q2", "q3"]
    assert ends["many"] == ["p"]
    # The watched one's stands within a line of its dot, wherever the others have to go.
    dot = float(there(re.search(r' cy="([\d.]+)" r="6"', drawn["few"]))[1])
    stands = int(there(re.search(r'<div class="lab e s"[^>]*;top:(\d+)px', drawn["few"]))[1])
    assert stands == pytest.approx(dot - 8, abs=17)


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
    assert f"Nothing in {left.folder} yet." in drawn["now"]
    assert "Runs<span>0 found</span>" in drawn["runs"]
    assert "There are no runs yet." in drawn["runs"]
    assert "No pilot has been tested yet." in drawn["pilots"]
    assert "There are no runs to compare yet." in drawn["compare"]
    assert all("<span>Graphics card</span><b>Free</b>" in screen for screen in drawn.values())


def test_the_card_is_not_called_free_while_something_else_computes_on_it(board, left, draw):
    left.run("p", LESSON, upto=20)
    now = left.look()[1]
    models = {name: model(board, now, "now", "p", run=board.run("p", now)) for name in "ab"}
    models["b"]["state"]["card_in_use"] = True
    drawn = draw(models)
    assert faults(drawn["b"]) == []
    elsewhere = "Something else is using the graphics card."
    assert elsewhere not in drawn["a"] and elsewhere in drawn["b"]


def test_a_screen_says_when_its_answer_has_not_come_or_no_longer_comes(board, left, draw):
    left.run("p", LESSON, upto=20)
    now = left.look()[1]
    models = {tab: model(board, now, tab, "p") for tab in TABS}
    models["lost"] = model(board, now, "now", "p", run=board.run("p", now))
    models["lost"]["state"]["lost"] = True
    drawn = draw(models)
    assert {name: faults(screen) for name, screen in drawn.items() if faults(screen)} == {}
    assert 'data-run="p"' in drawn["runs"]  # all of them, until one is chosen
    assert "Reading the tests…" in drawn["pilots"]
    assert "Reading the runs…" in drawn["compare"]
    assert "No answer since</span>" in drawn["lost"]
    assert "No answer since</span>" not in drawn["now"]
    assert "<span>Time</span>" not in "".join(drawn.values())  # no clock is shown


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
    # and under what stands in its place each pilot has a line that may run on to the next.
    verdict = r'<div class="than"><div class="flag (\w)">([^<]+)<'
    assert re.findall(verdict, drawn["now"]) == [("n", "Tested differently")]
    assert "Tested differently</div><div>from sure</div>" in drawn["compare"]
    known = f"camera angle known to {RADIO.camera_off_deg:g}°"
    for screen in drawn.values():
        line = r'<div class="why"><span class="q">(\w+):</span> ([^<]+)</div>'
        assert re.findall(line, screen) == [("wide", "camera angle known to 2°"), ("sure", known)]


def test_a_drawing_and_a_table_are_made_to_the_room_they_have(board, evening, draw):
    now = evening
    curve = model(board, now, "now", "wild", run=board.run("wild", now))
    pilots = model(board, now, "pilots", "wild", pilots=board.pilots(now))
    drawn = draw(
        {
            "not measured": curve,
            "wide": curve | {"sizes": {"curve": {"w": 900, "h": 400}}},
            "narrow": curve | {"sizes": {"curve": {"w": 340, "h": 260}}},
            "none": curve | {"sizes": {"curve": {"w": 20, "h": 0}}},
        }
        | {str(w): pilots | {"sizes": {"table": {"w": w, "h": 600}}} for w in (1240, 1000, 340)}
    )
    assert {name: faults(screen) for name, screen in drawn.items() if faults(screen)} == {}
    said = '<div class="chart" style="width:{}px;height:{}px">'
    assert said.format(786, 348) in drawn["not measured"]
    assert said.format(900, 400) in drawn["wide"]
    assert said.format(340, 260) in drawn["narrow"]
    assert said.format(786, 348) in drawn["none"]
    # A narrow one keeps its room for the curves. What its marks say is told on the bar, and
    # whose curve is whose under the chart, so that nothing is lost with the words on it.
    shrinks = "Steps and trying out shrink from here</div>"
    assert shrinks in drawn["wide"]
    assert shrinks not in drawn["narrow"]
    assert 'title="Steps and trying out shrink from here"></s>' in drawn["narrow"]
    assert '<i class="own"></i><b>wild</b>' in drawn["narrow"]
    # The pilots are rows of a table, rows without what matters least, or a block for each.
    for room, stand in (("1240", "rows"), ("1000", "rows tight"), ("340", "blocks")):
        assert f'<div class="scroll {stand}" data-keep="pilots"' in drawn[room]


def test_the_words_of_a_line_to_beat_stay_between_the_edges_of_its_chart(tmp_path):
    words = r'<div class="lab s over" style="(left|right):(\d+)px;[^>]*>([^<]+)<'
    charts = answer(tmp_path, BEATS)
    assert len(charts) == 4 * 33
    for width, chart in charts:
        ((side, at, says),) = re.findall(words, chart)
        long = 7 * len(says)
        start = int(at) if side == "left" else width - int(at) - long
        assert 56 <= start <= width - 20 - long, (width, side, at)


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
    words = r'<div class="lab (?:e|e s|over)" style="(left|right):(\d+)px;([^"]*)">([^<]+)<'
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
        # The watched one has its name, and both places say what they do. Others' names give way.
        assert {"own", "It costs more from here", "Steps shrink from here"} <= {b[3] for b in boxes}
        assert covered(boxes) == []


def test_the_names_in_a_crowd_of_dots_cover_none_of_them_and_no_other_words(tmp_path):
    words = r'<div class="lab (e s|s|s over)" style="(left|right):(\d+)px;top:(\d+)px">([^<]+)<'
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
            # Where the crowd leaves no place at all, the ringed one's name is over a dot. Then it
            # has no ground behind it, which would hide that.
            assert not over or (look, says) == ("s", "pilot0"), (width, says, top)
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


def test_the_mark_of_the_race_windows_pilot_shows_where_the_top_bar_has_no_room_for_it(screens):
    sheet = (PAGE / "style.css").read_text(encoding="utf-8")
    hidden = re.findall(r"([^{}]+)\{display:none\}", sheet)
    # What the bar says of that pilot gives way at two widths. Both are of the class "race".
    assert [head.strip() for head in hidden if ".race" in head] == [".meta.race"] * 2
    assert '<div class="meta race">' in screens["pilots"]
    assert '<div class="flag race">Race window</div>' in screens["pilots"]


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
    assert classes - set(re.findall(r"[\w-]+", code)) == {"c-state", "c-reward"}


CARD = Card("GeForce", busy=0.9, used_mb=7000, total_mb=8000, heat_c=61.0, watts=None)


def test_the_readings_are_those_of_the_machine_that_the_run_is_on(board, machines, draw):
    now = machines
    board.machine.seen = replace(board.machine.seen, card=CARD)
    keys = {key.rpartition("/")[2]: key for key in (run["key"] for run in board.state(now)["runs"])}
    models = {name: model(board, now, "runs", keys[name]) for name in ("wild", "far0", "lost")}
    here, far, lost = (screen.split("</header>")[0] for screen in draw(models).values())
    assert "<span>Card heat</span>" in here and "<span>Last news</span>" not in here
    assert "<b>97 % busy</b>" in far and "<span>Card heat</span>" not in far
    assert "<span>Last news</span>" in far and 'class="meta card"' not in far
    assert 'class="chips"' not in lost and 'class="meta news lost"' in lost


def test_a_site_on_the_internet_tells_what_the_computer_at_home_would(
    board, left, evening, draw, tmp_path
):
    left.race_window(left.folder / "sure10.pt")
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
        assert 'class="meta card"' not in screen and not faults(screen)
        assert "<span>Standard pilot</span><b>cam9</b>" in screen
    assert "<span>Flew clean</span>" in over and "<span>Last news</span>" not in over
    for name in ("Time left", "Card", "Card heat", "Memory", "Disk", "Last news"):
        assert f"<span>{name}</span>" in runs.split("</header>")[0]
    assert "Is it healthy?" in runs and "Card has room" in runs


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
    left.race_window(left.run("usual", LESSON, then=[left.test("track1", 980, run_s=9.4)]))
    then = [left.test("track1", 970, run_s=9.5), str(more), left.test("track2", 0, run_s=np.inf)]
    left.run("mine", LESSON, then=then)
    runs, _ = left.look()
    race = there(race_window([left.folder], runs))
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
