"""The keys that move about the site, pressed in a real browser on the page's own code."""

import json
import re
import shutil
import subprocess
from collections.abc import Iterator
from functools import partial
from http.server import SimpleHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from threading import Thread
from typing import Any, override

import pytest

from air65.dashboard.dashboard import PAGE

BROWSER = next(filter(None, map(shutil.which, ("google-chrome", "chromium", "chrome"))), None)
pytestmark = pytest.mark.skipif(BROWSER is None, reason="needs Chrome, to press keys in it")

# A page with a list, a field, and buttons of which three would fly a drone. What is asked of it
# is run with `press`, which says whether the browser would still act on the key, and `did`. Time
# is let go by with `later`.
ASKS = """<!doctype html><title></title><link rel="stylesheet" href="site.css">
<header id="heading"><nav><a data-part="fly" href="#fly">Fly</a></nav></header>
<button id="plain">Plain</button><button data-order="start">Start</button>
<button data-order="land">Land</button><button data-start="drone">Connect</button>
<div id="rows"><button data-run="a">a</button><button data-run="b">b</button>
<button data-run="c">c</button></div><input type="search" id="find">
<a id="link" href="#link">Link</a><button id="off" disabled>Off</button>
<script type="module">
import {along, labels, moving} from "./keys.js";
import {meant} from "./commands.js";
import {moved, speed} from "./pointer.js";
const did = [], found = {}, state = {off: false, on: "training"};
const $ = id => document.getElementById(id);
for (const name of ["click", "keydown"]) document.addEventListener(name, event => {
  const {id, dataset} = event.target;
  did.push(name === "click" ? id || Object.values(dataset)[0] : `key ${event.key}`);
});
const own = [["h", "Back", {h: () => { did.push("back"); }}],
  ["1  2", "Screens", {1: () => { did.push("one"); }, 2: () => { did.push("two"); }}],
  ["l", "Laps", {l: (_, n) => { did.push(`laps ${n}`); }}, true]];
moving({off: () => state.off, on: () => state.on, rows: () => [...$("rows").children],
  find: () => $("find"), more: () => state.on === "fly" ? [] : own,
  named: () => ({runs: () => { did.push("runs"); }, "on board": () => { did.push("view"); }})});
const press = (key, more = {}) => (document.activeElement || document.body).dispatchEvent(
  new KeyboardEvent("keydown", {key, bubbles: true, cancelable: true, ...more}));
const marked = () => document.activeElement.dataset.run;
const shown = () => [...document.querySelectorAll(".marks b")].map(b => b.textContent);
const taken = () => did.splice(0);
const later = ms => new Promise(done => setTimeout(done, ms));
const [arrow, line, number] = [".arrow", ".typed-line", ".number"].map(
  name => document.querySelector(name));
const [typed, says] = [line.querySelector("input"), line.querySelector("p")];
const type = text => {
  typed.value = text;
  typed.dispatchEvent(new Event("input", {bubbles: true}));
};
const spot = () => arrow.hidden ? null : arrow.style.transform.match(/[0-9.]+/g).map(Number);
// The pointer goes over the middle of something, with a number and a key for each way.
const over = node => {
  const r = node.getBoundingClientRect(), [x, y] = spot();
  const ways = [[r.left + r.width / 2 - x, "h", "l"], [r.top + r.height / 2 - y, "k", "j"]];
  for (const [by, back, on] of ways) {
    if (Math.abs(by) < 5) continue;
    for (const digit of String(Math.round(Math.abs(by) / 10))) press(digit);
    press(by < 0 ? back : on);
  }
};
SCRIPT
document.title = JSON.stringify(found);
</script>"""


class Quiet(SimpleHTTPRequestHandler):
    @override
    def log_message(self, format: str, *args: Any) -> None:
        pass


@pytest.fixture
def folder(tmp_path: Path) -> Path:
    return shutil.copytree(PAGE, tmp_path / "page")


@pytest.fixture
def address(folder: Path) -> Iterator[str]:
    with ThreadingHTTPServer(("127.0.0.1", 0), partial(Quiet, directory=str(folder))) as server:
        Thread(target=server.serve_forever, daemon=True).start()
        yield f"http://127.0.0.1:{server.server_port}/asks.html"
        server.shutdown()


@pytest.fixture
def pressed(folder: Path, address: str, tmp_path: Path):
    """What a script finds that presses keys on that page."""

    def asked(script: str) -> dict[str, Any]:
        (folder / "asks.html").write_text(ASKS.replace("SCRIPT", script), encoding="utf-8")
        command = [str(BROWSER), "--headless", "--no-sandbox", "--disable-gpu", "--dump-dom"]
        command += [f"--user-data-dir={tmp_path / 'browser'}", "--window-size=1200,800"]
        command += ["--virtual-time-budget=9000", address]
        told = subprocess.run(command, capture_output=True, text=True, check=True, timeout=60)
        title = re.search(r"<title>(.+?)</title>", told.stdout)
        assert title, told.stderr
        return json.loads(title[1])

    return asked


def test_a_list_is_gone_along_and_its_row_opened(pressed):
    found = pressed("""
      const at = keys => { for (const key of keys) press(key); return marked(); };
      found.gone = ["j", "j", "jj", "k", "gg", "G"].map(at);
      press("k"); taken();
      press("Enter");
      found.opened = taken();
      found.free = document.activeElement === document.body;
      found.next = at("j");
      press("h");
      found.own = taken();
      press("g"); press("y");
      found.fly = [taken(), location.hash];
      press("/");
      found.seeks = document.activeElement.id;
      found.typed = [press("j"), taken()];
      press("Enter");
      found.first = marked();
      found.ends = [along(-1, 1, 3), along(-1, -1, 3), along(2, 1, 3), along(0, -1, 3)];
    """)
    assert found["gone"] == ["a", "b", "c", "b", "a", "c"]
    assert found["opened"] == ["b"]
    assert found["free"], "Space is the page's again"
    assert found["next"] == "c"
    assert found["own"] == ["back"]
    assert found["fly"] == [["fly"], "#fly"]
    assert found["seeks"] == "find"
    assert found["typed"] == [True, ["key j"]], "a letter that is typed is only that"
    assert found["first"] == "a"
    assert found["ends"] == [0, 2, 2, 0]


def test_a_label_presses_what_it_stands_on_and_never_what_flies(pressed):
    found = pressed("""
      press("f");
      found.shown = shown();
      for (const letter of found.shown[1]) press(letter);
      found.pressed = taken();
      found.gone = shown();
      press("f"); press("z");
      found.other = [shown(), taken()];
      press("f"); press("Escape");
      found.shut = [shown(), taken()];
      found.many = [1, 16, 17, 90].map(labels);
    """)
    # Two links, the plain button, three rows and the field: not Start, Land or Connect, nor what
    # is off.
    assert len(found["shown"]) == 7
    assert found["pressed"] == ["plain"]
    assert found["gone"] == []
    assert found["other"] == [[], ["key z"]]
    assert found["shut"] == [[], ["key Escape"]], "Esc is always passed on"
    for n, names in zip((1, 16, 17, 90), found["many"], strict=True):
        assert len(set(names)) == n
        assert len({len(name) for name in names}) == 1, "none is the start of another"
        assert not set("".join(names)) & set("hlr"), "letters that land, or that Fly uses"


def test_a_number_says_how_often_and_alone_is_a_key_of_its_own(pressed):
    found = pressed("""
      const at = keys => { for (const key of keys) press(key); return marked(); };
      found.gone = ["2j", "2k", "3G", "1gg", "2gg", "9j", "0"].map(at);
      found.quiet = taken();
      press("1"); press("2");
      found.shown = [number.hidden, number.textContent];
      press("l"); press("l");
      found.laps = [taken(), number.hidden];
      press("2");
      found.early = taken();
      await later(600);
      found.later = [taken(), number.hidden];
      press("1"); press("h");
      found.other = taken();
      press("1"); press("2"); await later(2000);
      found.long = [taken(), number.hidden];
      press("2"); press("Escape"); await later(600);
      found.shut = taken();
      press("1"); state.off = true; await later(600);
      found.air = [taken(), number.hidden];
      Object.assign(state, {off: false, on: "fly"});
      found.fly = [press("1"), number.hidden];
      found.far = [along(-1, 2, 3), along(-1, -2, 3)];
    """)
    # From none, two down is the second. 0 begins no number, and here it is nobody's key.
    assert found["gone"] == ["b", "a", "c", "a", "b", "c", "c"]
    assert found["quiet"] == ["key 0"], "no digit before a key has done what it does alone"
    assert found["shown"] == [False, "12"]
    assert found["laps"] == [["laps 12", "laps 0"], True]
    assert found["early"] == [], "another key may follow"
    assert found["later"] == [["two"], True]
    assert found["other"] == ["one", "back"], "H takes no number, so both do what they do"
    assert found["long"] == [[], True]
    assert found["shut"] == ["key Escape"]
    assert found["air"] == [[], True], "nor once motors run"
    assert found["fly"] == [True, True], "there 1 and 2 are the tabs, at once"
    assert found["far"] == [1, 1]


def test_a_command_leads_somewhere(pressed):
    found = pressed("""
      press(":");
      found.open = [line.hidden, document.activeElement === typed, says.innerText.split(/\\s+/)];
      found.typing = [press("j"), press("1"), press(" "), taken()];
      type("ru"); press("Enter");
      found.runs = [taken(), line.hidden, document.activeElement === document.body];
      press(":"); type("fly"); press("Enter");
      found.fly = [taken(), location.hash];
      press(":"); press("Tab"); press("Tab"); found.tab = typed.value;
      press("Tab", {shiftKey: true}); found.back = typed.value;
      press("Escape");
      found.shut = [line.hidden, taken()];
      press(":"); type("land"); press("Enter");
      found.none = [says.innerText, line.hidden, taken()];
      type(""); press("Backspace");
      found.erased = line.hidden;
      press(":"); type("2"); press("Enter");
      found.row = marked();
      press(":"); type("help"); press("Enter");
      found.help = document.querySelector(".all-keys").hidden;
      press("Escape"); taken();
      press(":"); state.off = true; await later(200);
      found.air = [line.hidden, document.activeElement === document.body];
      found.meant = ["f", "Fly", "x"].map(so => meant(["flyover", "fly"], so));
    """)
    assert found["open"][:2] == [False, True]
    assert " ".join(found["open"][2]) == "training flights fly runs on board help"
    assert found["typing"][:3] == [True, True, True], "what is typed there is only that"
    assert found["runs"] == [["runs"], True, True]
    assert found["fly"] == [["fly"], "#fly"]
    assert [found["tab"], found["back"]] == ["flights", "training"]
    assert found["shut"] == [True, ["key Escape"]]
    assert found["none"] == ["No such command", False, []]
    assert found["erased"]
    assert found["row"] == "b"
    assert found["help"] is False
    assert found["air"] == [True, True], "so that L is heard by the page again"
    assert found["meant"] == [["flyover", "fly"], ["fly", "flyover"], []], "a whole name first"


def test_a_pointer_goes_presses_and_drags(pressed):
    found = pressed("""
      const told = [];
      for (const name of ["pointerdown", "pointermove", "pointerup", "pointercancel"])
        document.addEventListener(name, event => told.push([name, event.target.id, event.buttons]));
      press("m");
      const middle = spot();
      press("l"); press("j"); press("3"); press("h"); press("k");
      found.gone = spot().map((x, i) => x - middle[i]);
      for (const key of "hjkl") dispatchEvent(new KeyboardEvent("keyup", {key}));
      over($("plain")); taken(); told.length = 0; press("Enter");
      found.pressed = [taken(), told.splice(0)];
      over($("link")); press("Enter");
      found.link = [taken(), location.hash];
      told.length = 0;
      for (const node of document.querySelectorAll("[data-order],[data-start],#off")) {
        over(node); press("Enter"); press("v");
      }
      const downs = told.splice(0).filter(([name]) => name === "pointerdown");
      found.flies = [taken(), downs, arrow.className];
      over($("find")); press("Enter");
      found.field = [document.activeElement.id, press("h")];
      $("find").blur(); told.length = 0;
      over($("plain")); told.length = 0; press("v"); press("5"); press("l"); press("v");
      found.dragged = told.splice(0);
      over($("plain")); press("v"); press("Escape");
      found.left = [spot(), told.at(-1)];
      press("m"); press("m"); found.again = spot();
      press("m"); state.on = "fly"; await later(200); found.fly = [spot(), press("m"), spot()];
      state.on = "training"; press("m"); press("v"); state.off = true; await later(200);
      found.air = [spot(), told.at(-1)[0], press("l"), spot()];
      found.moved = [moved([5, 5], [-10, 30], [100, 20]), speed(0) < speed(400), speed(9000)];
    """)
    assert found["gone"] == [-20, 0]
    assert found["pressed"] == [
        ["plain"],
        [["pointerdown", "plain", 1], ["pointerup", "plain", 0]],
    ]
    assert found["link"] == [["link"], "#link"]
    assert found["flies"] == [[], [], "arrow"], "nothing that flies, and nothing that is off"
    assert found["field"] == ["find", True]
    assert found["dragged"] == [
        ["pointerdown", "plain", 1],
        ["pointermove", "plain", 1],
        ["pointerup", "plain", 0],
    ]
    assert found["left"] == [None, ["pointercancel", "plain", 0]]
    assert found["again"] is None
    assert found["fly"] == [None, True, None], "L lands there, and Space starts"
    assert found["air"] == [None, "pointercancel", True, None]
    assert found["moved"] == [[[0, 19], [-5, 16]], True, 1500]


def test_no_key_does_anything_in_the_air(pressed):
    found = pressed("""
      press("f");
      state.off = true;
      const all = ["l", "j", "k", "g", "y", "G", "f", "?", "/", "n", "h", "Enter", " ",
        ":", "m", "v", "5", "1", "Escape"];
      found.left = all.map(key => press(key));
      found.did = taken();
      found.keys = all.map(key => `key ${key}`);
      found.shown = [shown(), document.querySelector(".all-keys").hidden, marked() ?? null];
      found.open = [arrow, line, number].map(node => node.hidden);
      // And on the ground, Fly keeps the keys that it has itself.
      Object.assign(state, {off: false, on: "fly"});
      found.fly = ["l", "r", " ", "Enter", "1", "m", "h"].map(key => press(key));
    """)
    assert all(found["left"])
    assert found["did"] == found["keys"], "each reaches the page, and does nothing else"
    assert found["shown"] == [[], True, None]
    assert all(found["open"])
    assert all(found["fly"])
