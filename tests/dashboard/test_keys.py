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

# A page with a list, what stands over it, a field, and buttons that would fly a drone. What is
# asked of it is run with `press`, which says whether the browser would still act on the key, and
# `did`. Time is let go by with `later`.
ASKS = """<!doctype html><title></title><link rel="stylesheet" href="site.css">
<header id="heading"></header><button data-order="start">Start</button>
<div id="over"><button data-show="">All</button><select id="some">
<option>Alpha</option><option>Beta</option><option value="c">Gamma</option><option>Bravo</option>
</select></div>
<div id="rows"><button data-run="a">a</button><button data-run="b">b</button>
<button data-run="c">c</button></div><input type="search" id="find">
<script type="module">
import {along, moving} from "./keys.js";
import {lettered} from "./choices.js";
const did = [], found = {}, state = {off: false, on: "training"};
const $ = id => document.getElementById(id);
for (const name of ["click", "keydown"]) document.addEventListener(name, event => {
  const {id, dataset} = event.target;
  did.push(name === "click" ? id || Object.values(dataset)[0] : `key ${event.key}`);
});
$("some").addEventListener("change", event => did.push(`chose ${event.target.value}`));
moving({off: () => state.off, on: () => state.on, rows: () => [...$("rows").children],
  above: () => [...$("over").children], find: () => $("find"),
  own: () => state.on === "fly" ? {} : {1: () => { did.push("one"); }}});
const press = (key, more = {}) => (document.activeElement || document.body).dispatchEvent(
  new KeyboardEvent("keydown", {key, bubbles: true, cancelable: true, ...more}));
const marked = () => {
  const {id, dataset} = document.activeElement;
  return id || dataset.run || (dataset.show === "" ? "all" : null);
};
const [help, list] = [".all-keys", ".choices"].map(name => document.querySelector(name));
const at = () => list.hidden ? null : list.querySelector(".at").textContent;
const mouse = (node, ...kinds) => {
  const r = node.getBoundingClientRect(), clientX = r.left + 9, clientY = r.top + 9;
  return kinds.map(kind => node.dispatchEvent(
    new MouseEvent(kind, {bubbles: true, cancelable: true, clientX, clientY})));
};
const taken = () => did.splice(0);
const later = ms => new Promise(done => setTimeout(done, ms));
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
        # Without a window it has no mouse either, unless it is told that it has one.
        mouse = (
            "primaryHoverType=2,availableHoverTypes=2,primaryPointerType=4,availablePointerTypes=4"
        )
        command += [f"--blink-settings={mouse}", "--virtual-time-budget=9000", address]
        told = subprocess.run(command, capture_output=True, text=True, check=True, timeout=60)
        title = re.search(r"<title>(.+?)</title>", told.stdout)
        assert title, told.stderr
        return json.loads(title[1])

    return asked


def test_a_list_is_gone_along_and_its_row_opened(pressed):
    found = pressed("""
      const go = keys => { for (const key of keys) press(key); return marked(); };
      found.gone = ["j", "j", "jj", "k", "gg", "G"].map(go);
      press("k"); taken();
      press("Enter");
      found.opened = taken();
      found.free = document.activeElement === document.body;
      found.next = go("j");
      found.above = ["ggk", "k", "k", "j", "jj"].map(go);
      press("1");
      found.own = taken();
      press("/");
      found.seeks = marked();
      found.typed = [press("j"), press("g"), taken()];
      press("Enter");
      found.first = marked();
      found.ends = [along(-1, 1, 3), along(-1, -1, 3), along(2, 1, 3), along(0, -1, 3)];
      found.from = [along(-1, 1, 5, 2), along(-1, 1, 2, 2)];
    """)
    assert found["gone"] == ["a", "b", "c", "b", "a", "c"]
    assert found["opened"] == ["b"]
    assert found["free"], "Space is the page's again"
    assert found["next"] == "c"
    assert found["above"] == ["some", "all", "all", "some", "b"], "what stands over the list"
    assert found["own"] == ["one"]
    assert found["seeks"] == "find"
    assert found["typed"] == [True, True, ["key j", "key g"]], "a letter that is typed is only that"
    assert found["first"] == "a"
    assert found["ends"] == [0, 2, 2, 0]
    assert found["from"] == [2, 1]


def test_a_drop_down_is_gone_along_too(pressed):
    found = pressed("""
      const go = keys => { for (const key of keys) press(key); return at(); };
      $("some").focus();
      found.shut = at();
      press("Enter");
      found.open = at();
      found.gone = ["j", "j", "k", "G", "j", "gg", "k", "b", "b"].map(go);
      taken(); press("Enter");
      found.chosen = [at(), taken(), document.activeElement === document.body];
      $("some").focus(); press(" ");
      found.again = [at(), list.querySelector("[aria-selected=true]").textContent];
      press("j"); press("Escape");
      found.left = [at(), $("some").value, taken(), document.activeElement === document.body];
      found.mouse = [mouse($("some"), "mousedown"), at()];
      mouse(list.children[2], "mousedown", "mouseup", "click");
      found.pressed = [at(), taken()];
      mouse($("some"), "mousedown"); mouse($("some"), "mousedown");
      found.twice = at();
      mouse($("some"), "mousedown"); mouse($("find"), "mousedown");
      found.beside = at();
      $("some").focus(); press("Enter"); state.off = true; await later(200);
      found.air = [at(), document.activeElement === document.body];
      found.own = [mouse($("some"), "mousedown"), at()];
      found.lettered = [lettered(["a", "Bc", "b"], 1, "b"), lettered(["a"], 0, "x")];
    """)
    assert found["shut"] is None
    assert found["open"] == "Alpha"
    assert found["gone"] == [
        *("Beta", "Gamma", "Beta", "Bravo", "Bravo"),
        *("Alpha", "Alpha", "Beta", "Bravo"),
    ]
    assert found["chosen"] == [None, ["chose Bravo"], True]
    assert found["again"] == ["Bravo", "Bravo"]
    assert found["left"] == [None, "Bravo", ["key Escape"], True], "Esc is always passed on"
    assert found["mouse"] == [[False], "Bravo"], "in place of the browser's own list"
    assert found["pressed"] == [None, ["chose c"]], "and the page hears of no press beside it"
    assert found["twice"] is None
    assert found["beside"] is None
    assert found["air"] == [None, True], "so that L is heard by the page again"
    assert found["own"] == [[True], None], "the browser's list, as the page's keys are off"
    assert found["lettered"] == [2, 0]


def test_a_press_anywhere_in_the_box_of_a_drop_down_opens_the_sites_own_list(pressed):
    # A press on the name opens the browser's list, unless the page takes the click that follows.
    found = pressed("""
      $("over").insertAdjacentHTML("beforeend", `<label id="box"><span id="name">Kind</span></label>
        <label id="other"><input id="laps"></label>`);
      const kinds = ["mousedown", "mouseup", "click"];
      $("box").append($("some"));
      found.pressed = ["box", "name", "some"].map(id => {
        const goes_on = mouse($(id), ...kinds), open = at();
        mouse($(id), ...kinds);
        return [goes_on[2], open, at()];
      });
      found.other = [mouse($("laps"), ...kinds), mouse($("other"), ...kinds), at()];
      state.off = true;
      taken();
      $("some").showPicker = () => did.push("the browser's list");
      found.off = [mouse($("name"), ...kinds)[2], at(), taken().includes("the browser's list")];
    """)
    # The drop-down itself has only its mousedown taken: nothing opens at its click.
    assert found["pressed"] == [
        [False, "Alpha", None],
        [False, "Alpha", None],
        [True, "Alpha", None],
    ]
    assert found["other"] == [[True] * 3, [True] * 3, None]
    assert found["off"] == [False, None, True]  # in the air, as on a phone, it is the browser's


def test_the_arrow_and_the_list_belong_to_the_box_around_a_drop_down(pressed):
    found = pressed("""
      const box = document.createElement("label"), side = "background-position-x";
      box.className = "meta";
      box.style.width = "500px";
      $("over").append(box);
      const alone = getComputedStyle($("some"));
      found.alone = [alone.backgroundImage !== "none", alone[side], alone.paddingLeft];
      box.append($("some"));
      const [around, inside] = [box, $("some")].map(node => getComputedStyle(node));
      found.box = [around.backgroundImage !== "none", around[side], around.paddingLeft];
      found.inside = inside.backgroundImage;
      mouse(box, "mousedown");
      const [open, its] = [list, box].map(node => node.getBoundingClientRect());
      found.list = [open.left - its.left, open.width - its.width, open.top > its.bottom];
    """)
    # As far from the right edge as the words from the left one, but for the arrow's own margin.
    assert found["alone"] == [True, "calc(100% - 10px)", "12px"]
    assert found["box"] == [True, "calc(100% - 12px)", "14px"]
    assert found["inside"] == "none"
    assert found["list"] == [0, 0, True]


def test_the_groups_of_a_drop_down_are_named_in_its_list_and_passed_over(pressed):
    found = pressed("""
      $("some").innerHTML = `<optgroup label="Flying"><option>Reward</option><option>Gates</option>
        </optgroup><optgroup label="Learning"><option>Change</option></optgroup>`;
      mouse($("some"), "mousedown");
      found.list = [...list.children].map(node => [node.className, node.textContent]);
      press("j"); press("j");
      found.at = at();
      mouse(list.querySelector(".group"), "mousedown", "mouseup", "click");
      found.name = [at(), taken()];
      press("Enter");
      found.chosen = taken();
    """)
    names = ["Flying", "Reward", "Gates", "Learning", "Change"]
    assert [name for _, name in found["list"]] == names
    assert [name for look, name in found["list"] if look == "group"] == ["Flying", "Learning"]
    assert (found["at"], found["name"]) == ("Change", ["Change", []])
    assert found["chosen"] == ["chose Change"]


def test_every_key_is_told_of(pressed):
    found = pressed("""
      press("?");
      found.open = help.hidden;
      found.names = [...help.querySelectorAll("h2")].map(h => h.textContent);
      found.on = [...help.querySelectorAll(".on h2")].map(h => h.textContent);
      found.keys = [...help.querySelectorAll("dl > div")].map(row =>
        [...row.querySelectorAll("dt > *")].map(key => key.textContent).join(" "));
      press("?");
      found.shut = help.hidden;
      press("?"); taken(); press("Escape");
      found.left = [help.hidden, taken()];
      press("?"); press("j");
      found.goes = [help.hidden, marked()];
      press("?"); state.off = true; await later(200);
      found.air = help.hidden;
    """)
    assert found["open"] is False
    assert found["names"] == ["Everywhere", "Training", "Flights", "Fly"]
    assert found["on"] == ["Training"]
    assert found["keys"] == [
        *("j k", "g g", "G", "Enter", "/", "Esc", "?", "1 to 4"),
        *("Space", "\u2190 \u2192", "Shift + \u2190 \u2192", "Alt + \u2190 \u2192"),
        *("Ctrl + \u2190 \u2192", "Home", "1 to 6", "o", "W A S D", "Q E", "t"),
        *("Esc", "L", "Space", "R", "Enter", "1 2"),
    ]
    assert found["shut"]
    assert found["left"] == [True, ["key Escape"]]
    assert found["goes"] == [True, "a"]
    assert found["air"]


def test_no_key_does_anything_in_the_air(pressed):
    found = pressed("""
      state.off = true;
      const all = ["l", "j", "k", "g", "g", "G", "?", "/", "h", "Enter", " ", "1", "Escape"];
      found.left = all.map(key => press(key));
      found.did = taken();
      found.keys = all.map(key => `key ${key}`);
      found.shown = [help.hidden, list.hidden, marked()];
      // And on the ground, Fly keeps the keys that it has itself.
      Object.assign(state, {off: false, on: "fly"});
      found.fly = ["l", "r", " ", "Enter", "1", "2", "h", "/"].map(key => press(key));
    """)
    assert all(found["left"])
    assert found["did"] == found["keys"], "each reaches the page, and does nothing else"
    assert found["shown"] == [True, True, None]
    assert all(found["fly"])
