"""The keys that move about the site, pressed in a real browser on the page's own code."""

import shutil
from collections.abc import Iterator
from functools import partial
from http.server import SimpleHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from threading import Thread
from typing import Any, override

import pytest

from air65.dashboard.dashboard import PAGE
from drawn import BROWSER, titled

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
import {moving, stepped} from "./keys.js";
import {lettered} from "./choices.js";
const did = [], found = {}, state = {off: false, on: "training"};
const $ = id => document.getElementById(id);
for (const name of ["click", "keydown"]) document.addEventListener(name, event => {
  const {id, dataset} = event.target;
  did.push(name === "click" ? id || Object.values(dataset)[0] : `key ${event.key}`);
});
$("some").addEventListener("change", event => did.push(`chose ${event.target.value}`));
moving({off: () => state.off, on: () => state.on, rows: () => [...$("rows").children],
  above: () => [...$("over").children], seek: () => $("find").focus(),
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


# A page with the site's menu, of which Flights waits for a landing, and with what every page of the
# site has besides its own. A press on a plate of the menu leads to its part of this page.
WHOLE = """<!doctype html><title></title><link rel="stylesheet" href="site.css">
<header id="heading"><nav class="parts"><a data-page="now" href="#now">Now</a>
<a data-page="pilots" href="#pilots">Pilots</a>
<a data-page="flights" href="#flights" aria-disabled="true">Flights</a>
<a data-page="fly" href="#fly">Fly</a></nav></header><input type="search" id="find">
<script type="module">
import {shell} from "./shell.js";
const did = [], found = {};
const own = () => ({c: () => { did.push("cards"); }, 4: () => { did.push("its own 4"); }});
shell({state: () => null, own});
const press = key => (document.activeElement || document.body).dispatchEvent(
  new KeyboardEvent("keydown", {key, bubbles: true, cancelable: true}));
const led = key => [press(key), location.hash, did.splice(0)];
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

    def asked(script: str, page: str = ASKS) -> dict[str, Any]:
        (folder / "asks.html").write_text(page.replace("SCRIPT", script), encoding="utf-8")
        # Without a window it has no mouse either, unless it is told that it has one.
        mouse = (
            "primaryHoverType=2,availableHoverTypes=2,primaryPointerType=4,availablePointerTypes=4"
        )
        flags = (f"--blink-settings={mouse}", "--virtual-time-budget=9000")
        return titled(tmp_path, address, "1200,800", *flags)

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
      found.ends = [stepped(-1, 1, 3), stepped(-1, -1, 3), stepped(2, 1, 3), stepped(0, -1, 3)];
      found.from = [stepped(-1, 1, 5, 2), stepped(-1, 1, 2, 2)];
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


def test_the_list_is_as_wide_as_the_box_around_a_drop_down(pressed):
    found = pressed("""
      const box = document.createElement("label");
      box.className = "picker";
      box.style.cssText = "display:block;width:500px;height:52px";
      $("over").append(box);
      const alone = getComputedStyle($("some"));
      found.alone = [alone.backgroundImage !== "none", alone.backgroundPositionX];
      box.append($("some"));
      mouse(box, "mousedown");
      const [open, its] = [list, box].map(node => node.getBoundingClientRect());
      found.list = [open.left - its.left, open.width - its.width, open.top - its.bottom];
    """)
    assert found["alone"] == [True, "0px, calc(100% - 9px)"]  # its arrow
    assert found["list"] == [0, 0, 0]


def test_a_box_with_a_drop_down_opens_it_wherever_it_is_pressed(pressed):
    found = pressed("""
      const box = document.createElement("div"), number = document.createElement("b");
      box.className = "value";
      box.style.cssText = "background:rgb(185, 168, 255);color:rgb(20, 20, 20)";
      number.textContent = "4.87";
      $("over").append(box);
      box.append($("some"), number);
      mouse(number, "mousedown", "mouseup", "click");
      found.open = !list.hidden;
      const [its, lists] = [box, list].map(node => getComputedStyle(node));
      found.looks = [lists.backgroundColor === its.backgroundColor, lists.color === its.color];
      press("j"); press("Enter");
      found.then = [list.hidden, taken().at(-1)];
      mouse(number, "mousedown", "mouseup", "click");
      mouse(number, "mousedown", "mouseup", "click");
      found.twice = list.hidden;
    """)
    assert (found["open"], found["looks"]) == (True, [True, True])  # in the colours of its box
    assert (found["then"], found["twice"]) == ([True, "chose Beta"], True)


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
      found.open = help.open;
      found.names = [...help.querySelectorAll("section h2")].map(h => h.textContent);
      found.on = [...help.querySelectorAll(".on h2")].map(h => h.textContent);
      found.keys = [...help.querySelectorAll("dl > div")].map(row =>
        [...row.querySelectorAll("dt > *")].map(key =>  // an arrow is drawn: its name says which
          key.textContent || key.querySelector("svg").getAttribute("aria-label")).join(" "));
      press("?");
      found.shut = help.open;
      press("?"); taken();
      found.left = [press("Escape"), taken()];  // the browser itself shuts a dialog on Esc
      press("j"); press("Enter"); press("1");
      found.goes = [help.open, marked(), taken().includes("one")];
      state.off = true; await later(200);
      found.air = help.open;
    """)
    assert found["open"]
    assert found["names"] == ["Everywhere", "Now and Pilots", "Flights", "Fly"]
    assert found["on"] == ["Now and Pilots"]
    assert found["keys"] == [
        *("j k", "g g", "G", "Enter", "1 to 4", "/", "Esc", "?"),
        *("f", "Enter", "x", "t"),
        *("Space", "Left arrow Right arrow", "Shift + Left arrow Right arrow"),
        *("Alt + Left arrow Right arrow", "Ctrl + Left arrow Right arrow"),
        *("Home", "v", "c", "f", "o", "W A S D", "Q E", "t"),
        *("Esc", "L", "Space", "R", "Enter", "t", "[ ]", "p", "c"),
    ]
    assert not found["shut"]
    assert found["left"] == [True, ["key Escape"]]
    assert found["goes"] == [True, None, False], "the page under it has no keys"
    assert not found["air"]


def test_what_cannot_be_taken_back_is_asked_first(pressed):
    found = pressed("""
      const {agreed} = await import("./dialogs.js");
      const box = () => document.querySelector("dialog.asks");
      const says = name => box().querySelector(name).textContent;
      // Whether it is shut, and what was answered once the browser says that it is shut. That it
      // does with the next picture it draws, and a browser without a window draws none.
      const answer = async asked => {
        const shut = !box().open;
        let said = "nothing";
        asked.then(yes => { said = yes; });
        box().dispatchEvent(new Event("close"));
        await later(20);
        return [shut, said, box()];
      };
      const first = agreed("End practice?", "The simulated drone goes away.", "End practice");
      await later(50);
      found.asks = [box().open, box().matches(":modal"), box().getAttribute("role")];
      found.says = [box().getAttribute("aria-label"), says("h2"), says(".body p")];
      const part = (act, name) => act.querySelector(name)?.textContent;
      found.acts = [...box().querySelectorAll(".ends button")].map(act =>
        [part(act, ".cut"), act.className, part(act, "kbd")]);
      found.head = box().querySelectorAll(".head button").length;
      box().querySelector("[data-shut]").click();
      found.no = await answer(first);
      const second = agreed("Disconnect the drone?", "Radio and video are let go.", "Disconnect");
      await later(50);
      box().querySelector("[data-yes] .cut").click();
      found.yes = await answer(second);
      const third = agreed("End practice?", "The simulated drone goes away.", "End practice");
      await later(50);
      box().close();  // as the browser does on Esc
      found.esc = await answer(third);
    """)
    assert found["asks"] == [True, True, "alertdialog"]
    assert found["says"] == ["End practice?", "End practice?", "The simulated drone goes away."]
    # What keeps things as they are stands first and has the key; what takes away is red.
    keeps, takes = ["Cancel", "btn two word", "Esc"], ["End practice", "btn two danger", None]
    assert found["acts"] == [keeps, takes]
    assert found["head"] == 0, "nothing but the two answers shuts it"
    assert found["no"] == [True, False, None] and found["yes"] == [True, True, None]
    assert found["esc"] == [True, False, None]


def test_a_short_message_goes_by_itself_and_one_with_an_undo_stays_longer(pressed):
    found = pressed("""
      const {toast} = await import("./dialogs.js");
      const all = () => [...document.querySelectorAll(".toasts .toast")].map(one =>
        [one.className, ...["span", "button"].map(name => one.querySelector(name)?.textContent)]);
      let undone = 0;
      toast("Link copied");
      toast("3 taken away", "ok", ["Undo", () => { undone++; }]);
      toast("Link copied");  // said again, it stands there once
      found.said = [all(), document.querySelector(".toasts").getAttribute("role")];
      await later(4100);
      found.stays = all();
      document.querySelector(".toasts button").click();
      found.undone = [undone, all()];
      const gone = toast("Reading a.log", "busy");
      toast("That flight is gone", "warn");
      await later(4100);
      found.busy = all();
      gone();
      found.over = all();
    """)
    undo = ["toast ok", "3 taken away", "Undo"]
    assert found["said"] == [[undo, ["toast ok", "Link copied", None]], "status"]
    assert found["stays"] == [undo]
    assert found["undone"] == [1, []]
    # What is being done stays until it is over.
    assert found["busy"] == [["toast busy", "Reading a.log", None]] and found["over"] == []


def test_a_dialog_that_has_keys_of_its_own_keeps_them(pressed):
    found = pressed("""
      const own = document.createElement("dialog");
      own.innerHTML = `<button data-run="x">x</button><button data-run="y">y</button>`;
      document.body.append(own);
      const moves = marked => {
        own.toggleAttribute("data-moves", marked);
        own.showModal();
        own.querySelector("button").focus();
        const left = press("j"), at = document.activeElement.dataset.run;
        own.close();
        return [left, at];
      };
      found.own = moves(true);
      found.others = moves(false);
    """)
    assert found["own"] == [True, "x"], "the key is left to it"
    assert found["others"] == [False, "y"]


def test_esc_empties_a_search_field_of_the_page_and_says_so_as_typing_does(pressed):
    """Left to itself a browser empties the field or not, and Chromium tells a page of it by no
    "input": the pilots stayed narrowed under an empty field. In a dialog what was typed stays."""
    found = pressed("""
      const heard = [];
      const hear = event => heard.push([event.target.id, event.target.value]);
      document.addEventListener("input", hear);
      const free = () => document.activeElement === document.body;
      $("find").focus(); $("find").value = "calm";
      found.left = [press("Escape"), $("find").value, heard.splice(0), free()];
      $("find").focus();
      found.empty = [press("Escape"), heard.splice(0), free()];
      const box = document.createElement("dialog");
      box.innerHTML = `<input type="search" id="within"><button data-marked>One</button>`;
      document.body.append(box);
      box.showModal();
      $("within").focus(); $("within").value = "calm";
      found.within = [press("Escape"), $("within").value, heard.splice(0)];
      found.at = document.activeElement.textContent;
    """)
    assert found["left"] == [False, "", [["find", ""]], True], "the browser does not do it too"
    assert found["empty"] == [False, [], True], "nothing is said of a field that had nothing"
    assert found["within"] == [False, "calm", []]
    assert found["at"] == "One", "the keyboard stays in the dialog"


def test_the_numbers_of_the_menu_are_keys_on_every_page(pressed):
    """Flights had none of them, though the list of keys names them under "Everywhere"."""
    found = pressed(
        """
      found.pilots = led("2");
      found.now = led("1");
      found.waits = led("3");
      found.own = led("4");
      found.also = led("c");
      document.getElementById("find").focus();
      found.typed = led("2");
    """,
        WHOLE,
    )
    assert found["pilots"] == [False, "#pilots", []]
    assert found["now"] == [False, "#now", []]
    assert found["waits"] == [True, "#now", []], "a plate that waits for a landing leads nowhere"
    assert found["own"] == [False, "#now", ["its own 4"]], "a page's own key comes first"
    assert found["also"] == [False, "#now", ["cards"]]
    assert found["typed"] == [True, "#now", []], "a number that is typed is only that"


def test_no_key_does_anything_in_the_air(pressed):
    found = pressed("""
      state.off = true;
      const all = ["l", "j", "k", "g", "g", "G", "?", "/", "h", "Enter", " ", "1", "Escape"];
      found.left = all.map(key => press(key));
      found.did = taken();
      found.keys = all.map(key => `key ${key}`);
      found.shown = [!help.open, list.hidden, marked()];
      // And on the ground, Fly keeps the keys that it has itself.
      Object.assign(state, {off: false, on: "fly"});
      found.fly = ["l", "r", " ", "Enter", "1", "2", "h"].map(key => press(key));
    """)
    assert all(found["left"])
    assert found["did"] == found["keys"], "each reaches the page, and does nothing else"
    assert found["shown"] == [True, True, None]
    assert all(found["fly"])
