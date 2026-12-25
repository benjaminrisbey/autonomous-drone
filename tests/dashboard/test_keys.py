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
# is run with `press`, which says whether the browser would still act on the key, and `did`.
ASKS = """<!doctype html><title></title><link rel="stylesheet" href="site.css">
<header id="heading"><nav><a data-part="fly" href="#fly">Fly</a></nav></header>
<button id="plain">Plain</button><button data-order="start">Start</button>
<button data-order="land">Land</button><button data-start="drone">Connect</button>
<div id="rows"><button data-run="a">a</button><button data-run="b">b</button>
<button data-run="c">c</button></div><input type="search" id="find">
<script type="module">
import {along, labels, moving} from "./keys.js";
const did = [], found = {}, state = {off: false, on: "training"};
const $ = id => document.getElementById(id);
for (const name of ["click", "keydown"]) document.addEventListener(name, event => {
  const {id, dataset} = event.target;
  did.push(name === "click" ? id || Object.values(dataset)[0] : `key ${event.key}`);
});
moving({off: () => state.off, on: () => state.on, rows: () => [...$("rows").children],
  find: () => $("find"), more: () => [["h", "Back", {h: () => { did.push("back"); }}]]});
const press = (key, more = {}) => (document.activeElement || document.body).dispatchEvent(
  new KeyboardEvent("keydown", {key, bubbles: true, cancelable: true, ...more}));
const marked = () => document.activeElement.dataset.run;
const shown = () => [...document.querySelectorAll(".marks b")].map(b => b.textContent);
const taken = () => did.splice(0);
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
        command += [f"--user-data-dir={tmp_path / 'browser'}", "--window-size=1200,800", address]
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
    # The link, the plain button, three rows and the field: not Start, Land or Connect.
    assert len(found["shown"]) == 6
    assert found["pressed"] == ["plain"]
    assert found["gone"] == []
    assert found["other"] == [[], ["key z"]]
    assert found["shut"] == [[], ["key Escape"]], "Esc is always passed on"
    for n, names in zip((1, 16, 17, 90), found["many"], strict=True):
        assert len(set(names)) == n
        assert len({len(name) for name in names}) == 1, "none is the start of another"
        assert not set("".join(names)) & set("hlr"), "letters that land, or that Fly uses"


def test_no_key_does_anything_in_the_air(pressed):
    found = pressed("""
      press("f");
      state.off = true;
      const all = ["l", "j", "k", "g", "y", "G", "f", "?", "/", "n", "h", "Enter", " ", "Escape"];
      found.left = all.map(key => press(key));
      found.did = taken();
      found.keys = all.map(key => `key ${key}`);
      found.shown = [shown(), document.querySelector(".all-keys").hidden, marked() ?? null];
      // And on the ground, Fly keeps the keys that it has itself.
      Object.assign(state, {off: false, on: "fly"});
      found.fly = ["l", "r", " ", "Enter", "1"].map(key => press(key));
    """)
    assert all(found["left"])
    assert found["did"] == found["keys"], "each reaches the page, and does nothing else"
    assert found["shown"] == [[], True, None]
    assert all(found["fly"])
