"""Where Stop and Land stand on Fly, laid out by a real browser."""

import json
import re
import shutil
import subprocess

import pytest

from air65.dashboard.dashboard import PAGE
from drawn import NODE, answer

BROWSER = next(filter(None, map(shutil.which, ("google-chrome", "chromium", "chrome"))), None)
pytestmark = pytest.mark.skipif(
    NODE is None or BROWSER is None, reason="needs Node to draw the page and Chrome to lay it out"
)

DRAWS = """
import {pathToFileURL} from "node:url";

const [page] = process.argv.slice(2);
const {whole} = await import(pathToFileURL(`${page}/fly-simple.js`).href);
const says = [
  ["racing", "Lap 1."],
  ["slow lap", "Flying slowly. Gate 2 is next, and after that it looks for the one behind it."],
  ["motors stopped", "No picture agreed with where it believed it was. ".repeat(6)],
];
const scene = {real: false}, station = {}, view = "";
const model = {here: true, scene, station, view, held: 0, wish: {}, past: null, gone: false};
const drawn = simple => says.map(([state, why]) =>
  whole({...model, simple, state: {state, why, motors: true, can: ["land"]}}));
// Somebody new sees a stop before the flight and after it too, at the same place.
const down = [["ready", false], ["not ready", false], ["landed", true]].map(([state, ended]) =>
  whole({...model, simple: true, state: {state, ended, why: "", checks: [], can: []}}));
console.log(JSON.stringify({everything: drawn(false), simple: [...drawn(true), ...down]}));
"""
# Every screen in every width that its left column can be dragged to, and where the two are then.
# What the line at the top or the banner says has to end inside it.
MEASURES = """
const wide = [300, 330, 360, 420, 600, 900], found = {};
for (const [way, screens] of Object.entries(SCREENS)) {
  found[way] = [];
  const simple = way === "simple", said = simple ? ".tells" : ".ban .d";
  for (const screen of screens) {
    for (const width of wide) {
      document.getElementById("fly-screen").innerHTML = screen;
      const deck = document.querySelector(simple ? ".deck" : ".f-deck");
      deck.style.gridTemplateColumns = `${width}px 1fr 1fr`;
      const around = simple ? ".answer" : ".ban";
      const names = ['[data-order="stop"]', '[data-order="land"]', said, around];
      const boxes = names.map(name => document.querySelector(name)?.getBoundingClientRect());
      const [stop, land, says, box] = boxes;
      const inside = says.bottom <= box.bottom;
      found[way].push([stop.top, stop.height, inside, land?.top, land?.height]);
    }
  }
}
document.title = JSON.stringify(found);
"""


@pytest.mark.parametrize("window", ["1920,1080", "1366,768", "1000,768"])
def test_stop_and_land_stay_where_they_are_however_wide_their_column_is(window, tmp_path):
    screens = answer(tmp_path, DRAWS)
    sheets = "".join(
        f"<style>{(PAGE / f'{name}.css').read_text('utf-8')}</style>"
        for name in ("site", "style", "fly", "simple")
    )
    script = MEASURES.replace("SCREENS", json.dumps(screens).replace("</", "<\\/"))
    page = tmp_path / "fly.html"
    page.write_text(
        f'<!doctype html><title></title>{sheets}<header style="height:var(--head)"></header>'
        f'<div class="scr" id="fly">'
        f'<div id="fly-screen"></div></div><script>{script}</script>',
        encoding="utf-8",
    )
    command = [str(BROWSER), "--headless", "--no-sandbox", "--disable-gpu", "--dump-dom"]
    command += [f"--user-data-dir={tmp_path / 'browser'}", f"--window-size={window}", page.as_uri()]
    told = subprocess.run(command, capture_output=True, text=True, check=True, timeout=60)
    title = re.search(r"<title>(.+?)</title>", told.stdout)
    assert title, told.stderr
    places = json.loads(title[1])
    assert {way: len(some) for way, some in places.items()} == {"everything": 18, "simple": 36}
    for way, some in places.items():
        assert {tuple(place[:3]) for place in some} == {tuple(some[0][:3])}, way
        assert some[0][2], "what is said ends inside its box"
        in_the_air = {tuple(place[3:]) for place in some if place[3] is not None}
        assert len(in_the_air) == 1, way
    # To somebody new the two are as large as each other, for it is a choice between them.
    stop, land = places["simple"][0][1], places["simple"][0][4]
    assert stop == land
