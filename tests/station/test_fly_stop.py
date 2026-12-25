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
const {fly} = await import(pathToFileURL(`${page}/fly-screen.js`).href);
const says = [
  ["racing", "Lap 1."],
  ["slow lap", "Flying slowly. Gate 2 is next, and after that it looks for the one behind it."],
  ["motors stopped", "No picture agreed with where it believed it was. ".repeat(6)],
];
const model = {here: true, scene: {real: false}, held: 0, wish: {}, past: null, gone: false};
console.log(JSON.stringify(says.map(([state, why]) =>
  fly({...model, state: {state, why, motors: true, can: ["land"]}}))));
"""
# Every screen in every width that its left column can be dragged to, and where the two are then.
MEASURES = """
const wide = [300, 330, 360, 420, 600, 900], found = [];
for (const screen of SCREENS) {
  for (const width of wide) {
    document.getElementById("fly-screen").innerHTML = screen;
    document.querySelector(".f-main").style.gridTemplateColumns = `${width}px 1fr 1fr`;
    const [stop, land, says] = ['[data-order="stop"]', '[data-order="land"]', ".ban .d"]
      .map(name => document.querySelector(name).getBoundingClientRect());
    const banner = document.querySelector(".ban").getBoundingClientRect();
    found.push([stop.top, stop.height, land.top, land.height, says.bottom <= banner.bottom]);
  }
}
document.title = JSON.stringify(found);
"""


@pytest.mark.parametrize("window", ["1920,1080", "1366,768", "1000,768"])
def test_stop_and_land_stay_where_they_are_however_wide_their_column_is(window, tmp_path):
    screens = answer(tmp_path, DRAWS)
    sheets = "".join(
        f"<style>{(PAGE / f'{name}.css').read_text('utf-8')}</style>"
        for name in ("site", "style", "fly")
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
    assert len(places) == 3 * 6
    assert {tuple(place) for place in places} == {tuple(places[0])}
    assert places[0][-1], "what the banner says ends inside it"
