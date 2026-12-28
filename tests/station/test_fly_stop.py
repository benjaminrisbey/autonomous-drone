"""Where Stop and Land stand on Fly, laid out by a real browser."""

import json

import pytest

from drawn import BROWSER, NODE, answer, measured

pytestmark = pytest.mark.skipif(
    NODE is None or BROWSER is None, reason="needs Node to draw the page and Chrome to lay it out"
)

DRAWS = """
import {pathToFileURL} from "node:url";

const [page] = process.argv.slice(2);
const load = name => import(pathToFileURL(`${page}/${name}.js`).href);
const {fly} = await load("fly-screen"), {Lately} = await load("lately");
const says = [
  ["ready", "", false],
  ["racing", "Lap 1."],
  ["slow lap", "Flying slowly. Gate 2 is next, and after that it looks for the one behind it."],
  ["motors stopped", "No picture agreed with where it believed it was. ".repeat(6)],
];
const model = {here: true, scene: {real: false}, held: 0, wish: {}, gone: false, view: "camera",
  from: "Round", lately: new Lately(), tracks: {}};
console.log(JSON.stringify(says.map(([state, why, motors = true]) =>
  fly({...model, state: {state, why, motors, can: [motors ? "land" : "start"]}}))));
"""
# Every screen in every width that its left column can be dragged to, and where the two are then.
MEASURES = """
const wide = [300, 330, 360, 420, 600, 900], found = [];
const lies = name => document.querySelector(name)?.getBoundingClientRect();
for (const screen of SCREENS) {
  for (const width of wide) {
    document.getElementById("fly-screen").innerHTML = screen;
    // On a narrower page the parts lie under each other, and none is dragged.
    const columns = innerWidth >= 1100 ? `${width}px minmax(0,1fr) 264px` : "";
    document.querySelector(".page").style.gridTemplateColumns = columns;
    const [stop, land] = [lies('[data-order="stop"]'), lies('[data-order="land"]')];
    const seen = lies(".acts-of").bottom <= innerHeight, why = lies(".plate .says");
    found.push([stop.left, stop.top, stop.height, land.top, land.height,
      seen, !why || why.bottom <= lies(".plate").bottom]);
  }
}
document.title = JSON.stringify(found);
"""


@pytest.mark.parametrize("window", ["1920,1080", "1366,768", "1000,768"])
def test_stop_and_land_stay_where_they_are_however_wide_their_column_is(window, tmp_path):
    screens = answer(tmp_path, DRAWS)
    script = MEASURES.replace("SCREENS", json.dumps(screens).replace("</", "<\\/"))
    body = '<script>document.body.className = "on-fly"</script>'
    body += '<main class="scr" id="fly"><div id="fly-screen"></div></main>'
    places = measured(tmp_path, window, body, script)
    assert len(places) == 4 * 6
    assert {tuple(place) for place in places} == {tuple(places[0])}
    assert places[0][-2:] == [True, True], (
        "both are in sight, and what it says ends inside its part"
    )
