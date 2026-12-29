"""Where Stop and Land stand on Fly and on every other page, laid out by a real browser."""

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


# A flight, as Fly shows it, and the menu of another page while it goes on.
ELSEWHERE = """
import {pathToFileURL} from "node:url";

const [page] = process.argv.slice(2);
const load = name => import(pathToFileURL(`${page}/${name}.js`).href);
const {fly, keys} = await load("fly-screen"), {Lately} = await load("lately");
const {parts, tells} = await load("parts");
const state = {state: "racing", why: "Lap 1.", motors: true, volts: 4.1, can: ["land"]};
const model = {here: true, scene: {real: false}, held: 0, wish: {}, gone: false, view: "camera",
  from: "Round", lately: new Lately(), tracks: {}, state};
const menu = parts("now", {told: tells({station: state}), keys: keys(model), shut: true});
console.log(JSON.stringify([fly(model), menu]));
"""
PLACES = """
const [flown, menu] = DRAWN, found = {};
const lies = name => {
  const all = [...document.querySelectorAll(name)].filter(node => node.getClientRects().length);
  return all.map(node => node.getBoundingClientRect()).map(r => [r.left, r.top, r.width, r.height]);
};
const both = () => [lies('[data-order="land"]'), lies('[data-order="stop"]')];
document.getElementById("fly-screen").innerHTML = flown;
found.fly = both();
// Another page is looked at: Fly is not shown, and the menu holds the two.
document.body.className = "";
document.getElementById("fly").hidden = true;
document.getElementById("menu").innerHTML = menu;
found.elsewhere = both();
found.seen = found.elsewhere.flat().every(([x, y, w, h]) =>
  x >= 0 && y >= 0 && x + w <= innerWidth && y + h <= innerHeight);
document.title = JSON.stringify(found);
"""


@pytest.mark.parametrize("window", ["1920,1080", "1366,768", "1000,768", "500,800"])
def test_on_every_other_page_stop_and_land_stand_where_fly_has_them(window, tmp_path):
    drawn = answer(tmp_path, ELSEWHERE)
    script = PLACES.replace("DRAWN", json.dumps(drawn).replace("</", "<\\/"))
    body = '<script>document.body.className = "on-fly"</script><div id="menu"></div>'
    body += '<main class="scr" id="fly"><div id="fly-screen"></div></main>'
    found = measured(tmp_path, window, body, script)
    land, stop = found["fly"]
    assert len(land) == len(stop) == 1, "one of each on Fly"
    assert found["elsewhere"] == found["fly"], "neither has moved, nor is it larger or smaller"
    assert found["seen"], "and both are in sight"
