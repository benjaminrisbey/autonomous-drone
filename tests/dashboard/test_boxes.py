"""How the parts of a page share the room when a line between them is dragged, by its own code."""

import re

import pytest

from air65.dashboard.dashboard import PAGE
from drawn import NODE, answer

pytestmark = pytest.mark.skipif(NODE is None, reason="needs Node, to run the page's code")

ASKS = """
import {pathToFileURL} from "node:url";

const [page] = process.argv.slice(2);
const {moved, sheet, without} = await import(pathToFileURL(`${page}/boxes.js`).href);
const three = [400, 800, 600], leasts = [200, 200];
const sizes = {
  "#app #now": {columns: [300, 700.4, 300]},
  "#app #now .low": {high: 300},
  "#app #pilots": {columns: [900, 400]},
};
console.log(JSON.stringify({
  moved: [100, -100, 5000, -5000].map(by => moved(three, 0, 1, by, leasts)),
  small: [50, -50].map(by => moved([150, 800], 0, 1, by, leasts)),
  sheet: sheet({"(min-width:1600px)": sizes}),
  none: sheet({}),
  left: Object.keys(without(sizes, "#app #now")),
}));
"""


def test_a_column_gets_what_its_neighbour_gives_down_to_the_least(tmp_path):
    asked = answer(tmp_path, ASKS)
    widths = [[500, 700, 600], [300, 900, 600], [1000, 200, 600], [200, 1000, 600]]
    assert asked["moved"] == widths
    # One that is smaller than its least already, as in a small window, gets no smaller.
    assert asked["small"] == [[200, 750], [150, 800]]


def test_the_sizes_are_rules_for_their_own_kind_of_window(tmp_path):
    asked = answer(tmp_path, ASKS)
    sheet = asked["sheet"]
    assert sheet.startswith("@media (min-width:1600px){")
    assert sheet.count("{") == sheet.count("}")
    columns = "#app #now{grid-template-columns:minmax(0,300fr) minmax(0,700fr) minmax(0,300fr)}"
    assert columns in sheet
    assert "#app #now .low{flex:none;height:300px;" in sheet
    assert asked["none"] == ""
    assert asked["left"] == ["#app #pilots"]


def test_every_part_that_is_named_is_on_a_page():
    code = (PAGE / "boxes.js").read_text(encoding="utf-8")
    names = re.findall(r'\b(?:ACROSS|DOWN|FIXED|PRESSED) = "(.+?)"', code)
    assert len(names) == 4
    named = {name for some in names for name in re.findall(r"\.([\w-]+)", some)}
    (leasts,) = re.findall(r"^const LEASTS = \{(.+)\};", code, re.MULTILINE)
    named |= set(re.findall(r'"([\w-]+)": \d', leasts))
    files = [path for path in PAGE.iterdir() if path.suffix in (".html", ".js")]
    drawn = "".join(path.read_text("utf-8") for path in files if path.name != "boxes.js")
    some = re.findall(r'class="([^"]+)"', drawn) + re.findall(r'panel\("([\w -]+)"', drawn)
    marks = {name for names in some for name in names.split()}
    assert named - marks == set()
    assert "acts-of" in named  # Land and Stop are never taken hold of
