"""How the site's boxes share the room when one of them is dragged, by the page's own code."""

import re

import pytest

from air65.dashboard.dashboard import PAGE
from drawn import NODE, answer

pytestmark = pytest.mark.skipif(NODE is None, reason="needs Node, to run the page's code")

ASKS = """
import {pathToFileURL} from "node:url";

const [page] = process.argv.slice(2);
const {moved, sheet, without} = await import(pathToFileURL(`${page}/boxes.js`).href);
const three = {1: 400, 2: 800, 3: 600}, leasts = [200, 200];
const sizes = {
  "#now": {shares: {1: 400, 2: 800.4}},
  "#now .what": {high: 300, stacked: true},
  "#runs .list": {high: 500, stacked: false},
  "#runs.open": {columns: [300, 700]},
};
console.log(JSON.stringify({
  moved: [100, -100, 5000, -5000].map(by => moved(three, 1, 2, by, leasts)),
  small: [50, -50].map(by => moved({1: 150, 2: 800}, 1, 2, by, leasts)),
  sheet: sheet({"(min-width:1600px)": sizes}),
  none: sheet({}),
  left: Object.keys(without(sizes, "#runs")),
}));
"""


def test_a_box_gets_what_its_neighbour_gives_down_to_the_least(tmp_path):
    asked = answer(tmp_path, ASKS)
    widths = [[after[i] for i in "123"] for after in asked["moved"]]
    assert widths == [[500, 700, 600], [300, 900, 600], [1000, 200, 600], [200, 1000, 600]]
    # One that is smaller than its least already, as in a small window, gets no smaller.
    assert asked["small"] == [{"1": 200, "2": 750}, {"1": 150, "2": 800}]


def test_the_sizes_are_rules_for_their_own_kind_of_window(tmp_path):
    asked = answer(tmp_path, ASKS)
    sheet = asked["sheet"]
    assert sheet.startswith("@media (min-width:1600px){")
    assert sheet.count("{") == sheet.count("}")
    assert "#now>:nth-child(2){flex:800 1 800px;" in sheet
    assert "#now .what{flex:none;height:300px;" in sheet
    # Beside others in a row, a height leaves the width alone.
    assert "#runs .list{align-self:flex-start;height:500px;" in sheet
    assert "#runs.open{grid-template-columns:minmax(0,300fr) minmax(0,700fr)}" in sheet
    assert asked["none"] == ""
    assert asked["left"] == ["#now", "#now .what"]


def test_every_box_that_is_named_is_on_a_page():
    code = (PAGE / "boxes.js").read_text(encoding="utf-8")
    names = re.findall(r'^const (?:HOLDERS|FULL|FIXED|PRESSED) = "(.+)";', code, re.MULTILINE)
    assert len(names) == 4
    named = {name for some in names for name in re.findall(r"\.([\w-]+)", some)}
    (leasts,) = re.findall(r"^const LEASTS = \{(.+)\};", code, re.MULTILINE)
    named |= set(re.findall(r'"?([\w-]+)"?: \{', leasts))
    files = [path for path in PAGE.iterdir() if path.suffix in (".html", ".js")]
    drawn = "".join(path.read_text("utf-8") for path in files if path.name != "boxes.js")
    marks = {name for some in re.findall(r'class="([^"]+)"', drawn) for name in some.split()}
    assert named - marks == set()
