"""What the page reads off its curves at the pointer, and what stands behind a number of now."""

import pytest

from drawn import NODE, answer

pytestmark = pytest.mark.skipif(NODE is None, reason="needs Node, to run the page's code")

# Two curves of a chart, one of which begins later, and a small one. `backs` leads from places of
# the chart to updates and back again. `run` has the numbers of a quarter of an hour.
ASKS = """
import {pathToFileURL} from "node:url";

const [page] = process.argv.slice(2);
const load = name => import(pathToFileURL(`${page}/${name}.js`).href);
const {scales} = await load("draw");
const {big, little, there} = await load("reading");
const {lately} = await load("details");
const m = {key: "reward", name: "Reward", digits: 2, better: "higher", says: "What it earns."};
const lines = [
  {name: "a", xs: [10, 20, 30, 40], ys: [1, 2, null, 4], colour: "red"},
  {name: "b", xs: [30, 40, 50], ys: [5, 6, 7], colour: "blue"},
];
const plot = big(lines, 100, m), place = plot.place({w: 800, h: 300});
const run = {
  measures: [m, {key: "gates", name: "Gates", digits: 2, better: "higher", says: "Its gates."}],
  series: {
    update: [1, 2, 3, 4], hours: [0, .05, .1, .25], reward: [1, 5, 3, 4], gates: [2, 2, 2, 2],
  },
  now: {reward: 4, gates: 2, crashes: .05},
  beside: [{name: "other", series: {update: [3, 4], reward: [8, 9]}}],
};
const row = little({...run, share: .5}, m, "red", "sparks"), low = row.place({w: 200, h: 50});
const ending = (end, name) => [{xs: [0, end], ys: [0, 1], name}];
const width = (...one) => scales({w: 800, h: 300, lines: ending(...one), xMax: 100}).pw;
console.log(JSON.stringify({
  at: [20, 41, 30, 90].map(at => there(plot, at).map(p => [p.name, p.at, p.says])),
  says: plot.says(1200),
  backs: [0, 25, 100].map(at => place.at(place.x(at))),
  beside: [place.at(place.x(0) - 1), place.at(place.x(100) + 1)],
  small: [0, low.x(4), 199].map(x => low.at(x) ?? null),
  widths: [width(30, "a run"), width(100, "a run"), width(100, "a run with quite a long name")],
  reward: lately(run, "reward"), gates: lately(run, "gates").rows.map(r => r.name),
  none: lately({...run, series: {update: []}}, "reward"),
}));
"""


@pytest.fixture(scope="module")
def read(tmp_path_factory):
    return answer(tmp_path_factory.mktemp("reading"), ASKS)


def test_each_curve_says_its_nearest_number_and_none_where_it_has_none(read):
    at_20, at_41, at_30, at_90 = read["at"]
    assert at_20 == [["a", 20, "2.00"], ["b", 30, "5.00"]]
    assert at_41 == [["a", 40, "4.00"], ["b", 40, "6.00"]]
    assert at_30 == [["a", 20, "2.00"], ["b", 30, "5.00"]]  # the number of a that is missing
    assert at_90 == []
    assert read["says"] == "Update 1,200"


def test_a_place_on_a_chart_leads_back_to_the_update_that_is_drawn_there(read):
    assert read["backs"] == pytest.approx([0, 25, 100])
    assert read["beside"] == [None, None]
    assert read["small"] == [1, 4, None]  # half as wide as its training has got


def test_a_chart_takes_the_room_that_the_names_at_its_curves_ends_leave_it(read):
    early, late, long = read["widths"]
    assert early == late > long == 800 - 56 - 150


def test_a_number_of_now_says_how_it_was_before_and_how_the_others_stood(read):
    assert read["reward"]["says"] == "What it earns."
    assert {row["name"]: row["value"] for row in read["reward"]["rows"]} == {
        "Highest so far": "5.00, at update 2",
        "Ten minutes of training ago": "5.00",
        "At its first line": "1.00",
        "other at this update": "9.00",
    }
    assert read["gates"][0] == "One gate every"
    assert "other at this update" not in read["gates"]  # it has no such numbers
    assert read["none"] == {"says": "What it earns.", "rows": []}
