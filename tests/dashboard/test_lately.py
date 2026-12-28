"""What Fly remembers of the flight that it shows, of which the station says only how it is now."""

import pytest

from drawn import NODE, answer

pytestmark = pytest.mark.skipif(NODE is None, reason="needs Node, to run the page's code")

FLIES = """
const {Lately} = await import(`file://${process.argv[2]}/lately.js`);
const lately = new Lately(), seen = [];
const says = (t, more = {}) => {
  const state = {motors: true, flight: 1, t, gates: 4, laps: [], splits: [], speed: 2, height: 1,
    volts: 4.2 - t / 10, charge: 1 - t / 20, link: 90, sticks: [0, 0, 0, .5], doubt_cm: 3, ...more};
  lately.note(state);
  const {rows, best, top} = lately;
  seen.push({rows: rows.length, air: Boolean(rows[0]?.air), best: best?.s ?? null, top,
    more: lately.more(state, .14)});
};
says(1);
says(2, {speed: 7});
says(3, {this_lap: 0});
says(4, {this_lap: 1, splits: [.5, 1]});
says(5, {this_lap: .1, laps: [1.9], last_splits: [.5, 1, 1.5, 1.9]});
says(7, {this_lap: .1, laps: [1.9, 2], last_splits: [.5, 1, 1.5, 2]});
lately.note({motors: false, t: 8, speed: 99});
const over = {best: lately.best, links: lately.links.length, least: lately.least,
  laps: lately.laps, now: lately.now};
says(.2, {flight: 2, speed: 1});
for (let i = 0; i < 3000; i++) says(.3 + i / 100, {flight: 2});
console.log(JSON.stringify({seen: seen.slice(0, 7), over, many: seen.at(-1).rows,
  sticks: lately.sticks.length}));
"""


@pytest.fixture
def told(tmp_path):
    return answer(tmp_path, FLIES)


def test_the_curves_begin_anew_with_each_lap_and_the_best_one_stays(told):
    rows = [now["rows"] for now in told["seen"]]
    # Until the first lap begins, the time in the air stands in for it.
    assert rows[:6] == [1, 2, 1, 2, 1, 1]
    assert [now["air"] for now in told["seen"]][:3] == [True, True, False]
    assert [now["best"] for now in told["seen"]][:6] == [None, None, None, None, 1.9, 1.9]
    best = told["over"]["best"]
    assert (best["splits"], len(best["rows"])) == ([0.5, 1, 1.5, 1.9], 2)


def test_the_laps_that_the_battery_holds_are_told_after_a_whole_one(told):
    more = [now["more"] for now in told["seen"]]
    assert more[:4] == [None] * 4
    # The first lap took 20 % of it and left 75 %, of which 14 % are to stay: three more laps.
    assert more[4] == 3 and more[5] == 3


def test_what_comes_after_the_motors_stopped_changes_nothing_and_a_new_flight_all(told):
    assert (told["over"]["now"], told["over"]["laps"], told["over"]["links"]) == (7, 2, 6)
    assert told["over"]["least"] == pytest.approx(3.5)
    assert told["seen"][5]["top"] == 7
    fresh = told["seen"][6]
    assert (fresh["rows"], fresh["top"], fresh["best"]) == (1, 1, None)
    assert told["many"] == 1200 and told["sticks"] == 12, "a long flight fills no memory"
