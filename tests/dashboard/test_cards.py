"""The flights as cards to choose from: the steps to them by season and track, what sifts them,
what stands on each, and what is said of the one that is marked."""

import re

import pytest

from drawn import NODE, answer, faults, words

pytestmark = pytest.mark.skipif(NODE is None, reason="needs Node, to run the page's code")

CARDS = """
const load = name => import(`file://${process.argv[2]}/${name}.js`);
const {cards, limited, picture, tabbed, turned} = await load("flight-cards");
const {found} = await load("finding");
const {back, marked, placed, somewhere, step} = await load("season-cards");
const at = Date.now() / 1000;
const flight = (key, more) => ({key, track: "track1", at: at - 60, reason: "", most: 100,
  points: 95, best_s: 9.5, laps: 3, pilot: "wild29", passed: true, kind: "log", simulated: true,
  season: "6", source: "Practice", written: "28 Dec, 09:00", closest_m: .07, top_mps: 7.2,
  least_volts: 3.9, ...more});
const runs = [flight("a"), flight("b", {points: 80, best_s: 8.5, simulated: false}),
  flight("c", {points: 12, best_s: null, laps: 0, passed: false, at,
    reason: "lost: its pictures aren't what it <expects>, gate 11, lap 1"}),
  {key: "d", kind: "blackbox", track: "No track", file: "<my> flight.bbl", number: 2, at: at - 99,
    written: "28 Dec, 08:00", most: 0, points: 0, season: "others"}];
const square = {pipes: [[[0, 0, 0], [0, 0, 1]], [[0, 0, 1], [1, 0, 1]]], guide: [],
  records: {"Best human": 10.67}, short: "Track 1"};
const way = {way: [[0, 0, 0], [.6, 0, -.6]], speeds: [1, 7], seconds: 17.1, crossings: [.5],
  laps: [3.7, 3.1, 3.2, 3.0], passed: 10};
const named = (name, more) => ({...square, name, maker: "RaceGOW", season: 6, ...more});
const tracks = {track1: named("one", {number: 1, gates: 12}),
  track2: named("two", {number: 2, gates: 7}), old: named("three", {season: 5, number: 1}),
  Box: named("box", {maker: "own", season: null})};
const draw = (mark, more = {}, two = "", all = null, flat = true) => {
  const shown = {only: "", within: "", find: "", by: "score", ...more};
  const model = {runs, tracks, flat, ways: new Map([["a", way], ["c", way]]), shown,
    key: "a", against: null, mark, two, shortly: track => track === "track1" ? "Track 1" : track,
    when: r => r.written, all: all ?? found(runs, shown, track => track)};
  return cards(model, {orders: [["score", "Best score"], ["date", "Newest"]], empty: "NOTHING",
    means: ""});
};
const wrong = turned("track=track1~went=well", "went=wrong");
console.log(JSON.stringify({
  open: draw("a"), lost: draw("c"), box: draw("d"), two: draw("b", {}, "a"),
  sifted: draw("c", {only: wrong, within: "score=:50", by: "date"}),
  several: draw("a", {only: "end=landed~end=lost", within: "score=33:"}),
  none: draw("", {}, "", []),
  seasons: draw("6", {}, "", null, false),
  season: draw("track1", {only: "season=6"}, "", null, false),
  wrongs: draw("6", {only: "went=wrong"}, "", null, false),
  steps: [["", ""], ["season=6", ""], ["season=6~season=5", ""], ["season=6~track=track1", ""],
    ["", "wild"]].map(([only, find]) => step({only, find}, false)),
  marks: ["seasons", "tracks", "flights"].map(at =>
    marked({runs, all: runs, tracks, shown: {only: "season=6"}}, at)),
  placed: ["track=track1", "season=5", ""].map(to =>
    placed("pilot=wild29~season=6~track=track2", to, tracks)),
  somewhere: somewhere("pilot=wild29~season=6~track=track2"),
  back: [["season=6~track=track1", "wild", false], ["season=6~track=track1", "", false],
    ["track=track1", "", false], ["season=6", "", true], ["season=6", "", false],
    ["went=well", "", false]].map(([only, find, flat]) => back({only, find}, flat, tracks)),
  wrong, tabs: ["", "went=wrong", "flown=real", "went=well~flown=real", "track=track1"].map(tabbed),
  within: [limited("score=90:~days=:0", "numbers", "top=8:"),
    limited("score=90:~days=:0", "days", ""), limited("", "days", "days=:7")],
  pictures: [[runs[0], way], [runs[2], way], [runs[0], null]]
    .map(([r, w]) => picture(r, square, w)),
}));
"""


@pytest.fixture(scope="module")
def told(tmp_path_factory):
    return answer(tmp_path_factory.mktemp("cards"), CARDS)


def chosen(screen: str, name: str) -> str:
    """What a drop-down of the screen stands on."""
    options = re.search(rf'<select id="p-{name}".*?</select>', screen, re.DOTALL)
    assert options
    (one,) = re.findall(r"<option[^>]* selected>(.*?)</option>", options[0])
    return one


def test_no_card_has_a_slip_in_it(told):
    flights = ("open", "lost", "box", "two", "sifted", "several", "none")
    for name in (*flights, "seasons", "season", "wrongs"):
        assert faults(told[name]) == [], name
        assert "<expects>" not in told[name]
        assert "<my>" not in told[name]


def test_each_flight_has_a_card_that_says_how_it_went(told):
    screen = told["open"]
    a, b, c, d = re.findall(r'<button class="poster.*?</button>', screen, re.DOTALL)
    assert "Showing" in a
    assert "Best" in a
    assert "Real" in b
    assert "8.50" in b
    assert "poster fl dark" in c, "one that went wrong is always dark"
    assert all(word in c for word in ("Lost", "Gate 11, lap 1", "New"))
    assert "log file" in d


def test_beside_the_cards_stands_all_there_is_to_say_of_the_marked_one(told):
    said = words(told["open"].partition("told-of")[2])
    for what in ("Landed", "9.50", "10.67", "8.50", "17.1 s", "95 of 100", "7 cm", "Keep it"):
        assert what in said
    # Of more than three laps, the quickest three in a row.
    assert "Lap 1" not in said
    assert "Lap 4" in said
    lost = words(told["lost"].partition("told-of")[2])
    for what in ("Lost its way", "Its pictures aren't", "Gates passed", "Open it"):
        assert what in lost
    assert "Compare the two" in told["two"]
    assert "data-holds" not in told["box"], "a file of the drone's own can't be compared"


def test_what_sifts_the_cards_is_in_sight_and_says_what_is_chosen(told):
    assert "4 flights" in told["open"]
    assert '<h2 class="big">Track 1</h2>' in told["sifted"]
    assert "2 found" in told["several"]
    assert told["wrong"] == "track=track1~went=wrong"
    assert told["tabs"] == ["", "went=wrong", "flown=real", None, ""]
    names = ("track", "pilot", "end", "days", "numbers", "by")
    unset = ["Any track", "Any pilot", "Any way", "Any day", "Any", "Best score"]
    assert [chosen(told["open"], name) for name in names] == unset
    now = ["Track 1", "Any pilot", "Any way", "Any day", "Score under 50", "Newest"]
    assert [chosen(told["sifted"], name) for name in names] == now
    # What the drop-downs have no word for was chosen elsewhere.
    assert chosen(told["several"], "end") == "2 chosen"
    assert chosen(told["several"], "numbers") == "As it was set"
    assert told["within"] == ["days=:0~top=8:", "score=90:", "days=:7"]
    assert "NOTHING" in told["none"]


def test_a_card_shows_the_way_that_was_flown_and_where_it_broke_off(told):
    flown, lost, unknown = told["pictures"]
    assert "var(--way)" in flown
    assert "var(--red)" not in flown
    assert "var(--red)" in lost
    assert "var(--way)" not in unknown
    assert "var(--pipes" in unknown, "until its way is known it shows the pipes"


def test_first_there_is_a_card_for_each_season(told):
    six, five, mine, others = re.findall(r'<button class="poster.*?</button>', told["seasons"])
    assert 'data-place="season=6"' in six
    assert "data-marked" in six
    assert "Showing" in six
    for what in ("Season 6", "1 of 2 tracks flown", "3|flights", "67 %"):
        assert what in words(six)
    assert "disabled" in five
    assert "1 track, none flown yet" in words(five)
    assert "My tracks" in words(mine)
    assert "Log files" in words(others)
    assert "went well" not in words(others), "a log file doesn't say how it went"
    assert "All 4 flights" in told["seasons"]
    assert "None like that" in words(told["wrongs"])
    assert "went well" not in words(told["wrongs"].partition('class="strip"')[2])


def test_then_one_for_each_of_its_tracks(told):
    screen = told["season"]
    assert '<h2 class="big">Season 6</h2>' in screen
    one, two = re.findall(r'<button class="poster.*?</button>', screen)
    assert "Track 1|Last 28 Dec, 09:00|3|flights|Showing" in words(one)
    assert "disabled" in two
    assert "No flights yet" in words(two)
    said = words(screen.partition("told-of")[2])
    for what in ("RaceGOW, season 6", "10.67", "8.50", "2 of 3", "Best score|95", "Its flights"):
        assert what in said
    assert told["steps"] == ["seasons", "tracks", "seasons", "flights", "flights"]
    assert told["marks"] == [["6", "others"], ["track1"], ["a", "b", "c", "d"]]


def test_the_drop_down_leads_to_a_season_or_a_track(told):
    assert chosen(told["season"], "track") == "Season 6"
    options = re.findall(r'<option value="([^"]*)" data-n="(\d+)"', told["season"])
    assert options[:3] == [("season=6", "3"), ("track=track1", "3"), ("season=others", "1")]
    first, second, everywhere = told["placed"]
    assert first == "pilot=wild29~season=6~track=track1"
    assert second == "pilot=wild29~season=5"
    assert everywhere == "pilot=wild29"
    assert told["somewhere"] == "season=6~track=track2"


def test_back_leads_one_step_up(told):
    find, track, alone, flat, season, first = told["back"]
    assert find == {"only": "season=6~track=track1", "find": "", "flat": False}
    assert track["only"] == alone["only"] == "season=6"
    assert flat == {"only": "season=6", "find": "", "flat": False}
    assert season["only"] == ""
    assert first is None
