"""The flights as cards to choose from: the steps to them by season and track, what sifts them,
what stands on each, and what is said of the one that is marked. And the same flights as a
table, with a line for each."""

import json
import re

import pytest

from drawn import BROWSER, NODE, answer, faults, measured, narrow, window, words

pytestmark = pytest.mark.skipif(NODE is None, reason="needs Node, to run the page's code")

NO = "\N{EN DASH}"  # stands where a flight has no such number

CARDS = """
const load = name => import(`file://${process.argv[2]}/${name}.js`);
const {cards, limited, picture, tabbed, turned} = await load("flight-cards");
const {found} = await load("finding");
const {ordered, standing} = await load("order");
const {back, marked, placed, somewhere, step} = await load("season-cards");
const at = Date.now() / 1000;
const flight = (key, more) => ({key, track: "track1", at: at - 60, reason: "", most: 100,
  points: 95, best_s: 9.5, laps: 3, pilot: "wild29", passed: true, kind: "log", simulated: true,
  season: "6", source: "Practice", written: "28 Dec, 09:00", closest_m: .07, top_mps: 7.2,
  least_volts: 3.9, ahead: 1.17, ...more});
const runs = [flight("a"), flight("b", {points: 80, best_s: 8.5, simulated: false, ahead: 2.17,
    at: at - 120, closest_m: .12, top_mps: 8.4}),
  flight("c", {points: 12, best_s: null, laps: 0, passed: false, at, ahead: null,
    reason: "lost: its pictures aren't what it <expects>, gate 11, lap 1"}),
  {key: "d", kind: "blackbox", track: "No track", file: "<my> flight.bbl", number: 2, at: at - 99,
    written: "28 Dec, 08:00", most: 0, points: 0, season: "others", firmware: "Betaflight 2026.6"}];
const square = {pipes: [[[0, 0, 0], [0, 0, 1]], [[0, 0, 1], [1, 0, 1]]], guide: [],
  records: {"Best human": 10.67}, short: "Track 1"};
const way = {way: [[0, 0, 0], [.6, 0, -.6]], speeds: [1, 7], seconds: 17.1, crossings: [.5],
  laps: [3.7, 3.1, 3.2, 3.0], passed: 10};
const named = (name, more) => ({...square, name, maker: "RaceGOW", season: 6, ...more});
const tracks = {track1: named("one", {number: 1, gates: 12}),
  track2: named("two", {number: 2, gates: 7}), old: named("three", {season: 5, number: 1}),
  Box: named("box", {maker: "own", season: null})};
const ORDERS = [["score", "Best score"], ["date", "Newest"]];
// Those that are asked for, in the order that is: "human turned" is by that, the other way round.
const sorted = shown => { const [what, turned] = shown.by.split(" ");
  return ordered(found(runs, shown, track => track), what, Boolean(turned)); };
const keys = some => some.map(r => r.key).join("");
const WAYS = new Map([["a", way], ["c", way]]);
const draw = (mark, more = {}, two = "", all = null, flat = true, table = false, ways = WAYS) => {
  const shown = {only: "", within: "", find: "", by: "score", ...more};
  const model = {runs, tracks, flat, table, ways, shown,
    key: "a", against: null, mark, two, shortly: track => track === "track1" ? "Track 1" : track,
    when: r => r.written, all: all ?? sorted(shown)};
  // An order that only a heading gives is one more choice of the drop-down, as flight-list.js
  // has it.
  const usual = ORDERS.some(([by]) => by === shown.by);
  const orders = usual ? ORDERS : [...ORDERS, [shown.by, "By a heading"]];
  return cards(model, {orders, empty: "NOTHING", means: ""});
};
const lined = (mark, more = {}, two = "", all = null) => draw(mark, more, two, all, true, true);
// A flight for every way that one can end, and for all else that a card can say: for a real browser
// to lay out. Each card has what it says of its laps, as it has once its flight's way is known.
const ENDED = ["hit a pipe, gate 3, lap 2", "no video for 0.5 s, gate 2, lap 1", "by hand, gate 12",
  "landing failed: 0.4 m from its spot", "battery low", "gave up"];
const every = [flight("a"), flight("e", {best_s: 10.89, ahead: -.22, points: 83}),
  flight("f", {best_s: null, laps: 1, ahead: null, pilot: "none, a slow"}),
  flight("g", {kind: "run"}), flight("h", {best_s: null, laps: 0, ahead: null}),
  flight("i", {pilot: "overnight1-tilted-weaker-motor-late-video-sure", simulated: false}),
  flight("j", {pilot: "whole-looks-s0", simulated: false}), runs[2], runs[3],
  ...ENDED.map((reason, i) => flight(`w${i}`, {reason, passed: false, best_s: null, ahead: null,
    laps: i, points: 7 * i, simulated: i % 2 > 0}))];
const whole = screen => screen.replace(/data-fly="([^"]+)".*?<span class="way" data-own>/gs,
  (card, key) => { const run = every.find(r => r.key === key);
    return card + picture(run, tracks[run.track], run.kind === "blackbox" ? null : way); });
const wrong = turned("track=track1~went=well", "went=wrong");
console.log(JSON.stringify({
  open: draw("a"), lost: draw("c"), box: draw("d"), two: draw("b", {}, "a"),
  // One that fell in its first lap, as most that fall do: it has no laps to show.
  early: draw("c", {}, "", null, true, false, new Map([["c", {...way, laps: []}]])),
  sifted: draw("c", {only: wrong, within: "score=:50", by: "date"}),
  several: draw("a", {only: "end=landed~end=lost", within: "score=33:"}),
  none: draw("", {}, "", []),
  every: whole(draw("a", {}, "", every)),
  mixed: draw("a", {}, "", [runs[0], {...runs[1], track: "track2"}]),
  slow: draw("a", {}, "", [{...runs[0], key: "s", best_s: null, laps: 1, ahead: null}]),
  table: lined("a"), held: lined("b", {}, "a"), ahead: lined("a", {by: "human"}),
  behind: lined("a", {by: "human turned"}), few: lined("c", {only: "went=wrong"}),
  empty: lined("", {}, "", []), seasonal: draw("a", {}, "", null, false, true),
  orders: Object.fromEntries(["score", "time", "date", "human", "air", "top"].flatMap(by =>
    [[by, keys(ordered(runs, by))], [`${by} turned`, keys(ordered(runs, by, true))]])),
  worded: [false, true].map(turned => keys(ordered(runs, "track", turned, r => r.file || r.track))),
  standing: Object.values(standing(runs)).map(some => [...some].sort().join("")),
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
  pictures: [[runs[0], way], [runs[2], way], [runs[0], null], [{...runs[0], best_s: null}, way]]
    .map(([r, w]) => picture(r, tracks.track1, w)),
  unknown: picture(runs[0], {}, way),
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
    flights = ("open", "lost", "box", "two", "sifted", "several", "none", "mixed", "slow")
    for name in (*flights, "seasons", "season", "wrongs"):
        assert faults(told[name]) == [], name
        assert "<expects>" not in told[name]
        assert "<my>" not in told[name]


def posters(screen: str) -> list[str]:
    """The words of each card of a screen."""
    cards = re.findall(r'<button class="poster.*?</button>', screen, re.DOTALL)
    return [words(card) for card in cards]


def test_each_flight_has_a_card_that_says_how_it_went(told):
    screen = told["open"]
    a, b, c, d = re.findall(r'<button class="poster.*?</button>', screen, re.DOTALL)
    assert "Chosen" in a
    assert "Best" in a
    assert "Real" in b
    assert "poster fl dark" in c, "one that went wrong is always dark"
    assert all(word in c for word in ("Lost", "Gate 11, lap 1", "New", "Lost its way"))
    assert "&lt;my&gt; flight.bbl" in d
    assert all(word in words(d) for word in ("Flight 2", "Betaflight 2026.6", "Log file"))


def test_a_card_leads_with_what_tells_its_flight_from_the_others_of_its_track(told):
    """All flights of a track would look the same with a drawing of it. So a card is called by who
    flew, and says how long the three laps took and how that stands against the best human."""
    a, b, c, _ = posters(told["open"])
    assert a.startswith("|wild29|")
    human = "than the best human"
    assert all(what in a for what in ("28 Dec, 09:00", "9.50|s", f"1.17 s faster|{human}"))
    assert all(what in b for what in ("8.50|s", f"2.17 s faster|{human}", "80|score"))
    assert human not in c, "one that fell has no time to hold against it"
    # The track is the same on all of them, and is said once, over them.
    assert all("Track 1" not in card for card in (a, b, c))
    one, other = posters(told["mixed"])
    assert "Track 1, 28 Dec, 09:00" in one, "of several tracks each card says which is its own"
    assert "track2, 28 Dec, 09:00" in other
    # A careful flight has no three laps in a row to time: its card says how many it flew.
    (slow,) = posters(told["slow"])
    assert all(what in slow for what in ("1 lap", "No three laps in a row", "Landed"))
    assert "a lap of the best human" in told["open"], "what the line across the bars is"
    assert "a lap of the best human" not in told["slow"], "and not where no card has such bars"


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


def test_a_card_holds_each_of_its_three_laps_against_a_lap_of_the_best_human(told):
    flown, lost, waiting, slow = told["pictures"]
    # Of 3.7, 3.1, 3.2 and 3.0 s the quickest three in a row are the last three.
    assert words(flown) == "|Lap 2|3.10|Lap 3|3.20|Lap 4|3.00|"
    # The bars end where their laps do on a length of 1.3 laps of the best human, who took 10.67 s
    # for three, and the line across each is where a lap of that ends: at 1 of 1.3.
    most = 1.3 * 10.67 / 3
    assert re.findall(r'<i style="width:([\d.]+)%">', flown) == [
        f"{100 * lap / most:.1f}" for lap in (3.1, 3.2, 3.0)
    ]
    assert re.findall(r'<s style="left:([\d.]+)%">', flown) == ["76.9"] * 3
    assert "<s " not in told["unknown"], "where no human flew there is no line across them"
    # Of one that fell, how far it came: 12 gates, three laps.
    assert words(lost) == "|Gates|10 of 36|"
    assert words(slow) == "|17.1 s in the air|"
    assert waiting == "", "until its way is known a card waits"


def test_where_a_flight_fell_is_drawn_beside_the_cards(told):
    lost = told["lost"].partition("told-of")[2]
    assert 'class="fell-at"' in lost
    assert "var(--way)" in lost
    assert "var(--red)" in lost, "a cross where its way ended"
    assert "Best human" not in words(lost), "its times stand only beside one that landed"
    assert "fell-at" not in told["open"].partition("told-of")[2]


def test_first_there_is_a_card_for_each_season(told):
    six, five, mine, others = re.findall(r'<button class="poster.*?</button>', told["seasons"])
    assert 'data-place="season=6"' in six
    assert "data-marked" in six
    assert "Chosen" in six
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
    assert "Track 1|Last 28 Dec, 09:00|3|flights|Chosen" in words(one)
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


def test_the_flights_are_in_an_order_with_the_best_first(told):
    orders = told["orders"]
    assert orders["score"] == "abcd"
    assert orders["time"] == "bacd", "the quickest three laps, then those without any"
    assert orders["date"] == "cadb"
    assert orders["human"] == "bacd", "the one that is furthest ahead of the best human"
    assert orders["air"] == "bcad", "of two that are alike, the later one is first"
    assert orders["top"] == "bcad"
    # The other way round, what has no such number is last all the same.
    assert orders["score turned"] == "cbad"
    assert orders["human turned"] == "abcd"
    assert orders["date turned"] == "bdac"
    # By a word, they are in the order of the alphabet.
    assert told["worded"] == ["dcab", "bacd"]
    assert told["standing"] == ["a", "cd"], "the best of a track, and the newest of each"


def lines(screen: str) -> dict[str, str]:
    """The lines of the table by the keys of their flights, each as its tags are."""
    table = screen.partition('data-list="flights">')[2].partition('<section class="about')[0]
    return dict(
        re.findall(r'(?s)<div class="tr[^"]*" data-row="(\w+)">(.*?)(?=<div class="tr|$)', table)
    )


def test_the_same_flights_stand_in_a_table_with_a_line_for_each(told):
    for name in ("table", "held", "ahead", "behind", "few", "empty", "seasonal"):
        assert faults(told[name]) == [], name
        assert "<expects>" not in told[name]
        assert "<my>" not in told[name]
    # Which of the two ways is on is said by its button, and each foot names the key to the other.
    shown = r'data-as="(1?)" aria-pressed="(\w+)"'
    assert re.findall(shown, told["open"]) == [("", "true"), ("1", "false")]
    assert re.findall(shown, told["table"]) == [("", "false"), ("1", "true")]
    assert "|v|table|" in words(told["open"])
    assert "|4 of 4|j|k|move|Enter|open|x|mark two to compare|v|cards|" in words(told["table"])
    # A line says what a flight is chosen by, and the flags that its card has.
    a, b, c, d = (words(line) for line in lines(told["table"]).values())
    assert (
        a == "|Track 1|Chosen|Best|wild29|28 Dec, 09:00|Landed|95|9.50|1.17 s faster|7 cm|7.2 m/s|"
    )
    assert b == "|Track 1|Real|wild29|28 Dec, 09:00|Landed|80|8.50|2.17 s faster|12 cm|8.4 m/s|"
    assert c == f"|Track 1|New|wild29|28 Dec, 09:00|Lost its way|12|{NO}|{NO}|7 cm|7.2 m/s|"
    assert d == f"|<my> flight.bbl|{NO}|28 Dec, 08:00|Log file|{NO}|{NO}|{NO}|{NO}|{NO}|"
    assert '<span class="cut bad">Lost its way</span>' in lines(told["table"])["c"]
    # The one that is marked is told of beside the table, as beside the cards.
    assert 'data-line="a" title="track1, wild29, 28 Dec, 09:00" data-marked' in told["table"]
    assert "|My best here|8.50|" in words(told["table"].partition("told-of")[2])
    # It is the table wherever one is in the cards: it has no steps by season and track.
    assert told["seasonal"] == told["table"]
    assert "data-up" not in told["table"]


def test_a_heading_of_the_table_puts_the_flights_in_its_order(told):
    heads = r'data-order="(\w+)" aria-pressed="(\w+)"'
    names = ["track", "pilot", "date", "end", "score", "time", "human", "air", "top"]
    assert [name for name, _ in re.findall(heads, told["table"])] == names
    by = {
        name: [key for key, on in re.findall(heads, told[name]) if on == "true"]
        for name in ("table", "ahead", "behind")
    }
    assert (by["table"], by["ahead"], by["behind"]) == (["score"], ["human"], ["human"])
    assert list(lines(told["ahead"])) == ["b", "a", "c", "d"]
    assert list(lines(told["behind"])) == ["a", "b", "c", "d"]
    # The heading that the order is by says that one more press turns it round.
    pressed = r'data-order="human" aria-pressed="true" title="([^"]+)"'
    assert re.findall(pressed, told["ahead"]) == ["Press to turn the order round"]
    # An order that only a heading gives is one more choice of the drop-down, which is chosen.
    assert chosen(told["ahead"], "by") == "By a heading"
    assert chosen(told["table"], "by") == "Best score"


def test_in_the_table_two_flights_are_marked_to_compare_and_what_narrows_is_taken_back(told):
    held = told["held"]
    looks = {
        key: look for look, key in re.findall(r'<div class="(tr[^"]*)" data-row="(\w+)"', held)
    }
    assert looks == {"a": "tr ticked", "b": "tr on", "c": "tr", "d": "tr"}
    assert "|Track 1|Chosen|Compare|" in words(lines(held)["a"])
    assert "Compare the two" in held
    # What narrows the flights is counted at the foot, and one press takes it all back.
    few = told["few"]
    assert list(lines(few)) == ["c"]
    assert "|1 of 4|" in words(few.partition('class="deck-foot"')[2])
    assert ("data-anew" in few, "data-anew" in told["table"]) == (True, False)
    # Where no flight is like that, the foot has the key back to the cards alone.
    assert words(told["empty"].partition('class="deck-foot"')[2]) == "|>|0 of 4|v|cards|"
    assert "NOTHING" in told["empty"]
    assert "data-order" not in told["empty"]


# What a real browser makes of the cards: the parts of each that reach out of it, those that lie
# over the one before, and what is cut off.
FITS = """
const box = document.querySelector("dialog");
box.innerHTML = SCREEN;
box.showModal();
const at = part => part.getBoundingClientRect();
const seen = part => getComputedStyle(part).display !== "none" && at(part).width > 0;
document.title = JSON.stringify([...box.querySelectorAll(".fl")].map(card => {
  const edge = at(card), all = which => [...card.querySelectorAll(which)].filter(seen);
  const out = part => { const {left, right, top, bottom} = at(part);
    return left < edge.left - 1 || right > edge.right + 1 || top < edge.top - 1
      || bottom > edge.bottom + 1; };
  // From its top: who flew, when, the result and what that means, its laps, how it ended.
  const rows = all(":scope>.between, .flew, .hero, .gap, .lap-bars").map(at);
  const [name, flags] = [...card.querySelector(".between").children].map(at);
  const flyer = card.querySelector(".flyer>i");
  return {
    key: card.dataset.fly,
    out: all(".between>*, .flew, .hero, .gap, .lap-bars>*>*").filter(out).length,
    over: rows.slice(1).filter((row, i) => row.top < rows[i].bottom - 1).length,
    cut: all(".hero, .gap, .lap-bars b, .between:last-child *")
      .filter(part => part.scrollWidth > part.clientWidth + 1).length,
    beside: name.right <= flags.left + 1,
    // Its name: how many letters, how large they are set, and whether all of them are in sight.
    letters: flyer.textContent.length,
    px: parseFloat(getComputedStyle(flyer).fontSize),
    named: flyer.scrollWidth <= flyer.clientWidth + 1,
  };
}));
"""


# What a real browser makes of the panel beside the cards, which says all of the marked flight: how
# much of it is out of sight until it is scrolled, and which of its parts are there.
PANELS = """
const box = document.querySelector("dialog");
const high = part => part ? Math.round(part.getBoundingClientRect().height) : 0;
document.title = JSON.stringify(SCREENS.map(screen => {
  box.innerHTML = screen;
  if (!box.open) box.showModal();
  const told = box.querySelector(".told-of"), list = told.querySelector(".scroll");
  const rows = [...told.querySelectorAll(".rows>.kv")].filter(row => high(row));
  return {page: [innerWidth, innerHeight], hidden: list.scrollHeight - list.clientHeight,
    rows: rows.length, speeds: high(told.querySelector(".speeds")),
    laps: high(told.querySelector(".lap-bars")), drawn: high(told.querySelector(".fell-at")),
    acts: told.querySelectorAll(".acts>.btn").length};
}));
"""


# In a page of each size: whether the panel has the speeds and the laps of a flight that landed, of
# one that fell after some laps, and of one that fell in its first.
SAID_OF = {
    (1000, 768): ((False, True), (False, False), (False, False)),
    (1100, 790): ((True, True), (False, True), (True, False)),
    (1280, 720): ((False, True), (False, True), (False, False)),
    (1400, 700): ((False, True), (False, False), (False, False)),
    (1400, 790): ((True, True), (False, True), (True, False)),
    (1920, 1080): ((True, True), (True, True), (True, False)),
}


@pytest.mark.skipif(BROWSER is None, reason="needs Chrome to lay the cards out")
@pytest.mark.parametrize("page", SAID_OF)
def test_all_that_is_said_of_the_marked_flight_is_in_sight_at_once(told, tmp_path, page):
    """The panel beside the cards ends with the flight's lowest battery. In a window of 790 px that
    line was cut off, or out of sight under the buttons, for a flight that fell: the drawing of
    where it ended took the room. Now what matters least gives way to the panel's height: what is
    drawn becomes smaller, then the speeds go, then the laps. Nothing has to be scrolled to."""
    screens = [told["open"], told["lost"], told["early"]]
    script = PANELS.replace("SCREENS", json.dumps(screens).replace("</", "<\\/"))
    body = '<dialog class="f-tracks" aria-label="Flights"></dialog>'
    looks = ("site", "style", "flying", "flights")
    panels = measured(tmp_path, window(*page), body, script, looks)
    landed, fell, early = panels
    assert all(panel["page"] == list(page) for panel in panels)
    assert [panel["rows"] for panel in panels] == [4, 5, 5], "one that fell has its gates besides"
    for panel in panels:
        assert panel["acts"] == 2 and panel["hidden"] <= 1, panel
    assert landed["drawn"] == 0 and min(fell["drawn"], early["drawn"]) >= 84
    has = tuple((panel["speeds"] > 60, panel["laps"] > 40) for panel in panels)
    assert has == SAID_OF[page]


# In which line each part of the dialog's head stands on a phone, by the height of its middle, and
# how wide the field to look in is.
HEADS = """
const box = document.querySelector("dialog");
box.innerHTML = SCREEN;
box.showModal();
const head = box.querySelector("header");
const at = part => head.querySelector(part).getBoundingClientRect();
const line = part => Math.round(at(part).top + at(part).height / 2);
document.title = JSON.stringify({wide: Math.round(box.getBoundingClientRect().width),
  back: line("[data-up]"), name: line("h2"), field: line(".field"), as: line(".as"),
  shuts: line("[data-shut]"), room: Math.round(at(".field").width),
  out: Math.round(at("[data-shut]").right - head.getBoundingClientRect().right)});
"""


@pytest.mark.skipif(BROWSER is None, reason="needs Chrome to lay the dialog out")
@pytest.mark.parametrize("wide", [320, 360, 390, 430])
def test_on_a_phone_what_shuts_the_flights_stands_beside_the_field(told, tmp_path, wide):
    """Under the way back and the name, a phone has one line for the field, the cards or the table,
    and what shuts the dialog. On one of 360 px "Close" stood in a line of its own, and a row of
    cards less was in sight: the field asked for two fifths of the width before it gave way."""
    assert " data-up " in told["open"]
    script = HEADS.replace("SCREEN", json.dumps(told["open"]).replace("</", "<\\/"))
    # Chrome's window is never as narrow as a phone: the dialog, which is as wide as a phone's
    # window, is given that width instead.
    body = f'<dialog class="f-tracks" aria-label="Flights" style="width:{wide}px"></dialog>'
    found = measured(tmp_path, "500,844", body, script, ("site", "style", "flying", "flights"))
    assert found["wide"] == wide
    assert abs(found["back"] - found["name"]) <= 8 < found["field"] - found["name"], found
    assert abs(found["as"] - found["field"]) <= 4, found
    assert abs(found["shuts"] - found["field"]) <= 4, found
    assert found["room"] >= 80 and found["out"] <= 0, found


# Of each of the tabs over the flights: what it says and how much wider its plate is than that.
TABS = """
const box = document.querySelector("dialog");
box.innerHTML = SCREEN;
box.showModal();
const all = part => { const whole = document.createRange(); whole.selectNodeContents(part);
  return whole.getBoundingClientRect(); };
const tabs = [...box.querySelectorAll("header .seg:not(.as) > *")];
document.title = JSON.stringify({wide: Math.round(box.getBoundingClientRect().width),
  tabs: tabs.map(tab => ({says: tab.textContent.trim(),
    spare: tab.getBoundingClientRect().width - all(tab).width}))});
"""


@pytest.mark.skipif(BROWSER is None, reason="needs Chrome to lay the dialog out")
@pytest.mark.parametrize("wide", [320, 334, 335, 349, 369, 370, 390])
def test_on_the_narrowest_phones_no_tab_over_the_flights_touches_its_plate(told, tmp_path, wide):
    """Four tabs share a phone's width, and each says how many flights it holds. A plate of them
    leans and has a line at each side: what it says needs 16 px less than the plate is wide, or
    it touches them. On a phone of 320 px they had 8 px, and "5" stood on the edge of "Went
    wrong". Under 370 px the tabs now have smaller letters, which stand closer on the narrowest."""
    assert 'class="six' in told["open"]
    script = TABS.replace("SCREEN", json.dumps(told["open"]).replace("</", "<\\/"))
    body = '<dialog class="f-tracks" aria-label="Flights"></dialog>'
    found = narrow(tmp_path, wide, 740, body, script, ("site", "style", "flying", "flights"))
    assert found["wide"] == wide and len(found["tabs"]) == 4, found
    assert all(tab["says"] and tab["spare"] >= 16 for tab in found["tabs"]), found


@pytest.mark.skipif(BROWSER is None, reason="needs Chrome to lay the cards out")
@pytest.mark.parametrize("window", ["390,844", "800,700", "1000,768", "1280,720", "1920,1080"])
def test_a_card_holds_all_that_it_says_in_a_window_of_any_size(told, tmp_path, window):
    """However it ended and however narrow its card is: nothing that a card says reaches out of
    it, lies over what stands above, or is cut off."""
    script = FITS.replace("SCREEN", json.dumps(told["every"]).replace("</", "<\\/"))
    body = '<dialog class="f-tracks" aria-label="Flights"></dialog>'
    looks = ("site", "style", "flying", "flights")  # those of the Flights page
    found = measured(tmp_path, window, body, script, looks)
    assert len(found) == 15
    for card in found:
        assert (card["out"], card["over"], card["cut"], card["beside"]) == (0, 0, 0, True), card
    # A name is set as large as the room beside its flags allows. One of fourteen letters is whole
    # on the narrowest card, beside a flag. Only one that no card has room for ends in dots.
    names = {card["key"]: card for card in found}
    assert all(card["named"] for card in found if card["letters"] <= 14), found
    assert names["i"]["letters"] == 46 and not names["i"]["named"]
    assert 17 <= names["j"]["px"] <= names["a"]["px"] <= 34
    if window == "1920,1080":
        assert names["a"]["px"] == 34
