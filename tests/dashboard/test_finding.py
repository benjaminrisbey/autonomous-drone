"""How the lists of runs and of flights are sifted, and what a few typed letters may mean."""

import pytest

from drawn import NODE, answer

pytestmark = pytest.mark.skipif(NODE is None, reason="needs Node, to run the page's code")

SIFTS = """
const load = name => import(`file://${process.argv[2]}/${name}.js`);
const {counted, keeps, meets, spanned, spans} = await load("sieve");
const kinds = [{id: "state", of: r => r.state}, {id: "track", of: r => r.tracks}];
const numbers = [{id: "clean", of: r => r.clean}];
const all = [
  {id: "a", state: "over", tracks: ["one", "two"], clean: .9},
  {id: "b", state: "over", tracks: ["two"], clean: null},
  {id: "c", state: "learns", tracks: ["one"], clean: .5},
];
const left = (only, within = "") =>
  all.filter(r => meets(r, kinds, only) && keeps(r, numbers, within)).map(r => r.id).join("");
const some = spanned("", "clean", .6, null), both = spanned(some, "clean", .25, .95);
console.log(JSON.stringify({
  left: ["", "state=over", "track=one", "track=one~track=two", "track=one~state=over",
    "state=nothing"].map(only => left(only)),
  within: [some, both, spanned(both, "clean", null, null)],
  spans: spans(both), kept: [some, both].map(within => left("", within)),
  counted: [...counted(all, kinds, "track=one", kinds[0])],
  own: [...counted(all, kinds, "track=one", kinds[1])],
}));
"""
MEANS = """
const {found, meant, named} = await import(`file://${process.argv[2]}/finding.js`);
const now = Date.now() / 1000, midnight = new Date().setHours(0, 0, 0, 0) / 1000;
const flight = (key, more) => ({key, track: "track1", at: now, reason: "", most: 100, points: 95,
  best_s: 9.5, pilot: "wild29", passed: true, kind: "log", ...more});
const all = [flight("a"), flight("b", {at: midnight - 60, passed: false, reason: "it hit a pipe"}),
  flight("c", {track: "box", best_s: 12, simulated: true, points: 60})];
const names = named(all, track => track === "box" ? "Box" : "Track 1");
const none = {only: "", within: ""};
const means = (typed, chosen = none) => meant(typed, chosen, names).map(m => [m.of, m.says]);
const first = (typed, chosen = none) => {
  const [m] = meant(typed, chosen, names);
  return found(all, m.picks, track => names.track[track][0]).map(r => r.key).join("");
};
console.log(JSON.stringify({
  means: ["", "box", "to", "zz"].map(typed => means(typed)),
  again: means("box", {only: "track=box", within: ""}),
  first: ["under 10 s", "over 90", "today", "yesterday", "box", "touch", "sim"].map(t => first(t)),
  both: first("under 10 s", {only: "end=pipe", within: ""}),
}));
"""


def test_a_list_shows_what_meets_all_that_was_ticked(tmp_path):
    told = answer(tmp_path, SIFTS)
    # Of one kind any will do, but each kind has to be met.
    assert told["left"] == ["abc", "ab", "ac", "abc", "a", ""]
    assert told["within"] == ["clean=0.6:", "clean=0.25:0.95", ""]
    assert told["spans"] == {"clean": [0.25, 0.95]}
    assert told["kept"] == ["a", "ac"], "what has no such number keeps no limit of it"
    # Beside each word stands how many there would be, with what the other kinds leave.
    assert told["counted"] == [["over", 1], ["learns", 1]]
    assert told["own"] == [["one", 2], ["two", 2]]


def test_typed_letters_are_taken_for_what_they_may_mean(tmp_path):
    told = answer(tmp_path, MEANS)
    nothing, box, to, none = told["means"]
    assert (nothing, none) == ([], [])
    assert box == [["Track", "Box"]]
    assert ["How it ended", "Touched a pipe"] in to
    assert told["again"] == [], "it is chosen already"
    assert told["first"] == ["ab", "ab", "ac", "b", "c", "b", "c"]
    assert told["both"] == "b", "beside what was chosen before"
