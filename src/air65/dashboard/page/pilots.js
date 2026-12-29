// The Pilots screen: all that was trained, and how the pilot of each flies. It shows them in three
// ways: on one track as cards, the cleanest first, on all tracks as a wall of their tests, and over
// time as which went on from which. At the left stands the one that is marked. Those that are ticked
// are held against each other in a box under the others.

import {cards, day, untested} from "./cards.js";
import {HUES, count, esc, fix, kv, percent, real, shorter, strip, tenth} from "./draw.js";
import {tree} from "./family.js";
import {held, plots as plotsOfHeld} from "./held.js";
import {icon} from "./icons.js";
import {ORDERS, asked, fresh, inOrder, named, narrowing, nothing, sifted} from "./narrowing.js";
import {isStandard, whenever} from "./now.js";
import {clean, how} from "./order.js";
import {bar, button, cells, did, keys, link, panel, plate, tabs} from "./plates.js";
import {story} from "./story.js";
import {OWN, groups as bySeason} from "./tracks.js";
import {KEY, VERDICTS, human, wall, word_of} from "./wall.js";

// The ways to show them, and what the page is called in each for the looks. The first has no name in
// the address.
const LOOKS = [["", "One track"], ["all", "All tracks"], ["time", "Over time"]];
const AS = {"": "as-one", all: "as-all", time: "as-time"};
const HERE = "This computer";
const NONE = {tracks: [], groups: [], others: [], race: null, rule: ""};
const mean = row => { const some = Object.values(row.tracks); return some.length ? some.reduce((sum, t) => sum + t.share, 0) / some.length : -1; };

// The tracks that any of them was tested on, where the dashboard has not said which there are.
function flown(all) {
  const found = new Map();
  for (const r of all) for (const t of r.tests) if (!found.has(t.circuit)) found.set(t.circuit, {circuit: t.circuit, title: t.title, full: t.full, gates: t.gates, records: t.records || []});
  return [...found.values()].sort((a, b) => a.title.localeCompare(b.title, "en", {numeric: true}));
}

// What the page is about, from what the dashboard answered and what was chosen: the trainings, the
// tracks and the one that is shown, those that are ticked, those that are shown in their order, and
// the one that is marked. The page and the dialog of tracks draw from it, and main.js asks it which
// training is marked.
export function seen({state, pilots, picks}) {
  const all = state.runs, told = pilots || NONE, tracks = told.tracks.length ? told.tracks : flown(all);
  const rows = new Map(told.groups.flatMap(g => g.rows.map(r => [r.key, {...r, how: g.how}])));
  const race = all.find(r => isStandard(r, state)) || null, on_it = (r, circuit) => r.tests.find(t => t.circuit === circuit);
  const flew = t => all.filter(r => on_it(r, t.circuit)).length, most = Math.max(...tracks.map(flew), 0);
  // Until a track is chosen, it is the first that the standard pilot flew, or else that most of them flew.
  const track = tracks.find(t => t.circuit === picks.track) || race && tracks.find(t => on_it(race, t.circuit)) || tracks.find(t => flew(t) === most) || null;
  const look = LOOKS.some(([id]) => id === picks.look) ? picks.look : "", test = r => track ? on_it(r, track.circuit) : undefined;
  const picked = picks.compare.map(key => all.find(r => r.key === key)).filter(Boolean), order = ORDERS.some(([id]) => id === picks.order) ? picks.order : "";
  // Where one track is shown, "flew clean" is of that track, as the cards are.
  const narrows = look ? null : test, shown = sifted(all, picks, narrows);
  // Those that learn or wait stand before the cleanest and the fastest: they have no place among them yet.
  const first = r => order === "new" || order === "name" || r.alive || r.waits ? 0 : 1, way = inOrder(order, test);
  shown.sort((a, b) => first(a) - first(b) || way(a, b));
  const mark = shown.find(r => r.key === picks.pilot) || (shown.includes(race) ? race : shown[0]) || null;
  return {all, told, tracks, rows, race, track, look, test, narrows, picked, order, shown, mark, sieving: !!(picks.only || picks.within || picks.find)};
}
// The training that is marked.
export const chosen = model => seen(model).mark;
// The training that the way of Over time leads to. A step of that way can be marked and the way stays:
// so it is the one that was last marked there, as long as the marked one is on the way to it.
// `model.end` is its key, which main.js notes each time the page is drawn.
export function leadsTo(model) {
  const {all, look, mark} = seen(model), was = all.find(r => r.key === model.end);
  return look === "time" && mark && was && tree(all)(was).includes(mark) ? was : mark;
}

// ---- The tracks to choose from.

// All that the site knows, as tracks.js has them, and those that pilots were only tested on.
function everyTrack(model) {
  const some = Object.entries(model.tracks || {}).map(([title, t]) => ({...t, title, id: t.name})), has = new Set(some.map(t => t.id));
  for (const run of model.state.runs) for (const t of run.tests) {
    if (has.has(t.circuit)) continue;
    has.add(t.circuit);
    const [, season, number] = /^S(\d+) Track (\d+)$/.exec(t.title) || [];
    some.push({id: t.circuit, title: t.full, short: t.title, season: +season || null, number: +number || null, gates: t.gates, records: Object.fromEntries((t.records || []).map(r => [r.who, r.s]))});
  }
  return bySeason(some).flatMap(([, , those]) => those);
}
// The track that is shown, in the box that opens the others to choose from.
const choice = track => `<button class="choice slim first" data-open="tracks" aria-haspopup="dialog"><span>Track</span><b class="big cut">${esc(track.title)}</b><kbd>T</kbd></button>`;
// What the dialog of track-picker.js is told here: those can be chosen that a pilot was tested on.
export function picking(model) {
  const {all, tracks, track, mark} = seen(model), tested = new Map(tracks.map(t => [t.circuit, t]));
  const flew = id => all.filter(r => r.tests.some(t => t.circuit === id)), share = (r, id) => r.tests.find(t => t.circuit === id).share;
  const about = it => {
    const some = flew(it.id), [surest] = some.toSorted((a, b) => share(b, it.id) - share(a, it.id)), mine = mark?.tests.find(t => t.circuit === it.id), record = human(tested.get(it.id)), most = 1.080 * Math.max(record || 0, mine?.run_s || 0, 1);
    const time = (says, s, colour) => real(s) ? `<div class="time"><span>${says}</span><b class="big">${fix(s, 2)}</b>${bar(s / most, colour)}</div>` : "";
    return `<p class="q">${it.maker === OWN ? "Mine" : it.season ? `RaceGOW, season ${it.season}` : ""}</p><h3 class="big">${esc(it.number ? `Track ${it.number}` : it.short || it.title)}</h3>${time("Best human", record, "lilac")}${time(esc(mark?.name || ""), mine?.run_s, "cyan")}`
      + `<div class="rows">${[["Pilots tested on it", count(some.length)], ["Cleanest", surest && `${esc(surest.name)}, ${tenth(share(surest, it.id))} %`], ["Gates", it.gates], ["Pipes", it.pipes?.length]].filter(([, v]) => v).map(([name, v]) => `<div class="kv"><span>${name}</span><b>${v}</b></div>`).join("")}</div>`;
  };
  return {all: everyTrack(model).filter(t => tested.has(t.id)), chosen: track?.circuit || "", told: {about, note: t => `${count(flew(t.id).length)} tested`, figure: t => real(human(tested.get(t.id))) ? fix(human(tested.get(t.id)), 2) : ""}};
}

// ---- The one that is marked. The standard pilot flies under a name of its own: here it is called by
// the training that made it, which is the one that wears "Standard", where that training is known.

// In one word how it stands, with the colour of that: against the standard pilot where it was tested
// as that one was, or else what its training is doing, in the word and the colour that Now has for it.
function stands(r, row, state) {
  if (!r.tests.length) return how(r) === "finished" ? [r.kind === "detector" ? "Detector" : "Not tested", "grey"] : [r.banner, HUES[r.look] || "grey"];
  return row ? word_of(row) : isStandard(r, state) ? ["Standard", "lime"] : ["Other test", "grey"];
}
function top(at, state) {
  const {mark: r, rows, told, all, race} = at;
  if (!r) return plate({word: "0", colour: "orange", name: "pilots found", value: `of ${count(all.length)}`});
  const row = rows.get(r.key), [word, colour] = stands(r, row, state), racing = row?.racing ?? isStandard(r, state);
  const says = !r.tests.length ? r.tag || untested(r) : racing ? "Fly uses it" : row?.against ? `${VERDICTS[row.against.verdict]?.[2] || row.against.word} against ${race?.name || told.race?.name}` : row?.how || "";
  return plate({word: r.name, colour, name: word, value: r.tests.length ? `${tenth(clean(r))} %` : r.share != null && how(r) !== "finished" ? percent(r.share) : "", says, more: r.tests.length ? "" : r.why || r.line});
}
// Its tests, each with a mark where the standard pilot is, more of the track that is shown, and what its
// training was. `own` is all there is of its training, where that is known: it says where its drones crash.
function about(at, state, own) {
  const {mark: r, rows, told, all, track, test, race} = at;
  if (!r) return panel("list pilot", "Pilot", "lilac", "", `<div class="empty">${icon("training")}<b>No pilot is marked</b></div>`);
  const what = r.kind === "detector" ? "Detector" : "Pilot";
  const row = rows.get(r.key), [word, colour] = stands(r, row, state), racing = row?.racing ?? isStandard(r, state), other = racing ? null : told.race;
  const bars = r.tests.map(t => did(shorter(r.tests)(t), t, t.records?.[0]?.s, other?.tracks[t.circuit]?.share ?? null)).join("");
  const t = test(r), there = t ? `<div class="between s q there"><span>On ${esc(track.title)}</span><span>${count(t.drones - t.finished)} of ${count(t.drones)} didn't finish</span></div>${kv([{name: "Fastest drone, three laps", value: `${fix(t.best_run_s, 2)} s`}, {name: "Best lap", value: `${fix(t.best_lap_s, 2)} s`}, {name: "Top speed", value: `${fix(t.fastest_mps, 1)} m/s`}])}` : "";
  const up = tree(all)(r).slice(1, 4).map(one => one.name).join(", ");
  const facts = [["Goes on from", up || r.parent], ["New in it", fresh(r)], ["When", whenever(r)], ["Trained", real(r.hours) ? `${fix(r.hours, 1)} hours` : ""], ["Flown", r.flown], ["Kind", r.group || "Racing"], ["Learned on", r.learned?.says], ["On", r.machine || HERE], ["Tested as", row?.how]].filter(([, value]) => value).map(([name, value]) => ({name, value}));
  const made = Object.values(own?.flights || {}).find(f => f.state === "made"), crashed = made && own.result?.tracks.find(o => own.flights[o.circuit]?.state === "made");
  const gates = crashed ? `<div class="dark strips"><div class="between s"><span>Crashed on the way to</span><span>${esc(crashed.title)}, of ${count(made.drones)}</span></div>${strip(made.gates)}</div>` : "";
  const none = r.tests.length ? "" : `<p class="q no-test">${esc(untested(r))}</p>${r.alive && !r.waits ? cells(r.share) : ""}`;
  const says = racing ? `since ${esc(day({heard: told.race?.when || r.heard}))}` : r.tests.length ? esc(word) : esc(r.banner);
  return panel("list pilot", what, colour, says, `<div class="scroll" data-keep="pilot">${other && r.tests.length ? `<div class="between s q"><span>Flew clean</span><span><i class="aim"></i> is ${esc(race?.name || other.name)}</span></div>` : ""}${bars}${none}${there}${kv(facts)}${gates}</div><div class="acts">${button("Open training", ` data-watch="${esc(r.key)}"`, {look: "main", sign: "enter"})}${r.tests.length ? link("Flights", `/flights#pilot=${encodeURIComponent(r.name)}`) : ""}</div>`);
}

// ---- The page.

// The curves of those that are ticked, for reading.js.
export function plots(model) {
  const {picked, mark} = seen(model);
  return plotsOfHeld(model, picked, mark?.key || "");
}

// The wall of all tracks. Its rows are the dashboard's, by how each was tested: those that are shown,
// first those that flew the track that stands out, the cleanest over all its tracks on top. With a
// track that was chosen they are in its order. A test that ended no training, and a standard pilot
// whose training is gone, stand below them while nothing narrows.
function walled(at, picks) {
  const {told, tracks, track, shown, mark, sieving} = at, keys = new Set(shown.map(r => r.key)), sorted = !!track && track.circuit === picks.track;
  const on_it = r => r.tracks[track?.circuit]?.share ?? -1, by = sorted ? (a, b) => on_it(b) - on_it(a) || mean(b) - mean(a) : (a, b) => (on_it(b) >= 0) - (on_it(a) >= 0) || mean(b) - mean(a);
  const groups = told.groups.map(g => ({how: g.how, rows: g.rows.filter(r => keys.has(r.key)).sort(by)}));
  if (sorted) groups.sort((a, b) => b.rows.some(r => on_it(r) >= 0) - a.rows.some(r => on_it(r) >= 0));
  const gone = told.race && !told.race.key ? [{how: "The standard pilot, of a training that is not here", rows: [{...told.race, racing: true}]}] : [];
  const byHand = told.others.length ? [{how: "Tested by hand", rows: told.others.map(o => ({...o, key: null, racing: false, against: null}))}] : [];
  const all = [...groups, ...sieving ? [] : [...gone, ...byHand]];
  if (!all.some(g => g.rows.length)) return `<div class="empty">${icon("training")}<b>${sieving ? "None of these has been tested" : "No pilot has been tested yet"}</b></div>`;
  return `<div class="wall-key">${KEY}</div>${wall({tracks, groups: all, track, sorted, on: mark?.key || "", picked: picks.compare})}`;
}

export function pilots(model) {
  const {state, picks, sizes} = model, at = seen(model), {all, tracks, track, look, test, narrows, picked, order, shown, mark, sieving} = at;
  if (!all.length) return `<div class="page pilots" id="pilots"><div class="side">${plate({word: "0", colour: "violet", name: "trainings", says: state.card_in_use ? "The card is busy" : "The card is free"})}</div><section class="p opens fills wide"><h1 class="big">Nothing trained yet</h1><p>A training that is started on the computer shows here by itself. When it ends, its pilot is tested.</p><div class="code">air65 train-circuit --out runs/first.pt</div></section></div>`;
  const names = named(all), tested = all.filter(r => r.tests.length).length, own = model.pilot && mark && model.pilot.key === mark.key ? model.pilot : null;
  const says = !tracks.length ? "none is tested yet: a training is tested when it ends"
    : look === "all" ? "flew clean in %, and three laps in seconds"
    : look === "time" ? "each training goes on from an earlier one"
    : {"": "the cleanest first", fast: "the fastest first", new: "the newest first", name: "by name"}[order];
  const head = `<div class="h"><h2 class="tag indigo">Pilots</h2><i class="hatch indigo"></i><span class="h-says cut">${says}</span><div class="right">${tabs(LOOKS, look, "look", "How the pilots are shown")}${track && look !== "all" ? choice(track) : ""}</div></div>`;
  const places = new Map(all.filter(test).sort(inOrder(order === "fast" ? "fast" : "", test)).map((r, i) => [r, i]));
  const body = !shown.length ? nothing(all, picks, names, narrows)
    : look === "all" ? walled(at, picks)
    : look === "time" ? story({all, seen: shown, mark, to: leadsTo(model), test, human: track && human(track), track, sizes, race: state.race?.made_by})
    : cards({some: shown, picked, on: mark, state, human: track && human(track), test, places});
  const moves = look === "time" ? [["j k", "along its way"]] : [["j k", "move"]];
  const foot = shown.length ? `<div class="foot s">${keys([...moves, ["Enter", "open its training"], ["x", "tick to compare"], ...tracks.length ? [["t", "track"]] : []], "left")}<span>${sieving ? `${count(shown.length)} of ${count(all.length)}: ${esc(asked(picks, names).join(", "))}` : `${count(tested)} tested, ${count(all.length)} trained`}</span></div>` : "";
  const main = `<section class="p pilots-of fills">${head}${narrowing(all, picks, names, {orders: !look, test: narrows})}${body}${foot}</section>`;
  return `<div class="page pilots ${AS[look]}" id="pilots"><div class="side">${top(at, state)}${about(at, state, own)}</div><div class="mid" data-keep="mid">${main}${held(model, picked, mark, {test, track})}</div></div>`;
}
