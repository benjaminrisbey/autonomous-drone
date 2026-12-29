// The Compare screen: up to eight pilots against each other, each with a number and a colour that it
// keeps. At the left are all pilots there are, to be found and pressed. Over the rest stands the track
// that they are compared on, or all of them, and under it how they did there, how they learned, and
// their numbers. Below, what their trainings were told differently: every value once, with those that
// have it.

import {brief, chart, count, esc, fix, percent, real, shown, signed, sized, sure, tenth} from "./draw.js";
import {behind} from "./details.js";
import {drawing, poster} from "./drawings.js";
import {icon} from "./icons.js";
import {measured, standard} from "./now.js";
import {clean, like} from "./order.js";
import {VERDICTS} from "./pilots.js";
import {bar, button, field, flag, keys, panel, tabs, title} from "./plates.js";
import {plotted} from "./reading.js";
import {MOST_COMPARED} from "./runs.js";
import {OWN, groups} from "./tracks.js";

// Not green, orange or red: on these screens those say how something is doing. Eight colours can't all be
// told apart by everybody, so the number always stands with its colour.
export const COLOURS = ["lilac", "lime", "cyan", "pink", "gold", "azure", "teal", "chalk"];
const INKS = [...COLOURS.slice(0, -1).map(name => `var(--${name})`), "var(--white)"];
export const ALL = "all";  // in place of a track: all of them side by side
export const NONE = "none";  // in place of what is compared, once all was taken away
const PARTS = [["results", "Results", "green"], ["learning", "Learning", "cyan"], ["numbers", "Numbers", "lime"]];
const ACROSS = [["update", "By update"], ["hours", "By hours"]];
const no = i => `<b class="no ${COLOURS[i]}">${i + 1}</b>`;
const on_it = (run, circuit) => run.tests.find(t => t.circuit === circuit);
const s = (v, digits = 2) => real(v) ? `${fix(v, digits)} s` : "–";

// ---- The tracks.

// All that can be chosen, as tracks.js has them: those the site knows, and those that were only tested on.
function known(model) {
  const some = Object.entries(model.tracks || {}).map(([title, t]) => ({...t, title, id: t.name})), has = new Set(some.map(t => t.id));
  for (const run of [...model.state.runs, ...model.compare?.runs || []]) for (const t of run.tests) {
    if (has.has(t.circuit)) continue;
    has.add(t.circuit);
    const [, season, number] = /^S(\d+) Track (\d+)$/.exec(t.title) || [];
    some.push({id: t.circuit, title: t.full, short: t.title, season: +season || null, number: +number || null, gates: t.gates, records: Object.fromEntries(t.records.map(r => [r.who, r.s]))});
  }
  return groups(some);
}
// The same in one row, for a page that has only some of them to choose from.
export const everyTrack = model => known(model).flatMap(([, , some]) => some);
const record = track => { const [first] = Object.entries(track.records || {}).sort(([, a], [, b]) => a - b); return first ? {who: first[0], s: first[1]} : null; };
const MADE_UP = "New made-up tracks";  // as lessons.py calls them
const called = {mine: "Starters", others: "Made up"};
const season = (id, long) => called[id] || (long ? `Season ${id}` : `S${id}`);

// What the page is about: the runs that are compared, the tracks by their seasons and in one row, and the
// one that is chosen, which is null for all of them. Until one is, it is the first that most of them flew.
function chosen(model) {
  const {runs} = model.compare, {picks} = model, seasons = known(model), tracks = seasons.flatMap(([, , some]) => some);
  const flew = t => runs.filter(r => on_it(r, t.id)).length, most = Math.max(...tracks.map(flew), 0);
  const first = tracks.find(t => t.id === model.before) || tracks.find(t => flew(t) === most) || tracks[0];
  const track = picks.track === ALL ? null : tracks.find(t => t.id === picks.track) || first || null;
  return {runs, seasons, tracks, first, track, flew, lift: runs.find(r => r.key === picks.lift) || null};
}

// The track that they are compared on, in the box that opens all others, and what is known of it.
function track_of(model, at) {
  const {seasons, tracks, first, track, runs} = at, i = tracks.indexOf(track), best = track && record(track), n = track && model.state.runs.filter(r => on_it(r, track.id)).length;
  const step = (to, sign, key, says) => button(icon(sign, "small"), to ? ` data-track="${esc(to.id)}" aria-label="${says}: ${esc(to.short)}" title="${esc(to.short)}"` : ` disabled aria-label="${says}"`, {look: "small keyed", sign: key});
  const says = !track ? `<b>${tracks.length}</b> tracks, by season` : [track.gates ? `<b>${track.gates}</b> gates` : "", best ? `best human <b>${s(best.s)}</b>` : "", `flown by <b>${count(n)}</b> pilot${n === 1 ? "" : "s"}`].filter(Boolean).join(", ");
  const ways = `<div class="seg" role="group" aria-label="One track or all">${[[first?.id, "One track", !!track], [ALL, "All tracks", !track]].map(([id, name, here]) => `<button data-track="${esc(here && track ? track.id : id)}" aria-pressed="${here}">${name}</button>`).join("")}</div>`;
  const box = `<button class="choice first" data-open="tracks" aria-haspopup="dialog"><span>Track</span><b class="big cut">${esc(track ? track.short : `All ${tracks.length} tracks`)}</b><kbd>T</kbd></button>`;
  return panel("track-of", "Track", "pink", `${track ? step(tracks[i - 1], "back", "[", "The track before") + step(tracks[i + 1], "next", "]", "The next track") : ""}${ways}`, `<div class="in">${track?.pipes ? poster(track) : track ? "" : `<div class="few">${seasons.slice(0, 6).map(([, , [t]]) => t.pipes ? drawing(t.title) : "").join("")}</div>`}<div class="grow">${box}<p class="q cut">${says}</p></div></div>`);
}
// What the dialog of track-picker.js is told here: of each track how many of the compared ones flew it,
// and of the marked one what is known of it.
export function picking(model) {
  const {runs, tracks, track, flew} = chosen(model);
  const about = it => {
    const best = record(it), all = model.state.runs.filter(r => on_it(r, it.id)).length;
    return `<p class="q">${it.maker === OWN ? "Mine" : it.season ? `RaceGOW, season ${it.season}` : ""}</p><h3 class="big">${esc(it.number ? `Track ${it.number}` : it.short || it.title)}</h3>${best ? `<div class="time"><span>${esc(best.who)}</span><b class="big">${fix(best.s, 2)}</b>${bar(1, "lilac")}</div>` : ""}`
      + `<div class="rows">${[["Compared", `${flew(it)} of ${runs.length} flew it`], ["Pilots tested on it", count(all)], ["Gates", it.gates], ["Pipes", it.pipes?.length]].filter(([, v]) => v).map(([name, v]) => `<div class="kv"><span>${name}</span><b>${v}</b></div>`).join("")}</div>`;
  };
  return {all: tracks, chosen: track?.id || "", told: {about, note: t => { const some = flew(t); return some ? `${some} of ${runs.length} flew it` : "none flew it"; }, figure: t => { const best = record(t); return best ? fix(best.s, 2) : ""; }}};
}
// On how many of the tracks that others of them flew too each of them flew cleanest: their means are of
// different tracks, so that they say little of which is better.
function firsts(runs) {
  const shared = [...new Set(runs.flatMap(r => r.tests.map(t => t.circuit)))].map(id => runs.map(r => on_it(r, id)?.share)).filter(shares => shares.filter(real).length > 1);
  return {of: shared.length, on: runs.map((_, i) => shared.filter(shares => shares[i] === Math.max(...shares.filter(real))).length)};
}
// Which of them does best there, or on most tracks. A press opens its training.
function best_of({runs, track}) {
  const {of, on} = track ? {} : firsts(runs), share = r => track ? on_it(r, track.id)?.share : of ? on[runs.indexOf(r)] + (clean(r) || 0) / 2 : clean(r), some = runs.filter(r => track ? real(share(r)) : r.tests.length).sort((a, b) => share(b) - share(a));
  if (!some.length) return `<section class="best-of grey"><p><span>Best here</span></p><b class="big">None</b><p><span>${runs.length ? track ? "None of these flew it" : "None of these is tested" : "Nothing is compared"}</span></p></section>`;
  const [run] = some, t = track && on_it(run, track.id), human = track && record(track);
  return `<button class="best-of green" data-watch="${esc(run.key)}" title="Open ${esc(run.name)}"><p><span>${track ? "Best here" : of ? "Best on most tracks" : "Cleanest over its tracks"}</span><b>${t ? s(t.run_s) : ""}</b></p>${title(run.name)}<p><b>${tenth(track ? share(run) : clean(run))} % clean</b><span>${human ? `human ${s(human.s)}` : t ? "" : of ? `best on ${on[runs.indexOf(run)]} of ${of}` : `${run.tests.length} track${run.tests.length === 1 ? "" : "s"}`}</span></p></button>`;
}

// ---- The pilots at the left.

const LEARNED = [["mine", "Starters", OWN], ["others", "Made-up tracks", "made-up"]];
const ORDERS = [["", "Cleanest first"], ["fast", "Fastest first"], ["new", "Newest first"], ["name", "By name"]];
const KINDS = ["Racing", "Slow"];
// How a pilot stands in the list: on the track, or over all its own.
function stood(run, track) {
  const t = track && on_it(run, track.id), share = track ? t?.share : clean(run);
  if (real(share)) return {share, value: `<b class="sureness ${sure(share)}">${tenth(share)}</b>`, says: t ? s(t.run_s) : `${run.tests.length} track${run.tests.length === 1 ? "" : "s"}`};
  return {share: null, value: run.alive ? `<b class="sureness lime">${percent(run.share)}</b>` : "", says: run.state === "testing" ? "being tested" : run.alive ? "learning" : track && run.tests.length ? "not flown" : "not tested"};
}
// How long three laps took against the best human, over all its tracks or on one: less is faster.
function pace(run, track) {
  const some = run.tests.filter(t => (!track || t.circuit === track.id) && real(t.run_s) && t.records.length);
  return some.length ? some.reduce((sum, t) => sum + t.run_s / t.records[0].s, 0) / some.length : Infinity;
}
const ORDERED = {
  "": track => (a, b) => (stood(b, track).share ?? -1) - (stood(a, track).share ?? -1),
  fast: track => (a, b) => pace(a, track) - pace(b, track) || 0, new: () => (a, b) => b.heard_at - a.heard_at,
  name: () => (a, b) => a.key.localeCompare(b.key, "en", {numeric: true}),
};
// A name with what was looked for in it marked.
function lit(name, find) {
  const at = find ? name.toLowerCase().indexOf(find.toLowerCase()) : -1;
  return at < 0 ? title(name) : `<b class="big cut">${esc(name.slice(0, at))}<mark>${esc(name.slice(at, at + find.length))}</mark>${esc(name.slice(at + find.length))}</b>`;
}
function pilots(model, {runs, track, lift}) {
  const {picks, state} = model, {seek = "", kind = "", learned = "", order = ""} = picks;
  const all = state.runs.filter(r => r.kind === "pilot" && (r.tests.length || r.alive));
  const sought = all.filter(r => (!seek || like([r.key, r.group, r.machine || "", r.learned.says], seek)) && (!learned || r.learned.kinds.includes(learned))), of = word => word ? sought.filter(r => r.group === word) : sought;
  const found = of(kind).sort((ORDERED[order] || ORDERED[""])(track)), full = runs.length >= MOST_COMPARED;
  const row = run => {
    const i = runs.findIndex(r => r.key === run.key), in_it = i >= 0, {value, says} = stood(run, track), told = [standard(run, state) && "Standard", run.learned.says || run.group].filter(Boolean).join(", ");
    return `<div class="one-of${in_it ? " in" : ""}${run.key === lift?.key ? " on" : ""}" data-one="${esc(run.key)}"><button class="whole" ${in_it ? "data-lift" : "data-add"}="${esc(run.key)}"${in_it ? ` aria-pressed="${run.key === lift?.key}"` : full ? " disabled" : ""} title="${esc(in_it ? `${run.key} stands out` : full ? `${MOST_COMPARED} at most` : `Compare ${run.key}`)}">${in_it ? no(i) : `<i class="tick"></i>`}<span class="who">${lit(run.name, seek)}<span class="cut s q" title="${esc(told)}">${esc(told)}</span></span><span class="how">${value}<span class="s q">${says}</span></span></button>${in_it ? `<button class="off" data-drop="${esc(run.key)}" aria-label="Take ${esc(run.name)} away" title="Take it away">${icon("shut", "small")}</button>` : ""}</div>`;
  };
  const rest = found.filter(r => !runs.some(o => o.key === r.key)), looks = !!seek;
  const between = (says, more) => `<div class="group"><span>${says}</span><span>${more}</span></div>`;
  const rows = looks ? between(`${count(found.length)} found`, full ? `${MOST_COMPARED} at most` : keys([["Enter", "compare"]])) + found.map(row).join("") : runs.map(row).join("") + between(`${count(rest.length)} more`, full ? `${MOST_COMPARED} at most` : keys([["Enter", "compare"]])) + rest.map(row).join("");
  const kinds = [["", `All ${count(sought.length)}`], ...KINDS.filter(word => all.some(r => r.group === word)).map(word => [word, `${word} ${count(of(word).length)}`])];
  const seasons = [...new Set(all.flatMap(r => r.learned.kinds))].filter(id => +id).sort((a, b) => b - a).map(id => [id, season(id, true)]), learns = [["", "Any tracks"], ...seasons, ...LEARNED.filter(([, , word]) => all.some(r => r.learned.kinds.includes(word))).map(([, name, word]) => [word, name])];
  const picker = (id, name, some, now, set = false) => `<div class="picker${set ? " set" : ""}"><label for="pick-${id}">${name}</label><select id="pick-${id}" data-pick="${id}">${some.map(([key, says]) => `<option value="${key}"${key === now ? " selected" : ""}>${says}</option>`).join("")}</select></div>`;
  return panel("list choosing", "Pilots", "lilac", `${runs.length} of ${MOST_COMPARED} compared`, `<p class="s q">Each training makes one pilot. The drone stays the same.</p><div class="seek-by">${field("find-pilot", "Find a pilot", seek)}${tabs(kinds, kind, "kind", "Which kind")}<div class="pickers">${picker("learned", "Learned", learns, learned, learned !== learns[0][0])}${picker("order", "Order", ORDERS, order)}</div></div>
<div class="scroll" data-keep="choosing">${rows}</div><div class="acts">${lift ? button(`Open ${esc(lift.name)}`, ` data-watch="${esc(lift.key)}"`, {look: "main wide", sign: "enter"}) : ""}${button("Copy link", ` data-copy="link" title="The address of this comparison"${runs.length ? "" : " disabled"}`, {sign: "copy"})}${button("Clear", ` data-clear title="Take all of them away"${runs.length ? "" : " disabled"}`, {look: "danger", sign: "shut"})}</div>`);
}

// ---- How they did, in the middle. Its head has the parts to choose from in place of a name.

const part_of = picks => PARTS.find(([id]) => id === picks.part) || PARTS[0];
const heads = (picks, right) => { const [on, , colour] = part_of(picks); return `<div class="h views ${colour}">${tabs(PARTS, on, "part", "What is shown of them")}<i class="hatch ${colour}"></i><div class="right">${right}</div></div>`; };
const judged = (told, i) => i ? told.judged[i - 1] : null;
export const verdict_of = (told, i) => { const run = told.runs[i], j = judged(told, i); return !run.tests.length ? ["Untested", "grey"] : !told.runs[0].tests.length || !j ? ["No verdict", "grey"] : VERDICTS[j.verdict] || [j.word, "grey"]; };
// A long name is cut before its last letters, by which runs often differ alone.
const ended = name => { const at = name.length > 8 ? name.length - 3 : name.length; return `<span class="cut">${esc(name.slice(0, at))}</span>${esc(name.slice(at))}`; };
const name_of = (run, lift) => `<button class="whole named-of" data-lift="${esc(run.key)}" aria-pressed="${run === lift}" title="${esc(run.name)}">${ended(run.name)}</button>`;
const line = (run, i, lift, cells) => `<div class="tr${run === lift ? " on" : ""} ${COLOURS[i]}">${no(i)}${name_of(run, lift)}${cells}</div>`;
// Those that were tested in other conditions than the first can't be held against it, which is said in one
// line. A press on one says how they differ.
const unlike = told => {
  const some = told.runs.map((run, i) => ({run, i, why: judged(told, i)?.why})).filter(one => one.why);
  return some.length ? `<div class="unlike"><span class="q">Tested differently than ${no(0)}</span>${some.map(({run, i, why}) => { const {marks} = behind(`unlike-${i}`, []); return `<span class="cut"${marks}>${no(i)}<b class="cut">${esc(run.name)}</b><div id="unlike-${i}-more" hidden>${why.map(t => `<p><strong>${esc(t.title)}</strong>${esc(t.says)}</p>`).join("")}</div></span>`; }).join("")}</div>` : "";
};
const foot = (left, right) => `<div class="foot s"><span class="cut">${left}</span><span class="nobr">${right}</span></div>`;
const top_of = (values, least = false) => { const some = values.filter(real); return some.length > 1 ? Math[least ? "min" : "max"](...some) : null; };

function on_one(told, picks, {runs, track, lift}) {
  const tests = runs.map(r => on_it(r, track.id)), human = record(track), first = tests[0], some = tests.find(Boolean);
  const best = {share: top_of(tests.map(t => t?.share)), run_s: top_of(tests.map(t => t?.run_s), true), best_lap_s: top_of(tests.map(t => t?.best_lap_s), true)};
  const top = (t, key) => t[key] === best[key] ? " top" : "";
  const against = (t, i) => {
    if (!i) return `<span class="q">the first</span>`;
    const j = judged(told, i), its = j?.tracks.find(x => x.circuit === track.id);
    return !its || !first ? `<span class="q">${j?.why ? "other test" : "–"}</span>` : `<b class="${its.finish > 0 ? "good" : its.finish < 0 ? "bad" : "q"}" title="${esc(its.says)}">${signed(100 * its.more, 1)}</b>`;
  };
  const rows = runs.map((run, i) => {
    const t = tests[i], by = t && human && real(t.run_s) ? t.run_s - human.s : null;
    return line(run, i, lift, !t ? `<p class="none q cut">${run.tests.length ? `Has not flown this track.${run.learned.says ? ` It learned ${esc(run.learned.says)}.` : ""}` : run.alive ? run.state === "testing" ? `Being tested${run.left ? `, ${esc(run.left)} left` : ""}` : `Still learning, ${percent(run.share)}${run.left ? `, tested in ${esc(run.left)}` : ""}` : "Not tested"}</p>`
      : `<div class="c-bar" title="${count(t.finished)} of ${count(t.drones)} flew clean">${bar(t.share, COLOURS[i])}</div><b class="big${top(t, "share")}">${tenth(t.share)}</b><span class="${top(t, "run_s")}">${s(t.run_s)}</span><span class="c-human ${by < 0 ? "good" : by > 0 ? "bad" : "q"}">${by == null ? "–" : `${fix(Math.abs(by), 2)} s ${by < 0 ? "faster" : "slower"}`}</span><span class="c-lap${top(t, "best_lap_s")}">${s(t.best_lap_s)}</span><span class="c-first">${against(t, i)}</span>`);
  }).join("");
  return `<section class="p part-of">${heads(picks, some ? `<span class="cut">${some.laps ? `${some.laps} laps without a crash, ` : ""}${count(some.drones)} tries each</span>` : "")}<div class="scroll table at-one" data-keep="scores"><div class="tr hd"><span></span><span>Pilot</span><span class="c-bar">Flew clean</span><span>%</span><span>Three laps</span><span class="c-human">Against human</span><span class="c-lap">Best lap</span><span class="c-first cut" title="${esc(`Against ${runs[0].name}`)}">Against ${no(0)}</span></div>${rows}</div>${unlike(told)}${foot("The best in bold", human ? `Best human: ${esc(human.who.replace(/^.*\((.*)\)$/, "$1"))}, ${s(human.s)}` : "")}</section>`;
}
function on_all(told, picks, {runs, seasons, flew, lift}) {
  const [id, , tracks] = seasons.find(([one]) => one === picks.season) || seasons.find(([, , some]) => some.some(flew)) || seasons[0] || ["", "", []];
  const head = tracks.map(t => `<button data-track="${esc(t.id)}" title="${esc(t.title)} alone"><b class="cut">${esc(t.number ? `Track ${t.number}` : t.short)}</b><span>${record(t) ? s(record(t).s) : "–"}</span></button>`).join("");
  const most = tracks.map(t => top_of(runs.map(r => on_it(r, t.id)?.share)));
  const rows = runs.map((run, i) => line(run, i, lift, `${i ? flag(verdict_of(told, i)[1], verdict_of(told, i)[0], ` title="${esc(told.rule)}"`) : `<span class="q s">the first</span>`}${tracks.map((t, k) => { const x = on_it(run, t.id); return x ? `<span class="test ${sure(x.share)}${x.share === most[k] ? " top" : ""}" title="${count(x.finished)} of ${count(x.drones)} flew clean"><b class="big">${tenth(x.share)}</b><span>${fix(x.run_s, 2)}</span></span>` : `<span class="q">–</span>`; }).join("")}`)).join("");
  return `<section class="p part-of">${heads(picks, tabs(seasons.map(([one, , some]) => [one, `${season(one)} ${some.length}`]), id, "season", "Season"))}<div class="scroll table sides" data-keep="scores" style="--tracks:${tracks.length}"><div class="tr hd"><span></span><span>Pilot</span><span>Against ${no(0)}</span>${head}</div>${rows}</div>${unlike(told)}${foot("% that flew clean, and three laps in seconds. Under each track, the best human", "press a track for it alone")}</section>`;
}

// What the chart shows of them, over their updates or over the hours they trained. One that was pressed
// lies on top, beside the first, and the others are grey.
function charted(model) {
  const {runs} = model.compare, {picks} = model, lift = runs.find(r => r.key === picks.lift);
  const says = runs.find(r => r.measures.some(m => m.key === picks.measure)) || runs.find(r => r.measures.length), m = says?.measures.find(x => x.key === picks.measure) || says?.measures[0];
  const across = picks.across === "hours" ? "hours" : "update";
  const lines = !m ? [] : runs.map((run, i) => { const faint = lift && run !== lift && i; return {xs: run.series[across] || [], ys: run.series[m.key] || [], colour: faint ? "var(--edge)" : INKS[i], width: faint ? 1.4 : run === lift ? 4 : 2.6, name: run.name, tag: no(i), says: v => shown(v, m.digits), run}; });
  if (lift) lines.sort((a, b) => (b.run === lift) - (a.run === lift));
  const xMax = Math.max(...lines.map(l => l.xs[l.xs.length - 1] || 0), across === "update" ? Math.max(...runs.filter(r => r.alive).map(r => r.of || 0), 0) : 0) || 1;
  return {says, m, across, lines, xMax};
}
// Its curves for reading.js.
export function plots(model) {
  if (!model.compare?.runs.length || part_of(model.picks)[0] !== "learning") return {};
  const {m, across, lines, xMax} = charted(model);
  return m ? {curves: plotted(lines, xMax, m, across === "update" ? {} : {says: hours => `After ${fix(hours, 2)} hours`})} : {};
}
function learning(model) {
  const {says, m, across, lines, xMax} = charted(model);
  if (!m) return `<section class="p stage curve part-of">${heads(model.picks, "")}<div class="empty">${icon("training")}<b>None of them has printed any numbers</b></div></section>`;
  return `<section class="p stage curve part-of">${heads(model.picks, measured(says.measures, m.key) + tabs(ACROSS, across, "across", "What runs along the bottom"))}<p class="s q">${esc(m.says)}</p><div class="fit" data-fit="curves" data-read="curves">${chart({...sized(model.sizes, "curves", 1000, 300), lines, xMax, xName: across === "update" ? "updates" : "hours", equals: true, whole: m.whole})}</div></section>`;
}

// Their numbers side by side. The best of a row stands out, where they differ in it.
function numbers(told, picks, {runs, lift}) {
  const printed = [...new Map(runs.flatMap(r => r.measures).filter(m => !m.inner).map(m => [m.key, m])).values()];
  const rows = [{name: "Flew clean, %", of: clean, says: tenth, better: "higher"}, ...printed.map(m => ({name: m.unit === "a second" ? `${m.name} a second` : m.name, more: m.says, of: r => r.now[m.key], says: v => shown(v, m.digits), better: m.better})), {name: "Hours trained", of: r => r.hours, says: v => fix(v, 1)}];
  const row = ({name, more = "", of, says, better}) => {
    const values = runs.map(of), lit = values.filter(real).map(says), best = better && new Set(lit).size > 1 ? top_of(values, better === "lower") : null;
    return `<div class="tr"${more ? ` title="${esc(more)}"` : ""}><span class="q cut">${esc(name)}</span>${values.map(v => `<b class="${best != null && v === best ? "good" : ""}">${real(v) ? says(v) : "–"}</b>`).join("")}</div>`;
  };
  const texts = [["Flown", r => esc(r.flown || "–")], ["When", r => esc(r.alive ? `${percent(r.share)} done` : brief(r.heard))], [`Against ${no(0)}`, (r, i) => i ? flag(verdict_of(told, i)[1], verdict_of(told, i)[0]) : `<span class="q">the first</span>`]];
  return `<section class="p part-of">${heads(picks, `<span class="cut">${runs.some(r => r.alive) ? "so far" : "at the last update"}</span>`)}<div class="scroll table figures" data-keep="scores" style="--runs:${runs.length}"><div class="tr hd"><span></span>${runs.map((r, i) => `<button data-lift="${esc(r.key)}" aria-pressed="${r === lift}" title="${esc(r.name)}">${no(i)}<b class="cut">${esc(r.name)}</b></button>`).join("")}</div>${rows.map(row).join("")}${texts.map(([name, says]) => `<div class="tr"${/^Against/.test(name) ? ` title="${esc(told.rule)}"` : ""}><span class="q cut">${name}</span>${runs.map((r, i) => `<span class="s">${says(r, i)}</span>`).join("")}</div>`).join("")}</div></section>`;
}

// ---- What their trainings were told differently: a line for each setting, and in it every value once.

const NAMED = {Tracks: "Learned on"};
function differs(told, {runs, lift}) {
  const lines = told.differs.map(({name, values}) => {
    const by = Map.groupBy(runs.map((_, i) => i), i => values[i]);
    return `<div class="differing"><span class="q">${esc(NAMED[name] || name)}</span><div>${[...by].map(([value, who]) => `<p class="${lift && !who.includes(0) && !who.includes(runs.indexOf(lift)) ? "faint" : ""}">${who.map(no).join("")}<b>${esc(value)}</b></p>`).join("")}</div></div>`;
  }).join("");
  return panel("what-differs", "What differs", "orange", told.differs.length ? `${count(told.differs.length)} setting${told.differs.length === 1 ? "" : "s"}, all else is the same` : "", `<div class="in scroll" data-keep="differs">${lines || `<p class="q">${runs.length < 2 ? "Press a second pilot" : "Nothing in what they saved"}</p>`}</div>`);
}

export function compare(model) {
  const told = model.compare, at = chosen(model), {picks} = model, [part] = part_of(picks);
  const page = (look, body) => `<div class="page compare${look}${told.runs.length > 6 ? " full" : ""}" id="compare"><div class="side">${pilots(model, at)}</div><div class="mid">${at.tracks.length ? `<div class="over-all">${track_of(model, at)}${best_of(at)}</div>` : ""}${body}</div></div>`;
  if (!told.runs.length) return page(" none", `<section class="p opens fills"><h1 class="big">Nothing to compare yet</h1><p>${model.state.runs.length ? "Press a pilot at the left. Up to eight stand beside each other." : "A training makes a pilot, and there is none yet."}</p></section>`);
  const middle = part === "learning" ? learning(model) : part === "numbers" ? numbers(told, picks, at) : at.track ? on_one(told, picks, at) : on_all(told, picks, at);
  return page(` ${part}`, middle + differs(told, at));
}
