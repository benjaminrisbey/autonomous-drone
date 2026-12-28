// The Compare screen: up to three runs side by side, each in a colour that it keeps. Whether the later
// ones did better than the first in their tests, by a rule that is written out, their curves on one
// chart, how each did on each track, and the settings they were told differently.

import {CYAN, LILAC, LIME, apart, brief, chart, count, esc, fix, percent, real, shorter, shown, signed, sized, tenth} from "./draw.js";
import {icon} from "./icons.js";
import {measured} from "./now.js";
import {clean} from "./order.js";
import {big, button, chip, flag, panel, plate, slats, stage, tabs, title} from "./plates.js";
import {VERDICTS} from "./pilots.js";
import {plotted} from "./reading.js";

// Not green, orange or red: on these screens those say how something is doing.
export const COLOURS = ["lilac", "lime", "cyan"];
const INKS = [LILAC, LIME, CYAN], ACROSS = [["update", "By update"], ["hours", "By hours"]];
// The end of a name that has too little room, for by that sister runs are told apart.
const tail = (name, most = 16) => name.length > most ? `…${name.slice(2 - most)}` : name;
const word_of = (told, i) => { const run = told.runs[i], j = told.judged[i - 1]; return !run.tests.length ? ["Untested", "grey"] : !told.runs[0].tests.length || !j ? ["No verdict", "grey"] : VERDICTS[j.verdict] || [j.word, "grey"]; };

function slots(model) {
  const told = model.compare, all = model.state.runs;
  const options = (run, says) => `${says ? `<option value="">${says}</option>` : ""}${all.map(r => `<option value="${esc(r.key)}"${run && r.key === run.key ? " selected" : ""}>${esc([r.key, r.tests.length ? `${percent(clean(r))} clean` : r.banner].join(", "))}</option>`).join("")}`;
  const slot = (run, i) => {
    const [word] = i ? word_of(told, i) : [""], about = [model.state.race?.made_by === run.name ? "Standard" : run.group, brief(run.heard)].filter(Boolean).join(", ");
    // The drop-down lies unseen over the whole plate, for its own text would be cut where a name is long.
    return `<div class="slot ${COLOURS[i]}"><label><span class="line">${title(run.name)}</span><span class="between"><span class="cut" title="${esc(apart(run))}">${esc(about)}</span>${i ? flag("ink", word) : `<span class="s">the first</span>`}</span><span class="between"><b>${run.tests.length ? `${tenth(clean(run))} % clean` : run.alive ? `${percent(run.share)} done` : "not tested"}</b><span>${real(run.hours) ? `${fix(run.hours, 1)} h` : ""}</span></span><select data-slot="${i}" aria-label="${["First", "Second", "Third"][i]} run">${options(run)}</select></label><button class="off" data-drop="${i}" aria-label="Take ${esc(run.name)} away">${icon("shut", "small")}</button></div>`;
  };
  return told.runs.map(slot).join("") + (told.runs.length < 3 ? `<div class="slot add"><label>${icon("plus", "small")}<b>Add a run</b><select data-slot="${told.runs.length}" aria-label="Add a run">${options(null, "Add a run")}</select></label></div>` : "");
}
// How each differs from the first, track by track.
function differs(told) {
  const [first, ...others] = told.runs;
  if (!others.length) return "";
  if (!first.tests.length) return `<p class="q s">${esc(first.name)} is not tested yet</p>`;
  return `<div class="between s"><b class="nobr">Is it better?</b><span class="q cut" title="${esc(first.name)}">against ${esc(tail(first.name))}</span></div>${others.map((run, i) => {
    const j = told.judged[i];
    if (!run.tests.length) return `<p class="q s">${esc(run.name)} is not tested yet</p>`;
    if (!j) return `<p class="q s">${esc(run.name)} flew no track in common</p>`;
    if (j.why) return `<p class="s"><b>${esc(run.name)}</b> was tested differently</p>${j.why.map(t => `<p class="q s">${esc(t.title)}: ${esc(t.says)}</p>`).join("")}`;
    return `<div class="by hd s"><b>${chip(COLOURS[i + 1])} ${esc(run.name)}</b><span>in 100</span><span>three laps</span></div>${j.tracks.map(t => `<div class="by" title="${esc(t.says)}"><span class="cut">${esc(shorter(j.tracks)(t))}</span><b class="${t.finish > 0 ? "good" : t.finish < 0 ? "bad" : "q"}">${signed(100 * t.more, 1)}</b><b class="${t.speed > 0 ? "good" : t.speed < 0 ? "bad" : "q"}">${real(t.faster_s) ? `${signed(-t.faster_s, 2)} s` : "–"}</b></div>`).join("")}`;
  }).join("")}`;
}

// What the chart shows of the runs, over their updates or over the hours they trained.
function charted(model) {
  const told = model.compare, first = told.runs[0];
  const m = first.measures.find(x => x.key === model.picks.measure) || first.measures[0];
  const across = model.picks.across === "hours" ? "hours" : "update";
  const lines = !m ? [] : told.runs.map((run, i) => ({xs: run.series[across] || [], ys: run.series[m.key] || [], colour: INKS[i], width: 2.8, name: run.name}));
  const xMax = Math.max(...lines.map(l => l.xs[l.xs.length - 1] || 0), across === "update" ? first.of || 0 : 0) || 1;
  return {told, first, m, across, lines, xMax};
}
// Its curves for reading.js.
export function plots(model) {
  if (!model.compare?.runs.length) return {};
  const {m, across, lines, xMax} = charted(model);
  return m ? {curves: plotted(lines, xMax, m, across === "update" ? {} : {says: hours => `After ${fix(hours, 2)} hours`})} : {};
}
function curves(model) {
  const {first, m, across, lines, xMax} = charted(model);
  if (!m) return stage("curve", "Curves", "cyan", "", "", `<div class="empty">${icon("training")}<b>${esc(first.name)} has printed no numbers</b></div>`);
  return stage("curve", esc(m.name), "cyan", "", measured(first.measures, m.key) + tabs(ACROSS, across, "across", "What runs along the bottom"),
    `<p class="s q">${esc(m.says)}</p><div class="fit" data-fit="curves" data-read="curves">${chart({...sized(model.sizes, "curves", 836, 420), lines, xMax, xName: across === "update" ? "updates" : "hours", equals: true, whole: m.whole})}</div>`);
}

function tests(told) {
  const tracks = [];
  for (const run of told.runs) for (const t of run.tests) if (!tracks.some(x => x.circuit === t.circuit)) tracks.push(t);
  if (!tracks.length) return panel("theirs fills", "Tests", "grey", "", `<div class="empty">${icon("training")}<b>None of them has been tested</b></div>`);
  const low = Math.min(...told.runs.flatMap(r => r.tests.map(t => t.share))), floor = Math.max(0, Math.floor(10 * low - .5) / 10);
  const box = t => {
    const all = told.runs.map(run => run.tests.find(x => x.circuit === t.circuit)), human = t.records[0]?.s;
    return `<section class="dark"><div class="between"><b class="cut" title="${esc(t.title)}">${esc(shorter(tracks)(t))}</b>${real(human) ? `<span class="s good human">human ${fix(human, 2)}</span>` : ""}</div><div class="heaps">${all.map((x, i) => x ? `<div class="${COLOURS[i]}" title="${count(x.finished)} of ${count(x.drones)} flew clean"><b class="big">${tenth(x.share)}</b>${slats((x.share - floor) / (1 - floor), COLOURS[i])}<b class="${x.beats.length ? "good" : ""}">${fix(x.run_s, 2)}</b></div>` : `<div class="nothing"><b class="big">–</b><i></i><b class="s">not tested</b></div>`).join("")}</div></section>`;
  };
  return panel("theirs fills", "Tests", "green", "", `<div class="keys-of">${told.runs.map((r, i) => `<span class="key">${chip(COLOURS[i])}${esc(r.name)}</span>`).join("")}</div><div class="tracks${tracks.length > 6 ? " many" : ""}">${tracks.map(box).join("")}</div><div class="foot s"><span>bars: flew clean, %${floor ? `, from ${Math.round(100 * floor)}` : ""}</span><span>under them: the middle drone's three laps, s</span></div>`);
}

const PLATE = 24;  // letters of two names that have room beside each other on it
const heads = runs => runs.map((r, i) => `<span>${flag(COLOURS[i], tail(r.name, 7), ` title="${esc(r.name)}"`)}</span>`).join("");
// The best of a row stands out, where the runs differ in it.
function at_last(told, all) {
  const {runs} = told, printed = runs[0].measures.filter(m => !m.inner);
  const rows = [...printed.map(m => ({name: m.unit === "a second" ? `${m.name} /s` : m.name, more: m.says, of: r => r.now[m.key], says: v => shown(v, m.digits), better: m.better})), {name: "Flew clean", of: r => clean(r), says: tenth, better: "higher"}, {name: "Hours", of: r => r.hours, says: v => fix(v, 1)}];
  const line = ({name, more = "", of, says, better}) => {
    const values = runs.map(of), known = values.filter(real), best = better && new Set(known.map(says)).size > 1 ? better === "lower" ? Math.min(...known) : Math.max(...known) : null;
    return `<div class="tr"${more ? ` title="${esc(more)}"` : ""}><span class="q cut">${esc(name)}</span>${values.map(v => `<b class="${best != null && v === best ? "good" : ""}">${real(v) ? says(v) : "–"}</b>`).join("")}</div>`;
  };
  return panel("at-last", runs.some(r => r.alive) ? "So far" : "At last", "lime", "", `<div class="in" style="--runs:${runs.length}"><div class="tr hd"><span></span>${heads(runs)}</div>${rows.map(line).join("")}<div class="tr"><span class="q">Flown</span>${runs.map(r => `<b class="s">${esc(r.flown || "–")}</b>`).join("")}</div></div>`);
}
const settings = told => panel("what-differs", "What differs", "orange", told.differs.length ? count(told.differs.length) : "", `<div class="in">${told.differs.map(d => `<div class="differing"><b>${esc(d.name)}</b><div>${d.values.map((v, i) => `<span class="${COLOURS[i]}">${esc(v)}</span>`).join("")}</div></div>`).join("")}<p class="q">${told.runs.length < 2 ? "Add a second run" : told.differs.length ? "All else is the same" : "Nothing in what they saved"}</p></div>`);

// Which of them is the best, in a few words. A later one that is better than the first and flew cleaner
// than the other.
function outcome(told) {
  const [first, ...others] = told.runs;
  if (!others.length) return {word: "One run", colour: "lilac", name: first.name, value: "", says: "Add another to hold against it", title: "", more: "", run: first};
  const better = others.map((run, i) => ({run, j: told.judged[i]})).filter(({j}) => j?.verdict === "better").sort((a, b) => clean(b.run) - clean(a.run))[0], learns = others.find(r => r.alive);
  if (!better && learns) return {word: learns.banner, colour: "lime", name: learns.name, value: percent(learns.share), says: learns.left ? `Its tests begin in ${learns.left}` : learns.line, title: `${learns.name} still learns`, more: "So there is no verdict yet", run: learns};
  const {run, j} = better || {run: others[0], j: told.judged[0]}, [word, colour] = word_of(told, told.runs.indexOf(run));
  const more = j?.tracks.length ? j.tracks.reduce((sum, t) => sum + t.more, 0) / j.tracks.length : null, faster = j?.tracks.some(t => t.speed > 0), slower = j?.tracks.some(t => t.speed < 0), t = first.tests[0];
  const says = more == null ? "They can't be held against each other" : `${fix(Math.abs(100 * more), 1)} in 100 ${more >= 0 ? "more" : "fewer"} fly clean, and it is ${faster && slower ? "faster on some tracks" : faster ? "faster" : slower ? "slower" : "as fast"}`;
  return {word, colour, name: run.name, value: run.name.length + first.name.length > PLATE ? "" : `against ${first.name}`, says: t ? `${first.tests.length} track${first.tests.length === 1 ? "" : "s"}, ${count(t.drones)} drones each` : first.line, title: `${run.name} is ${{better: "better", worse: "worse", mixed: "mixed", same: "the same"}[j?.verdict] || "not comparable"}`, more: says, run};
}

export function compare(model) {
  const told = model.compare;
  if (!told.runs.length) return `<div class="page compare" id="compare"><div class="side">${plate({word: "None", colour: "violet", name: "to compare", value: "0", says: "Tick runs on Runs or Pilots"})}<section class="p list to-compare">${slots(model)}</section></div><section class="p opens fills wide"><h1 class="big">Nothing to compare yet</h1><p>Add a run at the left, or tick up to three on Runs.</p><div class="acts">${button("Runs", ` data-tab="runs"`, {look: "main large", sign: "2"})}</div></section></div>`;
  const it = outcome(told), {length} = told.runs;
  const left = plate(it) + panel("list to-compare", "To compare", "lilac", `${length} of 3`, `<div class="scroll" data-keep="to-compare">${slots(model)}${differs(told)}</div><div class="acts">${button("Copy link", ` data-copy="link"`, {look: "main", sign: "copy"})}${button("Clear", " data-clear", {sign: "shut"})}</div>`);
  const verdict = it.title ? panel("verdict-of", "Verdict", it.colour, `against ${esc(told.runs[0].name)}`, `<div class="in" title="${esc(told.rule)}"><b class="big">${esc(it.title)}</b><p>${esc(it.more)}</p><div class="acts">${button(`Open ${esc(it.run.name)}`, ` data-watch="${esc(it.run.key)}"`, {look: "main wide", sign: "enter"})}</div></div>`) : "";
  return `<div class="page compare" id="compare"><div class="side">${left}</div><div class="mid" data-keep="mid">${curves(model)}${tests(told)}</div><aside class="rail" data-keep="rail">${at_last(told, model.state.runs)}${settings(told)}${verdict}</aside></div>`;
}
