// The Now screen: one training, watched. What state it is in and why, how far it is, its curve
// beside those of its sister runs, its numbers of this moment, and whether it is healthy.

import {INK, GRN_TEXT, MAG, GREY, esc, fix, count, real, shown, box, dot, flag, kv, pick, reasons, trend, sized, chart, spark, play} from "./draw.js";
import {behind, details, lately} from "./details.js";
import {big, little} from "./reading.js";

export function banner(run) {
  const long = run.banner.length > 11 ? " m" : "";
  return `<div class="ban ${run.look}"><div><div class="st${long}">${esc(run.banner)}</div><div class="tag">${esc(run.tag)}</div></div>${run.why ? `<div class="d">${esc(run.why)}</div>` : ""}</div>`;
}

export const percent = share => real(share) ? Math.floor(100 * share + 1e-9) + " %" : "–";

function progress(run) {
  const left = (run.progress.find(r => r.name === "Time left") || {}).value;
  const stands = left ? left + " left" : run.alive ? "" : run.state === "finished" ? "done" : "not running";
  const marks = run.marks.map(m => `<s style="left:${m.share * 100}%" title="${esc(m.says)}"></s>`).join("");
  return `<div class="p far"><div class="h">How far it is</div>
<div class="much"><div class="big">${percent(run.share)}</div><div class="mid">${esc(stands)}</div></div>
<div class="bar"><i style="width:${(run.share ?? 0) * 100}%"></i>${marks}</div>${kv(run.progress.filter(r => r.name !== "Time left"))}</div>`;
}

function about(run) {
  return `<div class="p what"><div class="h">What this run is<span>${esc(run.name)}</span></div>
<div class="scroll" data-keep="facts">${kv(run.facts)}</div></div>`;
}

// The names of what can be drawn, as buttons. The one chosen is a block of ink.
export function switcher(measures, chosen, what = "measure") {
  return `<div class="seg">${measures.map(m => `<button class="${m.key === chosen ? "on" : ""}" data-${what}="${esc(m.key)}">${esc(m.name)}</button>`).join("")}</div>`;
}
// The number of a training that a chart shows, as the drop-down that the chart's heading is. Those
// of the learning itself, which only a training that keeps a journal has, are a group of their own.
export function measured(measures, chosen) {
  const some = list => list.map(m => `<option value="${esc(m.key)}"${m.key === chosen ? " selected" : ""}>${esc(m.name)}</option>`).join("");
  const flying = measures.filter(m => !m.inner), inner = measures.filter(m => m.inner);
  const options = inner.length ? `<optgroup label="Flying">${some(flying)}</optgroup><optgroup label="Learning">${some(inner)}</optgroup>` : some(flying);
  return `<select id="measure" aria-label="What the chart shows">${options}</select>`;
}
export const better = m => [m.unit, m.better ? m.better + " is better" : ""].filter(Boolean).join(", ");

// What the chart shows: a number of the watched run and, behind it, of its sister runs.
function charted(run, picks) {
  const m = run.measures.find(x => x.key === picks.measure) || run.measures[0];
  const lines = m ? [run, ...run.beside].map((r, i) => ({xs: r.series.update, ys: r.series[m.key] || [], colour: i ? GREY : INK, width: i ? 2 : 3, name: r.name})) : [];
  return {m, lines, xMax: Math.max(run.of || 0, ...lines.map(l => l.xs[l.xs.length - 1] || 0), 1)};
}

function curve(run, picks, sizes) {
  const {m, lines, xMax} = charted(run, picks);
  if (!m) return `<div class="p curve"><div class="h">Its curve</div><div class="note">No numbers yet.</div></div>`;
  const marks = run.of ? run.marks.map(k => ({x: k.share * run.of, says: k.says})) : [];
  // Under the curve stands each line's run, and what a sister run tries. Its name stays whole:
  // where there is too little room, what it tries gives way, and a pointer on it is told the rest.
  const others = run.beside.map(o => {
    const tries = o.tries.length ? ": " + esc(o.tries.join(", ")) : "";
    return `<div title="${esc(o.name)}${tries}"><i></i><b>${esc(o.name)}</b><span class="cut">${tries}</span></div>`;
  }).join("");
  return `<div class="p curve"><div class="h" title="${esc(m.says)}">${measured(run.measures, m.key)}<span>${esc(better(m))}</span></div>
<div class="fit" data-fit="curve" data-read="curve">${chart({...sized(sizes, "curve", 786, 348), lines, xMax, marks, whole: m.whole})}</div>
<div class="legend scroll" data-keep="legend"><div><i class="own"></i><b>${esc(run.name)}</b></div>${others}</div></div>`;
}

// The small curves under the numbers: which there are, and the colour of each.
const SPARKS = {pilot: {gates: INK, crashes: MAG, spread: GRN_TEXT}, detector: {loss: INK, speed: GRN_TEXT}};
const sparks = run => Object.entries(SPARKS[run.kind] || SPARKS.detector).flatMap(([key, colour]) => { const m = run.measures.find(x => x.key === key); return m ? [{m, colour}] : []; });

// The curves of this screen for reading.js, by what their boxes are marked with.
export function plots(model) {
  const run = model.run;
  if (!run) return {};
  const {m, lines, xMax} = charted(run, model.picks);
  const curves = m ? {curve: big(lines, xMax, m)} : {};
  if (!run.result || run.checks.length) for (const one of sparks(run)) curves[one.m.key] = little(run, one.m, one.colour, "sparks");
  return curves;
}

const GOING = {up: "rising", down: "falling", level: "level"};
function numbers(run) {
  const live = run.alive && !["stalled", "testing", "out of touch"].includes(run.state);  // in its tests it prints no more of them
  const wanted = ["reward", "gates", "crashes", "loss", "speed"], cells = wanted.map(k => run.cells.find(c => c.key === k)).filter(Boolean).slice(0, 4);
  const blocks = cells.map((c, i) => {
    const {says, rows} = lately(run, c.key), told = behind(`now-${c.key}`, rows, says);
    return `<div class="cell${i ? "" : " y"}"${told.marks}><div class="k">${esc(c.name)}${c.unit ? ", " + esc(c.unit) : ""}</div><div class="big">${esc(c.value)}</div><div class="going">${trend(c.trend, i ? c.good : null)}${GOING[c.trend]}</div>${told.more}</div>`;
  }).join("");
  const marks = run.marks.map(m => m.share), share = run.share ?? 1;
  const curves = sparks(run).map(({m, colour}) => `<div class="sp"><div><b>${esc(m.name)}</b><div class="k">${live ? "now" : "at last"} ${shown(run.now[m.key], m.digits)}</div></div><div data-read="${esc(m.key)}">${spark(run.series[m.key] || [], 600, 50, colour, marks, share, m.whole)}</div></div>`).join("");
  return `<div class="p nums"><div class="h">${live ? "Right now" : "Its last numbers"}</div>
<div class="cells">${blocks}</div><div class="sparks">${curves}</div></div>`;
}

// How its pilot did in the tests that ended its training, track by track. Green: faster than
// the best human.
export function tested(run) {
  const tracks = run.result.tracks.map(t => {
    const records = t.records.length ? t.records.map(r => `${esc(r.who)} <b>${fix(r.s, 2)} s</b>, ${t.beats.includes(r.who) ? `beaten by ${fix(r.s - t.run_s, 2)} s` : `${fix(t.run_s - r.s, 2)} s faster`}`).join(" &nbsp;·&nbsp; ") : "";
    const more = details(t);
    const cell = (i, k, v, look = "") => {
      const told = behind(`${t.circuit}-${i}`, more[i]);
      return `<div class="cell${look}"${told.marks}><div class="k">${k}</div><div class="big">${v}</div>${told.more}</div>`;
    };
    const flight = (run.flights || {})[t.circuit], replay = flight && flight.replay.state === "made" ? play({page: flight.replay.page, track: t.full}, "Replay") : "";
    return `<div class="track"><div><b>${esc(t.full)}</b>${t.gates ? `<span class="k">${t.gates} gates a lap</span>` : ""}${replay}</div>
<div class="cells">${cell(0, `Flew ${t.laps} clean laps`, `${count(t.finished)} <small>of ${count(t.drones)}</small>`)}${cell(1, "Middle drone's best 3", `${fix(t.run_s, 2)} <small>s</small>`, t.beats.length ? " g" : "")}${cell(2, "Fastest drone's best 3", `${fix(t.best_run_s, 2)} <small>s</small>`)}${cell(3, "Best lap", `${fix(t.best_lap_s, 2)} <small>s</small>`)}</div>
${records ? `<div class="k">${records}</div>` : ""}</div>`;
  }).join("");
  return `<div class="p tested"><div class="h">How its pilot did<span>green: faster than the best human</span></div><div class="scroll" data-keep="tested">${tracks}</div></div>`;
}

// How many of some runs are in each state, in words: "2 stalled, 41 learning". What is wrong is
// said first.
function tally(runs) {
  const states = new Map();
  for (const r of runs) states.set(r.banner, {look: r.look, n: ((states.get(r.banner) || {}).n || 0) + 1});
  const told = [...states].sort(([, a], [, b]) => (b.look === "r") - (a.look === "r") || b.n - a.n);
  return told.map(([banner, {n}]) => `${n} ${banner.toLowerCase()}`).join(", ");
}

// How many of some runs each machine has, in words: "2 here, 12 on Cluster".
function placed(runs) {
  const places = new Map();
  for (const r of runs) places.set(r.machine || "", (places.get(r.machine || "") || 0) + 1);
  if (places.size === 1 && places.has("")) return runs.length + " on the graphics card";
  return [...places].sort(([a], [b]) => a.localeCompare(b, "en")).map(([machine, n]) => `${n} ${machine ? "on " + esc(machine) : "here"}`).join(", ");
}

// More trainings at once than this have one line each, and only the first few of them are shown
// where the page has one column: all of them are on the Runs screen.
const FEW = 3;
function training(state, run) {
  const alive = state.runs.filter(r => r.alive), many = alive.length > FEW, waits = state.runs.filter(r => r.waits).length;
  const asks = (show, says) => `<button class="mk" data-tab="runs" data-show="${show}">${says}</button>`;
  const queue = waits ? asks("waiting", `${waits} wait${waits === 1 ? "s" : ""} in a queue`) : "";
  if (!alive.length) return `<div class="p training"><div class="h">Training now<span>nothing</span></div>${state.card_in_use ? `<div class="note">Something else is using the graphics card.</div>` : ""}${queue}</div>`;
  const wrong = r => r.look === "r" ? 0 : 1;  // one that is in trouble stands first
  const line = r => pick(r, r.key === run.key, "watch", r.name, percent(r.share), "", many ? `<div class="left">${esc(r.left || r.banner)}</div>` : "");
  const rows = [...alive].sort((a, b) => wrong(a) - wrong(b)).map(line).join("");
  const every = many ? asks("running", `All ${alive.length} in a table`) : "";
  return `<div class="p training${many ? " many" : ""}"><div class="h">Training now<span>${many ? tally(alive) : placed(alive)}</span></div><div class="scroll" data-keep="training">${rows}</div>${every || queue ? `<div class="asks">${every}${queue}</div>` : ""}</div>`;
}

function healthy(run) {
  const bad = run.checks.filter(c => !c.ok).length;
  const checks = run.checks.map(c => `<div class="chk${c.ok ? "" : " ill"}">${box(c.ok)}<b>${esc(c.name)}</b><div>${esc(c.says)}</div></div>`).join("");
  return `<div class="p healthy"><div class="h">Is it healthy?<span>${bad ? bad + " to look at" : "all well"}</span></div>${checks}</div>`;
}

// How a finished run did against what it went on from and against its sister runs.
export function against(run) {
  const rows = run.result.against.map(a => {
    const j = a.judged;
    return `<div class="judged"><div class="than">${flag(j ? j.look : "n", j ? j.word : "Not comparable")}<div>${esc(j ? j.than : "with")} <b class="nm">${esc(a.name)}</b>, ${esc(a.what)}</div></div>${j ? reasons(j) : `<div class="k">They flew no track in common.</div>`}</div>`;
  }).join("");
  const none = `<div class="note">No tested run to compare it with.</div>`;
  const counted = run.result.counted ? `<div class="counted">${esc(run.result.counted)} The most similar:</div>` : "";
  return `<div class="p healthy"><div class="h">Is it better?</div>${counted}${rows ? `<div class="scroll" data-keep="against">${rows}</div>` : none}</div>`;
}

function waiting(run) {
  const said = run.error.length ? run.error : run.said;
  return `<div class="p healthy"><div class="h">${run.error.length ? "The error it ended with" : "The last it printed"}</div>${said.length ? `<div class="scroll code" data-keep="said">${esc(said.join("\n"))}</div>` : `<div class="note">Its log has nothing but numbers.</div>`}</div>`;
}

function happened(state) {
  const events = state.events.map(e => `<div class="ev"><div class="t">${esc(e.at)}</div>${dot(e.look)}<div class="cut" title="${esc(e.says)}">${esc(e.says)}</div></div>`).join("");
  return `<div class="p happened"><div class="h">What happened</div><div class="scroll" data-keep="events">${events}</div></div>`;
}

// The machine that the watched run is on, and below it the others that trainings are fetched from.
// A site on the internet has nothing to say of its own, which trains nothing.
function machine(state, run) {
  if (state.only_shows && !run.place && !(state.machines || []).length) return "";
  const there = run.place, name = there ? esc(there.name) : state.only_shows ? "Machines" : "This machine";
  return `<div class="p machine"><div class="h">${name}${there ? `<span>${esc(there.heard)}</span>` : ""}</div>${kv(there ? there.rows : state.only_shows ? [] : state.machine)}${kv(state.machines || [])}</div>`;
}

export function now(model) {
  const state = model.state, run = model.run;
  if (!run) return `<div class="main"><div class="p wide"><div class="h">No trainings found</div><div class="note">Nothing in ${esc((state.folders || []).join(" or "))} yet.</div></div></div>`;
  const third = run.checks.length ? healthy(run) : run.result ? against(run) : waiting(run);
  return `<div class="main now" id="now"><div class="col one">${banner(run)}${progress(run)}${about(run)}</div>
<div class="col two">${curve(run, model.picks, model.sizes)}${run.result && !run.checks.length ? tested(run) : numbers(run)}</div>
<div class="col three">${training(state, run)}${third}${happened(state)}${machine(state, run)}</div></div>`;
}
