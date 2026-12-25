// The Now screen: one training, watched. What state it is in and why, how far it is, its curve
// beside those of its sister runs, its numbers of this moment, and whether it is healthy.

import {INK, GRN_TEXT, MAG, GREY, esc, fix, count, real, shown, box, dot, flag, kv, pick, reasons, trend, sized, chart, spark, play} from "./draw.js";

export function banner(run) {
  const long = run.banner.length > 11 ? " m" : "";
  return `<div class="ban ${run.look}"><div><div class="st${long}">${esc(run.banner)}</div><div class="tag">${esc(run.tag)}</div></div><div class="d">${esc(run.why)}</div></div>`;
}

export const percent = share => real(share) ? Math.floor(100 * share + 1e-9) + " %" : "–";

function progress(run) {
  const left = (run.progress.find(r => r.name === "Time left") || {}).value;
  const stands = left ? left + " left" : run.alive ? "" : run.state === "finished" ? "done" : "not running";
  const marks = run.marks.map(m => `<s style="left:${m.share * 100}%"></s>`).join("");
  const says = run.marks.length ? "Marks: " + run.marks.map(m => m.says.charAt(0).toLowerCase() + m.says.slice(1)).join("; ") : run.share == null ? "Its files do not say how long it was meant to train" : "";
  return `<div class="p far"><div class="h">How far it is<span>${run.of ? count(run.update) + " of " + count(run.of) + " updates" : count(run.update) + " updates"}</span></div>
<div class="much"><div class="big">${percent(run.share)}</div><div class="mid">${esc(stands)}</div></div>
<div class="bar"><i style="width:${(run.share ?? 0) * 100}%"></i>${marks}</div><div class="k">${esc(says)}</div>${kv(run.progress.filter(r => r.name !== "Time left"))}</div>`;
}

function about(run) {
  const tries = run.tries.length ? run.tries.map(t => flag("y", t)).join("") : `<div class="k">Nothing sets it apart from another run.</div>`;
  return `<div class="p what"><div class="h">What this run is<span>${esc(run.name)}</span></div>
<div class="k">What it tries that its sister runs do not</div><div class="tries">${tries}</div><div class="scroll" data-keep="facts">${kv(run.facts)}</div>
<div class="note foot">This page only reads what the training writes.</div></div>`;
}

// The names of what can be drawn, as buttons. The one chosen is a block of ink.
export function switcher(measures, chosen, what = "measure") {
  return `<div class="seg">${measures.map(m => `<button class="${m.key === chosen ? "on" : ""}" data-${what}="${esc(m.key)}">${esc(m.name)}</button>`).join("")}</div>`;
}
// The numbers of a training as buttons. Those of the learning itself, which only a training that
// keeps a journal has, stand in a second row, and then each row says what it is of.
export function switchers(measures, chosen) {
  const flying = measures.filter(m => !m.inner), inner = measures.filter(m => m.inner);
  if (!inner.length) return `<div class="measures alone">${switcher(flying, chosen)}</div>`;
  return `<div class="measures"><div class="k">Flying</div>${switcher(flying, chosen)}<div class="k">Learning</div>${switcher(inner, chosen)}</div>`;
}
export const better = m => [m.unit, m.better ? m.better + " is better" : ""].filter(Boolean).join(", ");

function curve(run, picks, sizes) {
  const m = run.measures.find(x => x.key === picks.measure) || run.measures[0];
  if (!m) return `<div class="p curve"><div class="h">Its curve</div><div class="note">It has printed no numbers yet. A training prints its first line a minute or two after it starts.</div></div>`;
  const lines = [{xs: run.series.update, ys: run.series[m.key] || [], colour: INK, width: 3, name: run.name}];
  for (const other of run.beside) lines.push({xs: other.series.update, ys: other.series[m.key] || [], colour: GREY, width: 2, name: other.name});
  const xMax = Math.max(run.of || 0, ...lines.map(l => l.xs[l.xs.length - 1] || 0), 1);
  const marks = run.of ? run.marks.map(k => ({x: k.share * run.of, says: k.says})) : [];
  // Under the curve stands each line's run, and what a sister run tries. Its name stays whole:
  // where there is too little room, what it tries gives way, and a pointer on it is told the rest.
  const others = run.beside.map(o => {
    const tries = o.tries.length ? ": " + esc(o.tries.join(", ")) : "";
    return `<div title="${esc(o.name)}${tries}"><i></i><b>${esc(o.name)}</b><span class="cut">${tries}</span></div>`;
  }).join("");
  // Not every sister run is drawn where there are many.
  const few = run.sisters > run.beside.length ? ` Behind it are the ${run.beside.length} of its ${count(run.sisters)} sister runs that were told most like it.` : "";
  return `<div class="p curve"><div class="h">${esc(m.name)}<span>${esc(better(m))}</span></div>
${switchers(run.measures, m.key)}<div class="fit" data-fit="curve">${chart({...sized(sizes, "curve", 786, 348), lines, xMax, marks, whole: m.whole})}</div>
<div class="legend scroll" data-keep="legend"><div><i class="own"></i><b>${esc(run.name)}</b></div>${others}</div><div class="note">${esc(m.says)}${few}</div></div>`;
}

const GOING = {up: "rising", down: "falling", level: "level"};
function numbers(run) {
  const live = run.alive && !["stalled", "testing", "out of touch"].includes(run.state);  // in its tests it prints no more of them
  const wanted = ["reward", "gates", "crashes", "loss", "speed"], cells = wanted.map(k => run.cells.find(c => c.key === k)).filter(Boolean).slice(0, 4);
  const blocks = cells.map((c, i) => `<div class="cell${i ? "" : " y"}"><div class="k">${esc(c.name)}${c.unit ? ", " + esc(c.unit) : ""}</div><div class="big">${esc(c.value)}</div><div class="going">${trend(c.trend, i ? c.good : null)}${GOING[c.trend]}</div></div>`).join("");
  const marks = run.marks.map(m => m.share), share = run.share ?? 1;
  const through = (key, colour) => {
    const m = run.measures.find(x => x.key === key);
    return m ? `<div class="sp"><div><b>${esc(m.name)}</b><div class="k">${live ? "now" : "at last"} ${shown(run.now[key], m.digits)}</div></div>${spark(run.series[key] || [], 600, 50, colour, marks, share, m.whole)}</div>` : "";
  };
  const curves = run.kind === "pilot" ? through("gates", INK) + through("crashes", MAG) + through("spread", GRN_TEXT) : through("loss", INK) + through("speed", GRN_TEXT);
  return `<div class="p nums"><div class="h">${live ? "Right now" : "Its last numbers"}<span>${live ? "its last line, and where each number went in the last five minutes" : "the last line it printed, and where each number was going"}</span></div>
<div class="cells">${blocks}</div>${run.plain ? `<div class="say">${esc(run.plain)}</div>` : ""}<div class="sparks">${curves}</div></div>`;
}

// How its pilot did in the tests that ended its training, track by track. Green: faster than a
// time to beat.
export function tested(run) {
  const tracks = run.result.tracks.map(t => {
    const records = t.records.length ? "Times to beat: " + t.records.map(r => `${esc(r.who)} <b>${fix(r.s, 2)} s</b>, ${t.beats.includes(r.who) ? `beaten by ${fix(r.s - t.run_s, 2)} s` : `${fix(t.run_s - r.s, 2)} s ahead of it`}`).join(" &nbsp;·&nbsp; ") : "No times to beat are known for this track";
    const cell = (k, v, look = "") => `<div class="cell${look}"><div class="k">${k}</div><div class="big">${v}</div></div>`;
    const flight = (run.flights || {})[t.circuit], replay = flight && flight.replay.state === "made" ? play({page: flight.replay.page, track: t.full}, "Replay") : "";
    return `<div class="track"><div><b>${esc(t.full)}</b>${t.gates ? `<span class="k">${t.gates} gates a lap</span>` : ""}${replay}</div>
<div class="cells">${cell(`Flew ${t.laps} clean laps`, `${count(t.finished)} <small>of ${count(t.drones)}</small>`)}${cell("Middle drone's best 3", `${fix(t.run_s, 2)} <small>s</small>`, t.beats.length ? " g" : "")}${cell("Fastest drone's best 3", `${fix(t.best_run_s, 2)} <small>s</small>`)}${cell("Best lap", `${fix(t.best_lap_s, 2)} <small>s</small>`)}</div>
<div class="k">${records}</div></div>`;
  }).join("");
  return `<div class="p tested"><div class="h">How its pilot did<span>${count(run.result.tracks[0].drones)} drones it never trained with; green: faster than a time to beat</span></div><div class="scroll" data-keep="tested">${tracks}</div></div>`;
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
  if (!alive.length) return `<div class="p training"><div class="h">Training now<span>nothing</span></div><div class="note">${state.card_in_use ? "Nothing is training, but something else computes on the graphics card, such as a test." : "Nothing is training, so the graphics card is free."} The screen shows the run that was heard from last.</div>${queue}</div>`;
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
  const none = `<div class="note">Neither what it went on from nor a sister run has tests to hold it against.</div>`;
  const counted = run.result.counted ? `<div class="counted">${esc(run.result.counted)} These were told most like it:</div>` : "";
  return `<div class="p healthy"><div class="h">Is it better?<span>against its sister runs</span></div>${counted}${rows ? `<div class="scroll" data-keep="against">${rows}</div>` : none}</div>`;
}

function waiting(run) {
  const said = run.error.length ? run.error : run.said;
  return `<div class="p healthy"><div class="h">${run.error.length ? "The error it ended with" : "The last it printed"}<span>from its log</span></div>${said.length ? `<div class="scroll code" data-keep="said">${esc(said.join("\n"))}</div>` : `<div class="note">Its log has nothing but numbers.</div>`}</div>`;
}

function happened(state) {
  const events = state.events.map(e => `<div class="ev"><div class="t">${esc(e.at)}</div>${dot(e.look)}<div class="cut" title="${esc(e.says)}">${esc(e.says)}</div></div>`).join("");
  return `<div class="p happened"><div class="h">What happened<span>newest first</span></div><div class="scroll" data-keep="events">${events}</div></div>`;
}

// The machine that the watched run is on, and below it the others that trainings are fetched from.
function machine(state, run) {
  const there = run.place, name = there ? esc(there.name) : "This machine";
  return `<div class="p machine"><div class="h">${name}<span>${there ? esc(there.heard) : "read every five seconds"}</span></div>${kv(there ? there.rows : state.machine)}${kv(state.machines || [])}</div>`;
}

export function now(model) {
  const state = model.state, run = model.run;
  if (!run) return `<div class="main"><div class="p wide"><div class="h">No trainings found</div><div class="note">Nothing has been written yet in ${esc((state.folders || []).join(" or "))}. A training shows up here by itself as soon as it starts.</div></div></div>`;
  const third = run.checks.length ? healthy(run) : run.result ? against(run) : waiting(run);
  return `<div class="main now" id="now"><div class="col one">${banner(run)}${progress(run)}${about(run)}</div>
<div class="col two">${curve(run, model.picks, model.sizes)}${run.result && !run.checks.length ? tested(run) : numbers(run)}</div>
<div class="col three">${training(state, run)}${third}${happened(state)}${machine(state, run)}</div></div>`;
}
