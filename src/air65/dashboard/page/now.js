// The Now screen: one training, watched. What state it is in and why, how far it is, its curve
// beside those of its sister runs, its numbers of this moment, and whether it is healthy.

import {INK, YEL, GRN_TEXT, MAG, GREY, SOFT, FAINT, esc, fix, count, real, shown, box, dot, trend, chart, spark, play} from "./draw.js";

const COLUMN = 988, GAP = 12;  // the height of a column of panels, and the space between two

export function banner(run) {
  const small = run.banner.length > 11 ? " m" : "";
  return `<div class="ban ${run.look}"><div class="col" style="align-items:flex-start;gap:8px"><div class="st${small}">${esc(run.banner)}</div><div class="tag">${esc(run.tag)}</div></div><div class="d">${esc(run.why)}</div></div>`;
}

export const percent = share => real(share) ? Math.floor(100 * share + 1e-9) + " %" : "–";
const kv = rows => rows.map(r => `<div class="kv"><span>${esc(r.name)}</span><b>${esc(r.value)}</b></div>`).join("");

function progress(run) {
  const share = run.share ?? 0, left = (run.progress.find(r => r.name === "Time left") || {}).value;
  const marks = run.marks.map(m => `<s style="position:absolute;top:-4px;width:3px;height:22px;background:${SOFT};left:${m.share * 100}%"></s>`).join("");
  const says = run.marks.length ? "Marks: " + run.marks.map(m => m.says.charAt(0).toLowerCase() + m.says.slice(1)).join("; ") : run.share == null ? "Its files do not say how long it was meant to train" : "";
  const lines = run.marks.length > 1 ? 2 : 1;  // what several marks say takes a second line, and the panel is that much higher
  return `<div class="p" style="height:${284 + 16 * lines}px"><div class="h">How far it is<span>${run.of ? count(run.update) + " of " + count(run.of) + " updates" : count(run.update) + " updates"}</span></div>
<div class="row" style="margin-top:8px;align-items:flex-end;justify-content:space-between"><div class="big">${percent(run.share)}</div><div class="mid">${esc(left ? left + " left" : run.alive ? "" : run.state === "finished" ? "done" : "not running")}</div></div>
<div class="bar" style="margin:12px 0 6px"><i style="width:${share * 100}%"></i>${marks}</div><div class="k" style="margin-bottom:8px;height:${16 * lines}px;overflow:hidden">${esc(says)}</div>${kv(run.progress.filter(r => r.name !== "Time left"))}</div>`;
}

function about(run) {
  const tries = run.tries.length ? run.tries.map(t => `<div class="tag s y" style="border-width:0">${esc(t)}</div>`).join("") : `<div class="k">Nothing sets it apart from another run.</div>`;
  const rows = run.facts.map(f => `<div class="kv"><span>${f.tried ? `<i style="display:inline-block;width:8px;height:8px;background:${YEL};margin-right:8px"></i>` : ""}${esc(f.name)}</span><b>${esc(f.value)}</b></div>`).join("");
  return `<div class="p grow"><div class="h">What this run is<span>${esc(run.name)}</span></div>
<div class="k" style="margin-top:10px">What it tries that its sister runs do not</div><div class="row" style="gap:6px;flex-wrap:wrap;margin:6px 0 12px">${tries}</div><div class="scroll" data-keep="facts">${rows}</div>
<div class="grow"></div><div class="note" style="padding-top:6px">This page only reads what the training writes.</div></div>`;
}

// The names of what can be drawn, as buttons. The one chosen is a block of ink.
export function switcher(measures, chosen, what = "measure") {
  return `<div class="seg">${measures.map(m => `<button class="${m.key === chosen ? "on" : ""}" data-${what}="${esc(m.key)}">${esc(m.name)}</button>`).join("")}</div>`;
}
// The numbers of a training as buttons. Those of the learning itself, which only a training that
// keeps a journal has, stand in a second row, and then each row says what it is of. What is
// drawn under two rows is SECOND_ROW less high.
export const SECOND_ROW = 36;
export const rows = measures => measures.some(m => m.inner) ? 2 : 1;
export function switchers(measures, chosen) {
  if (rows(measures) === 1) return `<div class="row" style="margin:10px 0">${switcher(measures, chosen)}</div>`;
  const row = (says, some) => `<div class="row" style="gap:10px;align-items:center"><div class="k" style="width:56px">${says}</div>${switcher(some, chosen)}</div>`;
  return `<div class="col" style="margin:10px 0;gap:${SECOND_ROW - 30}px">${row("Flying", measures.filter(m => !m.inner))}${row("Learning", measures.filter(m => m.inner))}</div>`;
}
export const better = m => [m.unit, m.better ? m.better + " is better" : ""].filter(Boolean).join(", ");

function curve(run, picks) {
  const m = run.measures.find(x => x.key === picks.measure) || run.measures[0];
  if (!m) return `<div class="p" style="height:560px"><div class="h">Its curve</div><div class="note" style="margin-top:12px">It has printed no numbers yet. A training prints its first line a minute or two after it starts.</div></div>`;
  const lines = [{xs: run.series.update, ys: run.series[m.key] || [], colour: INK, width: 3, name: run.name}];
  for (const other of run.beside) lines.push({xs: other.series.update, ys: other.series[m.key] || [], colour: GREY, width: 2, name: other.name});
  const xMax = Math.max(run.of || 0, ...lines.map(l => l.xs[l.xs.length - 1] || 0), 1);
  const marks = run.of ? run.marks.map(k => ({x: k.share * run.of, says: k.says})) : [];
  // Under the curve stands each line's run, and what a sister run tries. However many sisters
  // share that one line, their names stay whole: what they try gives way, and a pointer that
  // rests on it is told the rest.
  const sample = (colour, high, before = 0) => `<i style="flex:none;width:18px;height:${high}px;background:${colour};margin:0 8px 0 ${before}px"></i>`;
  const others = run.beside.map(o => {
    const tries = o.tries.length ? ": " + esc(o.tries.join(", ")) : "", whole = `title="${esc(o.name)}${tries}"`;
    return `${sample(GREY, 3, 22)}<b style="flex:none;font-weight:700" ${whole}>${esc(o.name)}</b><span style="min-width:0;overflow:hidden;text-overflow:ellipsis" ${whole}>${tries}</span>`;
  }).join("");
  return `<div class="p" style="height:560px"><div class="h">${esc(m.name)}<span>${esc(better(m))}</span></div>
${switchers(run.measures, m.key)}${chart({w: 786, h: 384 - SECOND_ROW * (rows(run.measures) - 1), lines, xMax, marks, whole: m.whole})}
<div class="row" style="align-items:center;margin-top:8px;height:20px;overflow:hidden;white-space:nowrap">${sample(INK, 4)}<b style="flex:none;font-weight:700">${esc(run.name)}</b>${others}</div>
<div class="note" style="margin-top:6px;height:40px;overflow:hidden">${esc(m.says)}</div></div>`;
}

const GOING = {up: "rising", down: "falling", level: "level"};
function numbers(run) {
  const live = run.alive && !["stalled", "testing"].includes(run.state);  // in its tests it prints no more of them
  const wanted = ["reward", "gates", "crashes", "loss", "speed"], cells = wanted.map(k => run.cells.find(c => c.key === k)).filter(Boolean).slice(0, 4);
  const blocks = cells.map((c, i) => `<div class="cell${i ? "" : " y"}" style="height:112px"><div class="k">${esc(c.name)}${c.unit ? ", " + esc(c.unit) : ""}</div><div class="big">${esc(c.value)}</div><div class="row" style="gap:6px;align-items:center;font-size:13px;line-height:16px;font-weight:600">${trend(c.trend, i ? c.good : null)}${GOING[c.trend]}</div></div>`).join("");
  const marks = run.marks.map(m => m.share), share = run.share ?? 1;
  const strip = (key, colour) => {
    const m = run.measures.find(x => x.key === key);
    if (!m) return "";
    return `<div class="row" style="align-items:center;gap:16px;margin-top:10px"><div style="width:170px"><b style="font-weight:700">${esc(m.name)}</b><div class="k">${live ? "now" : "at last"} ${shown(run.now[key], m.digits)}</div></div>${spark(run.series[key] || [], 600, 50, colour, marks, share, m.whole)}</div>`;
  };
  return `<div class="p grow"><div class="h">${live ? "Right now" : "Its last numbers"}<span>${live ? "its last line, and where each number went in the last five minutes" : "the last line it printed, and where each number was going"}</span></div>
<div class="row" style="margin-top:10px;gap:6px">${blocks}</div><div class="say" style="margin-top:12px;height:23px;overflow:hidden">${esc(run.plain)}</div>
${run.kind === "pilot" ? strip("gates", INK) + strip("crashes", MAG) + strip("spread", GRN_TEXT) : strip("loss", INK) + strip("speed", GRN_TEXT)}</div>`;
}

// How its pilot did in the tests that ended its training, track by track. Green: faster than a
// time to beat.
export function tested(run) {
  const tracks = run.result.tracks.map(t => {
    const records = t.records.length ? "Times to beat: " + t.records.map(r => `${esc(r.who)} <b style="font-weight:700;color:${INK}">${fix(r.s, 2)} s</b>, ${t.beats.includes(r.who) ? `beaten by ${fix(r.s - t.run_s, 2)} s` : `${fix(t.run_s - r.s, 2)} s ahead of it`}`).join(" &nbsp;·&nbsp; ") : "No times to beat are known for this track";
    const cell = (k, v, cl = "") => `<div class="cell ${cl}"><div class="k">${k}</div><div class="big">${v}</div></div>`;
    const flight = (run.flights || {})[t.circuit], replay = flight && flight.replay.state === "made" ? play({page: flight.replay.page, track: t.full}, "Replay") : "";
    return `<div style="margin-top:12px"><div class="row" style="justify-content:space-between;align-items:center;white-space:nowrap;height:24px"><b style="font-weight:800">${esc(t.full)}</b><div class="row" style="gap:16px;align-items:center"><span class="k">${t.gates ? t.gates + " gates a lap" : ""}</span>${replay}</div></div>
<div class="row" style="gap:6px;margin-top:6px">${cell(`Flew ${t.laps} clean laps`, `${count(t.finished)} <small>of ${count(t.drones)}</small>`)}${cell("Three laps in a row", `${fix(t.run_s, 2)} <small>s</small>`, t.beats.length ? "g" : "")}${cell("The best three", `${fix(t.best_run_s, 2)} <small>s</small>`)}${cell("Best lap", `${fix(t.best_lap_s, 2)} <small>s</small>`)}</div>
<div class="k" style="margin-top:6px">${records}</div></div>`;
  }).join("");
  return `<div class="p grow"><div class="h">How its pilot did<span>${count(run.result.tracks[0].drones)} drones it never trained with; green: faster than a time to beat</span></div><div class="scroll" data-keep="tested">${tracks}</div></div>`;
}

function training(state, run, high) {
  const alive = state.runs.filter(r => r.alive);
  const rows = alive.map(r => `<button class="pick ${r.key === run.key ? "on" : ""}" data-watch="${esc(r.key)}">${dot(r.look)}<div class="col grow" style="overflow:hidden"><div style="overflow:hidden;text-overflow:ellipsis"><b style="font-weight:800">${esc(r.name)}</b>${r.tries.length ? " &nbsp;" + esc(r.tries.join(", ")) : ""}</div><div style="overflow:hidden;text-overflow:ellipsis">${esc(r.line)}</div></div><div class="mid" style="margin-left:12px">${percent(r.share)}</div></button>`).join("");
  const none = `<div class="note" style="border-top:1px solid ${FAINT};padding-top:12px;height:64px">Nothing is training, so the graphics card is free. The screen shows the run that was heard from last.</div>`;
  return `<div class="p" style="padding:14px 0 0;height:${high}px"><div class="h" style="padding:0 16px 12px">Training now<span>${alive.length ? alive.length + " on the graphics card" : "nothing"}</span></div><div class="scroll" data-keep="training">${alive.length ? rows : `<div style="padding:0 16px">${none}</div>`}</div></div>`;
}

// The height of a line of Is it healthy? A training that keeps a journal has more of them than
// leave room for what happened, so they stand closer.
const check = checks => checks.length > 6 ? 36 : 44;

function healthy(run, high) {
  const bad = run.checks.filter(c => !c.ok).length, each = check(run.checks);
  return `<div class="p" style="height:${high}px"><div class="h" style="margin-bottom:8px">Is it healthy?<span>${bad ? bad + " to look at" : "all well"}</span></div>`
    + run.checks.map(c => `<div class="chk" style="height:${each}px">${box(c.ok)}<b style="width:160px;font-weight:700">${esc(c.name)}</b><div style="color:${c.ok ? SOFT : INK};font-weight:${c.ok ? 500 : 700};overflow:hidden;text-overflow:ellipsis">${esc(c.says)}</div></div>`).join("") + "</div>";
}

// How a finished run did against what it went on from and against its sister runs.
export function against(run, height) {
  const rows = run.result.against.map(a => {
    const j = a.judged;
    // Under a verdict stands what each track says; where the two cannot be judged, why not, which may take more than a line.
    const lines = j ? (j.why || j.tracks).map(t => `<div style="overflow:hidden;text-overflow:ellipsis${j.why ? ";white-space:normal" : ""}"><span style="color:${SOFT}">${esc(t.title)}:</span> ${esc(t.says)}</div>`).join("") : `<div class="k">They flew no track in common.</div>`;
    return `<div style="border-top:1px solid ${FAINT};padding:8px 0;white-space:nowrap"><div class="row" style="gap:10px;align-items:center;margin-bottom:4px"><div class="tag s ${j ? j.look : "n"}" style="border-width:0">${esc(j ? j.word : "Not comparable")}</div><div style="overflow:hidden;text-overflow:ellipsis">${esc(j ? j.than : "with")} <b style="font-weight:800">${esc(a.name)}</b>, ${esc(a.what)}</div></div>${lines}</div>`;
  }).join("");
  const none = `<div class="note" style="border-top:1px solid ${FAINT};padding-top:12px">Neither what it went on from nor a sister run has tests to hold it against.</div>`;
  return `<div class="p" style="height:${height}px"><div class="h" style="margin-bottom:8px">Is it better?<span>against its sister runs</span></div><div class="scroll" data-keep="against">${rows || none}</div></div>`;
}

function waiting(run, high) {
  const said = run.error.length ? run.error : run.said;
  return `<div class="p" style="height:${high}px"><div class="h" style="margin-bottom:8px">${run.error.length ? "The error it ended with" : "The last it printed"}<span>from its log</span></div><div class="scroll" data-keep="said" style="font-size:13px;line-height:18px;white-space:pre-wrap;word-break:break-all">${said.length ? esc(said.join("\n")) : `<span style="color:${SOFT}">Its log has nothing but numbers.</span>`}</div></div>`;
}

// As many of the newest events as fit whole into `high`. The rest is reached by scrolling.
function happened(state, high) {
  const whole = Math.max(1, Math.floor((high - 60) / 30));
  return `<div class="p grow"><div class="h" style="margin-bottom:10px">What happened<span>newest first</span></div><div class="scroll" style="max-height:${30 * whole}px" data-keep="events">`
    + state.events.map(e => `<div class="ev"><div class="t">${esc(e.at)}</div>${dot(e.look)}<div style="overflow:hidden;text-overflow:ellipsis">${esc(e.says)}</div></div>`).join("") + "</div></div>";
}

function machine(state, high) {
  return `<div class="p" style="height:${high}px"><div class="h" style="margin-bottom:8px">This machine<span>read every five seconds</span></div>${kv(state.machine)}</div>`;
}

export function now(model) {
  const state = model.state, run = model.run;
  if (!run) return `<div class="main"><div class="p grow"><div class="h">No trainings found</div><div class="note" style="margin-top:12px">Nothing has been written yet in ${esc((state.folders || []).join(" or "))}. A training shows up here by itself as soon as it starts.</div></div></div>`;
  const alive = state.runs.filter(r => r.alive).length;
  // Each as high as what it holds: its heading, its rows, and the panel's own edges.
  const high = {training: 60 + 64 * Math.max(1, Math.min(alive, 3)), third: run.checks.length ? 58 + check(run.checks) * run.checks.length : 320, machine: 58 + 28 * state.machine.length};
  const left = COLUMN - 3 * GAP - high.training - high.third - high.machine;
  const third = run.checks.length ? healthy(run, high.third) : run.result ? against(run, high.third) : waiting(run, high.third);
  const under = run.result && !run.checks.length ? tested(run) : numbers(run);
  return `<div class="main"><div class="col" style="width:440px;gap:${GAP}px">${banner(run)}${progress(run)}${about(run)}</div>
<div class="col" style="width:820px;gap:${GAP}px">${curve(run, model.picks)}${under}</div>
<div class="col" style="width:604px;gap:${GAP}px">${training(state, run, high.training)}${third}${happened(state, left)}${machine(state, high.machine)}</div></div>`;
}
