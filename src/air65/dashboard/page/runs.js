// The Runs screen: every training there is a log of, and all that is known of the chosen one.

import {INK, MAG, GRN_TEXT, BLU_TEXT, YEL, FAINT, BAR, esc, fix, count, shown, dot, spark, play, asking, strip} from "./draw.js";
import {percent} from "./now.js";

const COLOURS = {reward: INK, gates: INK, crashes: MAG, gave_up: MAG, spread: GRN_TEXT, step: GRN_TEXT, speed: BLU_TEXT, loss: INK, change: GRN_TEXT, foreseen: INK, held: GRN_TEXT, miss: MAG, pull: GRN_TEXT};

// What a run comes to, at the right of its line: how many of its test's drones flew clean, or
// how far it is while it trains.
function score(r) {
  if (r.tests.length) return [percent(r.tests.reduce((sum, t) => sum + t.share, 0) / r.tests.length), "flew clean"];
  return r.alive ? [percent(r.share), "done"] : ["", ""];
}

function list(model) {
  const runs = model.state.runs, chosen = model.chosen ? model.chosen.key : "";
  const rows = runs.map(r => {
    const [value, what] = score(r);
    return `<button class="pick ${r.key === chosen ? "on" : ""}" data-run="${esc(r.key)}">${dot(r.look)}<div class="col grow" style="overflow:hidden"><div style="overflow:hidden;text-overflow:ellipsis"><b style="font-weight:800">${esc(r.key)}</b>${r.tries.length ? " &nbsp;" + esc(r.tries.join(", ")) : ""}</div><div style="overflow:hidden;text-overflow:ellipsis">${esc(r.line)}</div></div><div class="col" style="margin-left:12px;align-items:flex-end"><div class="mid">${value}</div><div style="font-size:13px;line-height:16px">${what}</div></div></button>`;
  }).join("");
  return `<div class="p" style="width:440px;padding:14px 0 0"><div class="h" style="padding:0 16px 12px">Runs<span>${runs.length} found, newest first</span></div><div class="scroll" data-keep="runs">${rows}</div></div>`;
}

function head(run) {
  const stat = (k, v) => `<div class="cell"><div class="k">${k}</div><div class="big">${v}</div></div>`;
  const row = name => (run.progress.find(r => r.name === name) || {}).value;
  const flown = (row("Flown so far") || "").split(" of flying")[0];
  return `<div class="p" style="height:152px"><div class="h">${esc(run.name)}<span>${esc(run.tries.join(", "))}</span></div><div class="row" style="margin-top:10px;gap:6px">
<div class="cell ${run.look}" style="flex:1.4 1 0"><div class="k">${esc(run.tag)}</div><div class="big">${esc(run.banner)}</div></div>
${stat(run.of ? "Updates, of " + count(run.of) : "Updates", count(run.update))}${stat("Trained for", esc(row("Training for") || "–"))}${stat("Flown, all drones together", esc(flown || "–"))}</div></div>`;
}

// Some of its numbers, each from its first update to its last as a small curve beside its name.
function curves(run, measures) {
  const marks = run.marks.map(m => m.share), share = run.share ?? 1;
  return measures.map(m => `<div class="row" style="align-items:center;gap:16px;margin-top:10px"><div style="width:170px;white-space:nowrap"><b style="font-weight:700">${esc(m.name)}</b><div class="k">${shown(run.now[m.key], m.digits)}${m.unit ? " " + esc(m.unit) : ""}</div></div>${spark(run.series[m.key] || [], 640, 40, COLOURS[m.key] || INK, marks, share, m.whole)}</div>`).join("");
}

// The numbers it prints.
function through(run) {
  return `<div class="h">Through the run<span>${run.marks.length ? "dashed lines: " + esc(run.marks.map(m => m.says.toLowerCase()).join("; ")) : "from its first update to its last"}</span></div>${curves(run, run.measures.filter(m => !m.inner))}`;
}

// Those of the learning itself, if it keeps a journal. They stand last: what its pilot came to
// is looked for first.
function learnt(run) {
  const inner = run.measures.filter(m => m.inner);
  return inner.length ? `<div class="h" style="margin-top:22px">How it learnt<span>from its journal: its updates between two lines, on average</span></div>${curves(run, inner)}` : "";
}

// The columns of its tests. The last has room for "Being flown" and for how long: 2 min 59 s.
const WIDE = {track: 172, clean: 108, laps: 84, best: 102, lap: 72, top: 84, replay: 204};
const CRASHES = 404;  // the width of one track's crashes: two tracks side by side
const THROUGH = 826;  // the width of all that is known of the run: of a curve, the tests, the crashes
const in100 = (some, all) => Math.round(100 * some / all);

// `here` is whether a flight can be asked for: on the dashboard's own computer.
function tests(run, here) {
  if (!run.result) return `<div class="h" style="margin-top:22px;margin-bottom:8px">Tested</div><div class="note">${run.alive ? "It is tested when its training is over." : "Its log has no tests."}</div>`;
  const flights = run.flights || {};
  const head = `<div class="tr hd"><div style="width:${WIDE.track}px">Track</div><div style="width:${WIDE.clean}px">Flew clean</div><div style="width:${WIDE.laps}px">Three laps</div><div style="width:${WIDE.best}px">The best three</div><div style="width:${WIDE.lap}px">Best lap</div><div style="width:${WIDE.top}px">Top speed</div><div style="width:${WIDE.replay}px">Replay</div></div>`;
  const rows = run.result.tracks.map(t => {
    const told = flights[t.circuit] && flights[t.circuit].replay;
    const replay = !told ? "" : told.state === "made" ? play({page: told.page, track: t.full}, "Play") : asking("replay", t.circuit, told, "Make one", here);
    return `<div class="tr"><div style="width:${WIDE.track}px"><b style="font-weight:700">${esc(t.full)}</b></div><div style="width:${WIDE.clean}px"><b style="font-weight:700">${count(t.finished)}</b> of ${count(t.drones)}</div><div style="width:${WIDE.laps}px"><b style="font-weight:700;color:${t.beats.length ? GRN_TEXT : INK}">${fix(t.run_s, 2)} s</b></div><div style="width:${WIDE.best}px">${fix(t.best_run_s, 2)} s</div><div style="width:${WIDE.lap}px">${fix(t.best_lap_s, 2)} s</div><div style="width:${WIDE.top}px">${fix(t.fastest_mps, 1)} m/s</div><div style="width:${WIDE.replay}px;overflow:visible">${replay}</div></div>`;
  }).join("");
  const beaten = run.result.tracks.filter(t => t.records.length).map(t => `${esc(t.title)}: ` + t.records.map(r => `${esc(r.who)} ${fix(r.s, 2)} s${t.beats.includes(r.who) ? ", beaten" : ""}`).join("; ")).join(" &nbsp;·&nbsp; ");
  const tested = run.result.tracks.map(t => t.full), more = (run.replays || []).filter(r => !tested.includes(r.track));
  const others = more.length ? `<div class="row" style="gap:18px;align-items:center;margin-top:10px;flex-wrap:wrap"><span class="k">Replays on other tracks</span>${more.map(r => play(r, r.track)).join("")}</div>` : "";
  return `<div class="h" style="margin-top:22px;margin-bottom:4px">Tested<span>green: faster than a time to beat</span></div>${head}${rows}<div class="k" style="margin-top:8px">${beaten ? "Times to beat for three laps in a row. " + beaten : ""}</div>${others}`;
}

// Where its drones crashed in its test, flown again: a bar for each gate they were on the way to.
function crashes(run, here) {
  const flights = run.flights || {}, tracks = run.result ? run.result.tracks.filter(t => flights[t.circuit]) : [];
  if (!tracks.length) return "";
  const how = here ? "Its test is flown again on the processor, for some minutes. The graphics card is not used." : "That is asked for on the computer the dashboard runs on.";
  const blocks = tracks.map(t => {
    const p = flights[t.circuit].places, name = `<b style="font-weight:800">${esc(t.title)}</b>`;
    if (p.state !== "made") return `<div class="col" style="width:${CRASHES}px;gap:8px">${name}${asking("places", t.circuit, p, "Find where they crash", here)}<div class="k">${p.state === "failed" ? "" : how}</div></div>`;
    const most = Math.max(...p.gates), worst = p.gates.indexOf(most);
    const says = p.crashed ? `${count(p.crashed)} of ${count(p.drones)} crashed${most ? `, most on the way to gate ${worst + 1}` : ""}.` : `None of ${count(p.drones)} crashed.`;
    // Beside its own test's count: the two agree if the pilot is flown here as it was there.
    const check = `${count(p.finished)} flew clean, ${in100(p.finished, p.drones)} in 100. Its test: ${in100(t.finished, t.drones)} in 100.${p.gave_up ? ` ${p.gave_up} gave up.` : ""}`;
    return `<div class="col" style="width:${CRASHES}px"><div style="white-space:nowrap">${name} &nbsp;${says}</div><div class="k" style="margin:2px 0 6px">${check}</div>${strip(p.gates, CRASHES, 84)}</div>`;
  }).join("");
  return `<div class="h" style="margin-top:22px;margin-bottom:10px">Where they crash<span>its test flown again on the processor; a bar for each gate they were on the way to</span></div><div class="row" style="gap:18px;flex-wrap:wrap">${blocks}</div>`;
}

function told(run) {
  const rows = run.settings.map(s => `<div class="kv"><span>${s.tried ? `<i style="display:inline-block;width:8px;height:8px;background:${YEL};margin-right:8px"></i>` : ""}${esc(s.name)}</span><b>${esc(s.value)}</b></div>`).join("");
  const files = run.files.map(f => `<div class="kv"><span>${esc(f.what)}</span><b>${esc(f.name)}, ${esc(f.size)}, ${esc(f.written)}</b></div>`).join("");
  // What a training that keeps a journal says of itself: its code, its starts and its command.
  const from = run.origin ? `<div class="h" style="margin-top:22px;margin-bottom:8px">Where it came from<span>from its journal</span></div>${run.origin.rows.map(r => `<div class="kv"><span>${esc(r.name)}</span><b>${esc(r.value)}</b></div>`).join("")}
<div class="k" style="border-top:1px solid ${FAINT};padding-top:6px">Started with</div><div style="font-size:13px;line-height:18px;white-space:pre-wrap;word-break:break-all">${esc(run.origin.command)}</div>` : "";
  return `<div class="p grow"><div class="h" style="margin-bottom:8px">What it was told<span>yellow: what its sister runs were told otherwise</span></div><div class="scroll" data-keep="told">${rows || `<div class="note">It saved no settings.</div>`}${from}
<div class="h" style="margin-top:22px;margin-bottom:8px">What it wrote</div>${files}${run.error.length ? `<div class="h" style="margin-top:22px;margin-bottom:8px">The error it ended with</div><div style="font-size:13px;line-height:18px;white-space:pre-wrap;word-break:break-all">${esc(run.error.join("\n"))}</div>` : ""}</div></div>`;
}

export function runs(model) {
  const run = model.chosen;
  if (!run) return `<div class="main">${list(model)}<div class="p grow"><div class="note">Choose a run on the left.</div></div></div>`;
  return `<div class="main">${list(model)}<div class="col grow" style="gap:12px">${head(run)}
<div class="row grow" style="gap:12px;min-height:0"><div class="p" style="width:${THROUGH + BAR + 34}px"><div class="scroll" data-keep="through">${through(run)}${tests(run, model.state.here)}${crashes(run, model.state.here)}${learnt(run)}</div></div>${told(run)}</div></div></div>`;
}
