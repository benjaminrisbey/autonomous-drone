// The Runs screen: every training there is a log of, in a table, and all that is known of the
// chosen one, with the others in a list beside it.

import {INK, MAG, GRN_TEXT, BLU_TEXT, esc, fix, count, real, shown, apart, kv, part, pick, spark, play, asking, strip} from "./draw.js";
import {clock} from "./airtime.js";
import {percent} from "./now.js";

const COLOURS = {reward: INK, gates: INK, crashes: MAG, gave_up: MAG, spread: GRN_TEXT, step: GRN_TEXT, speed: BLU_TEXT, loss: INK, change: GRN_TEXT, foreseen: INK, held: GRN_TEXT, miss: MAG, pull: GRN_TEXT};

// The share of its tests' drones that flew clean, over all its tracks. None for a run without tests.
export const clean = r => r.tests.length ? r.tests.reduce((sum, t) => sum + t.share, 0) / r.tests.length : null;

// What a run comes to, at the right of its line: how many of its test's drones flew clean, or
// how far it is while it trains.
function score(r) {
  if (r.tests.length) return [percent(clean(r)), "flew clean"];
  return r.alive ? [percent(r.share), "done"] : ["", ""];
}

// What a run last said, for where the list is no table. Of one that is over, how long its drones
// flew stands before that.
const last = r => r.flown && !r.alive ? `Flew ${r.flown}, ${r.line[0].toLowerCase()}${r.line.slice(1)}` : r.line;

// Which runs the list can be of: by how far they are,
const SHOWS = [
  ["", "All", () => true],
  ["running", "Running", r => r.alive],
  ["waiting", "Waiting", r => r.waits],
  ["finished", "Finished", r => !r.alive && r.state === "finished"],
  ["cut", "Cut short", r => !r.alive && !r.waits && r.state !== "finished"],
];
// and by the machine they are on, where trainings are fetched from others too.
const places = state => (state.machines || []).length ? [
  ["", "Everywhere", () => true],
  ["here", "This machine", r => !r.machine],
  ...state.machines.map(m => ["on " + m.name, m.name, r => r.machine === m.name]),
] : [];

// Two ways to put runs in order by a number of theirs. One without that number stands last.
const least = of => (a, b) => (real(of(a)) ? of(a) : Infinity) - (real(of(b)) ? of(b) : Infinity) || 0;
const most = of => least(r => real(of(r)) ? -of(r) : null);
const LOOKS = ["r", "y", "b", "n", "g", "w"];  // of the states: first what is wrong, then what runs
const number = (key, digits) => r => real(r.now[key]) ? fix(r.now[key], digits) : "";
// The columns of the table: what each is called, the order in which a press on that puts the runs,
// and what it says of a run. Unasked, the runs stand as they come: the running ones, then the newest.
const COLUMNS = [
  {key: "name", name: "Run", order: (a, b) => a.key.localeCompare(b.key, "en", {numeric: true})},
  {key: "state", name: "State", order: (a, b) => LOOKS.indexOf(a.look) - LOOKS.indexOf(b.look), says: r => esc(r.banner)},
  {key: "share", name: "How far", order: most(r => r.share), says: r => part(r.share, percent(r.share))},
  {key: "time", name: "Time left, or last heard", order: (a, b) => least(r => r.left_s)(a, b) || most(r => r.heard_at)(a, b), says: r => esc(r.left ? r.left + " left" : r.heard)},
  {key: "flown", name: "Flown", order: most(r => r.flown_s), says: r => esc(r.flown), figure: true},
  {key: "reward", name: "Reward", order: most(r => r.now.reward), says: number("reward", 2), figure: true},
  {key: "gates", name: "Gates a second", order: most(r => r.now.gates), says: number("gates", 2), figure: true},
  {key: "crashes", name: "Crashes a second", order: least(r => r.now.crashes), says: number("crashes", 3), figure: true},
  {key: "clean", name: "Flew clean in its tests", order: most(clean), says: r => r.tests.length ? part(clean(r), `<b>${percent(clean(r))}</b> <span class="q">${r.tests.map(t => count(t.finished)).join(", ")}</span>`) : ""},
];

// Whether all that was typed is found in what the list says of a run, in any order.
function like(r, typed) {
  const said = [r.key, r.banner, r.line, r.parent || "", apart(r)].join(" ").toLowerCase();
  return typed.toLowerCase().split(/\s+/).every(word => said.includes(word));
}

// Every run that is asked for. Where the list has the whole window it is a table, and elsewhere two
// lines for each run: style.css decides that by the room there is.
function list(model, chosen) {
  const all = model.state.runs, {show, at, find, sort} = model.picks, spots = places(model.state);
  const one = (kinds, key) => kinds.find(([k]) => k === key) || ["", "", () => true];
  const [kind, , shows] = one(SHOWS, show), [spot, , there] = one(spots, at);
  const column = COLUMNS.find(c => c.key === sort);
  const runs = all.filter(r => shows(r) && there(r) && like(r, find || ""));
  if (column) runs.sort(column.order);
  // Each button counts what a press on it would show, of what the other row of buttons leaves.
  const counted = (kinds, left) => kinds.map(([key, name, of]) => [key, name, all.filter(r => of(r) && left(r)).length]);
  const buttons = (what, chosen, kinds) => `<div class="seg">${kinds.map(([key, name, n]) => `<button class="${key === chosen ? "on" : ""}" data-${what}="${esc(key)}">${esc(name)}<i> ${count(n)}</i></button>`).join("")}</div>`;
  const some = counted(SHOWS, there).filter(([key, , n]) => n || key === kind || !key);
  const is = c => `c c-${c.key}${c.figure ? " fig" : ""}`;
  const heads = COLUMNS.map(c => `<button class="${is(c)}${c === column ? " on" : ""}" data-sort="${c.key}">${c.name}</button>`).join("");
  const cells = r => COLUMNS.filter(c => c.says).map(c => `<div class="${is(c)}">${c.says(r)}</div>`).join("");
  const rows = runs.map(r => pick({...r, line: last(r)}, chosen && r.key === chosen.key, "run", r.key, ...score(r), cells(r))).join("");
  const none = `<div class="note">${all.length ? "No run is like that." : "There are no runs yet."}</div>`;
  const found = runs.length === all.length ? `${count(all.length)} found` : `${count(runs.length)} of ${count(all.length)}`;
  const beside = chosen ? `<button class="mk" data-run="">All in a table</button>` : `<span>${found}${column ? "" : ", running first, then the newest"}</span>`;
  const flown = !chosen && model.state.flown ? clock(model.state.flown, model.flown) : "";
  return `<div class="p list"><div class="atop"><div><div class="h">Runs${beside}</div>
<div class="sift${spots.length ? " both" : ""}">${buttons("show", kind, some)}${spots.length ? buttons("at", spot, counted(spots, shows)) : ""}<input id="find" type="search" placeholder="Find a run" aria-label="Find a run" autocomplete="off" spellcheck="false" value="${esc(find || "")}"></div></div>${flown}</div>
<div class="scroll" data-keep="runs"><div class="pick heads">${heads}</div>${rows || none}</div></div>`;
}

function head(run) {
  const stat = (k, v) => `<div class="cell"><div class="k">${k}</div><div class="big">${v}</div></div>`;
  const row = name => (run.progress.find(r => r.name === name) || {}).value;
  const flown = (row("Flown so far") || "").split(" of flying")[0];
  return `<div class="p head"><div class="h">${esc(run.name)}<span>${esc(apart(run))}</span></div><div class="cells">
<div class="cell lead ${run.look}"><div class="k">${esc(run.tag)}</div><div class="big">${esc(run.banner)}</div></div>
${stat(run.of ? "Updates, of " + count(run.of) : "Updates", count(run.update))}${stat("Trained for", esc(row("Training for") || "–"))}${stat("Flown, all drones together", esc(flown || "–"))}</div></div>`;
}

// Some of its numbers, each from its first update to its last as a small curve beside its name.
function curves(run, measures) {
  const marks = run.marks.map(m => m.share), share = run.share ?? 1;
  return `<div class="sparks">${measures.map(m => `<div class="sp"><div><b>${esc(m.name)}</b><div class="k">${shown(run.now[m.key], m.digits)}${m.unit ? " " + esc(m.unit) : ""}</div></div>${spark(run.series[m.key] || [], 640, 40, COLOURS[m.key] || INK, marks, share, m.whole)}</div>`).join("")}</div>`;
}

// The numbers it prints.
function through(run) {
  return `<div class="h">Through the run<span>${run.marks.length ? "dashed lines: " + esc(run.marks.map(m => m.says.toLowerCase()).join("; ")) : "from its first update to its last"}</span></div>${curves(run, run.measures.filter(m => !m.inner))}`;
}

// Those of the learning itself, if it keeps a journal. They stand last: what its pilot came to
// is looked for first.
function learnt(run) {
  const inner = run.measures.filter(m => m.inner);
  return inner.length ? `<div class="h">How it learnt<span>from its journal: its updates between two lines, on average</span></div>${curves(run, inner)}` : "";
}

const in100 = (some, all) => Math.round(100 * some / all);

// Its tests, a row for each track. Where a row has no room it is a block, in which each number
// shows what it is. `here` is whether a flight can be asked for: on the dashboard's own computer.
function tests(run, here) {
  if (!run.result) return `<div class="h">Tested</div><div class="note">${run.alive ? "It is tested when its training is over." : "Its log has no tests."}</div>`;
  const flights = run.flights || {};
  const columns = ["Track", "Flew clean", "Best 3, middle", "Best 3, fastest", "Best lap", "Top speed", "Replay"];
  const rows = run.result.tracks.map(t => {
    const told = flights[t.circuit] && flights[t.circuit].replay;
    const replay = !told ? "" : told.state === "made" ? play({page: told.page, track: t.full}, "Play") : asking("replay", t.circuit, told, "Make one", here);
    const cells = [`<b>${count(t.finished)}</b> of ${count(t.drones)}`, `<b${t.beats.length ? ` class="good"` : ""}>${fix(t.run_s, 2)} s</b>`, `${fix(t.best_run_s, 2)} s`, `${fix(t.best_lap_s, 2)} s`, `${fix(t.fastest_mps, 1)} m/s`, replay];
    return `<div class="tr"><div><b>${esc(t.full)}</b></div>${cells.map((cell, i) => `<div><i>${columns[i + 1]}</i>${cell}</div>`).join("")}</div>`;
  }).join("");
  const beaten = run.result.tracks.filter(t => t.records.length).map(t => `${esc(t.title)}: ` + t.records.map(r => `${esc(r.who)} ${fix(r.s, 2)} s${t.beats.includes(r.who) ? ", beaten" : ""}`).join("; ")).join(" &nbsp;·&nbsp; ");
  const tested = run.result.tracks.map(t => t.full), more = (run.replays || []).filter(r => !tested.includes(r.track));
  const others = more.length ? `<div class="more"><span class="k">Replays on other tracks</span>${more.map(r => play(r, r.track)).join("")}</div>` : "";
  return `<div class="h">Tested<span>green: faster than a time to beat</span></div><div class="tests"><div class="tr hd">${columns.map(name => `<div>${name}</div>`).join("")}</div>${rows}${beaten ? `<div class="k">Times to beat for three laps in a row. ${beaten}</div>` : ""}${others}</div>`;
}

// Where its drones crashed in its test, flown again: a bar for each gate they were on the way to.
function crashes(run, here) {
  const flights = run.flights || {}, tracks = run.result ? run.result.tracks.filter(t => flights[t.circuit]) : [];
  if (!tracks.length) return "";
  const how = here ? "Its test is flown again on the processor, for some minutes. The graphics card is not used." : "That is asked for on the computer the dashboard runs on.";
  const blocks = tracks.map(t => {
    const p = flights[t.circuit].places, name = `<b class="nm">${esc(t.title)}</b>`;
    if (p.state !== "made") return `<div>${name}${asking("places", t.circuit, p, "Find where they crash", here)}<div class="k">${p.state === "failed" ? "" : how}</div></div>`;
    const most = Math.max(...p.gates), worst = p.gates.indexOf(most);
    const says = p.crashed ? `${count(p.crashed)} of ${count(p.drones)} crashed${most ? `, most on the way to gate ${worst + 1}` : ""}.` : `None of ${count(p.drones)} crashed.`;
    // Beside its own test's count: the two agree if the pilot is flown here as it was there.
    const check = `${count(p.finished)} flew clean, ${in100(p.finished, p.drones)} in 100. Its test: ${in100(t.finished, t.drones)} in 100.${p.gave_up ? ` ${p.gave_up} gave up.` : ""}`;
    return `<div><div>${name} &nbsp;${says}</div><div class="k">${check}</div>${strip(p.gates, 84)}</div>`;
  }).join("");
  return `<div class="h">Where they crash<span>its test flown again on the processor; a bar for each gate they were on the way to</span></div><div class="crashes">${blocks}</div>`;
}

function told(run) {
  // What a training that keeps a journal says of itself: its code, its starts and its command.
  // One on another machine that has none, as while it waits there, was sent there with a command.
  const from = run.origin ? `<div class="h">Where it came from<span>from its journal</span></div>${kv(run.origin.rows)}<div class="k">Started with</div><div class="code">${esc(run.origin.command)}</div>` : "";
  const sent = run.place && run.place.command && !from ? `<div class="k">Sent there with</div><div class="code">${esc(run.place.command)}</div>` : "";
  const there = run.place ? `<div class="h">Its machine<span>${esc(run.place.name)}, ${esc(run.place.heard)}</span></div>${kv(run.place.rows)}${sent}` : "";
  const files = run.files.map(f => ({name: f.what, value: `${f.name}, ${f.size}, ${f.written}`}));
  const error = run.error.length ? `<div class="h">The error it ended with</div><div class="code">${esc(run.error.join("\n"))}</div>` : "";
  return `<div class="p told"><div class="h">What it was told<span>yellow: what its sister runs were told otherwise</span></div><div class="scroll" data-keep="told">${kv(run.settings) || `<div class="note">It saved no settings.</div>`}${there}${from}
<div class="h">What it wrote</div>${kv(files)}${error}</div></div>`;
}

// The screen is all runs until one is chosen. Then it is that run, with a way back, and beside it
// the others in a list where there is the room.
export function runs(model) {
  const run = model.picks.run ? model.chosen : null, here = model.state.here;
  if (!run) return `<div class="main runs" id="runs">${list(model, null)}</div>`;
  return `<div class="main runs open" id="runs">${list(model, run)}<div class="col rest"><button class="back" data-run="">All runs</button>${head(run)}
<div class="col all"><div class="p through"><div class="scroll" data-keep="through">${through(run)}${tests(run, here)}${crashes(run, here)}${learnt(run)}</div></div>${told(run)}</div></div></div>`;
}
