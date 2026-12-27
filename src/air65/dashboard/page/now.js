// The Now screen: a list of the runs, and all there is to say of the one that is open. While it
// learns: how far it is, its numbers of this moment, a chart of one of them beside its sister runs,
// and whether it is healthy. Once it is over: how its pilot did in its tests, where its drones crash,
// and whether it is better than others. Its settings are in a drawer.

import {ACCENT, FAINT, GRN, QUIET, RED, SECOND, THIRD, YEL, asking, brief, chart, count, dot, esc, fix, flag, kv, part, percent, real, seg, shown, sized, spark, strip, sure} from "./draw.js";
import {lastHour} from "./computer.js";
import {behind, details, gone, lately} from "./details.js";
import {icon, mark} from "./icons.js";
import {clean, grouped, stands} from "./order.js";
import {big, little} from "./reading.js";

const LOOKS = {r: "bad", y: "warn", g: "good"};
const standing = run => { const {kind, share} = stands(run); return mark(kind, run.banner, share); };
const row = (run, name) => (run.progress.find(r => r.name === name) || {}).value;

// ---- The runs at the left.

function line(r, on) {
  const share = clean(r), comes = share != null ? percent(share) : r.alive ? percent(r.share) : "";
  const says = r.state === "failed" ? `<span class="bad">Failed</span>` : comes;
  return `<button class="pick${on ? " on" : ""}" data-watch="${esc(r.key)}"${on ? ` aria-current="true"` : ""} title="${esc(r.line)}">${standing(r)}<span class="long"><b>${esc(r.name)}</b>${r.machine ? ` <span class="s">${esc(r.machine)}</span>` : ""}</span><span class="comes">${says}</span></button>`;
}
const list = (runs, run) => `<section class="list" aria-label="Runs"><div class="hh"><h2>Runs</h2><button class="btn bare only" data-seek aria-label="Search">${icon("search", "small")}</button></div>
<div class="scroll" data-keep="runs">${grouped(runs).map(([name, some]) => `<div class="group"><span>${name}</span><span>${count(some.length)}</span></div>${some.map(r => line(r, r.key === run.key)).join("")}`).join("")}</div></section>`;

// Which run is open. Its name is a list of all of them where the runs have no column of their own.
function named(runs, run) {
  const option = r => `<option value="${esc(r.key)}"${r.key === run.key ? " selected" : ""}>${esc(r.key + (r.alive ? `, ${r.banner.toLowerCase()}` : ""))}</option>`;
  return `<h1 class="n3 cut">${esc(run.name)}</h1><select data-pick="watch" aria-label="The run that is open">${runs.map(option).join("")}</select>`;
}
function head(state, run, tab) {
  const over = !run.alive && !run.waits, left = row(run, "Time left"), ends = row(run, "Ends at about");
  const says = over ? `${run.banner} ${brief(run.heard)}` : run.alive && real(run.share) ? `${run.banner}, ${percent(run.share)}` : run.banner;
  const right = left ? `<b>${esc(left.replace(/^about /, ""))} left</b><span class="q">Ends ${esc(ends)}</span>`
    : over ? `${run.result ? seg([["", "Tests"], ["curves", "Curves"]], tab, "view", "What is shown of it") : ""}${run.result ? `<a class="btn" href="/flights#pilot=${encodeURIComponent(run.name)}">${icon("flights", "small")}Flights</a>` : ""}<a class="btn${run.result ? " main" : ""}" href="#tab=compare&compare=${encodeURIComponent([run.key, state.race?.made_by].filter((key, i, all) => key && all.indexOf(key) === i).join(","))}">${icon("compare", "small")}Compare</a>` : "";
  const place = run.place ? `<span class="q cut">on ${esc(run.place.name)}, ${esc(run.place.heard)}</span>` : "";
  return `<div class="hh top-of"><div class="whose-it">${standing(run)}${named(state.runs, run)}<span class="cut ${LOOKS[run.look] && run.look !== "g" && run.look !== "y" ? LOOKS[run.look] : "q"}">${esc(says)}</span>${place}</div><div class="to-do">${right}</div></div>`;
}

// ---- A run that learns, or was ended before its tests.

function far(run) {
  const why = run.why && run.state !== "failed" ? `<p class="why ${run.look === "r" ? "bad" : ""}">${esc(run.why)}</p>` : "";
  if (run.share == null) return why && `<section class="p far">${why}</section>`;
  const marks = run.marks.map(m => `<s style="left:${m.share * 100}%" title="${esc(m.says)}"></s>`).join(""), began = run.origin?.rows.find(r => r.name === "Began")?.value;
  return `<section class="p far"><div class="bar ${run.look === "r" ? "r" : ""}" role="progressbar" aria-label="How far it is" aria-valuemin="0" aria-valuemax="100" aria-valuenow="${Math.floor(run.share * 100)}"><i style="width:${run.share * 100}%"></i>${marks}</div>
<div class="under"><span>${esc(began ? brief(began) : row(run, "Training for") || "")}</span><span>${count(run.update)}${run.of ? ` of ${count(run.of)}` : ""}</span></div>
${why}</section>`;
}

// The numbers of this moment that matter most. The one that is pressed goes into the chart.
const FIRST = ["reward", "gates", "crashes", "gave_up", "loss", "speed"];
const full = c => c.unit === "a second" ? `${c.name} a second` : c.name;
function tiles(run, chosen) {
  const cells = FIRST.map(key => run.cells.find(c => c.key === key)).filter(Boolean).slice(0, 4);
  if (!cells.length) return "";
  return `<div class="tiles">${cells.map(c => {
    const {says, rows} = lately(run, c.key), told = behind(`now-${c.key}`, rows, says), went = gone(run, c.key);
    return `<button class="tile${c.key === chosen ? " on" : ""}" data-measure="${esc(c.key)}" aria-pressed="${c.key === chosen}"${told.marks}><span class="cut">${esc(full(c))}</span><span class="n"><b class="n2">${esc(c.value)}</b>${went ? `<em class="${went.good == null ? "q" : went.good ? "good" : "bad"}">${went.by}</em>` : ""}</span>${told.more}</button>`;
  }).join("")}</div>`;
}

// The number of a training that a chart shows, to choose. Those of the learning itself, which only a
// training that keeps a journal has, are a group of their own.
export function measured(measures, chosen) {
  const some = list => list.map(m => `<option value="${esc(m.key)}"${m.key === chosen ? " selected" : ""}>${esc(m.name)}</option>`).join("");
  const flying = measures.filter(m => !m.inner), inner = measures.filter(m => m.inner);
  const options = inner.length ? `<optgroup label="Flying">${some(flying)}</optgroup><optgroup label="Learning">${some(inner)}</optgroup>` : some(flying);
  return `<select data-pick="measure" aria-label="What the chart shows">${options}</select>`;
}
export const better = m => [m.unit, m.better ? m.better + " is better" : ""].filter(Boolean).join(", ");

// What the chart shows: a number of the open run and, behind it, of its sister runs. One of those
// stands out: the one that was pressed, or else what the run went on from.
function charted(run, picks) {
  const m = run.measures.find(x => x.key === picks.measure) || run.measures[0], own = run.look === "r" ? RED : ACCENT;
  const beside = run.beside.find(r => r.key === picks.beside) || run.beside.find(r => r.key === run.parent) || run.beside[0];
  const others = run.beside.filter(r => r !== beside).map(r => ({run: r, colour: FAINT, width: 1})), first = beside ? [{run: beside, colour: QUIET, width: 1.6}] : [];
  const lines = m ? [{run, colour: own, width: 2.2}, ...first, ...others].map(({run: r, colour, width}) => ({xs: r.series.update, ys: r.series[m.key] || [], colour, width, name: r.name})) : [];
  return {m, own, beside, lines, xMax: Math.max(run.of || 0, ...lines.map(l => l.xs[l.xs.length - 1] || 0), 1)};
}
function curve(run, picks, sizes) {
  const {m, own, beside, lines, xMax} = charted(run, picks);
  if (!m) return `<section class="p curve"><div class="empty">${icon("training")}<b>No numbers yet</b></div></section>`;
  const marks = run.of ? run.marks.map(k => ({x: k.share * run.of, says: k.says})) : [];
  const others = run.beside.map(o => `<button data-beside="${esc(o.key)}" aria-pressed="${o === beside}" title="${esc(o.tries.join(", "))}"><i class="dot"></i>${esc(o.name)}</button>`).join("");
  return `<section class="p curve"><div class="ways">${measured(run.measures, m.key)}<div class="legend"><b><i class="dot" style="background:${own}"></i>${esc(run.name)}</b>${others}</div><span class="q cut" title="${esc(m.says)}">${esc(better(m))}</span></div>
<div class="fit" data-fit="curve" data-read="curve">${chart({...sized(sizes, "curve", 660, 416), lines, xMax, marks, whole: m.whole})}</div></section>`;
}

// ---- A run that was tested.

const stat = (name, value) => `<div class="tile"><span class="cut">${name}</span><span class="n"><b class="n2">${esc(value)}</b></span></div>`;
const totals = run => `<div class="tiles">${stat("Flew clean", percent(clean(run)))}${stat("Trained for", row(run, "Training for") || "–")}${stat("Flown", row(run, "Flown so far") || "–")}${stat("Updates", count(run.update))}</div>`;

// How its pilot did, track by track. Behind each number is more of it.
function tests(run) {
  const rows = run.result.tracks.map(t => {
    const more = details(t), human = t.records.map(r => `Best human ${fix(r.s, 2)} s`).join(", ");
    const cell = (i, says, look = "") => { const told = behind(`${t.circuit}-${i}`, more[i]); return `<div class="c c${i} ${look}"${told.marks}>${says}${told.more}</div>`; };
    return `<div class="tr"><b class="cut" title="${esc([t.full, t.gates ? `${t.gates} gates a lap` : "", human].filter(Boolean).join(", "))}">${esc(t.title)}</b>${cell(0, part(t.share, `${fix(100 * t.share, 1)} %`, sure(t.share)))}${cell(1, `${fix(t.run_s, 2)} s`, t.beats.length ? "good" : "")}${cell(2, `${fix(t.best_run_s, 2)} s`)}${cell(3, `${fix(t.best_lap_s, 2)} s`)}<div class="c q speed">${fix(t.fastest_mps, 1)} m/s</div></div>`;
  }).join("");
  const {drones, laps} = run.result.tracks[0] || {};
  return `<section class="p tests"><div class="h"><h2>Tests</h2><span class="s">${drones ? `${count(drones)} drones, ${laps} laps` : ""}</span><span class="s key"><i class="dot" style="background:${GRN}"></i>Faster than the best human</span></div>
<div class="tr hd"><span>Track</span><span>Flew clean</span><span class="c1">Middle, 3 laps</span><span class="c2">Fastest</span><span class="c3">Best lap</span><span class="speed">Top speed</span></div>${rows}</section>`;
}

// Where its drones crashed on one of the tracks, flown again: a bar for each gate they were on the way to.
function crashes(run, chosen, here) {
  const flights = run.flights || {}, tracks = run.result.tracks.filter(t => flights[t.circuit]);
  if (!tracks.length) return "";
  const t = tracks.find(t => t.circuit === chosen) || tracks.find(t => flights[t.circuit].state === "made") || tracks[0], told = flights[t.circuit];
  const choice = `<select data-pick="track" aria-label="Track">${tracks.map(x => `<option value="${esc(x.circuit)}"${x === t ? " selected" : ""}>${esc(x.title)}</option>`).join("")}</select>`;
  let says = "", shows;
  if (told.state === "made") {
    const most = Math.max(...told.gates), in100 = (some, all) => Math.round(100 * some / all);
    says = told.crashed ? `${count(told.crashed)} of ${count(told.drones)}${most ? `, most before gate ${told.gates.indexOf(most) + 1}` : ""}` : `None of ${count(told.drones)}`;
    // Beside its own test's count: the two agree if the pilot is flown here as it was there.
    says += `<span class="again"> ${in100(told.finished, told.drones)} in 100 clean, in its test ${in100(t.finished, t.drones)}${told.gave_up ? `, ${told.gave_up} gave up` : ""}</span>`;
    shows = strip(told.gates);
  } else shows = `<div class="empty">${asking(t.circuit, told, here)}${here || told.state !== "none" ? "" : `<span class="s">Only on the dashboard's own computer</span>`}</div>`;
  return `<section class="p crashes"><div class="h"><h2>Where they crash</h2>${choice}</div>${says ? `<div class="q s">${says}</div>` : ""}${shows}</section>`;
}

// Its numbers from the first update to the last, each as a small curve.
const COLOURS = {reward: ACCENT, gates: ACCENT, crashes: YEL, gave_up: YEL, spread: GRN, step: GRN, speed: SECOND, loss: ACCENT, change: GRN, foreseen: ACCENT, held: GRN, miss: YEL, pull: THIRD};
const colour = m => COLOURS[m.key] || ACCENT;
function through(run) {
  const marks = run.marks.map(m => m.share), share = run.share ?? 1;
  const small = m => `<div class="sp"><div class="between"><span class="q s" title="${esc(m.says)}">${esc(m.name)}</span><b class="s">${shown(run.now[m.key], m.digits)}</b></div><div data-read="${esc(m.key)}">${spark(run.series[m.key] || [], 400, 48, colour(m), marks, share, m.whole)}</div></div>`;
  const flying = run.measures.filter(m => !m.inner), inner = run.measures.filter(m => m.inner);
  return `<section class="p through"><div class="h"><h2>Through the run</h2></div><div class="sparks">${flying.map(small).join("")}${inner.length ? `<h3 class="q s">How it learnt</h3>${inner.map(small).join("")}` : ""}</div></section>`;
}

// The curves of this screen for reading.js, by what their boxes are marked with.
const showsTests = (run, picks) => run.result && !run.checks.length && picks.view !== "curves";
export function plots(model) {
  const {run, picks} = model;
  if (!run) return {};
  if (showsTests(run, picks)) return Object.fromEntries(run.measures.map(m => [m.key, little(run, m, colour(m), "sparks")]));
  const {m, lines, xMax} = charted(run, picks);
  return m ? {curve: big(lines, xMax, m)} : {};
}

// ---- What stands beside and below.

function healthy(run) {
  const bad = run.checks.filter(c => !c.ok).length;
  const checks = [...run.checks].sort((a, b) => a.ok - b.ok).map(c => {
    const told = behind(`check-${run.checks.indexOf(c)}`, [], c.says);
    return `<div class="chk${c.ok ? "" : " ill"}"${told.marks}>${mark(c.ok ? "ok" : "no", c.ok ? "Well" : "To look at")}<span>${esc(c.name)}</span><span class="q cut">${esc(c.value ?? "")}</span>${told.more}</div>`;
  }).join("");
  return `<section class="p healthy"><div class="h"><h2>Checks</h2><span class="${bad ? "bad" : "good"}">${bad ? `${bad} to look at` : `${run.checks.length} of ${run.checks.length}`}</span></div>${checks}</section>`;
}

// How a finished run did against what it went on from and against its sister runs: on each track,
// how many flew clean, and behind that what it comes to.
const WAYS = {1: "ok", 0: "cut", "-1": "no"};
export function judged(own, a, id) {
  if (!a.judged) return `<p class="q s">They flew no track in common</p>`;
  if (a.judged.why) return a.judged.why.map(t => `<p class="q s">${esc(t.title)}: ${esc(t.says)}</p>`).join("");
  return a.judged.tracks.map(t => {
    const mine = own.find(x => x.circuit === t.circuit), its = a.tracks?.[t.circuit], told = behind(`${id}-${t.circuit}`, [], t.says);
    return `<div class="chk"${told.marks}>${mark(WAYS[Math.sign(t.finish || t.speed || 0)], t.says)}<span>${esc(t.title)}</span><span class="q cut">${mine && its ? `${Math.round(100 * mine.share)}, not ${Math.round(100 * its.share)} %` : esc(t.says)}</span>${told.more}</div>`;
  }).join("");
}
function against(run) {
  const {against: some, counted} = run.result, own = run.result.tracks;
  if (!some.length) return `<section class="p healthy"><div class="h"><h2>Is it better?</h2></div><p class="q s">No tested run to compare it with</p></section>`;
  const word = a => { const j = a.judged; return flag(j ? j.look : "n", j ? j.word : "Not comparable"); };
  const than = a => `${esc(a.judged ? a.judged.than : "with")} <b>${esc(a.name)}</b>`;
  const others = some.slice(1).map((a, i) => `<details class="judged" data-than="${esc(a.key ?? a.name)}"><summary>${word(a)}<span class="long" title="${esc(a.what)}">${than(a)}</span>${icon("down", "small")}</summary>${judged(own, a, `than-${i + 1}`)}</details>`).join("");
  return `<section class="p healthy"><div class="h"><h2>Is it better?</h2>${word(some[0])}</div><p class="q s than">${than(some[0])}, ${esc(some[0].what)}</p>${judged(own, some[0], "than-0")}${counted ? `<p class="q s counted">${esc(counted)}</p>` : ""}${others}</section>`;
}

// The rows that say what a run is, and those that say how it goes.
const GOES = ["Training for", "Last heard from", "Flown so far"];
const goes = run => { const speed = run.cells.find(c => c.key === "speed"); return [...run.progress.filter(r => GOES.includes(r.name)).map(r => ({...r, value: brief(r.value)})), ...speed ? [{name: "Speed", value: `${speed.value} ${speed.unit}`}] : []]; };
const about = run => `<section class="p what"><div class="h"><h2>Run</h2>${run.settings.length || run.files.length || run.place?.command ? `<button class="link" data-settings>Settings</button>` : ""}</div>${kv(goes(run))}${kv(run.facts)}</section>`;

// An event in few words: of tests, how many flew clean in all.
const short = says => says.replace(/: ([\d, and]+) of ([\d,]+) flew clean$/, (_, flew, of) => { const all = flew.match(/\d{1,3}(,\d{3})*/g).map(n => +n.replace(/,/g, "")); return `, ${percent(all.reduce((a, b) => a + b) / all.length / +of.replace(/,/g, ""))} clean`; });
const happened = state => `<section class="p happened"><div class="h"><h2>What happened</h2></div><div class="scroll" data-keep="events">${state.events.map(e => `<div class="ev"><time class="q">${esc(brief(e.at))}</time>${e.look === "r" ? dot("r") : ""}<span class="cut" title="${esc(e.says)}">${esc(short(e.says))}</span></div>`).join("") || `<p class="q s">Nothing yet</p>`}</div></section>`;

const numbersOf = (state, run) => (run.machine && run.alive ? run.chips : state.chips) || [];
function card(state, run) {
  const chips = numbersOf(state, run), drawn = lastHour(chips), of = name => chips.find(c => c.name === name)?.value.replace(" busy", "") || "";
  return drawn && `<section class="p card"><div class="h"><h2>Card</h2><span><i class="hot">${esc(of("Card"))}</i> <i class="warn">${esc(of("Card heat"))}</i></span></div>${drawn}</section>`;
}
const HAS = {y: "warn", r: "bad"};
function computer(state, run) {
  const chips = numbersOf(state, run).filter(c => !["Card", "Card heat"].includes(c.name)), others = state.machines || [], {place} = run;
  const rows = chips.map(c => `<div class="kv"><span>${esc(c.name)}</span><b class="${HAS[c.look] || ""}">${esc(c.value)}</b></div>`).join("");
  // It may be a game, or a program of somebody else's.
  const taken = state.card_in_use && !state.runs.some(r => r.alive && !r.machine) ? `<p class="s warn">Something else uses the card</p>` : "";
  return (rows || place || taken ? `<section class="p machine"><div class="h"><h2>${place ? esc(place.name) : "Computer"}</h2></div>${taken}${rows}${place ? kv(place.rows) : ""}</section>` : "")
    + (others.length ? `<section class="p machine"><div class="h"><h2>Machines</h2></div>${kv(others)}</section>` : "");
}

// The error it ended with, which comes before all else, or the last it printed.
function ended(run) {
  if (!run.error.length) return run.said.length ? `<section class="p said"><div class="h"><h2>The last it printed</h2></div><div class="code scroll" data-keep="said">${esc(run.said.join("\n"))}</div></section>` : "";
  return `<section class="p said"><div class="h"><h2 class="cut" title="${esc(run.why)}">${esc(run.error.at(-1).split(":")[0].split(".").at(-1))}</h2><button class="btn main" data-copy="error">${icon("copy", "small")}Copy error</button></div><div class="code scroll" data-keep="said">${run.error.map((l, i) => i === run.error.length - 1 ? `<b>${esc(l)}</b>` : esc(l)).join("\n")}</div></section>`;
}

// ---- What it was told, in a drawer.

export function settings(run, shows) {
  const told = shows === "tried" ? run.settings.filter(r => r.tried) : run.settings, tried = run.settings.filter(r => r.tried).length;
  const choice = tried ? `<select data-pick="told" aria-label="Which settings"><option value="">All settings</option><option value="tried"${shows === "tried" ? " selected" : ""}>Other than its sister runs (${tried})</option></select>` : "";
  const command = text => `<div class="code">${esc(text)}<button class="btn bare only" data-copy="command" aria-label="Copy the command">${icon("copy", "small")}</button></div>`;
  const from = run.origin ? `<div class="h"><h2>Where it came from</h2></div>${kv(run.origin.rows)}${command(run.origin.command)}` : "";
  const there = run.place ? `<div class="h"><h2>${esc(run.place.name)}</h2><span class="s">${esc(run.place.heard)}</span></div>${kv(run.place.rows)}${run.place.command && !from ? command(run.place.command) : ""}` : "";
  const files = run.files.map(f => `<div class="kv"><span title="${esc(f.what)}">${esc(f.name)}</span><b>${esc(f.size)}, ${esc(brief(f.written))}</b></div>`).join("");
  return `<div class="body"><div class="h"><h2>Told</h2>${choice}</div><div class="ruled">${kv(told) || `<p class="q">It saved no settings</p>`}</div>${there}${from}${files ? `<div class="h"><h2>What it wrote</h2></div>${files}` : ""}</div>`;
}
export const command = run => run.origin?.command || run.place?.command || "";

// ----

export function now(model) {
  const {state, run, picks, sizes} = model;
  if (!run) return `<div class="empty">${icon("training")}<b>No trainings found</b><span>Nothing in ${esc((state.folders || []).join(" or "))} yet</span></div>`;
  const over = showsTests(run, picks), low = over ? `${crashes(run, picks.track, state.here)}${through(run)}` : `${happened(state)}${card(state, run)}`;
  const middle = over ? totals(run) + tests(run) : ended(run) + far(run) + tiles(run, (run.measures.find(x => x.key === picks.measure) || run.measures[0])?.key) + curve(run, picks, sizes);
  const beside = `${run.checks.length ? healthy(run) : run.result ? against(run) : ""}${about(run)}${over ? happened(state) : computer(state, run)}`;
  return `<div class="page now" id="now">${list(state.runs, run)}<div class="mid" data-keep="mid">${head(state, run, picks.view || "")}${middle}<div class="low">${low}</div></div><aside class="rail" data-keep="rail">${beside}</aside></div>`;
}
