// The Now screen: a list of the runs at the left, and all there is to say of the one that is open.
// While it learns: a chart of one of its numbers against the run it goes on from, how far it is by the
// clock, its numbers of this moment, and in one line whether it is healthy. Once it is over: how its pilot
// did in its tests, where its drones crash, and whether it is better than others. Its settings are in a
// drawer.

import {CYAN, FAINT, GREEN, HUES, LILAC, LIME, ORANGE, PINK, RED, VIOLET, apart, brief, chart, count, esc, fix, kv, nearest, percent, real, shorter, shown, signed, sized, spark, stacks, strip, sure, tenth} from "./draw.js";
import {KEY, atWork, lastHour, named} from "./computer.js";
import {behind, details, gone, lately} from "./details.js";
import {icon, mark} from "./icons.js";
import {clean, grouped, like, saying, stands} from "./order.js";
import {bar, big, button, cells, chip, field, flag, head, keys, link, panel, plate, slats, split, stage, stat, tabs, title} from "./plates.js";
import {plotted} from "./reading.js";

const row = (run, name) => (run.progress.find(r => r.name === name) || {}).value;
const race = state => state.race?.made_by || state.race?.name;

// ---- The runs at the left.

// How a run stands, as [a number, what it is of]: how many of its drones flew clean, or how far it is.
export const stood = r => real(clean(r)) ? [Math.floor(100 * clean(r) + 1e-9), "% clean"] : r.waits || r.share == null ? ["–", ""] : [Math.floor(100 * r.share + 1e-9), "% done"];
// And when: how long it still takes, or how it ended.
export function whenever(r) {
  if (r.waits) return "waits";
  if (r.state === "out of touch") return `heard ${brief(r.heard)}`;
  if (r.alive) return r.left ? `${r.left} left` : r.banner.toLowerCase();
  return r.state === "finished" ? r.heard : `${r.state === "failed" ? "failed" : "cut short"} ${brief(r.heard)}`;
}
// A small curve of how it went, drawn only as far across as the run came.
export const went = (r, colour = "currentColor") => r.curve?.length > 1 ? spark(r.curve, 48, 26, colour, r.alive || r.tests.length === 0 ? Math.min(1, r.share ?? 1) : 1) : `<i class="none"></i>`;
// Whether a training made the standard pilot, the one that Fly uses.
export const isStandard = (r, state) => state.race?.key ? state.race.key === r.key : race(state) === r.name && !r.machine;
export const standard = (r, state) => isStandard(r, state) ? flag("green", "Standard") : "";

function line(r, state, on) {
  const [n, of] = stood(r), ill = r.look === "r" ? " bad" : "";
  return `<button class="pick${on ? " on" : ""}" data-watch="${esc(r.key)}"${on ? ` aria-current="true"` : ""} title="${esc(r.line)}">${went(r)}<span class="who"><span class="line">${title(r.name)}</span><span class="cut s${ill}">${esc([isStandard(r, state) && "Standard", whenever(r), r.machine].filter(Boolean).join(", "))}</span></span><span class="how"><b class="big">${n}</b><span class="s">${of}</span></span></button>`;
}
function list(state, run, find) {
  const all = state.runs, some = find ? all.filter(r => like(saying(r), find)) : all;
  return panel("list", "Pilots", "indigo", some.length === all.length ? count(all.length) : `${count(some.length)} of ${count(all.length)}`, `<div class="seeks">${field("find", "Find a pilot", find)}${button("All pilots", ` data-tab="pilots" title="All that was trained, and how each flies"`, {look: "small", sign: "2"})}</div>
<div class="scroll" data-keep="runs">${grouped(some).map(([name, those]) => `<div class="group"><span>${name}</span><span>${count(those.length)}</span></div>${those.map(r => line(r, state, r.key === run?.key)).join("")}`).join("") || `<div class="empty">${icon("search")}<b>No pilot is like that</b></div>`}</div><div class="foot">${keys([["j k", "move"], ["Enter", "open"]])}</div>`);
}

// ---- What goes on, in one word.

function state_of(run) {
  const done = run.share == null ? "" : percent(run.share), over = !run.alive && !run.waits;
  return plate({word: run.banner, colour: HUES[run.look] || "grey", name: run.name, value: run.result ? `${tenth(clean(run))} %` : over && done ? `at ${done}` : done, more: run.why || run.line});
}
const lasted = hours => { const m = Math.round(60 * hours); return m < 60 ? `${m} min` : `${Math.floor(m / 60)} h ${String(m % 60).padStart(2, "0")}`; };

// ---- The large chart: one number of the run, and behind it that of the runs it is held against.

const FIRST = ["reward", "loss", "gates", "crashes", "gave_up", "speed"];  // those with a tab of their own
const COLOURS = {reward: LIME, gates: CYAN, crashes: RED, gave_up: ORANGE, spread: VIOLET, step: PINK, speed: GREEN, loss: LIME, change: GREEN, foreseen: CYAN, held: PINK, miss: ORANGE, pull: VIOLET};
const NAMES = {[LIME]: "lime", [CYAN]: "cyan", [RED]: "red", [ORANGE]: "orange", [VIOLET]: "violet", [PINK]: "pink", [GREEN]: "green"};
const hue = m => NAMES[COLOURS[m.key]] || "cyan";
const full = m => m.unit === "a second" ? `${m.name} a second` : m.name;

// The number of a training that a chart shows, to choose: the ones that matter most as tabs, and the
// others behind "More", each with how it is now against the highest it was. "More" keeps its name when one
// of them is shown, so that the row of tabs never changes its width: the panel's head says which it is.
export function measured(measures, chosen, of = null) {
  const tab = m => `<button data-measure="${esc(m.key)}" aria-pressed="${m.key === chosen}">${esc(m.name)}</button>`;
  const first = FIRST.map(key => measures.find(m => m.key === key)).filter(Boolean), more = measures.filter(m => !first.includes(m)), other = more.find(m => m.key === chosen);
  const menu = more.length ? `<details class="menu" data-menu><summary class="${other ? "on" : ""}">More${icon("down", "small")}</summary><div popover="manual"><p class="between"><b>More curves</b><span class="q">now</span></p>${more.map(m => `<button data-measure="${esc(m.key)}" aria-pressed="${m.key === chosen}"><span class="cut">${esc(m.name)}</span>${of ? bar(high(of, m), hue(m)) : ""}<b class="big">${of ? shown(of.now[m.key], m.digits) : ""}</b></button>`).join("")}</div></details>` : "";
  return `<div class="seg" role="group" aria-label="What the chart shows">${first.map(tab).join("")}${menu}</div>`;
}
// How high a number is now against the highest of its curve, or against twice its aim, if it has one: early
// in a training such a number may be many times what it is ever after.
const high = (run, m) => { if (m.aim) return (run.now[m.key] ?? 0) / (2 * m.aim); const most = Math.max(...(run.series[m.key] || []).filter(real).map(Math.abs)); return most > 0 ? Math.abs(run.now[m.key] ?? 0) / most : 0; };
export const better = m => [m.unit, m.better ? `${m.better} is better` : ""].filter(Boolean).join(", ");

// What it is held against: the run that was picked or else the one it went on from, and one more.
function charted(run, picks) {
  const m = run.measures.find(x => x.key === picks.measure) || run.measures[0];
  const beside = run.beside.find(r => r.key === picks.beside) || run.beside.find(r => r.name === run.parent) || run.beside[0], other = run.beside.find(r => r !== beside);
  const lines = m ? [{run, width: 4}, ...beside ? [{run: beside, colour: LILAC, width: 2.2}] : [], ...other ? [{run: other, colour: FAINT, width: 1.8}] : []].map(({run: r, colour = LIME, width}) => ({xs: r.series.update, ys: r.series[m.key] || [], colour, width, name: r.name, key: r.key})) : [];
  return {m, lines, xMax: Math.max(run.of || 0, ...lines.map(l => l.xs[l.xs.length - 1] || 0), 1)};
}
// What stands over the chart: the number now, with its best, and what the others had at the same update.
function values(run, {m, lines}, picks, state) {
  const {xs, ys} = lines[0], known = ys.map((_, i) => i).filter(i => real(ys[i])), end = known.at(-1), say = v => shown(v, m.digits);
  if (end == null) return "";
  const now = real(run.now[m.key]) ? run.now[m.key] : ys[end], top = known.map(i => ys[i]).reduce((a, b) => m.better === "lower" ? Math.min(a, b) : Math.max(a, b));
  const own = run.look === "r" ? "red" : run.look === "w" ? "orange" : "lime", plates = [[`${run.name}, ${run.alive ? run.state === "out of touch" ? "last" : "now" : "at last"}`, say(now), own, m.better ? `best ${say(top)}` : ""]];
  const here = lines.slice(1).map(l => { const i = nearest(l.xs, l.ys, xs[end]); return i < 0 ? null : l.ys[i]; });
  const choice = `<select data-pick="beside" aria-label="The training it is held against">${run.beside.map(o => `<option value="${esc(o.key)}"${o.key === lines[1]?.key ? " selected" : ""}>${esc(o.name)} here</option>`).join("")}</select>`;
  if (lines[1]) plates.push([null, real(here[0]) ? say(here[0]) : "–", "lilac", race(state) === lines[1].name ? "standard" : "", choice]);
  if (lines[2] && real(here[1])) plates.push([`${lines[2].name} here`, say(here[1]), "dim"]);
  if (m.key === "gates" && now > 0) plates.push(["One gate every", fix(1 / now, 2), "dim", "s"]);
  if (m.key === "crashes" && now > 0) plates.push(["One crash every", fix(1 / now, 0), "dim", "s"]);
  return `<div class="values">${plates.map(([name, value, look, unit = "", pick]) => `<div class="value ${look}">${pick || `<span>${esc(name)}</span>`}${big(value, unit)}</div>`).join("")}</div>`;
}
// Where the curve ends while there is more to come, or was to come.
const ENDS = {failed: ["Failed at update", RED, true], stopped: ["Stopped at", ORANGE], ended: ["Ended at", ORANGE], stalled: ["Silent since", RED, true], "out of touch": ["Last heard at", ORANGE]};
function comes(run, m) {
  if (!run.of || run.update >= run.of) return null;
  const [says, colour, over = false] = ENDS[run.state] || ["", LIME];
  return {x: run.update, tag: says ? `${says} ${count(run.update)}` : shown(run.now[m.key], m.digits), colour, over, says: run.alive ? `${count(run.of - run.update)} updates to go` : ""};
}
const VIEWS = [["", "Tests"], ["curves", "Curves"]];
function curve(run, picks, sizes, state) {
  const all = charted(run, picks), {m, lines, xMax} = all, view = run.result ? tabs(VIEWS, "curves", "view", "What is shown of it") : "";
  if (!m) return stage("curve", "Curves", "cyan", "", view, `<div class="empty">${icon("training")}<b>No numbers yet</b><span>${esc(run.why || "The first come within a minute or two")}</span></div>`);
  const marks = run.of ? run.marks.map(k => ({x: k.share * run.of, says: k.says})) : [];
  return stage("curve", esc(m.name), "cyan", `<span title="${esc(m.says)}">${esc(m.unit || m.says)}</span>`, view + measured(run.measures, m.key, run), `${values(run, all, picks, state)}
<div class="fit" data-fit="curve" data-read="curve">${chart({...sized(sizes, "curve", 836, 350), lines, xMax, marks, whole: m.whole, ends: comes(run, m)})}</div>`);
}

// ---- How far it is.

const S_A_DAY = 86400;
// What a clock on the wall says so many hours from now. The time of the state is the computer's own,
// so that the page says the same wherever it is open.
function clocked(time, hours) {
  const [h, m, s = 0] = time.split(" ").at(-1).split(":").map(Number), at = (((h * 3600 + m * 60 + s + hours * 3600) % S_A_DAY) + S_A_DAY) % S_A_DAY;
  return `${String(Math.floor(at / 3600)).padStart(2, "0")}:${String(Math.floor(at / 60) % 60).padStart(2, "0")}`;
}
// When it began, as the panel of the run says it too.
const began_at = run => brief(run.origin?.rows.find(r => r.name === "Began")?.value || "");
// The times of one that is over: when it began, and when it ended, where it had come to.
function ended(run, share) {
  const began = began_at(run), whole = share >= 1, near = share < .5;
  return `${near && began ? "" : `<span class="lab first" style="left:0">${esc(began)}${began && "<br>Began"}</span>`}<span class="lab ${whole ? "last" : near ? "own" : "own back"}" style="left:${(100 * Math.min(1, share)).toFixed(2)}%">${esc(brief(run.heard))}<br>${near && began ? `<em>began ${esc(began)}</em>` : "Ended"}</span>`;
}
function far(run, state) {
  if (run.share == null || !real(run.hours)) return "";
  const goes = run.alive && real(run.left_s), left = goes ? run.left_s / 3600 : 0, over = !run.alive, share = goes ? run.hours / (run.hours + left || 1) : over && run.share >= 1 ? 1 : run.share;
  const ends = row(run, "Ends at about")?.slice(0, 5), saved = run.checks.find(c => c.name === "Saved lately")?.value;
  const facts = goes ? [["Left", ...split(lasted(left))], ["Ends", ends]] : [["Trained", ...split(lasted(run.hours))], ["Each", run.update ? fix(3600 * run.hours / run.update, 1) : "–", "s"]];
  // Each time takes up to a fifth of the width, on a phone. That of now stands beside its line.
  const back = share > .7, beside = share + (back ? -.1 : .1), says = share > .17 && share < .85;
  // The first one names its day when that was not today: it then takes the room of the next one too.
  const quarter = i => clocked(state.time, -run.hours + i * (run.hours + left) / 4), first = began_at(run) || quarter(0), marks = goes ? [0, 1, 2, 3, 4].filter(i => i === 0 || i === 4 || (!says || Math.abs(i / 4 - beside) > .19) && !(i === 1 && first.length > 5)) : [];
  const clock = goes ? marks.map(i => `<span class="lab${i === 4 ? " last" : i ? "" : " first"}" style="left:${25 * i}%">${i === 4 ? ends : i ? quarter(i) : esc(first)}${i === 0 ? "<br>Began" : i === 4 ? "<br>Tests" : ""}</span>`).join("") + (!says ? "" : `<span class="lab own${back ? " back" : ""}" style="left:${(100 * share).toFixed(2)}%">${clocked(state.time, 0)}${saved ? `<br><em>saved ${esc(saved)}</em>` : ""}</span>`) : ended(run, share);
  return panel("far", over ? "How it went" : "How far", over ? "green" : "lime", "", `<div class="in"><div class="came"><div class="line"><b class="big huge">${count(run.update)}</b><span>${run.of ? `<b>of ${count(run.of)}</b><br>` : ""}<span class="q">updates</span></span></div><div class="stats">${facts.map(([name, n, unit]) => stat(name, n, unit)).join("")}</div></div>
<div class="clocked" role="progressbar" aria-label="How far it is" aria-valuemin="0" aria-valuemax="100" aria-valuenow="${Math.floor(run.share * 100)}"><div class="way">${cells(share)}${share < 1 ? `<s style="left:${(100 * share).toFixed(2)}%"></s>` : ""}</div><div class="times">${clock}</div></div></div>`);
}

// ---- The numbers of this moment. The one that is pressed goes into the chart.

const TILES = ["gates", "crashes", "gave_up", "speed", "loss"];
function tiles(run, chosen) {
  const some = TILES.map(key => run.measures.find(m => m.key === key)).filter(Boolean).slice(0, 4);
  return some.length ? `<div class="tiles">${some.map(m => {
    const {says, rows} = lately(run, m.key), told = behind(`now-${m.key}`, rows, says), by = gone(run, m.key), value = `${shown(run.now[m.key], m.digits)}`, unit = m.key === "speed" ? "M" : "";
    return `<button class="tile ${hue(m)}${m.key === chosen ? " on" : ""}" data-measure="${esc(m.key)}" aria-pressed="${m.key === chosen}"${told.marks}><span class="cut">${esc(m.key === "speed" ? "Steps a second" : full(m))}</span><em class="${by?.good == null ? "q" : by.good ? "good" : "bad"}">${by && run.alive ? by.by : ""}</em>${big(value, unit)}${stacks(run.series[m.key] || [], `var(--${hue(m)})`)}${told.more}</button>`;
  }).join("")}</div>` : "";
}
// What only a training that keeps a journal says of its learning, or else the two numbers of it that
// every one prints: each against the highest it was.
const NOTES = {foreseen: "1 is fully", held: "of choices", miss: "squared", pull: "not to grow", spread: "", step: ""};
function learning(run, chosen) {
  const inner = run.measures.filter(m => m.inner), some = (inner.length ? inner : run.measures.filter(m => m.key === "spread" || m.key === "step")).slice(0, 5);
  return some.length ? `<div class="tiles">${some.map(m => {
    const {says, rows} = lately(run, m.key), told = behind(`learns-${m.key}`, rows, says);
    return `<button class="tile learnt ${hue(m)}${m.key === chosen ? " on" : ""}" data-measure="${esc(m.key)}" aria-pressed="${m.key === chosen}"${told.marks}><span class="cut">${esc(m.name)}</span><em class="q">${m.aim ? `aim ${m.aim}` : NOTES[m.key] ?? ""}</em>${big(shown(run.now[m.key], m.digits))}${bar(high(run, m), hue(m), m.aim ? .5 : null)}${told.more}</button>`;
  }).join("")}</div>` : "";
}
// Both in one place, one of them at a time.
const PARTS = {"": ["Numbers", "cyan", tiles], inner: ["Learning", "violet", learning]};
function moment(run, picks, chosen) {
  const some = Object.entries(PARTS).map(([key, [name, colour, draws]]) => ({key, name, colour, body: draws(run, chosen)})).filter(p => p.body), on = some.find(p => p.key === picks.moment) || some[0], silent = run.state === "out of touch";
  if (!on) return "";
  const right = on.key ? "of their highest" : !run.alive ? "at its end" : silent ? `of ${esc(brief(run.heard))}` : "change in ten minutes";
  return `<section class="p moment${silent ? " silent" : ""}"><div class="h views ${on.colour}">${tabs(some.map(p => [p.key, p.name]), on.key, "moment", "Which of its numbers")}<i class="hatch ${on.colour}"></i><div class="right"><span class="cut">${right}</span></div></div>${on.body}</section>`;
}

// ---- A run that was tested.

// Which of its tracks is looked at more closely.
const looked = (run, picks) => run.result.tracks.find(t => t.circuit === picks.track) || run.result.tracks[0];
const MANY = 6;  // tracks, from which on each has less room
function tests(run, picks) {
  const {tracks, against: some} = run.result, {drones, laps} = tracks[0] || {}, on = looked(run, picks), other = held(run, picks);
  const columns = tracks.map(t => {
    const more = details(t), told = behind(`test-${t.circuit}`, more[0]), human = t.records[0]?.s, its = other?.tracks?.[t.circuit]?.share, longest = 1.1 * Math.max(t.run_s || 0, human || 0);
    const by = real(human) && real(t.run_s) ? t.run_s - human : null;
    return `<button class="track${t === on ? " on" : ""}" data-track="${esc(t.circuit)}" aria-pressed="${t === on}" title="${esc(t.full)}"${told.marks}><b class="cut">${esc(t.title)}</b><span class="${sure(t.share)} share">${big(tenth(t.share), "%")}</span>
<div class="heap">${slats(t.share, sure(t.share) === "red" ? "red" : sure(t.share) === "orange" ? "orange" : "tall")}${real(its) ? `<s style="bottom:${(100 * its).toFixed(1)}%"><i class="flag lilac">${esc(other.name)} ${Math.floor(100 * its + 1e-9)}</i></s>` : ""}</div>
<span class="s">${t.laps_timed === 3 ? "Three laps" : `${t.laps_timed} laps`}</span><span class="between">${big(fix(t.run_s, 2), "s")}${by == null ? "" : `<b class="${by < 0 ? "good" : "warn"}">${signed(by, 2)}</b>`}</span>${longest ? bar(t.run_s / longest, "cyan", human ? human / longest : null) : ""}<span class="s">fastest ${fix(t.best_run_s, 2)}</span>${real(human) ? `<span class="s ${by < 0 ? "good" : ""}">best human ${fix(human, 2)}</span>` : ""}${told.more}</button>`;
  }).join("");
  return stage("tests", "Tests", "cyan", drones ? `${count(drones)} drones on each, ${laps} laps` : "", tabs(VIEWS, "", "view", "What is shown of it"), `<div class="tracks${tracks.length > MANY ? " many" : ""}">${columns}</div>`);
}

// Where its drones crashed on that track, flown again: a stack for each gate they were on the way to. A
// flight that isn't made yet is asked for, on the dashboard's own computer alone. `asked` is the track
// that one is being asked for on now: its button says so until the answer is there.
function crashes(run, picks, here, asked) {
  const t = looked(run, picks), told = (run.flights || {})[t.circuit], tracks = run.result.tracks;
  const choice = `<select data-pick="track" aria-label="Track">${tracks.map(x => `<option value="${esc(x.circuit)}"${x === t ? " selected" : ""}>${esc(x.title)}</option>`).join("")}</select>`;
  let says = "Not flown again yet", shows, bare = "";
  if (told?.state === "made") {
    const most = Math.max(...told.gates), in100 = (some, all) => Math.round(100 * some / all);
    says = told.crashed ? `${count(told.crashed)} of ${count(told.drones)}${most ? `, most on the way to gate ${told.gates.indexOf(most) + 1}` : ""}` : `None of ${count(told.drones)}`;
    // Beside its own test's count: the two agree if the pilot is flown here as it was there.
    says += `<span class="q s"> ${in100(told.finished, told.drones)} in 100 clean, in its test ${in100(t.finished, t.drones)}${told.gave_up ? `, ${told.gave_up} gave up` : ""}</span>`;
    shows = strip(told.gates);
  } else if (told?.state === "making") { says = "Being flown"; shows = `<div class="empty">${mark("busy")}<b>${real(told.share) ? `${Math.floor(100 * told.share)} % of its laps` : "Being flown"}</b><span>for ${esc(told.for || "a moment")}</span></div>`; }
  else if (told?.state === "waiting") shows = `<div class="empty">${mark("wait")}<b>Waits its turn</b></div>`;
  else {
    const failed = told?.state === "failed";
    bare = " bare";
    if (failed) says = `<span class="bad">The flight failed</span>`;
    shows = `<div class="empty">${icon("flights")}<b>${failed && told.error ? esc(told.error) : "Flown again, it shows at which gates they crash"}</b>${here && told ? button(failed ? "Try again" : "Fly it", ` data-make="${esc(t.circuit)}"${asked === t.circuit ? ` aria-busy="true"` : ""}`, {look: "main", sign: "play"}) : `<span>${here ? "Its pilot isn't kept here" : "Only on the dashboard's own computer"}</span>`}</div>`;
  }
  return panel(`crashes${bare}`, "Crashes", "red", "", `<div class="asks-for"><b>${says}</b>${choice}</div><div class="dark strips">${shows}</div>`);
}
// More of that track, as rows.
function numbered(run, picks) {
  const t = looked(run, picks), [share, laps, fastest, lap] = details(t), one = (some, name, says = name) => some.filter(r => r.name === name).map(r => ({name: says, value: r.value}));
  const rows = [{name: "Flew clean", value: count(t.finished)}, ...one(share, "Crashed"), ...one(share, "Lost their way"), ...one(share, "In their first lap"), ...one(laps, "Half of them took"), ...one(laps, "The slowest took"), ...one(laps, "Faster than the best human", "Beat the best human"),
    ...real(t.best_lap_s) ? [{name: "Best lap", value: `${fix(t.best_lap_s, 2)} s`}] : [], ...one(fastest, "Its laps", "The fastest's laps"), ...one(lap, "Top speed of any drone", "Top speed"), ...t.gates ? [{name: "Gates a lap", value: String(t.gates)}] : []];
  return panel("numbered", esc(t.title), "cyan", esc(run.name), `<div class="in scroll" data-keep="numbered">${kv(rows)}</div>`);
}

// ---- Whether it is better: against the run it went on from and against its sister runs.

const WORDS = {better: ["Yes", "green"], worse: ["No", "red"], mixed: ["Mixed", "orange"], same: ["Same", "cyan"], unlike: ["Unlike", "grey"], unknown: ["Unknown", "grey"]};
const held = (run, picks) => { const some = run.result.against; return some.find(a => (a.key ?? a.name) === picks.than) || some[0]; };
const SPAN = .06;  // of all drones: a difference as large fills half the bar
// How two sets of tests differ, track by track: `judged` is as pilots.py says it.
export function differ(judged, id) {
  if (judged.why) return judged.why.map(t => `<p class="q s">${esc(t.title)}: ${esc(t.says)}</p>`).join("");
  const named = shorter(judged.tracks), long = judged.tracks.some(t => named(t).length > 8) ? " long" : "";
  return judged.tracks.map(t => {
    const told = behind(`${id}-${t.circuit}`, [], t.says), by = Math.max(-1, Math.min(1, t.more / SPAN)), look = t.finish > 0 ? "good" : t.finish < 0 ? "bad" : "q";
    return `<div class="differs${long}"${told.marks}><span class="cut">${esc(named(t))}</span><div class="both ${t.finish > 0 ? "green" : t.finish < 0 ? "red" : "grey"}"><i style="${by < 0 ? "right" : "left"}:50%;width:${(50 * Math.abs(by)).toFixed(1)}%"></i></div><b class="${look}">${signed(100 * t.more, 1)}</b><span class="${t.speed > 0 ? "good" : t.speed < 0 ? "bad" : "q"} s">${real(t.faster_s) ? signed(-t.faster_s, 2) : ""}</span>${told.more}</div>`;
  }).join("");
}
export function verdict(judged) {
  const [word, colour] = judged ? WORDS[judged.verdict] : ["None", "grey"], on = (well, ill) => judged?.tracks.filter(t => well === (t.finish > 0 || t.speed > 0) && ill === (t.finish < 0 || t.speed < 0)).length || 0;
  const up = on(true, false), down = on(false, true), both = on(true, true);
  const of = (n, how) => n ? `${n} track${n === 1 ? "" : "s"} ${how}` : `none ${how}`;
  return {word, colour, says: !judged ? "No track in common" : judged.why ? "They were tested differently" : `<b>${of(up, "better")}</b>,<br><span class="q">${both ? `${down} worse, ${both} mixed` : of(down, "worse")}</span>`};
}
function against(run, picks) {
  const {against: some, counted} = run.result;
  if (!some.length) return panel("better", "Better?", "grey", "", `<p class="in q">No tested pilot to hold it against</p>`);
  const a = held(run, picks), {word, colour, says} = verdict(a.judged);
  const choice = some.length > 1 ? `<select data-pick="than" aria-label="The pilot it is held against">${some.map(o => `<option value="${esc(o.key ?? o.name)}"${o === a ? " selected" : ""}>${esc(o.name)}</option>`).join("")}</select>` : `against ${esc(a.name)}`;
  return panel("better", "Better?", colour, choice, `<div class="in"><div class="says-so"><b class="big">${word}</b><span>${says}</span></div>${a.judged ? `<div class="scroll by-track" data-keep="than">${differ(a.judged, "than")}</div>` : ""}<p class="q s" title="${esc(a.what)}">${esc(a.what)}</p>${counted ? `<p class="q s">${esc(counted)}</p>` : ""}</div>`);
}

// ---- What stands at the right.

// In one line, which opens all of them. What isn't well stands below it in any case.
function healthy(run) {
  const {checks} = run, bad = checks.filter(c => !c.ok), colour = bad.length ? "red" : "green";
  const says = c => { const told = behind(`check-${checks.indexOf(c)}`, [], c.says); return `<div class="check${c.ok ? "" : " bad"}"${told.marks}>${chip(c.ok ? "green" : "red")}<span>${esc(c.name)}</span><b class="cut">${esc(c.value ?? "")}</b>${told.more}</div>`; };
  const all = `<details class="menu all-checks" data-menu><summary>${head("Checks", colour, bad.length ? `<b class="bad">${bad.length} to look at</b>` : `<b>All ${checks.length} well</b>`)}${icon("down", "small")}</summary><div popover="manual">${checks.map(says).join("")}</div></details>`;
  return `<section class="p healthy">${all}${bad.length ? `<div class="in">${bad.map(c => `<p class="bad"><b>${esc(c.name)}</b> <span>${esc(c.value ?? "")}</span></p>`).join("")}</div>` : ""}</section>`;
}
const numbersOf = (state, run) => (run?.machine && run.alive ? run.chips : state.chips) || [];
// By no training: it may be a game, or a program of somebody else's.
const isTaken = state => state.card_in_use && !state.runs.some(r => r.alive && !r.machine);
export function card(state, run) {
  const chips = numbersOf(state, run), drawn = lastHour(chips);
  const other = isTaken(state) ? `<p class="s warn">Something else uses the card</p>` : "";
  if (!chips.length && !other) return "";
  return panel("card", "Card", "orange", drawn ? "the last hour" : "", `${atWork(chips)}${drawn || other ? `<div class="in">${drawn && `${drawn}<div class="between"><b class="cut">${esc(named(chips))}</b>${KEY}</div>`}${other}</div>` : ""}`);
}
// The numbers of this computer stand in the menu, so here is only that.
const taken = state => isTaken(state) ? card(state, null) : "";
const machines = (state, run) => (run.place ? panel("place", esc(run.place.name), "orange", esc(run.place.heard || ""), `<div class="in">${kv(run.place.rows)}</div>`) : "")
  + (state.machines?.length ? panel("machines", "Machines", "orange", "", `<div class="in">${kv(state.machines)}</div>`) : "");

// What it is and what is new in it, with where else there is more of it.
export function facts(run) {
  const of = name => run.facts.find(r => r.name === name)?.value, own = run.tries.filter(t => !t.startsWith("goes on from") && t !== of("Tracks")).join(", "), began = run.origin?.rows.find(r => r.name === "Began")?.value;
  return [["Goes on from", of("Goes on from")], ["Tracks", run.learned?.says || of("Tracks")], ["New in it", own], ["Drones", run.settings.find(r => r.key === "drones")?.value], ["On", run.machine], ["Began", began && brief(began)], ...run.alive ? [] : [run.waits ? ["Sent", brief(run.heard).replace(/^sent /, "")] : ["Ended", brief(run.heard)]], ...run.alive || !real(run.hours) ? [] : [["Trained", lasted(run.hours)], ["Updates", `${count(run.update)}${run.of > run.update ? ` of ${count(run.of)}` : ""}`]], ["Flown so far", row(run, "Flown so far")], ["Pilot kept", !run.alive && !run.waits && !run.result && brief(run.files.find(f => f.what === "The pilot")?.written || "")]].filter(([, value]) => value).map(([name, value]) => ({name, value}));
}
// Pilots with this one ticked, and beside it the one that it went on from, or else the standard pilot.
const compareTo = (run, state) => `#tab=pilots&compare=${encodeURIComponent([run.key, run.beside.find(r => r.name === run.parent)?.key || state.race?.key || race(state)].filter((key, i, some) => key && some.indexOf(key) === i).join(","))}`;
function about(run, state) {
  const told = run.settings.length || run.files.length || run.place?.command, tested = !!run.result;
  return panel("what", "Training", "lilac", standard(run, state) || `<span class="cut">${esc(run.name)}</span>`, `<div class="in">${kv(facts(run))}<div class="acts">${tested ? link("Flights", `/flights#pilot=${encodeURIComponent(run.name)}`, {look: "main"}) : ""}${told && !tested ? button("Settings", " data-settings", {sign: "gear"}) : ""}${link("Compare", compareTo(run, state), {look: tested ? "" : "main"})}${told && tested ? button("Settings and output", " data-settings", {look: "wide", sign: "gear"}) : ""}</div></div>`);
}

// An event in few words: of tests, how many flew clean in all.
const short = ({says, clean: flew}) => says.replace(/: [\d, and]+ of [\d,]+ flew clean$/, real(flew) ? `, ${percent(flew)} clean` : "").replace(/ began: .*/, " began").replace(/ %/g, "\u00a0%");
const happened = state => panel("happened", "Happened", "pink", "", `<div class="in scroll">${state.events.map(e => `<div class="event" title="${esc(`${e.at}: ${e.says}`)}"><time class="q">${esc(brief(e.at).replace(/(\D) \d\d:\d\d$/, "$1"))}</time>${chip(HUES[e.look] || "grey")}<span>${esc(short(e))}</span></div>`).join("") || `<p class="q s">Nothing yet</p>`}</div>`);

// ---- A run that failed or was ended early.

// What an error is about in a word or two, for those that are met.
const MEANT = [[/out ?of ?memory/i, "Out of memory"], [/no space left/i, "Disk full"], [/keyboardinterrupt/i, "Stopped by hand"], [/killed|sigkill/i, "Killed"], [/nan|not finite/i, "Not a number"]];
function broke(run) {
  const last = run.error.at(-1) || "", [, kind = "", says = ""] = /^([\w.]+):?\s*(.*)$/.exec(last) || [], word = MEANT.find(([of]) => of.test(last))?.[1] || kind.split(".").at(-1).replace(/Error$/, "").replace(/([a-z])([A-Z])/g, "$1 $2") || "Error";
  return panel("broke", "Error", "red", esc(brief(run.heard)), `<div class="in"><div class="state red small"><b class="big" style="--letters:${Math.max(6, .92 * word.length)}">${esc(word)}</b><p>${esc(says || run.why)}</p></div></div>`);
}
function lines(run) {
  const some = run.error.length ? run.error : run.said;
  if (!some.length) return "";
  return panel("lines", "Last lines", run.error.length ? "red" : "orange", "", `<div class="asks-for"><b>What it wrote before it ${run.error.length ? "stopped" : "ended"}</b>${button("Copy", ` data-copy="error"`, {look: "small", sign: "copy"})}</div><div class="code scroll" data-keep="said">${some.map((l, i) => run.error.length && (i === some.length - 1 || /^Traceback/.test(l)) ? `<b>${esc(l)}</b>` : esc(l)).join("\n")}</div>`);
}
export const wrote = run => (run.error.length ? run.error : run.said).join("\n");

// ---- What it was told, in a drawer.

const TOLD = [["", "All"], ["tried", "Its own"], ["origin", "Origin"], ["output", "Output"]];
const command = run => run.origin?.command || run.place?.command || "";
export {command};
// `shows` is the tab that is open, and `find` what is looked for among the settings.
export function settings(run, shows, find = "") {
  const own = run.settings.filter(r => r.tried).length, other = run.settings.some(r => r.before != null), said = command(run);
  const rows = run.settings.filter(r => (shows !== "tried" || r.tried) && (!find || `${r.name} ${r.value}`.toLowerCase().includes(find.toLowerCase())));
  const table = `<div class="told"><div class="tr hd"><span>Setting</span><span>${esc(run.name)}</span><span>${other ? esc(run.parent) : ""}</span></div>${rows.map(r => `<div class="tr${r.tried ? " tried" : ""}"><span>${esc(r.name)}</span><b>${esc(r.value)}</b><span>${esc(r.before ?? "")}</span></div>`).join("") || `<p class="q">${run.settings.length ? "No setting is like that" : "It saved no settings"}</p>`}</div>`;
  const shell = said ? `<div class="h"><h2 class="tag cyan">Command</h2><i class="hatch cyan"></i><div class="right">as it was started</div></div><div class="code">${esc(said)}</div>${button("Copy command", ` data-copy="command"`, {look: "main", sign: "copy"})}` : "";
  const origin = `${run.origin ? kv(run.origin.rows) : ""}${run.place ? kv(run.place.rows) : ""}` || `<p class="q">It did not save where it came from</p>`;
  const output = run.files.map(f => `<div class="kv"><span title="${esc(f.what)}">${esc(f.name)}</span><b>${esc(f.size)}, ${esc(brief(f.written))}</b></div>`).join("") || `<p class="q">It wrote nothing</p>`;
  const part = shows === "origin" ? ["Origin", "violet", `<div class="ruled">${origin}</div>${shell}`] : shows === "output" ? ["Output", "green", `<div class="ruled">${output}</div>${run.said.length ? `<div class="code">${esc(run.said.join("\n"))}</div>` : ""}`] : ["Settings", "orange", table + shell];
  return `<div class="body"><p class="q">${run.settings.length ? `${run.settings.length} settings, of which ${own} ${own === 1 ? "is" : "are"} its own` : ""}</p><div class="asks-for">${tabs(TOLD, shows, "told", "What is shown")}${shows === "" || shows === "tried" ? field("find-told", "Find a setting", find, "") : ""}</div><div class="h"><h2 class="tag ${part[1]}">${part[0]}</h2><i class="hatch ${part[1]}"></i></div>${part[2]}</div>`;
}

// ---- When nothing learns, or there is nothing yet.

const NEWEST = 3;
// What a track is called over a narrow column: of several seasons "S6 T1", as "S6 Track 1" has no room
// there and would be cut to the same letters for every track.
const narrow = tracks => { const named = shorter(tracks); return t => named(t).replace(/^(S\d+) Track /, "$1 T"); };
function quiet(state, find) {
  const over = state.runs.filter(r => !r.alive && !r.waits), last = over[0], some = over.slice(0, NEWEST), week = over.filter(r => r.heard_at > over[0].heard_at - 7 * S_A_DAY);
  const best = over.filter(r => r.tests.length).reduce((a, b) => !a || clean(b) > clean(a) ? b : a, null), hours = week.reduce((sum, r) => sum + (r.hours || 0), 0), pilot = state.runs.find(r => r.name === race(state));
  const newest = some.map(r => `<button class="pick lately ${r.tests.length ? sure(clean(r)) : r.look === "r" ? "red" : "grey"} dark" data-watch="${esc(r.key)}"><span class="who">${title(r.name)}<span class="s">${esc(whenever(r))}</span><span class="s cut">${esc(apart(r))}</span>${standard(r, state)}</span>${r.curve?.length > 1 ? spark(r.curve, 240, 90, "var(--of)") : "<i></i>"}<span class="heaps">${r.tests.slice(0, MANY).map(t => `<span>${slats(t.share, sure(t.share))}<span class="s cut">${esc(narrow(r.tests)(t))}</span><b>${tenth(t.share)}</b></span>`).join("")}</span></button>`).join("");
  const left = plate({word: "Quiet", colour: "grey", name: "Nothing learns"}) + list(state, null, find);
  const middle = `<section class="p opens"><h1 class="big">Nothing learns now</h1><p>${last ? `The last training ended ${esc(last.heard)}. None waits.` : ""}</p><div class="acts">${last ? button(`Open ${esc(last.name)}`, ` data-watch="${esc(last.key)}"`, {look: "main large", sign: "enter"}) : ""}${button("All pilots", ` data-tab="pilots"`, {look: "large", sign: "2"})}</div></section>${panel("newest fills", "Newest", "green", some.length > 1 ? `the last ${some.length} trainings` : "", `<div class="in">${newest}</div>`)}`;
  const right = taken(state) + panel("week", "Last week", "blue", "", `<div class="in">${kv([{name: "Trainings", value: `${week.length} ended`}, {name: "Trained", value: `${fix(hours, 0)} hours`}, ...best ? [{name: "Best of all", value: `${best.name}, ${tenth(clean(best))} %`}] : []])}</div>`) + happened(state)
    + (state.race ? panel("standing", "Standard", "lime", "", `<div class="in"><div class="says-so"><b class="big">${esc(state.race.name)}</b><span>${pilot?.tests.length ? `<b>${tenth(clean(pilot))} % clean</b><br>` : ""}<span class="q">${pilot?.tests.length || 0} tracks</span></span></div><div class="acts">${button("Pilots", ` data-tab="pilots"`, {look: "wide", sign: "2"})}</div></div>`) : "");
  return {left, middle, right};
}
const none = state => `<div class="page now" id="now"><div class="side">${plate({word: "Empty", colour: "violet", name: "No trainings", value: "0"})}</div><section class="p opens fills wide"><h1 class="big">No trainings found</h1><p>The first one shows here by itself, within a few seconds of its start.</p><div class="code">air65 train-circuit --out runs/first.pt</div><h2>Looked in</h2>${(state.folders || []).map(f => `<p class="q">${esc(f)}</p>`).join("")}</section></div>`;

// ----

const showsTests = (run, picks) => run.result && picks.view !== "curves" && !run.alive;
// Nothing learns, nothing is wrong, and no run was asked for.
const isQuiet = ({state, run, picks}) => !picks.watch && !!run && !state.runs.some(r => r.alive || r.waits) && run.look !== "r";
// The curves of this screen for reading.js, by what their boxes are marked with.
export function plots(model) {
  const {run, picks} = model;
  if (!run || isQuiet(model) || showsTests(run, picks)) return {};
  const {m, lines, xMax} = charted(run, picks);
  return m ? {curve: plotted(lines, xMax, m)} : {};
}

export function now(model) {
  const {state, run, picks, sizes, asked} = model;
  if (!run) return none(state);
  const page = ({left, middle, right}) => `<div class="page now" id="now"><div class="side">${left}</div><div class="mid" data-keep="mid">${middle}</div><aside class="rail" data-keep="rail">${right}</aside></div>`;
  if (isQuiet(model)) return page(quiet(state, picks.find));
  const left = state_of(run) + list(state, run, picks.find), cut = !run.alive && !run.waits && !run.result, chosen = (run.measures.find(x => x.key === picks.measure) || run.measures[0])?.key;
  const more = run.why && !run.error.length ? `<div class="notice ${run.look === "r" ? "bad" : "warn"}">${mark(run.look === "r" ? "no" : "warn")}<span>${esc(run.why)}</span></div>` : "";
  if (showsTests(run, picks)) return page({left, middle: tests(run, picks) + `<div class="low">${crashes(run, picks, state.here, asked)}${numbered(run, picks)}</div>`, right: against(run, picks) + taken(state) + about(run, state) + happened(state)});
  const below = cut && (run.error.length || run.said.length) ? lines(run) : far(run, state) + moment(run, picks, chosen);
  const right = (run.checks.length ? healthy(run) : "") + (cut && run.error.length ? broke(run) : "") + (run.result ? against(run, picks) : "") + taken(state) + machines(state, run) + (run.machine && run.chips?.length ? card(state, run) : "") + about(run, state) + happened(state);
  return page({left, middle: more + curve(run, picks, sizes, state) + below, right});
}
