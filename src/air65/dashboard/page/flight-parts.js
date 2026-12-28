// What the page of flights says of the one that plays: what stands still, and what changes with every
// moment. All of it is drawn here from a Run of flight.js, and nothing here knows of the page.

import {behind} from "./details.js";
import {degrees, facts, minus} from "./dials.js";
import {CYAN, GREEN, LILAC, ORANGE, WHITE, count, esc, fix, small, spark} from "./draw.js";
import {bar, big, button, chip, stat} from "./plates.js";

const PHASES = {look: "Looking", "slow lap": "Slow lap", race: "Racing", "flying back": "Flying back", landing: "Landing", "motors off": "Motors off", "take-off": "Taking off", hover: "Hovering"};  // of a logged flight
const POINTS = 300;  // of a small curve: no window shows more of it
const NONE = "–";
const large = words => words ? words[0].toUpperCase() + words.slice(1) : "";
const cm = m => (100 * m).toFixed(m < .1 ? 1 : 0);
const signed = s => `${s < 0 ? "−" : "+"}${Math.abs(s).toFixed(2)}`;
const mean = some => some.reduce((a, b) => a + b, 0) / Math.max(1, some.length);

export const row = (name, value, look = "") => `<div class="kv"><span>${name}</span><b${look && ` class="${look}"`}>${value}</b></div>`;
// How good a number is: good up to the first bound, bad from the second.
const under = (value, good, bad) => value < good ? "" : value < bad ? "warn" : "bad";
export const charged = volts => volts > 3.300 ? "" : volts > 3 ? "warn" : "bad";

// ---- How it went.

// Its one word, as plate() of plates.js wants it.
export function went(run, {name, when, by}) {
  const {told} = run, says = [by, when].filter(Boolean).join(", ");
  if (run.box) return {word: "Log file", colour: "lilac", name: told.file, value: `flight ${told.number}`, says: `${told.firmware || "Betaflight"}, ${when}`, more: told.file};
  const {verdict} = told, best = told.best_s ? `${told.best_s.toFixed(2)} s` : "", lap = run.lap(run.seconds), at = lap && told.planned ? `lap ${Math.min(lap, told.planned)} of ${told.planned}` : best;
  if (!run.logged) return {word: "Flown", colour: "green", name, value: best, says};
  if (verdict.passed) return {word: "Landed", colour: "green", name, value: best || (told.laps.length ? `${told.laps.length} lap${told.laps.length === 1 ? "" : "s"}` : ""), says};
  const reason = verdict.reason || told.ended || "", word = /\bhit\b/.test(reason) ? "Crashed" : /by hand/.test(reason) ? "Stopped" : /landing failed/.test(reason) ? "Missed" : /battery/.test(reason) ? "Empty" : /no video/.test(reason) ? "No video" : /lost/.test(reason) ? "Lost" : "Ended";
  return {word, colour: "red", name, value: at, says, more: large(reason)};
}

// The score, part by part. What was measured for each is told where the pointer rests on it.
export function score({points, most, parts, reason}) {
  if (!most) return {says: "no score", body: `<p class="in q">${esc(large(reason) || "Nothing to count")}</p>`};
  const known = parts.reduce((sum, part) => sum + (part.points === null ? 0 : part.most), 0);
  return {says: `${points} of ${known}`, body: `<div class="in scored">${parts.map((part, i) => {
    const {marks, more} = behind(`part-${i}`, [], part.measured), share = part.points === null ? 0 : part.points / part.most;
    return `<div${marks}><span>${esc(part.name)}</span>${bar(share, share > .99 ? "green" : share > .4 ? "orange" : "red")}<b>${part.points === null ? NONE : `${Math.round(part.points)} of ${part.most}`}</b>${more}</div>`;
  }).join("")}</div>`};
}
// And of one that failed, what went wrong, moment by moment. `now` is the time that is shown.
export const why = causes => `<div class="in why">${causes.slice(-4).map(({at, says, look}, i) => `<button data-at="${at.toFixed(3)}" class="${i ? "" : "first "}${look}">${chip(look)}<span class="cut">${esc(says)}</span><b>${at.toFixed(2)}</b></button>`).join("")}${button("Go to the cause", ` data-at="${Math.max(0, causes.at(-4)?.at ?? causes[0].at) - .3}"`, {look: "main small"})}</div>`;

// What it does at this moment, in words.
export function doing(run, time, laps) {
  const {told} = run, last = run.logged && time >= run.seconds - .05;
  if (run.box) return last ? "Ended" : run.flying(time) ? "Flying" : "On the ground";
  if (last) return large(told.ended);
  const phase = run.logged ? told.rows.phase[run.frame(time)] : null, words = phase ? PHASES[phase] || large(phase) : laps.over ? "Finished" : laps.lap ? "Racing" : "Starting";
  return words + (laps.over || !laps.lap || phase === "hover" ? "" : `, lap ${laps.lap}${run.logged && !told.planned ? "" : ` of ${told.planned || told.laps.length}`}`);
}

// ---- Over the picture.

const hud = (name, colour, body, more = "") => `<div class="hud ${name} ${colour}"${more}>${body}</div>`;
// What is always there: the gate to come, how fast and how high it is, and how near to a pipe.
export function over(run, time, {next, speed, height}) {
  const i = run.frame(time), {rows} = run;
  const low = hud("speed", "cyan", stat(run.box ? "Speed, about" : "Speed", speed.toFixed(1), "m/s")) + hud("height", "orange", stat(run.box ? "Height, about" : "Height", height.toFixed(2), "m"));
  if (run.box) return low;
  const far = next < 0 ? 0 : run.far(time, next);
  return (next < 0 ? "" : hud("next", "lime", `${big(next + 1)}<span><b>Next</b><b>${far.toFixed(1)} m</b></span>`)) + low
    + hud("pipe", "pink", stat("Nearest pipe", Math.max(0, 100 * rows.air[i]).toFixed(0), "cm") + stat("Closest", (100 * run.least).toFixed(0), "cm"));
}
// The one that it is compared with, and which of them is ahead.
export function beside(run, other, name, time) {
  const by = run.ahead(time, other);
  return hud("versus", "lilac", `<span><span class="cut">Against ${esc(name)}</span><b>${by === null ? "before the first gate" : Math.abs(by) < .005 ? "level here" : `${Math.abs(by).toFixed(2)} s ${by > 0 ? "ahead" : "behind"} here`}</b></span><button data-against="" aria-label="Compare no longer">×</button>`);
}

// ---- The laps.

const lapTimes = (run, laps) => run.told.laps.map((s, k) => {
  const [from, to] = [run.frame(run.crossings[k]), run.frame(run.crossings[k + 1])], flown = laps.lap > k + 1 || laps.over;
  const all = Array.from({length: Math.max(1, to - from)}, (_, i) => from + i);
  return {name: `Lap ${k + 1}`, s, flown, now: laps.lap === k + 1 && !laps.over, speed: mean(all.map(i => run.speeds[i])), air: Math.max(0, 100 * Math.min(...all.map(i => run.rows.air[i])))};
});
// The laps up to this moment beside those to beat. `human` is the best human's three laps.
export function laps(run, at, {human = null, other = null, otherName = ""} = {}) {
  const {told} = run, {lap, now, over: done, best} = at, all = lapTimes(run, at), three = told.best_s, top = 1.050 * Math.max(...told.laps, ...(other?.told.laps ?? []), .1);
  const begun = lap && !done, first = begun ? now : best, by = begun && lap > 1 ? run.ahead(run.crossings[lap - 1] + now, shifted(run, lap)) : null;
  const left = `<div class="pair"><div class="blue"><span>${begun ? "This lap" : lap ? "Best lap" : "Before lap 1"}</span>${big(first == null ? NONE : first.toFixed(2))}${by == null ? "" : `<b>${minus(signed(-by))}</b>`}</div><div class="${other ? "lilac" : told.crashed ? "red" : "green"}">`
    + (other ? `<span class="cut">${esc(otherName)}</span>${big(other.told.best_s ? other.told.best_s.toFixed(2) : NONE)}` : three ? `<span>Three laps</span>${big(three.toFixed(2))}` : `<span>Gates passed</span>${big(run.passes.length)}<b>${told.planned ? `of ${told.planned * run.gates + 1}` : ""}</b>`) + "</div></div>";
  if (!all.length) return `${left}<div class="lap-list"><div class="empty">${lap ? `No whole lap: it ended ${(run.seconds - run.crossings[0]).toFixed(1)} s after the start` : "It never went through the first gate"}</div></div>`;
  const lines = all.map((l, k) => {
    const theirs = other?.told.laps[k], shown = l.now ? now : l.s;
    return `<div class="lap${l.now ? " on" : ""}"><span>${l.name}</span>${other ? `<div class="both-of"><div class="slab"><i class="blue" style="width:${(100 * shown / top).toFixed(1)}%"></i></div><div class="slab lilac"><i style="width:${(100 * (theirs || 0) / top).toFixed(1)}%"></i></div></div>` : `<div class="slab ${l.now ? "blue" : "lilac"}"><i style="width:${(100 * shown / top).toFixed(1)}%"></i></div>`}${big(shown.toFixed(2))}${other ? `<b class="wide">${theirs ? signed(l.s - theirs) : NONE}</b>` : `<span>${l.speed.toFixed(1)}</span><b>${l.air.toFixed(0)}</b>`}</div>`;
  });
  const goal = human && three ? `<div class="lap all"><span>All</span>${bar(three / (1.070 * Math.max(human, three)), three < human ? "green" : "orange", human / (1.070 * Math.max(human, three)))}<b class="wide">human ${human.toFixed(2)}</b></div>` : "";
  return `${left}<div class="lap-list"><div class="lap hd"><span></span><span>Seconds</span><span></span>${other ? `<span class="wide">Slower by</span>` : `<span>m/s</span><span>Air, cm</span>`}</div><div class="scroll">${lines.join("")}</div>${goal}</div>`;
}
// The best lap flown before this one, as if it had begun when this one did: for how much it is ahead.
function shifted(run, lap) {
  const {laps: all} = run.told, best = all.slice(0, lap - 1).reduce((a, s, i) => s < all[a] ? i : a, 0), from = run.crossings[best] - run.crossings[0], to = run.crossings[best + 1] - run.crossings[0], since = run.crossings[lap - 1] - run.crossings[0];
  const before = run.through.filter(t => t < since - 1e-6);
  return {through: [...before, ...run.through.filter(t => t >= from - 1e-6 && t < to - 1e-6).map(t => t - from + since)]};
}

// The gates of this lap, each with when it was passed and by how much that was sooner or later than in
// the best lap, or than in the other flight. gates() of dials.js draws them.
export function passed(run, time, at, next, other = null) {
  const times = lap => { const from = run.crossings[lap]; return at_gates(run, from, run.crossings[lap + 1] ?? Infinity); };
  const {laps: all} = run.told, best = all.length ? times(all.indexOf(Math.min(...all))) : [], lap = at.lap - 1;
  const theirs = other && other.crossings[lap] != null ? at_gates(other, other.crossings[lap], other.crossings[lap + 1] ?? Infinity) : best;
  return run.passed(time).map((when, gate) => {
    if (!at.over && gate === next) return run.failed && time >= run.seconds - .05 ? {colour: "red", says: "here", more: time.toFixed(2)} : {colour: "lime", says: "next", more: `${run.far(time, gate).toFixed(1)} m`, next: true};
    if (gate === 0 && at.lap) return {colour: "lilac", says: at.over ? "end" : "0.00", more: at.over ? "" : "start"};
    if (when === null) return {colour: "", says: best[gate] == null ? NONE : best[gate].toFixed(2)};
    const by = theirs[gate] == null ? null : when - theirs[gate];
    return {colour: by !== null && by > .005 ? "orange" : "green", says: when.toFixed(2), more: by === null ? "" : Math.abs(by) < .005 ? "best" : minus(signed(by))};
  });
}
function at_gates(run, from, to) {
  const out = [];
  for (const {gate, at} of run.passes) if (at > from + 1e-6 && at <= to + 1e-6 && gate) out[gate] = at - from;
  return out;
}

// ---- What it saw.

export function seen(run, i, picture) {
  if (!picture) return `<span>No picture yet</span>`;
  const off = run.knows ? run.off(i) : null, unsure = run.rows.doubt?.[i], there = picture.found + picture.missed, last = i >= run.frames - 1 && run.failed;
  return `<b class="${picture.found >= Math.min(3, there) ? "" : picture.found ? "warn" : "bad"}">${last ? "The last picture" : `Found ${picture.found} of ${there} joints`}</b><span class="${off !== null ? under(off, .1, .2) : unsure != null ? under(unsure, .1, .2) : ""}">${off !== null ? `${cm(off)} cm off` : unsure != null ? `sure to ${cm(unsure)} cm` : ""}</span>`;
}
// The same with all there is to it.
export function sees(run, i, picture) {
  const off = run.knows ? run.off(i) : null, unsure = run.rows.doubt?.[i];
  return row("Joints found", picture ? `${picture.found} of ${picture.found + picture.missed}` : NONE)
    + row(run.logged ? "Fit no joint" : "Made up", picture ? picture.mistaken : NONE, picture?.mistaken ? "warn" : "")
    + row("Picture came after", `${(run.rows.video_frames[i] * run.told.dt * 1000).toFixed(0)} ms`) + row("Its age", picture ? `${(picture.age * 1000).toFixed(0)} ms` : NONE, under(run.age(i), .1, .2))
    + (off !== null ? row("Its place", `${cm(off)} cm off`, under(off, .1, .2)) : "") + (unsure != null ? row("Unsure by", `${cm(unsure)} cm`, under(unsure, .1, .2)) : "") + (run.rows.link ? row("Radio link", `${fix(run.rows.link[i], 0)} %`, under(100 - run.rows.link[i], 21, 50)) : "");
}
// Where it believes it is, seen from above with north up: the cross is where it really is, or without
// that, the ring how unsure it is. The edge is 6 cm off, and what is further stays there.
export function thinks(run, i, unsure) {
  const spot = k => { const [n, e] = run.error(k), far = Math.max(1, Math.hypot(n, e) * 100 / 5.600); return [75 + e / far * 100 * 12.500, 75 - n / far * 100 * 12.500].map(x => x.toFixed(1)); };
  const trail = run.knows ? Array.from({length: Math.min(26, i + 1)}, (_, k) => spot(i - k).join(" ")).join("L") : "", [x, y] = run.knows ? spot(i) : [75, 75];
  return `<g fill="none" stroke="var(--grid)"><circle cx="75" cy="75" r="25"/><circle cx="75" cy="75" r="62.500"/></g><text x="79" y="25" fill="var(--dim)" font-size="12">5 cm</text>`
    + (run.knows ? `<path d="M${trail}" stroke="${CYAN}" stroke-width="2" fill="none"/><path d="M69 75h12M75 69v12" stroke="${WHITE}" stroke-width="2"/>` : `<circle cx="75" cy="75" r="${Math.min(73, unsure * 1250).toFixed(1)}" fill="${CYAN}" fill-opacity=".15" stroke="${CYAN}" stroke-width="2"/>`)
    + `<circle cx="${x}" cy="${y}" r="6" fill="var(--lime)"/>`;
}

// ---- The battery.

export const left = (run, i) => run.box ? "" : `${(100 * run.rows.charge[i]).toFixed(0)} % left`;
export function power(run, i) {
  const {rows} = run;
  return facts([["Now", rows.volts[i].toFixed(2), "V", charged(rows.volts[i])], ["Lowest", rows.volts.reduce((a, b) => Math.min(a, b), Infinity).toFixed(2), "V"], ["Throttle", (100 * rows.sticks[i][3]).toFixed(0), "%"]]);
}
// Its volts over the whole flight, from full down to where the motors would stop.
const [EMPTY, FULL] = [3, 4.350];
export function volts(run, i, [wide, high]) {
  const {rows} = run, n = Math.min(run.frames, 160), each = (run.frames - 1) / Math.max(1, n - 1), at = Array.from({length: n}, (_, k) => Math.round(k * each));
  const x = k => k / Math.max(1, run.frames - 1) * wide, y = v => 2 + (1 - (v - EMPTY) / (FULL - EMPTY)) * (high - 8), line = at.map(k => `${x(k).toFixed(1)} ${y(rows.volts[k]).toFixed(1)}`).join("L");
  return `<svg viewBox="0 0 ${wide} ${high}" preserveAspectRatio="none" aria-hidden="true"><path d="M${line}L${wide} ${high - 6}H0z" fill="var(--green)" fill-opacity=".3"/><path d="M${line}" fill="none" stroke="var(--green)" stroke-width="2.500"/><path d="M0 ${high - 3}H${wide}" stroke="var(--red)" stroke-width="6" stroke-dasharray="6 4"/><path d="M${x(i).toFixed(1)} 0V${high}" stroke="var(--ink)" stroke-width="2"/></svg>`;
}
// The same of a blackbox file,
export const drawn = ({told, rows}, i) => facts([["Battery", rows.volts ? rows.volts[i].toFixed(2) : NONE, rows.volts ? "V" : "", rows.volts ? charged(rows.volts[i] / told.cells) : ""], ["Current", rows.amps ? rows.amps[i].toFixed(1) : NONE, rows.amps ? "A" : ""], ["Throttle", (100 * rows.sticks[i][3]).toFixed(0), "%"]]);
// with what is known of the file itself,
export function filed({told}) {
  const often = Math.round(told.frames / Math.max(.01, told.seconds));
  return row("Firmware", esc(told.firmware || NONE)) + row("Written", `${count(often)} a second`) + row("Damaged", told.damaged ? `${count(told.damaged)} of ${count(told.frames + told.damaged)}` : "none", told.damaged ? "warn" : "") + row("Tilt", told.own_attitude ? "from the drone" : "from its turning");
}
// and how far the real drone turned from what the simulator makes of the same sticks.
export function against({apart}) {
  if (!apart.length) return row("It did not take off", "");
  const step = ms => ms === null ? "" : Math.abs(ms) < 3 ? ", in step" : `, ${Math.abs(ms)} ms ${ms > 0 ? "later" : "sooner"}`;
  return ["Roll", "Pitch", "Yaw"].map((name, i) => row(name, `${apart[i].dps.toFixed(0)}°/s apart${step(apart[i].later_ms)}`)).join("");
}

// ---- The whole flight.

// The curves of it, each {key, name, says, xs, ys, colour, digits, unit}, with no more points than are seen.
export function whole(run) {
  const {rows, told} = run, every = Math.max(1, Math.ceil(run.frames / POINTS)), at = Array.from({length: Math.ceil(run.frames / every)}, (_, k) => k * every);
  const curve = (key, name, says, value, colour, digits, unit) => ({key, name, says, xs: at.map(i => i * told.dt), ys: at.map(value), colour, digits, unit});
  const off = run.knows ? i => run.off(i) * 100 : rows.doubt ? i => rows.doubt[i] * 100 : null, volts = rows.volts && at.map(i => rows.volts[i]);
  const out = [curve("speed", "Speed", `up to ${run.fastest.toFixed(1)} m/s`, i => run.speeds[i], CYAN, 1, " m/s")];
  if (!run.box) out.push(curve("air", "To a pipe", `least ${(100 * run.least).toFixed(0)} cm`, i => Math.max(0, 100 * rows.air[i]), ORANGE, 0, " cm"));
  if (off) { const line = curve("off", run.knows ? "Off its place" : "Unsure by", "", off, LILAC, 1, " cm"); out.push({...line, says: `up to ${Math.max(...line.ys).toFixed(1)} cm`}); }
  if (volts) out.push(curve("volts", "Battery", `down to ${Math.min(...volts).toFixed(2)} V`, i => rows.volts[i], GREEN, 2, " V"));
  return out;
}
export const wholes = lines => lines.map(line => `<div class="over"><span><b>${line.name}</b><span class="q s">${line.says}</span></span><div data-read="${line.key}">${spark(line.ys, 280, 30, line.colour)}</div></div>`).join("");
// Those curves as reading.js reads them.
export const plots = lines => Object.fromEntries(lines.map(line => [line.key, {
  lines: [line], says: at => `${at.toFixed(2)} s`,
  place: ({w, h}) => { const s = small(line.ys, w, h); return {x: at => s.px(line.xs.indexOf(at)), y: s.py, at: x => line.xs[Math.max(0, Math.min(line.xs.length - 1, Math.round(s.back(x))))], top: 0, high: h}; },
}]));

// ---- The flight as text.

export function moment(run, time) {
  const i = run.frame(time), {rows} = run, {position, velocity} = run.state(time), {roll, pitch} = run.tilt(time), sticks = rows.sticks[i], two = x => minus(x.toFixed(2));
  const three = ([a, b, c]) => [a, b, -c].map(two).join(", ");
  return row("Time", `${time.toFixed(3)} s`) + row("Place, m", three(position)) + row("Speed, m/s", three(velocity)) + row("Roll, pitch", `${degrees(roll)}, ${degrees(pitch)}`) + row("Sticks", sticks.slice(0, 3).map(two).join(", "));
}
export const lines = run => run.text.map(({at, says, main}, i) => `<button class="line${main ? " large" : ""}" data-line="${i}"><i>${at.toFixed(2)}</i><span>${esc(says)}</span></button>`).join("");
