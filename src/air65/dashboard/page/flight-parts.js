// What the page of flights says of the one that plays: what stands still, and what changes with every
// moment. All of it is drawn here from a Run of flight.js, and nothing here knows of the page.

import {behind} from "./details.js";
import {level} from "./dials.js";
import {ACCENT, GRN, QUIET, YEL, count, esc, fix, small, spark} from "./draw.js";

const PHASES = {look: "Looking", "slow lap": "Slow lap", race: "Racing", "flying back": "Flying back", landing: "Landing", "motors off": "Motors off", "take-off": "Take-off", hover: "Hovering"};  // of a logged flight
const POINTS = 300;  // of a small curve: no window shows more of it
const NONE = "\u2013";
const large = words => words ? words[0].toUpperCase() + words.slice(1) : "";
const seconds = s => s === null ? NONE : `${s.toFixed(2)} s`;
const cm = m => `${(100 * m).toFixed(1)} cm`;
const minus = x => x.toFixed(2).replace("-", "\u2212");

export const row = (name, value, look = "") => `<div class="kv"><span>${name}</span><b${look && ` class="${look}"`}>${value}</b></div>`;

// How good a number is: good up to the first bound, bad from the second.
const under = (value, good, bad) => value < good ? "" : value < bad ? "warn" : "bad";
export const charged = volts => volts > 3.3 ? "" : volts > 3 ? "warn" : "bad";

// The score, with its parts. What was measured for each is told where the pointer rests on it.
export function score({passed, reason, points, most, parts}) {
  const known = parts.reduce((sum, part) => sum + (part.points === null ? 0 : part.most), 0);
  const of = !most ? "" : passed && known < 100 ? `of ${known}` : "of 100";
  const flag = passed === null ? "" : `<span class="flag ${passed ? "g" : "r"}">${passed ? "Passed" : "Failed"}</span>`;
  return `<div class="total"><b class="n1">${most ? points : NONE}</b><span class="q grow">${of}</span>${flag}</div>${reason ? `<p class="s ${passed ? "q" : "bad"}">${esc(large(reason))}</p>` : ""}`
    + parts.map((part, i) => {
      const {marks, more} = behind(`part-${i}`, [], part.measured), share = part.points === null ? 0 : part.points / part.most;
      const line = part.points === null ? row(esc(part.name), "not counted", "q") : level(esc(part.name), share, `${Math.round(part.points)} of ${part.most}`, share > .99 ? "g" : share > .4 ? "y" : "r");
      return `<div${marks}>${line}${more}</div>`;
    }).join("");
}

// What it does at this moment, as [its look, in words].
export function doing(run, time, laps) {
  const {told} = run, last = run.logged && time >= run.seconds - .05;
  if (run.box) return last ? ["g", "Ended"] : run.flying(time) ? ["y", "Flying"] : ["n", "On the ground"];
  if (last) return told.crashed ? ["r", "Crashed"] : ["g", large(told.ended)];
  const phase = run.logged ? told.rows.phase[run.frame(time)] : null, words = phase ? PHASES[phase] || large(phase) : laps.over ? "Finished" : laps.lap ? "Racing" : "Starting";
  const lap = laps.over || !laps.lap || phase === "hover" ? "" : `, lap ${laps.lap}${run.logged && !told.planned ? "" : ` of ${told.planned || told.laps.length}`}`;
  return [laps.over ? "g" : laps.lap ? "y" : "n", words + lap];
}

// The gates of this lap, for the strip under the picture: when each was passed, and which is next.
export const strip = (run, time, laps, next) => run.passed(time).map((at, gate) =>
  !laps.over && gate === next ? ["y", "next"] : gate === 0 && laps.lap ? ["g", laps.over ? "end" : "start"] : at !== null ? ["g", at.toFixed(2)] : ["n", NONE]);

// The laps up to this moment, and those to beat.
export function laps(run, {lap, now, best, three, over}, human) {
  const done = run.told.laps.slice(0, Math.max(0, lap - 1)), line = (name, value, look = "") => `<div class="lap ${look}"><span>${name}</span><b>${value}</b></div>`;
  return done.map((s, i) => line(`Lap ${i + 1}`, seconds(s))).join("")
    + (over ? "" : lap ? line(`Lap ${lap}, now`, seconds(now), "on") : line("Before lap 1", NONE, "on"))
    + line("Best lap", seconds(best)) + line("Best three", seconds(three)) + (human ? line("Best human, three", seconds(human), "good") : "");
}

// What the network was last given, and what it made of it.
export function seen(run, i, picture) {
  const found = picture ? picture.found : 0, there = picture ? found + picture.missed : 0, off = run.knows ? run.off(i) : null, unsure = run.rows.doubt?.[i];
  return row("Joints found", picture ? `${found} of ${there}` : NONE, found >= Math.min(3, there) ? "" : found ? "warn" : "bad")
    + (picture?.mistaken ? row(run.logged ? "Fit no joint" : "Made up", picture.mistaken, "warn") : "")
    + row("Picture after", `${(run.rows.video_frames[i] * run.told.dt * 1000).toFixed(0)} ms`) + row("Its age", picture ? `${(picture.age * 1000).toFixed(0)} ms` : NONE)
    + (off !== null ? row("Position", `${cm(off)} off`, under(off, .1, .2)) : unsure != null ? row("Unsure by", cm(unsure), under(unsure, .1, .2)) : "");
}

// Where it believes it is, seen from above with north up: the cross is where it really is, or without
// that, the ring how unsure it is. The edge is 6 cm off, and what is further stays there.
export function thinks(run, i, unsure) {
  const spot = k => { const [n, e] = run.error(k), far = Math.max(1, Math.hypot(n, e) * 100 / 5.6); return [75 + e / far * 100 * 12.5, 75 - n / far * 100 * 12.5].map(x => x.toFixed(1)); };
  const trail = run.knows ? Array.from({length: Math.min(26, i + 1)}, (_, k) => spot(i - k).join(" ")).join("L") : "", [x, y] = run.knows ? spot(i) : [75, 75];
  return `<g fill="none" stroke="var(--line)"><circle cx="75" cy="75" r="25"/><circle cx="75" cy="75" r="62.5"/></g><text x="79" y="25" fill="${QUIET}" font-size="12">5 cm</text>`
    + (run.knows ? `<path d="M${trail}" stroke="${YEL}" stroke-width="2" fill="none"/><path d="M69 75h12M75 69v12" stroke="var(--ink)" stroke-width="2"/>` : `<circle cx="75" cy="75" r="${Math.min(73, unsure * 1250).toFixed(1)}" fill="${YEL}" fill-opacity=".15" stroke="${YEL}" stroke-width="2"/>`)
    + `<circle cx="${x}" cy="${y}" r="5" fill="${YEL}"/>`;
}

export function power(run, i) {
  const {rows} = run;
  return row("To the nearest pipe", `${(Math.max(0, rows.air[i]) * 100).toFixed(0)} cm`, rows.air[i] < .05 ? "warn" : "") + row("Closest", `${(run.least * 100).toFixed(0)} cm`)
    + row("Battery", `${rows.volts[i].toFixed(2)} V, ${(rows.charge[i] * 100).toFixed(0)} % left`, charged(rows.volts[i])) + row("Throttle", `${(rows.sticks[i][3] * 100).toFixed(0)} %`);
}

// The same of a blackbox file, with what is known of the file itself.
export function filed({told, rows}, i) {
  const often = Math.round(told.frames / Math.max(.01, told.seconds));
  return (rows.volts ? row("Battery", `${rows.volts[i].toFixed(2)} V`, charged(rows.volts[i] / told.cells)) : "") + (rows.amps ? row("Current", `${rows.amps[i].toFixed(1)} A`) : "")
    + row("Throttle", `${(rows.sticks[i][3] * 100).toFixed(0)} %`) + row("Written", `${count(often)} a second`) + row("Damaged", told.damaged ? `${count(told.damaged)} of ${count(told.frames + told.damaged)}` : "none") + row("Tilt", told.own_attitude ? "from the drone" : "from its turning");
}

// How far the real drone turned from what the simulator makes of the same sticks.
export function against({apart}) {
  if (!apart.length) return row("It did not take off", "");
  const step = ms => ms === null ? "" : Math.abs(ms) < 3 ? ", in step" : `, ${Math.abs(ms)} ms ${ms > 0 ? "later" : "sooner"}`;
  return ["Roll", "Pitch", "Yaw"].map((name, i) => row(name, `${apart[i].dps.toFixed(0)}\u00b0/s apart${step(apart[i].later_ms)}`)).join("");
}

// ---- The whole flight.

// The curves of it, each {key, name, says, xs, ys, colour, digits, unit}, with no more points than are seen.
export function whole(run) {
  const {rows, told} = run, every = Math.max(1, Math.ceil(run.frames / POINTS)), at = Array.from({length: Math.ceil(run.frames / every)}, (_, k) => k * every);
  const curve = (key, name, says, value, colour, digits, unit) => ({key, name, says, xs: at.map(i => i * told.dt), ys: at.map(value), colour, digits, unit});
  const off = run.knows ? i => run.off(i) * 100 : rows.doubt ? i => rows.doubt[i] * 100 : null, volts = rows.volts && at.map(i => rows.volts[i]);
  const speed = curve("speed", "Speed", `up to ${run.fastest.toFixed(1)} m/s`, i => run.speeds[i], ACCENT, 1, " m/s"), out = [speed];
  if (off) { const line = curve("off", run.knows ? "Position error" : "Unsure by", "", off, YEL, 1, " cm"); out.push({...line, says: `up to ${Math.max(...line.ys).toFixed(1)} cm`}); }
  if (volts) out.push(curve("volts", "Battery", `down to ${Math.min(...volts).toFixed(2)} V`, i => rows.volts[i], GRN, 2, " V"));
  return out;
}

export const wholes = lines => lines.map(line => `<div class="over"><span><b>${line.name}</b><span class="q xs">${line.says}</span></span><div data-read="${line.key}">${spark(line.ys, 280, 46, line.colour)}</div></div>`).join("");

// Those curves as reading.js reads them.
export const plots = lines => Object.fromEntries(lines.map(line => [line.key, {
  group: "whole", lines: [line], says: at => `${at.toFixed(2)} s`,
  place: ({w, h}) => { const s = small(line.ys, w, h); return {x: at => s.px(line.xs.indexOf(at)), y: s.py, at: x => line.xs[Math.max(0, Math.min(line.xs.length - 1, Math.round(s.back(x))))], top: 0, high: h}; },
}]));

// And its laps: how long each took, how fast it was on average, and how far off it believed itself.
export function lapped(run) {
  const {told, rows} = run, mean = some => some.reduce((a, b) => a + b, 0) / Math.max(1, some.length), least = Math.min(...told.laps);
  const each = told.laps.map((s, k) => {
    const [from, to] = [run.frame(run.crossings[k]), run.frame(run.crossings[k + 1])], all = Array.from({length: Math.max(1, to - from)}, (_, i) => from + i);
    const off = run.knows ? mean(all.map(i => run.off(i))) : rows.doubt ? mean(all.map(i => rows.doubt[i])) : null;
    return `<tr><td>${k + 1}</td><td${s === least ? ` class="good"` : ""}>${seconds(s)}</td><td>${fix(mean(all.map(i => run.speeds[i])))} m/s</td><td>${off === null ? NONE : cm(off)}</td></tr>`;
  });
  return each.length ? `<table><thead><tr><th>Lap</th><th>Time</th><th>Speed</th><th>${run.knows ? "Off by" : "Unsure"}</th></tr></thead><tbody>${each.join("")}</tbody></table>` : `<div class="empty">No whole lap was flown</div>`;
}

// ---- The flight as text.

export function moment(run, time) {
  const i = run.frame(time), {rows} = run, {position, velocity} = run.state(time), {roll, pitch} = run.tilt(time), sticks = rows.sticks[i];
  const three = ([a, b, c]) => [a, b, -c].map(minus).join(", "), deg = x => `${x.toFixed(0).replace(/^-/, "\u2212")}\u00b0`;
  return row("Time", `${time.toFixed(3)} s`) + row("Place, m", three(position)) + row("Speed, m/s", three(velocity)) + row("Roll, pitch", `${deg(roll)}, ${deg(pitch)}`)
    + row("Sticks", sticks.slice(0, 3).map(minus).join(", ")) + row("Throttle", `${(sticks[3] * 100).toFixed(0)} %`) + (run.box ? "" : row("Air to a pipe", cm(rows.air[i])));
}
export const lines = run => run.text.map(({at, says, main}, i) => `<button class="line${main ? " large" : ""}" data-line="${i}"><i>${at.toFixed(2)}</i><span>${esc(says)}</span></button>`).join("");
