// The page of the best run: it plays the film of the run, and draws round it what was so at the
// moment that the film shows. The film is the clock, so nothing can run ahead of the picture.

import {FOUND, MISSED, Run, length, path, rotate} from "./best-run.js";
import {Flown, curves, follow, motors} from "./blackbox.js";
import {DISPLAYS, chosen, choose, dark} from "./display.js";
import {esc} from "./draw.js";

const $ = id => document.getElementById(id);
const RATES = [[.25, "¼"], [.5, "½"], [1, "1×"], [2, "2×"]];
const [SLOW, FAST] = [3, 8.5];  // m/s, the two ends of the colours of the trail
const TRAIL_S = 2.9;
const NARROW = matchMedia("(max-width: 999px)");  // the parts stand under each other then, as best.html has it too
const signed = x => `${x < -.5 ? "−" : ""}${Math.abs(x).toFixed(0)}`;
const seconds = x => x === null ? "–" : x.toFixed(2);
const say = (id, text) => { const node = $(id); if (node.textContent !== text) node.textContent = text; };
const fill = (id, html) => { const node = $(id); if (node.said !== html) node.innerHTML = node.said = html; };
const ask = async path => { const answer = await fetch(path); if (!answer.ok) throw new Error(`${answer.status}`); return answer.json(); };

const film = $("film");
const PHASES = {look: "Looking", "slow lap": "Slow lap", race: "Racing", landing: "Landing", "motors off": "Motors off", "take-off": "Take-off", hover: "Hovering"};  // of a logged flight
let run = null, runs = [], key = null, time = 0, rate = 1, playing = false, wanted = null, last = 0, sky = null, display = chosen();

// ---- The clock. With a film it is the picture that is on the screen, without one it runs by itself.

const filmed = () => Boolean(run && run.told.film);

function shown(_, picture) {
  time = picture.mediaTime;
  paint();
  film.requestVideoFrameCallback(shown);
}

function tick(now) {
  const passed = Math.min(.1, (now - last) / 1000);
  last = now;
  if (run && !filmed() && playing) {
    time = Math.min(run.seconds, time + passed * rate);
    if (time >= run.seconds) play(false);
    paint();
  } else if (filmed() && !film.requestVideoFrameCallback && time !== film.currentTime) {
    time = film.currentTime;
    paint();
  }
  requestAnimationFrame(tick);
}

function play(on) {
  playing = on;
  if (on && time >= run.seconds - .1) go(0);
  if (filmed()) {
    if (on) film.play().catch(() => play(false));
    else film.pause();
  }
  $("go").innerHTML = on ? '<svg width="16" height="16"><path d="M4 2v12M12 2v12" stroke="currentColor" stroke-width="4"/></svg>' : '<svg width="16" height="16"><path d="M3 1l11 7-11 7z" fill="currentColor"/></svg>';
  $("go").setAttribute("aria-label", on ? "Pause" : "Play");
}

// To a moment of the run. While the film is still on its way to one, only the newest wish is kept.
function go(to) {
  to = Math.max(0, Math.min(run.seconds, to));
  if (!filmed()) { time = to; paint(); return; }
  if (film.seeking) { wanted = to; return; }
  film.currentTime = Math.min(to + .001, Math.max(0, (film.duration || run.seconds) - .02));
}
film.addEventListener("seeked", () => { if (wanted !== null) { const to = wanted; wanted = null; go(to); } });
film.addEventListener("ended", () => play(false));
film.addEventListener("loadeddata", () => { if (!film.requestVideoFrameCallback) paint(); });

// A lap back goes to where this one began, or to the one before if that was only just now.
function lap(way) {
  const {crossings} = run, n = run.told.laps.length;
  if (way > 0) go(crossings.find((x, i) => i < n && x > time + .05) ?? run.finish);
  else go(crossings.findLast((x, i) => i < n && x < time - .6) ?? 0);
}

function pace(to) {
  rate = film.playbackRate = film.defaultPlaybackRate = to;
  $("rates").innerHTML = RATES.map(([x, name]) => `<button data-rate="${x}" class="${x === rate ? "on" : ""}" aria-pressed="${x === rate}">${name}</button>`).join("");
}

// ---- What stands still while a run plays.

const kv = (name, value) => `<div class="kv"><span>${esc(name)}</span><b>${esc(value)}</b></div>`;
const meta = (name, value) => `<div class="meta"><span>${esc(name)}</span><b>${esc(value)}</b></div>`;

// The parts that both layouts have move to the one that is shown.
function lay() {
  const [shown, other] = run.box ? ["box", "replay"] : ["replay", "box"];
  $(shown).append($("ban"), $("tilt"), $("play"));
  $(other).hidden = true;
  $(shown).hidden = !$("runs").hidden;
  say("n-speed", run.box ? "Speed, worked out" : "Speed");
  say("n-height", run.box ? "Height, worked out" : "Height");
  say("fastest", `Full bar: ${run.fastest.toFixed(1)} m/s, its fastest`);
  say("total", ` of ${run.seconds.toFixed(1)} s`);
}

function stillBox() {
  const {told} = run, turn = (x, i) => `${x.dps.toFixed(0)}°/s apart${x.later_ms === null ? "" : Math.abs(x.later_ms) < 3 ? ", in step" : `, ${Math.abs(x.later_ms)} ms ${x.later_ms > 0 ? "later" : "sooner"}`}`;
  $("metas").innerHTML = meta("Blackbox file", told.file) + meta("Flight in it", String(told.number)) + meta("Flight controller", told.firmware);
  say("made", "Blackbox");
  $("against").innerHTML = told.apart.length ? ["Roll", "Pitch", "Yaw"].map((name, i) => `<div class="kv tall"><span>${name}</span><b>${turn(told.apart[i], i)}</b></div>`).join("") : '<div class="kv tall"><span>It did not take off.</span></div>';
  say("against-says", "Typical difference in the air. The simulator flies the same sticks with the drone's own settings, and starts from the drone's tilt every half a second.");
  $("x-file").innerHTML = kv("Numbers written", `${Math.round(told.frames / Math.max(.01, told.seconds)).toLocaleString("en")} times a second`) + kv("Damaged", told.damaged ? `${told.damaged} of ${told.frames + told.damaged}` : "none") + kv("Tilt", told.own_attitude ? "written by the drone" : "from its turning");
}

function paintBox() {
  const {rows, told} = run, i = run.frame(time), flying = run.flying(time), event = run.event(time), over = time >= run.seconds - .05;
  $("ban").className = `ban ${over ? "g" : flying ? "y" : "n"}`;
  const state = over ? "Ended" : flying ? "Flying" : "On ground";
  $("b-state").classList.toggle("m", state.length > 8);
  say("b-state", state);
  say("b-lap", `Flight ${told.number} of the file`);
  say("b-says", event ? `${event[1][0].toUpperCase()}${event[1].slice(1)}.` : `Turning at ${run.turning[i].toFixed(0)}° a second.`);
  const chip = (name, value, look) => `<div class="chip ${look}"><span>${name}</span><b>${value}</b></div>`, volts = rows.volts ? rows.volts[i] : null;
  fill("chips", (volts === null ? "" : chip("Battery", `${volts.toFixed(2)} V`, volts / told.cells > 3.3 ? "g" : volts / told.cells > 3 ? "y" : "r")) + (rows.amps ? chip("Current", `${rows.amps[i].toFixed(1)} A`, "n") : "") + chip("Throttle", `${(rows.sticks[i][3] * 100).toFixed(0)} %`, "n"));
  // On a phone fewer units across make the words larger.
  const [across, down] = NARROW.matches ? [600, 340] : [1152, 576];
  $("curves").setAttribute("viewBox", `0 0 ${across} ${down}`);
  fill("curves", curves(run, time, across, down));
  fill("motors", motors(run, i));
  say("x-volts", volts === null ? "–" : volts.toFixed(2));
  const canvas = $("follow"), wide = canvas.clientWidth, high = canvas.clientHeight, sharp = (devicePixelRatio || 1) * (canvas.getBoundingClientRect().width / wide || 1);
  if (wide) {
    if (canvas.width !== Math.round(wide * sharp) || canvas.height !== Math.round(high * sharp)) { canvas.width = Math.round(wide * sharp); canvas.height = Math.round(high * sharp); }
    follow(canvas.getContext("2d"), run, time, wide, high, sharp, {ink: css("--ink"), panel: css("--panel"), faint: css("--line-faint"), yellow: css("--yellow")});
  }
  dials(i, run.state(time));
  timeline({lap: 0});
}

function still() {
  const {told} = run;
  $("scr").classList.remove("empty");
  lay();
  if (run.box) return stillBox();
  $("metas").innerHTML = meta("Track", told.track.title) + meta("Pilot", run.logged ? told.pilot : `${told.pilot}, by camera`)
    + (run.logged ? meta("Flight log", new Date(told.written * 1000).toLocaleString("en-GB", {day: "numeric", month: "short", hour: "2-digit", minute: "2-digit"})) : meta("Why this run", `Fastest clean run of ${told.drones.toLocaleString("en")}`))
    + meta("Best three laps in a row", told.best_s === null ? "–" : `${told.best_s.toFixed(2)} s`);
  say("made", run.logged ? told.source : "Simulated");
  say("n-fits", run.logged ? "Of them, fit the track" : "Mistaken for a joint");
  say("n-cross", run.knows ? "Cross: where it really is" : "Its own estimate, no cross");
  say("n-off", run.knows ? " cm off" : " cm unsure");
  say("n-key", run.logged ? "Yellow: found." : "Yellow: found. Dashed: missed. Red cross: mistaken.");
  say("n-eye", run.logged ? "From the drone's camera, as it came" : "From the drone's camera, drawn sharp");
  $("records").innerHTML = Object.entries(told.track.records).sort((a, b) => a[1] - b[1]).map(([name, s]) => kv(name, s.toFixed(2))).join("");
  say("gates", `${run.gates} gates`);
  say("leastsays", `Red mark: ${(run.least * 100).toFixed(0)} cm, its closest in this run`);
  $("least").style.left = `${Math.min(run.least / .6, .99) * 100}%`;
  say("slow", String(SLOW));
  say("fast", String(FAST));
  $("none").hidden = filmed();
  film.hidden = !filmed();
  if (!filmed()) say("none", run.logged ? "No video was kept of this flight, or it was not made ready on the drone's computer. Everything else plays." : "This run's camera pictures have not been drawn yet. Everything else plays.");
  $("seen").getContext("2d").clearRect(0, 0, 320, 240);
}

// The bar to jump in: the run's speed, its laps, and yellow under the best three.
let playhead = null;
function line() {
  const wide = $("line").clientWidth || 1370, high = $("line").clientHeight || 56, x = t => t / run.seconds * wide, y = v => high - 6 - v / run.fastest * (high - 24);
  const curve = run.speeds.map((v, i) => i % 3 ? "" : `${x(i * run.told.dt).toFixed(1)} ${y(Math.min(v, run.fastest)).toFixed(1)}`).filter(Boolean).join("L");
  const n = run.told.laps.length, [from, to] = run.told.best_laps || [];
  const laps = run.crossings.slice(0, n + 1).map((t, i) => `<path d="M${x(t).toFixed(1)} 0V${high}" stroke="var(--line)"/>` + (i < n ? `<text data-lap="${i + 1}" x="${(x(t) + 6).toFixed(1)}" y="14" font-size="13" font-weight="500" fill="var(--quiet)">${wide < 700 ? "" : "Lap "}${i + 1}</text>` : "")).join("");
  const best = !from ? "" : `<rect x="${x(run.crossings[from - 1]).toFixed(1)}" y="${high - 4}" width="${(x(run.crossings[to]) - x(run.crossings[from - 1])).toFixed(1)}" height="4" fill="var(--yellow)"/>`;
  $("line").setAttribute("viewBox", `0 0 ${wide} ${high}`);
  $("line").innerHTML = `${laps}${best}<path d="M${curve}" stroke="var(--grey)" stroke-width="2" fill="none"/><clipPath id="flown"><rect height="${high}" width="0"/></clipPath><path d="M${curve}" stroke="var(--ink)" stroke-width="3" fill="none" clip-path="url(#flown)"/><path id="hand" stroke="var(--ink)" stroke-width="2"/><circle id="knob" r="7" fill="var(--yellow)" stroke="var(--ink)" stroke-width="2"/>`;
  $("line").setAttribute("aria-valuemax", run.seconds.toFixed(1));
  playhead = {x, y, flown: $("line").querySelector("clipPath rect"), hand: $("hand"), knob: $("knob"), laps: [...$("line").querySelectorAll("[data-lap]")]};
}

// ---- What changes with every picture.

function paint() {
  if (!run) return;
  if (run.box) return paintBox();
  const {rows, told} = run, i = run.frame(time), state = run.state(time), laps = run.laps(time), next = rows.gate[i], picture = run.picture(time);
  const air = Math.max(0, rows.air[i]) * 100, off = run.knows ? length(run.error(i)) * 100 : null, unsure = rows.doubt ? rows.doubt[i] * 100 : null;

  banner(laps, i, next);
  const cell = (name, value, look = "") => `<div class="lapc ${look}"><div class="k">${name}</div><div class="big">${seconds(value)}</div></div>`;
  fill("four", cell(laps.over ? "Last lap flown" : laps.lap ? `This lap, lap ${laps.lap}` : "This lap", laps.now, "y") + cell("Last lap", laps.last) + cell("Best lap", laps.best) + cell("Best three in a row", laps.three, "n"));
  bars(laps);
  chips(picture, off, unsure, rows.volts[i]);
  ahead(state, next, laps.over);
  say("into", `${time.toFixed(2)} s into the run`);

  dials(i, state);
  say("charge", `${(rows.charge[i] * 100).toFixed(0)} % left`);
  say("air", air.toFixed(0));
  $("airbar").style.width = `${Math.min(1, air / 60) * 100}%`;
  say("volts", `${rows.volts[i].toFixed(2)} V`);
  say("throttle", `${(rows.sticks[i][3] * 100).toFixed(0)} %`);

  strip(laps, next);
  above(i, state, next);
  gets(picture, i, next, off, unsure);
  timeline(laps);
}

// How it is tilted, where the sticks are, and how fast and high it is.
function dials(i, state) {
  const {roll, pitch} = run.tilt(time);
  say("t-says", `${signed(roll)}° roll, ${signed(pitch)}° pitch`);
  fill("horizon", `<clipPath id="hz"><circle r="54"/></clipPath><g clip-path="url(#hz)"><g transform="rotate(${(-roll).toFixed(1)}) translate(0 ${Math.max(-60, Math.min(60, pitch)).toFixed(1)})"><rect x="-150" y="-300" width="300" height="300" fill="#1677D2"/><rect x="-150" width="300" height="300" fill="#8A6A45"/><path d="M-150 0H150" stroke="#fff" stroke-width="2"/></g></g><circle r="54" fill="none" stroke="var(--ink)" stroke-width="2"/><path d="M-34 0h22M12 0h22M0 -4v8" stroke="#F7BE00" stroke-width="5"/>`);
  const [r, p, y, throttle] = run.rows.sticks[i], speed = length(state.velocity);
  stick("left", y, 2 * throttle - 1);
  stick("right", r, p);
  say("speed", speed.toFixed(1));
  say("height", Math.max(0, -state.position[2]).toFixed(2));
  $("speedbar").style.width = `${Math.min(1, speed / run.fastest) * 100}%`;
}

// What it is doing. A logged flight says that itself, and how it ended.
function banner(laps, i, next) {
  const {told} = run, phase = run.logged ? told.rows.phase[i] : null, last = run.logged && time >= run.seconds - .05;
  const state = last ? told.crashed ? "Crashed" : "Ended" : phase ? PHASES[phase] || phase : laps.over ? "Finished" : laps.lap ? "Racing" : "Starting";
  const look = last ? told.crashed ? "r" : "g" : phase ? phase === "race" || phase === "slow lap" ? "y" : "n" : laps.over ? "g" : laps.lap ? "y" : "n";
  $("ban").className = `ban ${look}`;
  $("b-state").classList.toggle("m", state.length > 8);
  say("b-state", state);
  say("b-lap", laps.over ? `${told.laps.length} clean laps` : laps.lap ? run.logged ? `Lap ${laps.lap}` : `Lap ${laps.lap} of ${told.laps.length}` : "Before lap 1");
  say("b-says", last ? `It ended with: ${told.ended}.` : laps.over ? "No pipe was touched." : `Gate ${next + 1} is next.`);
}

function bars({lap}) {
  if (!run.told.laps.length) return fill("bars", `<text x="0" y="60" font-size="14" fill="var(--quiet)">No whole lap was flown.</text>`);
  const all = run.told.laps, wide = 336 / all.length, least = Math.min(...all), spread = Math.max(.05, Math.max(...all) - least);
  fill("bars", all.map((s, i) => {
    const high = 18 + (s - least) / spread * 54, now = i + 1 === lap;
    return `<rect x="${(i * wide + 3).toFixed(1)}" y="${(78 - high).toFixed(1)}" width="${(wide - 6).toFixed(1)}" height="${high.toFixed(1)}" fill="${now ? "var(--yellow)" : i + 1 < lap ? "var(--ink)" : "var(--off)"}"><title>Lap ${i + 1}: ${s.toFixed(2)} s</title></rect><text x="${((i + .5) * wide).toFixed(1)}" y="94" text-anchor="middle" font-size="13" fill="var(--quiet)">${i + 1}</text>`;
  }).join(""));
}

function chips(picture, off, unsure, volts) {
  const chip = (name, value, look) => `<div class="chip ${look}"><span>${name}</span><b>${value}</b></div>`, found = picture ? picture.found : 0;
  fill("chips", chip("Joint finder", `${found} joint${found === 1 ? "" : "s"}`, found >= 3 ? "g" : found ? "y" : "r")
    + (off === null ? chip("Unsure by", `${unsure.toFixed(1)} cm`, unsure < 10 ? "g" : unsure < 20 ? "y" : "r") : chip("Position", `${off.toFixed(1)} cm off`, off < 10 ? "g" : off < 20 ? "y" : "r"))
    + chip("Battery", `${volts.toFixed(2)} V`, volts > 3.3 ? "g" : volts > 3 ? "y" : "r") + (run.told.crashed ? chip("Crashes", "1", "r") : chip("Crashes", "0", "g")));
}

// The next gate and the one after it, over the camera's picture.
function ahead(state, next, over) {
  const [wide, high] = [1152, 576], edge = gate => run.see(run.outline(gate), state), here = edge(next);
  fill("ahead", over ? "" : `<path d="${path(edge((next + 1) % run.gates), wide, high)}" fill="none" stroke="#fff" stroke-width="2" stroke-dasharray="7 7" opacity=".75"/><path d="${path(here, wide, high)}" fill="none" stroke="#F7BE00" stroke-width="6" stroke-linejoin="miter"/>`);
  const inside = here.filter(p => p.ahead > 0 && p.x > 0 && p.x < 1 && p.y > 0 && p.y < 1), label = $("gatename");
  label.hidden = over || !inside.length;
  if (label.hidden) return;
  const top = inside.reduce((a, b) => b.y < a.y ? b : a), room = $("eye");
  say("gatename", `Gate ${next + 1}`);
  const x = Math.max(8, Math.min(room.clientWidth - 82, top.x * room.clientWidth - 34)), y = Math.max(38, Math.min(room.clientHeight - 36, top.y * room.clientHeight - 32));
  label.style.transform = `translate(${x.toFixed(0)}px,${y.toFixed(0)}px)`;
}

function stick(id, x, y) {
  const at = v => 42 + Math.max(-1, Math.min(1, v)) * 33;
  fill(id, `<path d="M42 0V84M0 42H84" stroke="var(--line)"/><rect x="1" y="1" width="82" height="82" fill="none" stroke="var(--ink)" stroke-width="2"/><circle cx="${at(x).toFixed(1)}" cy="${at(-y).toFixed(1)}" r="8" fill="var(--magenta)"/>`);
}

// The gates of this lap: when each was passed, and which is next.
function strip(laps, next) {
  const passed = run.passed(time);
  fill("strip", passed.map((at, gate) => {
    const [look, word] = !laps.over && gate === next ? ["y", "next"] : gate === 0 && laps.lap ? ["g", laps.over ? "finish" : "start"] : at !== null ? ["g", at.toFixed(2)] : ["n", "–"];
    return `<div class="gate ${look}"><b>${gate + 1}</b><span>${word}</span></div>`;
  }).join(""));
}

// ---- The track from above.

const up = p => [p[0], p[1], -p[2]];
const less = (a, b) => a.map((x, i) => x - b[i]), dotted = (a, b) => a.reduce((s, x, i) => s + x * b[i], 0);

// Where to look from, so that the track, the run and their shadows fill the room there is.
function looking(wide, high) {
  const {track} = run.told, ends = track.pipes.flat().map(up), [lo, hi] = [Math.min, Math.max].map(f => [0, 1, 2].map(i => f(...ends.map(p => p[i]))));
  const middle = [(lo[0] + hi[0]) / 2, (lo[1] + hi[1]) / 2, .5], az = 196 * Math.PI / 180, el = 24 * Math.PI / 180;
  const f = [-Math.cos(az) * Math.cos(el), -Math.sin(az) * Math.cos(el), -Math.sin(el)], eye = middle.map((x, i) => x - 6.5 * f[i]);
  const size = Math.hypot(f[0], f[1]), r = [f[1] / size, -f[0] / size, 0], u = [r[1] * f[2] - r[2] * f[1], r[2] * f[0] - r[0] * f[2], r[0] * f[1] - r[1] * f[0]];
  const flat = p => { const q = less(up(p), eye), z = dotted(q, f); return [-dotted(q, r) / z, -dotted(q, u) / z]; };
  const flown = run.rows.position.filter((_, i) => i % 5 === 0), all = [...track.pipes.flat(), ...flown, ...flown.map(([x, y]) => [x, y, 0])].map(flat);
  const x = all.map(p => p[0]), y = all.map(p => p[1]), [x0, x1, y0, y1] = [Math.min(...x), Math.max(...x), Math.min(...y), Math.max(...y)];
  const legend = wide > 600 ? 170 : 0, scale = Math.min((wide - legend - 24) / (x1 - x0), (high - 14) / (y1 - y0));
  return p => { const [a, b] = flat(p); return [(wide - legend) / 2 + scale * (a - (x0 + x1) / 2), high / 2 + scale * (b - (y0 + y1) / 2)]; };
}

const css = name => getComputedStyle(document.documentElement).getPropertyValue(name).trim();

function sized() {
  const canvas = $("sky"), wide = canvas.clientWidth, high = canvas.clientHeight, sharp = (devicePixelRatio || 1) * (canvas.getBoundingClientRect().width / wide || 1);
  if (!run || run.box || !wide) return;
  canvas.width = Math.round(wide * sharp);
  canvas.height = Math.round(high * sharp);
  const ramp = [0, 1, 2].map(i => css(`--ramp${i}`).split(",").map(Number));
  const colour = v => { const s = Math.max(0, Math.min(1, (v - SLOW) / (FAST - SLOW))) * 2, i = Math.min(1, Math.floor(s)); return `rgb(${ramp[i].map((x, k) => Math.round(x + (ramp[i + 1][k] - x) * (s - i))).join(",")})`; };
  const names = new Map();
  run.told.track.middle.forEach((m, i) => { const at = m.map(x => x.toFixed(2)).join(); names.set(at, [...(names.get(at) || []), i]); });
  sky = {context: canvas.getContext("2d"), wide, high, sharp, colour, at: looking(wide, high), ink: css("--ink"), panel: css("--panel"), faint: css("--line-faint"), magenta: css("--magenta"), yellow: css("--yellow"), names: [...names.values()]};
  placed();
}

// Where the names of the gates stand: at the gate's middle, or beside the name that is there.
function placed() {
  const taken = [];
  sky.names = sky.names.map(who => {
    let [x, y] = sky.at(run.told.track.middle[who[0]]);
    const text = who.map(i => i + 1).join(", "), wide = 9 * text.length + 10;
    while (taken.some(([a, b, c]) => Math.abs(x - a) < (wide + c) / 2 + 2 && Math.abs(y - b) < 24)) { x += 2; y -= 3; }
    y = Math.max(12, y);
    taken.push([x, y, wide]);
    return {who, text, wide, x, y};
  });
}

function above(i, state, next) {
  if (!sky) return;
  const {context: c, at, ink, yellow} = sky, {track} = run.told;
  const draw = (points, closed) => { c.beginPath(); points.map(at).forEach(([x, y], k) => k ? c.lineTo(x, y) : c.moveTo(x, y)); if (closed) c.closePath(); };
  const stroke = (colour, wide) => { c.strokeStyle = colour; c.lineWidth = wide; c.stroke(); };
  c.setTransform(sky.sharp, 0, 0, sky.sharp, 0, 0);
  c.clearRect(0, 0, sky.wide, sky.high);
  c.lineCap = c.lineJoin = "round";
  for (let k = -5; k <= 5; k++) {
    const a = k * .6096;
    draw([[a, -2.4384, 0], [a, 2.4384, 0]]);
    stroke(sky.faint, 1);
    if (Math.abs(k) <= 4) { draw([[-3.048, a, 0], [3.048, a, 0]]); stroke(sky.faint, 1); }
  }
  const gate = run.outline(next, 1);
  draw(gate, true);
  c.globalAlpha = .16;
  c.fillStyle = yellow;
  c.fill();
  c.globalAlpha = 1;
  for (const pipe of track.pipes) { draw(pipe); stroke(ink, 4); }
  draw(gate, true);
  stroke(yellow, 3);
  c.fillStyle = sky.magenta;
  for (const joint of track.joints) { const [x, y] = at(joint); c.beginPath(); c.arc(x, y, 5, 0, 7); c.fill(); }
  const from = Math.max(0, i - Math.round(TRAIL_S / run.told.dt));
  for (let k = from; k < i; k += 2) { draw(run.rows.position.slice(k, Math.min(i, k + 2) + 1)); stroke(sky.colour(run.speeds[k]), 4); }
  c.font = "800 15px Archivo";
  c.textAlign = "center";
  c.textBaseline = "middle";
  for (const {who, text, wide, x, y} of sky.names) {
    const on = who.includes(next);
    c.globalAlpha = on ? 1 : .82;
    c.fillStyle = on ? yellow : sky.panel;
    c.fillRect(x - wide / 2, y - 11, wide, 22);
    c.globalAlpha = 1;
    c.fillStyle = on ? "#15181C" : ink;
    c.fillText(text, x, y + 1);
  }
  // The drone, drawn larger than it is, and where on the floor it is above.
  const here = state.position, floor = [here[0], here[1], 0], [x, y] = at(floor);
  c.setLineDash([2, 4]);
  draw([here, floor]);
  stroke(ink, 1);
  c.setLineDash([]);
  c.globalAlpha = .3;
  c.fillStyle = ink;
  c.beginPath();
  c.ellipse(x, y, 9, 4, 0, 0, 7);
  c.fill();
  c.globalAlpha = 1;
  const part = p => rotate(state.attitude, p).map((v, k) => v + here[k]), arm = .085, hubs = [[arm, arm, 0], [arm, -arm, 0], [-arm, -arm, 0], [-arm, arm, 0]];
  for (const k of [0, 1]) { draw([part(hubs[k]), part(hubs[k + 2])]); stroke(ink, 3); }
  hubs.forEach(([a, b], k) => {
    draw(Array.from({length: 20}, (_, j) => part([a + .048 * Math.cos(j / 20 * 2 * Math.PI), b + .048 * Math.sin(j / 20 * 2 * Math.PI), 0])), true);
    c.globalAlpha = .6;
    c.fillStyle = sky.panel;
    c.fill();
    c.globalAlpha = 1;
    stroke(k < 2 ? yellow : ink, 2.4);
  });
}

// ---- What the network gets: its picture with what was found in it, and where it thinks it is.

function gets(picture, i, next, off, unsure) {
  const canvas = $("seen"), {film: cut} = run.told;
  if (cut && film.readyState >= 2) {
    // The picture stands under the sharp one, at the film's own size.
    canvas.getContext("2d").drawImage(film, 0, cut.high, 320, 240, 0, 0, 320, 240);
  }
  say("age", picture ? `its picture is ${(picture.age * 1000).toFixed(0)} ms old` : "no picture yet");
  fill("marks", (picture ? picture.marks : []).map(([x, y, kind]) => kind === FOUND || kind === MISSED
    ? `<rect x="${x - 7.4}" y="${y - 7.4}" width="14.8" height="14.8" fill="none" stroke-width="2.8" ${kind === FOUND ? 'stroke="#F7BE00"' : 'stroke="#fff" stroke-dasharray="3.7 2.8"'}/>`
    : `<path d="M${x - 6.5} ${y - 6.5}l13 13m0 -13l-13 13" stroke="#CF1322" stroke-width="3.7"/>`).join(""));
  const found = picture ? picture.found : 0, there = picture ? found + picture.missed : 0;
  // Which joints there were to find, only a simulator knows. A log says how many fit the track.
  say("found", run.logged ? `${found} joint${found === 1 ? "" : "s"} found` : `${found} of ${there} joints found`);
  say("joints", run.logged ? String(found) : `${found} of ${there}`);
  say("mistaken", String(!picture ? 0 : run.logged ? picture.fitted : picture.mistaken));
  say("late", `${(run.rows.video_frames[i] * run.told.dt * 1000).toFixed(0)} ms`);
  say("obeys", run.rows.stick_frames ? `${(run.rows.stick_frames[i] * run.told.dt * 1000).toFixed(0)} ms` : "–");
  say("off", (off ?? unsure).toFixed(1));
  // North is up and 6 cm is the edge. What is further off stays at the edge.
  const spot = k => { const [n, e] = run.error(k), far = Math.max(1, Math.hypot(n, e) * 100 / 5.6); return [86 + e / far * 100 * 86 / 6, 86 - n / far * 100 * 86 / 6].map(x => x.toFixed(1)); };
  const known = run.knows, trail = known ? Array.from({length: Math.min(26, i + 1)}, (_, k) => spot(i - k).join(" ")).join("L") : "", [x, y] = known ? spot(i) : [86, 86];
  fill("thinks", `<rect width="172" height="172" fill="var(--ground)"/><g fill="none" stroke="var(--line)"><circle cx="86" cy="86" r="28.7"/><circle cx="86" cy="86" r="71.7"/></g><text x="90" y="28" fill="var(--quiet)" font-size="13">5 cm</text>${known ? `<path d="M${trail}" stroke="var(--yellow)" stroke-width="3" fill="none"/><path d="M79 86h14M86 79v14" stroke="var(--ink)" stroke-width="3"/>` : `<circle cx="86" cy="86" r="${Math.min(84, unsure * 86 / 6).toFixed(1)}" fill="var(--yellow)" fill-opacity=".25" stroke="var(--yellow)" stroke-width="3"/>`}<circle cx="${x}" cy="${y}" r="7" fill="var(--yellow)" stroke="var(--ink)" stroke-width="2"/>`);
  fill("next", ["next", "then", "then"].map((word, k) => `<div class="gate ${k ? "n" : "y"}"><b>${(next + k) % run.gates + 1}</b><span>${word}</span></div>`).join(""));
}

function timeline({lap: now}) {
  const x = playhead.x(time);
  playhead.flown.setAttribute("width", x.toFixed(1));
  playhead.hand.setAttribute("d", `M${x.toFixed(1)} 0V60`);
  playhead.knob.setAttribute("cx", x.toFixed(1));
  playhead.knob.setAttribute("cy", playhead.y(Math.min(run.fastest, run.speeds[run.frame(time)])).toFixed(1));
  for (const [i, name] of playhead.laps.entries()) {
    name.setAttribute("fill", i + 1 === now ? "var(--ink)" : "var(--quiet)");
    name.setAttribute("font-weight", i + 1 === now ? "700" : "500");
  }
  $("line").setAttribute("aria-valuenow", time.toFixed(1));
  say("now", time.toFixed(2));
}

// ---- Which run, and how the page is shown.

function list() {
  const row = (r, ...cells) => `<button class="run${r.key === key ? " on" : ""}" data-run="${esc(r.key)}"><b>${esc(r.pilot)}</b><span>${esc(r.track)}</span><b>${r.best_s === null ? "–" : `${r.best_s.toFixed(2)} s`}</b><span>${r.laps}</span>${cells.map(cell => `<span>${esc(cell)}</span>`).join("")}</button>`;
  const part = (title, note, heads, rows) => !rows.length ? "" : `<section class="p"><h2>${title}<span>${note}</span></h2><div class="run heads">${heads.map(h => `<span>${h}</span>`).join("")}</div>${rows.join("")}</section>`;
  const four = ["Pilot", "Track", "Best three in a row", "Laps"];
  $("runs").innerHTML = part("Best runs", "simulated, choose one to play it", [...four, "Finished ten laps", "Saved"], runs.filter(r => r.kind === "run").map(r => row(r, `${r.finished.toLocaleString("en")} of ${r.drones.toLocaleString("en")} drones`, r.written)))
    + part("Flight logs", "of the real drone, and of practice", [...four, "Ended with", "Flown"], runs.filter(r => r.kind === "log").map(r => row(r, r.ended, `${r.written}, ${r.source.toLowerCase()}, ${r.seconds.toFixed(0)} s`)))
    + part("Blackbox files", "of the drone's flight controller, beside the simulator", ["File", "Flight in it", "", "", "Flight controller", "Copied here"], runs.filter(r => r.kind === "blackbox").map(r => `<button class="run${r.key === key ? " on" : ""}" data-run="${esc(r.key)}"><b>${esc(r.file)}</b><span>${r.number}</span><span></span><span></span><span>${esc(r.firmware)}</span><span>${esc(r.written)}</span></button>`));
}

function tab(name) {
  for (const button of document.querySelectorAll("[data-tab]")) button.classList.toggle("on", button.dataset.tab === name);
  $(run?.box ? "box" : "replay").hidden = name !== "replay";
  $("runs").hidden = name !== "runs";
  if (name === "runs") { if (run) play(false); list(); }
  else fit();
}

async function open(chosenKey) {
  const told = await ask(`/best/run?run=${encodeURIComponent(chosenKey)}`);
  film.pause();
  film.removeAttribute("src");
  film.load();  // or its last picture would stay
  run = told.kind === "blackbox" ? new Flown(told) : new Run(told);
  key = chosenKey;
  time = 0;
  wanted = null;
  still();
  if (filmed()) {
    film.src = `/best/film?run=${encodeURIComponent(key)}&made=${told.written}`;
    pace(rate);  // a new film begins at its own pace
  }
  history.replaceState(null, "", `?run=${encodeURIComponent(key)}`);
  play(false);
  fit();
}

// A log from this computer: chosen, or dropped on the page.
let quiet = 0;
function tell(words, stays) {
  $("says").hidden = !words;
  say("says", words);
  clearTimeout(quiet);
  if (words && !stays) quiet = setTimeout(() => tell(""), 9000);
}

async function take(file) {
  if (!file) return;
  if (run) play(false);
  tell(`Reading ${file.name} and flying its sticks in the simulator. A long flight takes a while.`, true);
  try {
    const answer = await fetch(`/best/open?name=${encodeURIComponent(file.name)}`, {method: "POST", body: file});
    if (answer.status === 403) return tell("A log can only be opened on the computer that the dashboard runs on.");
    if (!answer.ok) throw new Error(`${answer.status}`);
    const {key: taken, why} = await answer.json();
    if (!taken) return tell(`${file.name} can't be played: ${why}.`);
    await open(taken);
    runs = await ask("/best/runs");
    tab("replay");
    tell("");
    play(true);
  } catch (error) { tell(`${file.name} could not be opened (${error.message}).`); }
}
$("open").addEventListener("click", () => $("file").click());
$("file").addEventListener("change", () => { take($("file").files[0]); $("file").value = ""; });
addEventListener("dragover", event => { event.preventDefault(); $("scr").classList.add("drop"); });
addEventListener("dragleave", event => { if (!event.relatedTarget) $("scr").classList.remove("drop"); });
addEventListener("drop", event => { event.preventDefault(); $("scr").classList.remove("drop"); take(event.dataTransfer.files[0]); });

function settings(on) {
  $("menu").hidden = !on;
  $("brand").setAttribute("aria-expanded", String(on));
  $("menu").innerHTML = `<h2>Settings</h2><div class="k">Display</div><div class="seg">${DISPLAYS.map(([name, words]) => `<button data-choose="${name}" class="${name === display ? "on" : ""}" aria-pressed="${name === display}">${words}</button>`).join("")}</div><div class="k">As this device: dark when the computer or phone is set to dark, and light when it is not.</div>`;
}

const night = matchMedia("(prefers-color-scheme: dark)");
function lit() {
  if (dark(display, night.matches)) document.documentElement.dataset.display = "dark";
  else delete document.documentElement.dataset.display;
  sized();
  paint();
}

// A wide window shows the whole page at once, made as large as it fits. A narrow one has a layout
// of its own.
function fit() {
  const narrow = NARROW.matches, page = $("scr"), root = document.documentElement;
  root.classList.toggle("narrow", narrow);
  const [wide, high] = [root.clientWidth, root.clientHeight], scale = Math.min(wide / 1920, high / 1080);
  page.style.transform = narrow ? "" : `translate(${((wide - 1920 * scale) / 2).toFixed(1)}px,${((high - 1080 * scale) / 2).toFixed(1)}px) scale(${scale})`;
  if (run) line();
  sized();
  paint();
}

// ---- What the page is asked.

document.addEventListener("click", event => {
  const at = name => event.target.closest(`[data-${name}]`)?.dataset[name];
  if (event.target.closest("#brand")) return settings($("menu").hidden);
  if (at("choose")) { display = at("choose"); choose(display); settings(true); return lit(); }
  if (!event.target.closest("#menu")) settings(false);
  if (at("tab")) return tab(at("tab"));
  if (at("run")) return open(at("run")).then(() => { tab("replay"); play(true); }).catch(trouble);
  if (!run) return;
  if (at("rate")) pace(Number(at("rate")));
  if (at("do") === "go") play(!playing);
  if (at("do") === "back") lap(-1);
  if (at("do") === "on") lap(1);
});
const jump = event => { const box = $("line").getBoundingClientRect(); go((event.clientX - box.left) / box.width * run.seconds); };
$("line").addEventListener("pointerdown", event => { if (run) { $("line").setPointerCapture(event.pointerId); jump(event); } });
$("line").addEventListener("pointermove", event => { if (run && $("line").hasPointerCapture(event.pointerId)) jump(event); });
document.addEventListener("keydown", event => {
  if (event.key === "Escape") settings(false);
  if (!run || !$("runs").hidden || event.ctrlKey || event.metaKey || event.altKey) return;
  const does = {ArrowLeft: () => event.shiftKey ? lap(-1) : go(time - 1), ArrowRight: () => event.shiftKey ? lap(1) : go(time + 1), ",": () => go(time - run.told.dt * 2), ".": () => go(time + run.told.dt * 2), Home: () => go(0)};
  if (event.key === " " && !event.target.closest("button:not(#go),a")) { event.preventDefault(); play(!playing); }
  else if (does[event.key]) { event.preventDefault(); does[event.key](); }
});
$("go").addEventListener("keyup", event => { if (event.key === " ") event.preventDefault(); });  // the page has done it
night.addEventListener("change", lit);
addEventListener("resize", fit);
document.fonts.ready.then(() => paint());

function trouble(error) {
  run = null;
  $("scr").classList.add("empty");
  $("none").hidden = false;
  say("none", `The run could not be read (${error.message}). Reload the page to try again.`);
}

async function start() {
  pace(1);
  if (film.requestVideoFrameCallback) film.requestVideoFrameCallback(shown);
  requestAnimationFrame(tick);
  runs = await ask("/best/runs");
  const asked = new URLSearchParams(location.search).get("run"), first = runs.find(r => r.key === asked) || runs[0];
  fit();
  if (first) return open(first.key);
  $("none").hidden = false;
  say("none", "Open a log to play it: a blackbox file of Betaflight, or a flight log of ours. Every flight that the drone logs shows up here by itself.");
}
start().catch(trouble);
