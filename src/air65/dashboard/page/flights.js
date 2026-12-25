// The page that plays flights: it draws one in its room, live, and round that what was so at the
// moment that is shown. Beside it are all flights there are, in folders by track, passed and failed.

import {Above} from "./above.js";
import {Flown, curves, motors} from "./blackbox.js";
import {resizable} from "./boxes.js";
import {esc} from "./draw.js";
import {moving} from "./keys.js";
import {FOUND, MISTAKEN, Run, quickly} from "./flight.js";
import {FROM, SPEEDS, marks as worth, rows, some, top} from "./flights-simple.js";
import {acts} from "./answer.js";
import {VIEWS, Viewpoint, path, see} from "./look.js";
import {ordered} from "./order.js";
import {attendTo, heading, tell as tellMenu} from "./heading.js";
import {flown, remember} from "./parts.js";
import {NO_3D, Scene} from "./scene.js";
import {choosing, simple} from "./simple.js";
import {length, rotate} from "./vectors.js";

const $ = id => document.getElementById(id);
const [SLOWEST, QUICKEST] = [.1, 4];  // times as fast as it was flown: the ends of the slider
const [SLOW, FAST] = [3, 8.5];  // m/s, the two ends of the colours of the trail
const TRAIL_S = 2.9, BEHIND_S = 1.6;  // of the way it came: from above, and in the large picture
const PAINTS = [[.93, .35, .67], [.97, .75, 0]];  // of the drone's way, and of the simulated one's
const HOLD_S = .35;  // a step that is held goes on after so long, and then ever quicker
const REST_S = 1;  // how long a flight stands still at its end before it begins again
const NARROW = matchMedia("(max-width: 999px)");  // the parts stand under each other then, as flights.html has it too
const LOOKS = {"On board": "From the drone's camera, drawn sharp", Chase: "From behind the drone", Around: "From beside the drone", Above: "From above the track", Trackside: "From beside the track", Free: "From where you like"};
const PHASES = {look: "Looking", "slow lap": "Slow lap", race: "Racing", "flying back": "Flying back", landing: "Landing", "motors off": "Motors off", "take-off": "Take-off", hover: "Hovering"};  // of a logged flight
const css = name => getComputedStyle(document.documentElement).getPropertyValue(name).trim();
const signed = x => `${x < -.5 ? "\u2212" : ""}${Math.abs(x).toFixed(0)}`;
const seconds = x => x === null ? "\u2013" : x.toFixed(2);
const say = (id, text) => { const node = $(id); if (node.textContent !== text) node.textContent = text; };
const fill = (id, html) => { const node = $(id); if (node.said !== html) node.innerHTML = node.said = html; };
const ask = async (path, as = "json") => { const answer = await fetch(path); if (!answer.ok) throw new Error(`${answer.status}`); return answer[as](); };
const kv = (name, value) => `<div class="kv"><span>${esc(name)}</span><b>${esc(value)}</b></div>`;
const meta = (name, value, look = "") => `<div class="meta${look}"><span>${esc(name)}</span><b>${esc(value)}</b></div>`;
const chip = (name, value, look) => `<div class="chip ${look}"><span>${name}</span><b>${value}</b></div>`;

let run = null, runs = [], key = null, time = 0, rate = 1, playing = false, last = 0, stale = true, rested = 0, stepping = null;
let scene = null, flat = "", room = {name: null}, sky = null, look = null, side = "flights", held = "";
let point = new Viewpoint();
const keys = new Set();

// ---- The clock. A flight begins again when it is over.

function tick(now) {
  const passed = Math.min(.1, (now - last) / 1000);
  last = now;
  const down = (more, less) => keys.has(more) - keys.has(less);
  if (run && walks(down("KeyW", "KeyS"), down("KeyD", "KeyA"), down("KeyE", "KeyQ"), passed)) stale = true;
  if (run && playing && held !== "line") {
    if (time < run.seconds) { time = Math.min(run.seconds, time + passed * rate); rested = 0; stale = true; }
    else if ((rested += passed) > REST_S) { [time, rested, stale] = [0, 0, true]; point.jumps = true; }
  }
  if (run && stepping && (stepping.held += passed) > HOLD_S) {
    stepping.due += passed * quickly(stepping.held - HOLD_S, stepping.fine);
    const steps = Math.floor(stepping.due);
    stepping.due -= steps;
    if (steps) go(run.step(time, stepping.way * steps, stepping.fine));
  }
  if (run && stale) { stale = false; paint(passed); }
  requestAnimationFrame(tick);
}

const [PLAY, PAUSE] = ["M3 1l11 7-11 7z", "M4 2v12M12 2v12"];
function play(on) {
  playing = on;
  $("go").innerHTML = `<svg width="16" height="16"><path d="${on ? PAUSE : PLAY}" ${on ? 'stroke="currentColor" stroke-width="4"' : 'fill="currentColor"'}/></svg>`;
  $("go").setAttribute("aria-label", on ? "Pause" : "Play");
  if (!on) address();
}

function go(to) {
  to = Math.max(0, Math.min(run.seconds, to));
  if (Math.abs(to - time) > .3) point.jumps = true;
  [time, stale] = [to, true];
}
function step(to) { play(false); go(to); address(); }

// One frame: to the picture of the drone's camera that came next, or before. Or, if it is to be
// `fine`, one millisecond. Held, it runs on, and ever quicker.
function hold(way, fine) { step(run.step(time, way, fine)); stepping = {way, fine, held: 0, due: 0}; }
function letGo() { if (stepping) { stepping = null; address(); } }

// A lap back goes to where this one began, or to the one before if that was only just now.
function lap(way) {
  const {crossings} = run, n = run.told.laps.length;
  if (way > 0) go(crossings.find((x, i) => i < n && x > time + .05) ?? run.finish);
  else go(crossings.findLast((x, i) => i < n && x < time - .6) ?? 0);
  address();
}

function pace(to) {
  rate = Math.abs(Math.log(to)) < .12 ? 1 : to;
  $("pace").value = Math.log(rate / SLOWEST) / Math.log(QUICKEST / SLOWEST);
  say("usual", `${rate < 1 ? rate.toFixed(2) : rate.toFixed(1)}\u00d7`);
  fill("speeds", SPEEDS.map(([name, times]) => `<button data-pace="${times}" class="${times === rate ? "on" : ""}" aria-pressed="${times === rate}">${name}</button>`).join(""));
}

// ---- From where it is looked at. What was chosen last holds for the next flight too, and is kept
// for the next visit where the browser keeps anything.

function choose(name) {
  if (run.box && name === "On board") return;  // a blackbox file has no camera
  if (name !== point.view) point.go(name);
  chosen();
}
function chosen() {
  point.jumps = true;
  try { localStorage.setItem("flights view", JSON.stringify([point.view])); } catch { /* it is asked for again then */ }
  views();
  stale = true;
}
function kept() {
  try {
    const [name] = JSON.parse(localStorage.getItem("flights view"));
    if (VIEWS.includes(name)) { point = new Viewpoint(name); return; }
  } catch { /* nothing was kept */ }
  if (simple()) point = new Viewpoint("Trackside");  // the whole track in view, which from on board nobody new can make out
}
function walks(ahead, right, over, passed) {
  if (!ahead && !right && !over) return false;
  if (point.view === "On board") choose("Free");
  const was = point.view;
  point.walk([ahead, right, over], passed, keys.has("ShiftLeft"));
  if (was !== point.view) chosen();
  return true;
}

// The flight and the moment stand in the address, so that one comes back to them. Fly, which has
// only just written a log, names that by its file.
function address() { if (key) history.replaceState(null, "", `#run=${encodeURIComponent(key)}&t=${time.toFixed(3)}`); }
const asked = () => { const said = new URLSearchParams(location.hash.slice(1)); return {run: said.get("run"), log: said.get("log"), t: Number(said.get("t")) || 0}; };
const named = ({run: which, log}) => runs?.find(r => which ? r.key === which : log && r.file === log);

// ---- What stands still while a flight plays.

function still() {
  const {told} = run;
  $("scr").classList.remove("empty");
  $("scr").classList.toggle("box", Boolean(run.box));
  say("n-speed", run.box ? "Speed, worked out" : "Speed");
  say("n-height", run.box ? "Height, worked out" : "Height");
  say("fastest", `Full bar: ${run.fastest.toFixed(1)} m/s, its fastest`);
  say("total", ` of ${run.seconds.toFixed(1)} s`);
  $("none").hidden = true;
  if (run.box) return stillBox();
  const pilot = run.logged ? told.pilot : `${told.pilot}, by camera`;
  tellMenu({own: {flights: flown({...told, pilot, track: told.track.title})}});
  $("metas").innerHTML = meta("Track", told.track.title, " flown") + meta("Pilot", pilot, " flown")
    + meta(run.logged ? told.source : "Simulated", when(told.written)) + meta("Best three laps", told.best_s === null ? "\u2013" : `${told.best_s.toFixed(2)} s`);
  score(told.verdict);
  say("n-cross", run.knows ? "Cross: where it really is" : "Its own estimate, no cross");
  say("n-off", run.knows ? " cm off" : " cm unsure");
  say("n-key", !run.logged ? "Which joints there were, the simulator knows." : run.knows ? "Held against the joints that were in the picture." : "Held against the joints that should be there from where it believed it was. The truth isn't known.");
  const human = Object.entries(told.track.records).filter(([name]) => /human/i.test(name)).map(([, s]) => s).sort((a, b) => a - b)[0];
  say("human", human ? `best human, three: ${human.toFixed(2)} s` : "seconds");
  say("gates", `${run.gates} gates`);
  say("leastsays", `Red mark: ${(run.least * 100).toFixed(0)} cm, its closest in this flight`);
  $("least").style.left = `${Math.min(run.least / .6, .99) * 100}%`;
  say("slow", String(SLOW));
  say("fast", String(FAST));
  say("really", told.hall ? told.hall[0].toUpperCase() + told.hall.slice(1).replaceAll("_", " ") : "not known");
  say("shown-in", room.name ?? "no room");
  $("seen").getContext("2d").clearRect(0, 0, 320, 240);
  $("unseen").hidden = Boolean(told.sheets);
  say("unseen", "The pictures of this flight were not kept. What was found in them was.");
}

const when = written => new Date(written * 1000).toLocaleString("en-GB", {day: "numeric", month: "short", hour: "2-digit", minute: "2-digit"});

// The parts of the score, with what was measured for each and what that gave.
function score(verdict) {
  const {passed, reason, points, most, parts} = verdict, flag = passed === null ? "" : `<div class="flag ${passed ? "g" : "r"}">${passed ? "Passed" : "Failed"}</div>`;
  const known = parts.reduce((sum, part) => sum + (part.points === null ? 0 : part.most), 0);
  const of = !most ? "" : passed && known < 100 ? `of the ${known} that this flight can tell` : "of 100";
  $("parts").innerHTML = `<div class="total"><div class="big">${most ? points : "\u2013"}</div><div class="of">${of}</div>${flag}</div>${reason ? `<div class="k">${esc(reason[0].toUpperCase() + reason.slice(1))}</div>` : ""}`
    + parts.map(part => `<div class="count${part.points === null ? " no" : ""}"><div class="l"><span>${esc(part.name)}</span><b>${part.points === null ? "not counted" : `${Math.round(part.points)} of ${part.most}`}</b></div><div class="bar"><i style="width:${part.points === null ? 0 : part.points / part.most * 100}%"></i></div><div class="k">${esc(part.measured)}</div></div>`).join("");
}

function stillBox() {
  const {told} = run, turn = x => `${x.dps.toFixed(0)}\u00b0/s apart${x.later_ms === null ? "" : Math.abs(x.later_ms) < 3 ? ", in step" : `, ${Math.abs(x.later_ms)} ms ${x.later_ms > 0 ? "later" : "sooner"}`}`;
  tellMenu({own: {flights: {big: "", small: `Blackbox file ${told.file}`}}});
  $("metas").innerHTML = meta("Blackbox file", told.file) + meta("Flight in it", String(told.number)) + meta("Flight controller", told.firmware);
  $("against").innerHTML = told.apart.length ? ["Roll", "Pitch", "Yaw"].map((name, i) => `<div class="kv tall"><span>${name}</span><b>${turn(told.apart[i])}</b></div>`).join("") : '<div class="kv tall"><span>It did not take off.</span></div>';
  say("against-says", "Typical difference in the air. The simulator flies the same sticks with the drone's own settings, and starts from the drone's tilt every half a second. A blackbox doesn't know where the drone was: its path is worked out from its tilt and motors, and drifts.");
  $("x-file").innerHTML = kv("Numbers written", `${Math.round(told.frames / Math.max(.01, told.seconds)).toLocaleString("en")} times a second`) + kv("Damaged", told.damaged ? `${told.damaged} of ${told.frames + told.damaged}` : "none") + kv("Tilt", told.own_attitude ? "written by the drone" : "from its turning");
}

// The bar to jump in: the flight's speed, its laps, and yellow under the best three.
let playhead = null;
function line() {
  const few = simple(), wide = $("line").clientWidth || 1000, whole = $("line").clientHeight || 56, high = few ? whole - 20 : whole, x = t => t / run.seconds * wide, y = v => high - 6 - v / run.fastest * (high - 24);
  const curve = run.speeds.map((v, i) => i % 3 ? "" : `${x(i * run.told.dt).toFixed(1)} ${y(Math.min(v, run.fastest)).toFixed(1)}`).filter(Boolean).join("L");
  const n = run.told.laps.length, [from, to] = run.told.best_laps || [];
  const laps = run.crossings.slice(0, n + 1).map((t, i) => `<path d="M${x(t).toFixed(1)} 0V${high}" stroke="var(--line)"/>` + (i < n ? `<text data-lap="${i + 1}" x="${(x(t) + 6).toFixed(1)}" y="14" font-size="13" font-weight="500" fill="var(--quiet)">${few && x(run.told.laps[i]) > 110 ? `Lap ${i + 1}, ${run.told.laps[i].toFixed(2)} s` : `${wide < 700 ? "" : "Lap "}${i + 1}`}</text>` : "")).join("");
  const best = !from ? "" : `<rect x="${x(run.crossings[from - 1]).toFixed(1)}" y="${high - 4}" width="${(x(run.crossings[to]) - x(run.crossings[from - 1])).toFixed(1)}" height="4" fill="var(--yellow)"/>`;
  // Under the bar stands what is worth a look. Two that are close to each other share no place.
  let free = wide;
  const notes = (few ? worth(run) : []).reverse().map(({at, says, bad}) => {
    const long = 8 * says.length, left = Math.max(0, Math.min(free - long, x(at) - long / 2)), look = bad ? "var(--red-text)" : "var(--quiet)";
    free = left - 12;
    return `<path d="M${Math.min(x(at), wide - 1.5).toFixed(1)} 0V${high}" stroke="${look}" stroke-width="3"/><text data-at="${at.toFixed(3)}" x="${(left + long / 2).toFixed(1)}" y="${high + 16}" text-anchor="middle" font-size="14" font-weight="700" fill="${look}">${esc(says)}</text>`;
  }).join("");
  $("line").setAttribute("viewBox", `0 0 ${wide} ${whole}`);
  $("line").innerHTML = `${laps}${few ? "" : best}${notes}<path d="M${curve}" stroke="var(--grey)" stroke-width="2" fill="none"/><clipPath id="flown"><rect height="${high}" width="0"/></clipPath><path d="M${curve}" stroke="var(--ink)" stroke-width="3" fill="none" clip-path="url(#flown)"/><path id="hand" stroke="var(--ink)" stroke-width="2"/><circle id="knob" r="7" fill="var(--yellow)" stroke="var(--ink)" stroke-width="2"/>`;
  $("line").setAttribute("aria-valuemax", run.seconds.toFixed(1));
  playhead = {x, y, high, flown: $("line").querySelector("clipPath rect"), hand: $("hand"), knob: $("knob"), laps: [...$("line").querySelectorAll("[data-lap]")]};
}

// ---- What changes with every moment.

function paint(passed = 0) {
  const {rows} = run, i = run.frame(time), state = run.state(time), laps = run.laps(time), next = rows.gate[i];
  const picture = run.box ? null : run.picture(time), off = run.knows ? length(run.error(i)) * 100 : null, unsure = rows.doubt ? rows.doubt[i] * 100 : null;
  if (!run.box) gets(picture, i, off, unsure);
  const homing = !run.box && run.homing(time);
  view(state, homing || laps.over, next, passed, picture);
  dials(i, state);
  timeline(laps);
  if (simple()) return counts(i, state);
  if (side === "text") text(i, state);
  if (run.box) return paintBox(i);
  const air = Math.max(0, rows.air[i]) * 100;
  banner(laps, i, next, homing);
  const cell = (name, value, look = "") => `<div class="lapc ${look}"><div class="k">${name}</div><div class="big">${seconds(value)}</div></div>`;
  fill("four", cell(laps.over ? "Last lap flown" : laps.lap ? `This lap, lap ${laps.lap}` : "This lap", laps.now, "y") + cell("Last lap", laps.last) + cell("Best lap", laps.best) + cell("Best three in a row", laps.three, "n"));
  bars(laps);
  const found = picture ? picture.found : 0;
  fill("chips", chip("Joint finder", `${found} joint${found === 1 ? "" : "s"}`, found >= 3 ? "g" : found ? "y" : "r")
    + (off === null ? chip("Unsure by", `${unsure.toFixed(1)} cm`, unsure < 10 ? "g" : unsure < 20 ? "y" : "r") : chip("Position", `${off.toFixed(1)} cm off`, off < 10 ? "g" : off < 20 ? "y" : "r"))
    + chip("Battery", `${rows.volts[i].toFixed(2)} V`, rows.volts[i] > 3.3 ? "g" : rows.volts[i] > 3 ? "y" : "r"));
  say("charge", `${(rows.charge[i] * 100).toFixed(0)} % left`);
  say("air", air.toFixed(0));
  $("airbar").style.width = `${Math.min(1, air / 60) * 100}%`;
  say("volts", `${rows.volts[i].toFixed(2)} V`);
  say("throttle", `${(rows.sticks[i][3] * 100).toFixed(0)} %`);
  strip(laps, homing ? -1 : next);
  above(i, state, homing || laps.over ? -1 : next);
}

// The three numbers that stand over the picture where little is shown.
function counts(i, {velocity, position}) {
  say("c-speed", `${length(velocity).toFixed(1)} m/s`);
  say("c-height", `${Math.max(0, -position[2]).toFixed(2)} m`);
  say("c-air", `${(Math.max(0, run.rows.air[i]) * 100).toFixed(0)} cm`);
}

// The large picture, with the next gate and the one after it over it.
function view(state, over, next, passed, picture) {
  const canvas = $("view"), wide = canvas.clientWidth, high = canvas.clientHeight;
  if (!wide || !scene) return;
  const sharp = Math.min(NARROW.matches ? 1.5 : 2, devicePixelRatio || 1) * (canvas.getBoundingClientRect().width / wide), size = [wide, high].map(x => Math.round(x * sharp));
  if (canvas.width !== size[0] || canvas.height !== size[1]) [canvas.width, canvas.height] = size;
  look = point.from(state, run.told.lens, run.back(time), wide / high, passed);
  const drones = [{...state, paint: PAINTS[0], trail: run.trail(time, BEHIND_S)}];
  if (run.box) drones.push({...run.state(time, "sim_position"), paint: PAINTS[1], ghost: true, trail: run.trail(time, BEHIND_S, "sim_position")});
  scene.draw(look, {drones, size: point.size, empty: run.box, home: run.told.home});
  say("into", `${time.toFixed(run.filled(time) ? 3 : 2)} s into the flight`);
  $("ahead").setAttribute("viewBox", `0 0 ${wide} ${high}`);
  const marked = !run.box && !over, aboard = point.view === "On board", edge = marked ? run.outline(next) : [];
  fill("ahead", !marked ? "" : (aboard ? `<path d="${path(look, run.outline((next + 1) % run.gates), wide, high)}" fill="none" stroke="#fff" stroke-width="2" stroke-dasharray="7 7" opacity=".75"/>` : "") + `<path d="${path(look, edge, wide, high)}" fill="none" stroke="#F7BE00" stroke-width="${aboard ? 5 : 3}" stroke-linejoin="round"/>` + (aboard && picture ? squares(look, run.known(picture.number), wide, high) : ""));
  const inside = see(look, edge).filter(p => p.ahead > 0 && p.x > 0 && p.x < 1 && p.y > 0 && p.y < 1), label = $("gatename");
  label.hidden = !inside.length;
  if (label.hidden) return;
  const top = inside.reduce((a, b) => b.y < a.y ? b : a);
  say("gatename", `Gate ${next + 1}`);
  label.style.transform = `translate(${Math.max(8, Math.min(wide - 82, top.x * wide - 34)).toFixed(0)}px,${Math.max(simple() && !NARROW.matches ? 64 : 38, Math.min(high - 84, top.y * high - 32)).toFixed(0)}px)`;
}

// The joints that it found in its newest picture, where they are in the large one now.
const squares = (look, joints, wide, high) => see(look, joints).filter(p => p.ahead > 0).map(p => `<rect x="${(p.x * wide - 13).toFixed(1)}" y="${(p.y * high - 13).toFixed(1)}" width="26" height="26" fill="none" stroke="#F7BE00" stroke-width="3"/>`).join("");

// How it is tilted, where the sticks are, and how fast and high it is.
function dials(i, state) {
  const {roll, pitch} = run.tilt(time);
  say("t-says", `${signed(roll)}\u00b0 roll, ${signed(pitch)}\u00b0 pitch`);
  fill("horizon", `<clipPath id="hz"><circle r="54"/></clipPath><g clip-path="url(#hz)"><g transform="rotate(${(-roll).toFixed(1)}) translate(0 ${Math.max(-60, Math.min(60, pitch)).toFixed(1)})"><rect x="-150" y="-300" width="300" height="300" fill="#1677D2"/><rect x="-150" width="300" height="300" fill="#8A6A45"/><path d="M-150 0H150" stroke="#fff" stroke-width="2"/></g></g><circle r="54" fill="none" stroke="var(--ink)" stroke-width="2"/><path d="M-34 0h22M12 0h22M0 -4v8" stroke="#F7BE00" stroke-width="5"/>`);
  const [r, p, y, throttle] = run.rows.sticks[i], speed = length(state.velocity);
  stick("left", y, 2 * throttle - 1);
  stick("right", r, p);
  say("speed", speed.toFixed(1));
  say("height", Math.max(0, -state.position[2]).toFixed(2));
  $("speedbar").style.width = `${Math.min(1, speed / run.fastest) * 100}%`;
}

function stick(id, x, y) {
  const at = v => 42 + Math.max(-1, Math.min(1, v)) * 33;
  fill(id, `<path d="M42 0V84M0 42H84" stroke="var(--line)"/><rect x="1" y="1" width="82" height="82" fill="none" stroke="var(--ink)" stroke-width="2"/><circle cx="${at(x).toFixed(1)}" cy="${at(-y).toFixed(1)}" r="8" fill="var(--magenta)"/>`);
}

function state(words, look, tag, says) {
  $("ban").className = `ban ${look}`;
  $("b-state").classList.toggle("m", words.length > 8);
  say("b-state", words);
  say("b-lap", tag);
  say("b-says", says);
}

// What it is doing. A logged flight says that itself, and how it ended.
function banner(laps, i, next, homing) {
  const {told} = run, phase = run.logged ? told.rows.phase[i] : null, last = run.logged && time >= run.seconds - .05;
  const words = last ? told.crashed ? "Crashed" : "Ended" : phase ? PHASES[phase] || phase : laps.over ? "Finished" : laps.lap ? "Racing" : "Starting";
  const look = last ? told.crashed ? "r" : "g" : phase ? phase === "race" || phase === "slow lap" ? "y" : "n" : laps.over ? "g" : laps.lap ? "y" : "n";
  state(words, look, laps.over ? `${told.laps.length} laps` : laps.lap ? run.logged ? `Lap ${laps.lap}` : `Lap ${laps.lap} of ${told.laps.length}` : "Before lap 1", last ? `End: ${told.ended}` : homing ? "Back to where it stood" : laps.over ? run.logged ? "All laps done" : "No pipe was touched" : `Gate ${next + 1} is next`);
}

function paintBox(i) {
  const {rows, told} = run, flying = run.flying(time), event = run.event(time), over = time >= run.seconds - .05, volts = rows.volts ? rows.volts[i] : null;
  state(over ? "Ended" : flying ? "Flying" : "On ground", over ? "g" : flying ? "y" : "n", `Flight ${told.number}`, event ? `${event[1][0].toUpperCase()}${event[1].slice(1)}` : `Turning at ${run.turning[i].toFixed(0)}\u00b0 a second`);
  fill("chips", (volts === null ? "" : chip("Battery", `${volts.toFixed(2)} V`, volts / told.cells > 3.3 ? "g" : volts / told.cells > 3 ? "y" : "r")) + (rows.amps ? chip("Current", `${rows.amps[i].toFixed(1)} A`, "n") : "") + chip("Throttle", `${(rows.sticks[i][3] * 100).toFixed(0)} %`, "n"));
  const [across, down] = NARROW.matches ? [600, 420] : [800, 300];  // on a phone fewer units across make the words larger
  $("curves").setAttribute("viewBox", `0 0 ${across} ${down}`);
  fill("curves", curves(run, time, across, down));
  fill("motors", motors(run, i));
  say("x-volts", volts === null ? "\u2013" : volts.toFixed(2));
}

function bars({lap}) {
  if (!run.told.laps.length) return fill("bars", `<text x="0" y="50" font-size="14" fill="var(--quiet)">No whole lap was flown.</text>`);
  const all = run.told.laps, wide = 336 / all.length, least = Math.min(...all), spread = Math.max(.05, Math.max(...all) - least);
  fill("bars", all.map((s, i) => {
    const high = 18 + (s - least) / spread * 54, now = i + 1 === lap;
    return `<rect x="${(i * wide + 3).toFixed(1)}" y="${(78 - high).toFixed(1)}" width="${(wide - 6).toFixed(1)}" height="${high.toFixed(1)}" fill="${now ? "var(--yellow)" : i + 1 < lap ? "var(--ink)" : "var(--off)"}"><title>Lap ${i + 1}: ${s.toFixed(2)} s</title></rect><text x="${((i + .5) * wide).toFixed(1)}" y="94" text-anchor="middle" font-size="13" fill="var(--quiet)">${i + 1}</text>`;
  }).join(""));
}

// The gates of this lap: when each was passed, and which is next.
function strip(laps, next) {
  fill("strip", run.passed(time).map((at, gate) => {
    const [look, word] = !laps.over && gate === next ? ["y", "next"] : gate === 0 && laps.lap ? ["g", laps.over ? "end" : "start"] : at !== null ? ["g", at.toFixed(2)] : ["n", "\u2013"];
    return `<div class="gate ${look}"><b>${gate + 1}</b><span>${word}</span></div>`;
  }).join(""));
}

function timeline({lap: now}) {
  const x = playhead.x(time), filled = run.filled(time);
  playhead.flown.setAttribute("width", x.toFixed(1));
  playhead.hand.setAttribute("d", `M${x.toFixed(1)} 0V${playhead.high}`);
  playhead.knob.setAttribute("cx", x.toFixed(1));
  playhead.knob.setAttribute("cy", playhead.y(Math.min(run.fastest, run.speeds[run.frame(time)])).toFixed(1));
  for (const [i, name] of playhead.laps.entries()) {
    name.setAttribute("fill", i + 1 === now ? "var(--ink)" : "var(--quiet)");
    name.setAttribute("font-weight", i + 1 === now ? "700" : "500");
  }
  $("line").setAttribute("aria-valuenow", time.toFixed(1));
  say("now", time.toFixed(3));
  // Only every so often something was written down. Between that the drone is on a straight line.
  const every = Math.round(run.told.dt * 1000);
  const number = run.rows.picture?.[run.frame(time)] ?? -1, frame = number < 0 ? "" : `frame ${number + 1} of ${run.told.pictures.length}, `;
  say("kept", playing ? `recorded every ${every} ms` : filled ? `filled in, ${filled} ms after a record` : `${frame}as recorded`);
}

// ---- The track from above.

function sized() {
  const canvas = $("sky"), wide = canvas.clientWidth, high = canvas.clientHeight, sharp = (devicePixelRatio || 1) * (canvas.getBoundingClientRect().width / wide || 1);
  if (!run || run.box || !wide) return;
  [canvas.width, canvas.height] = [wide, high].map(x => Math.round(x * sharp));
  const ramp = [0, 1, 2].map(i => css(`--ramp${i}`).split(",").map(Number));
  const colour = v => { const s = Math.max(0, Math.min(1, (v - SLOW) / (FAST - SLOW))) * 2, i = Math.min(1, Math.floor(s)); return `rgb(${ramp[i].map((x, k) => Math.round(x + (ramp[i + 1][k] - x) * (s - i))).join(",")})`; };
  const names = new Map(), pipes = run.told.track.pipes.flat(), flown = run.rows.position.filter((_, i) => i % 5 === 0);
  run.told.track.middle.forEach((m, i) => { const at = m.map(x => x.toFixed(2)).join(); names.set(at, [...(names.get(at) || []), i]); });
  sky = {context: canvas.getContext("2d"), wide, high, sharp, colour, above: new Above(pipes, [...pipes, ...flown, ...flown.map(([x, y]) => [x, y, 0])], wide - 24, high - 16), ink: css("--ink"), panel: css("--panel"), faint: css("--line-faint"), magenta: css("--magenta"), yellow: css("--yellow"), names: [...names.values()]};
  sky.at = place => { const [x, y] = sky.above.at(place); return [x + 12, y + 8]; };
}

// Where the names of the gates stand: at the gate's middle, or beside the name that is there.
function placed() {
  const taken = [];
  return sky.names.map(who => {
    let [x, y] = sky.at(run.told.track.middle[who[0]]);
    const text = who.map(i => i + 1).join(", "), wide = 9 * text.length + 10;
    while (taken.some(([a, b, c]) => Math.abs(x - a) < (wide + c) / 2 + 2 && Math.abs(y - b) < 24)) { x += 2; y -= 3; }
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
  c.fillStyle = yellow;
  if (track.pipes.length) for (const line of run.pad()) { draw(line, true); c.fill(); }
  const gate = next < 0 ? [] : run.outline(next, 1);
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
  for (const {who, text, wide, x, y} of placed()) {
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

// The kept pictures come many on a sheet, and the next sheet is asked for ahead of time.
const sheets = new Map();
function sheet(number) {
  const {count, across, down} = run.told.sheets, most = Math.ceil(count / (across * down)), named = `/flights/sheet?run=${encodeURIComponent(key)}&n=${number % most}&made=${run.told.written}`;
  if (!sheets.has(named)) {
    const picture = new Image();
    picture.onload = () => { stale = true; };
    picture.src = named;
    sheets.set(named, picture);
    if (sheets.size > 12) sheets.delete(sheets.keys().next().value);
  }
  return sheets.get(named);
}

const marks = picture => picture.marks.map(([x, y, kind]) => kind === MISTAKEN
    ? `<path d="M${(x - 6.5).toFixed(1)} ${(y - 6.5).toFixed(1)}l13 13m0 -13l-13 13" stroke="#FF5C66" stroke-width="3.4"/>`
    : `<rect x="${(x - 7.4).toFixed(1)}" y="${(y - 7.4).toFixed(1)}" width="14.8" height="14.8" fill="none" stroke-width="2.8" ${kind === FOUND ? 'stroke="#F7BE00"' : 'stroke="#fff" stroke-dasharray="3.7 2.8"'}/>`).join("");

function gets(picture, i, off, unsure) {
  const kept = run.told.sheets, canvas = $("seen").getContext("2d");
  if (kept && picture) {
    const each = kept.across * kept.down, place = picture.number % each, from = sheet(Math.floor(picture.number / each));
    if (from.complete && from.naturalWidth) canvas.drawImage(from, place % kept.across * 320, Math.floor(place / kept.across) * 240, 320, 240, 0, 0, 320, 240);
    sheet(Math.floor(picture.number / each) + 1);
  }
  say("age", picture ? `its picture is ${(picture.age * 1000).toFixed(0)} ms old` : "no picture yet");
  fill("marks", picture ? marks(picture) : "");
  const found = picture ? picture.found : 0, there = picture ? found + picture.missed : 0;
  say("found", `${found} of ${there} joints found`);
  const count = (words, n, mark) => `<div class="kv"><span><i style="${mark}"></i>${words}</span><b>${n}</b></div>`;
  fill("joints", count("Joints found", `${found} of ${there}`, "border:2px solid var(--yellow)") + count("Missed", picture ? picture.missed : 0, "border:2px dashed var(--ink)") + count(run.logged ? "Fit no joint" : "Made up", picture ? picture.mistaken : 0, "background:var(--red-text)"));
  say("late", `${(run.rows.video_frames[i] * run.told.dt * 1000).toFixed(0)} ms`);
  say("off", (off ?? unsure).toFixed(1));
  // North is up and 6 cm is the edge. What is further off stays at the edge.
  const spot = k => { const [n, e] = run.error(k), far = Math.max(1, Math.hypot(n, e) * 100 / 5.6); return [86 + e / far * 100 * 86 / 6, 86 - n / far * 100 * 86 / 6].map(x => x.toFixed(1)); };
  const known = run.knows, trail = known ? Array.from({length: Math.min(26, i + 1)}, (_, k) => spot(i - k).join(" ")).join("L") : "", [x, y] = known ? spot(i) : [86, 86];
  fill("thinks", `<rect width="172" height="172" fill="var(--ground)"/><g fill="none" stroke="var(--line)"><circle cx="86" cy="86" r="28.7"/><circle cx="86" cy="86" r="71.7"/></g><text x="90" y="28" fill="var(--quiet)" font-size="13">5 cm</text>${known ? `<path d="M${trail}" stroke="var(--yellow)" stroke-width="3" fill="none"/><path d="M79 86h14M86 79v14" stroke="var(--ink)" stroke-width="3"/>` : `<circle cx="86" cy="86" r="${Math.min(84, unsure * 86 / 6).toFixed(1)}" fill="var(--yellow)" fill-opacity=".25" stroke="var(--yellow)" stroke-width="3"/>`}<circle cx="${x}" cy="${y}" r="7" fill="var(--yellow)" stroke="var(--ink)" stroke-width="2"/>`);
}

// ---- The flight as text.

function lines() {
  $("t-lines").innerHTML = run.text.map(({at, says, main}, i) => `<button class="tl-line${main ? " big-one" : ""}" data-line="${i}"><i>${at.toFixed(2)}</i><span>${esc(says)}</span></button>`).join("");
  lines.on = -1;
}

function text(i, {position, velocity}) {
  const {rows} = run, words = (name, ...values) => `<div><span>${name}</span><b>${values.join("&nbsp; ")}</b></div>`, m = x => x.toFixed(2).replace("-", "\u2212"), [r, p, y, throttle] = rows.sticks[i], {roll, pitch} = run.tilt(time);
  fill("t-now", words("Time", `${time.toFixed(3)} s`) + words("North, east, height", m(position[0]), m(position[1]), m(-position[2])) + words("The same, m/s", m(velocity[0]), m(velocity[1]), m(-velocity[2])) + words("Roll, pitch", `${signed(roll)}\u00b0`, `${signed(pitch)}\u00b0`)
    + words("Roll, pitch, yaw sticks", m(r), m(p), m(y)) + words("Throttle", `${(throttle * 100).toFixed(0)} %`) + (run.box ? "" : words("Air to a pipe", `${(rows.air[i] * 100).toFixed(1)} cm`)));
  const at = run.text.findLastIndex(line => line.at <= time + 1e-6);
  if (at === lines.on) return;
  lines.on = at;
  const box = $("t-lines"), all = [...box.children];
  all.forEach((line, k) => { line.classList.toggle("on", k === at); line.classList.toggle("later", k > at); });
  if (all[at] && !box.matches(":hover")) box.scrollTop = all[at].offsetTop - box.offsetTop - box.clientHeight / 2;
}

// ---- Which flight: the folders, and what of them is shown.

const SHOWN = {track: "", passed: "", pilot: "", by: "score", turned: false, find: ""};
const TURNS = {score: ["Best first", "Worst first"], time: ["Quickest first", "Slowest first"], date: ["Newest first", "Oldest first"]};
const shut = new Set();

function filters() {
  const options = (id, all, names) => { $(id).innerHTML = `<option value="">${all}</option>` + names.map(name => `<option${name === SHOWN[id.slice(2)] ? " selected" : ""}>${esc(name)}</option>`).join(""); };
  options("f-track", "Every track", [...new Set(runs.map(r => r.track))].sort());
  options("f-pilot", "Every pilot", [...new Set(runs.map(r => r.pilot).filter(Boolean))].sort());
}

function folders() {
  const there = ordered(runs, SHOWN);
  if (simple()) {
    fill("f-some", some(runs, SHOWN));
    const box = $("folders");
    box.innerHTML = rows(there, key) || (runs.length ? '<div class="nothing">No flight is like that.</div>' : "");
    const on = box.querySelector(".run.on"), from = on && on.offsetTop - box.offsetTop;
    if (on && (from < box.scrollTop || from + on.offsetHeight > box.scrollTop + box.clientHeight)) box.scrollTop = from - (box.clientHeight - on.offsetHeight) / 2;
    return;
  }
  const tracks = [...new Set(there.map(r => r.track))].sort((a, b) => (a === "No track") - (b === "No track") || a.localeCompare(b));
  $("f-turn").textContent = TURNS[SHOWN.by][+SHOWN.turned];
  const entry = r => {
    const [points, look] = r.most ? [r.points, r.passed ? "g" : "r"] : ["\u2013", "n"], what = r.kind === "blackbox" ? `${r.file}, flight ${r.number}` : r.best_s ? `Three laps in ${r.best_s.toFixed(2)} s` : r.laps ? `${r.laps} lap${r.laps === 1 ? "" : "s"}` : "No whole lap";
    return `<button class="run${r.key === key ? " on" : ""}" data-run="${esc(r.key)}"><span class="pts ${look}">${points}</span><span class="what"><b>${esc(what)}</b><span>${esc([r.written, r.pilot, r.kind === "run" && "laps only, no take-off"].filter(Boolean).join(", "))}</span>${r.passed || !r.reason ? "" : `<span class="why">${esc(r.reason[0].toUpperCase() + r.reason.slice(1))}</span>`}</span></button>`;
  };
  const folder = (name, look, some) => some.length ? `<div class="folder ${look}">${name}, ${some.length}</div>${some.map(entry).join("")}` : "";
  $("folders").innerHTML = tracks.map(track => {
    const some = there.filter(r => r.track === track);
    return `<details class="track" data-track="${esc(track)}"${shut.has(track) ? "" : " open"}><summary><b>${esc(track)}</b><span>${some.length}</span></summary>${folder("Passed", "good", some.filter(r => r.passed))}${folder("Failed", "bad", some.filter(r => r.passed === false))}${folder("Without a score", "", some.filter(r => r.passed === null))}</details>`;
  }).join("") || `<div class="nothing">${runs.length ? "No flight is like that." : "No flight has been kept yet."}</div>`;
}

// The column at the left has two sides: how the flight went, and which flights there are.
function show(tab) {
  $("scr").classList.toggle("listing", tab === "list");
  for (const button of document.querySelectorAll("[data-tab]")) {
    button.classList.toggle("on", button.dataset.tab === tab);
    button.setAttribute("aria-pressed", String(button.dataset.tab === tab));
  }
}

function turnTo(name) {
  side = name;
  document.querySelector("[data-side]").setAttribute("aria-pressed", String(name === "text"));
  $("side-flights").hidden = name !== "flights";
  $("side-text").hidden = name !== "text";
  $("side-drive").hidden = name !== "drive";
  $("open").setAttribute("aria-pressed", String(name === "drive"));
  lines.on = -1;
  stale = true;
}

function views() {
  fill("views", VIEWS.map((name, i) => `<button data-view="${name}" class="${name === point.view ? "on" : ""}" aria-pressed="${name === point.view}" title="Key ${i + 1}"><i>${i + 1}</i>${simple() ? FROM[name] : name}</button>`).join(""));
  say("n-eye", !simple() ? LOOKS[point.view] : point.view === "Free" ? "Drag to look round, scroll to come nearer" : "");
}

async function open(chosen, at = 0) {
  const told = await ask(`/flights/run?run=${encodeURIComponent(chosen)}`);
  run = told.kind === "blackbox" ? new Flown(told) : new Run(told);
  key = chosen;
  time = Math.min(at, run.seconds);
  sheets.clear();
  still();
  answered();
  if (flat) { $("none").hidden = false; say("none", flat); }
  scene?.track(run.box ? null : told.track);
  if (run.box && point.view === "On board") point = new Viewpoint("Chase");
  const flown = [...run.rows.position.filter((_, i) => i % 5 === 0), ...(run.told.track?.joints || [])];
  point.watch(flown);
  point.jumps = true;
  point.inside = place => run.box || !scene ? place : scene.inside(place);
  views();
  lines();
  folders();
  fit();
  address();
}

// The logs in Google Drive, in the folders they have there. One that is on the dashboard's own
// computer too is played from there.
const flownAt = name => { const at = name.match(/^(\d{4})-(\d\d)-(\d\d)_(\d\d)(\d\d)/); return at ? new Date(at[1], at[2] - 1, at[3], at[4], at[5]).toLocaleString("en-GB", {day: "2-digit", month: "short", hour: "2-digit", minute: "2-digit"}) : name; };

async function drive() {
  const note = words => { $("drive").innerHTML = `<div class="nothing">${esc(words)}</div>`; };
  note("Looking in Google Drive.");
  try {
    const {flights, why, signed_in} = await ask("/flights/drive");
    if (!flights) return note(signed_in ? `${why}. The flights on the dashboard's own computer are under Flights.` : `${why}. The README says how, under Flight logs.`);
    if (!flights.length) return note("No flight is in Google Drive yet.");
    const tracks = Map.groupBy(flights, f => f.folders[0] || "Other flights");
    $("drive").innerHTML = [...tracks].sort(([a], [b]) => a.localeCompare(b)).map(([track, some]) => {
      const results = [...Map.groupBy(some, f => f.folders[1] || "")].sort(([a], [b]) => (a === "Failed") - (b === "Failed"));
      return `<details class="track" open><summary><b>${esc(track)}</b><span>${some.length}</span></summary>${results.map(([result, those]) => (result ? `<div class="folder ${{Passed: "good", Failed: "bad"}[result] || ""}">${esc(result)}, ${those.length}</div>` : "") + those.sort((a, b) => b.name.localeCompare(a.name)).map(f => `<button class="run" data-drive="${esc(f.id)}" data-key="${esc(f.key || "")}"><span class="what"><b>${esc(flownAt(f.name))}</b><span class="why">${esc(f.about)}</span></span></button>`).join("")).join("")}</details>`;
    }).join("");
  } catch (error) { note(`Google Drive could not be asked (${error.message}).`); }
}

async function bring(id, known) {
  let here = known;
  tell("Bringing the flight from Google Drive.", true);
  try {
    if (!here) {
      const answer = await fetch(`/flights/fetch?id=${encodeURIComponent(id)}`, {method: "POST"});
      if (!answer.ok) throw new Error(`${answer.status}`);
      const {key: brought, why} = await answer.json();
      if (!brought) return tell(`The flight can't be played: ${why}.`);
      here = brought;
    }
    runs = await ask("/flights/list");
    filters();
    await open(here);
    turnTo("flights");
    tell("");
    play(true);
  } catch (error) { tell(`The flight could not be opened (${error.message}).`); }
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
  tell(`Reading ${file.name}. The sticks of a blackbox file are flown in the simulator first, and for a long flight that takes a while.`, true);
  try {
    const answer = await fetch(`/flights/open?name=${encodeURIComponent(file.name)}`, {method: "POST", body: file});
    if (answer.status === 403) return tell("A log can only be opened on the computer that the dashboard runs on.");
    if (!answer.ok) throw new Error(`${answer.status}`);
    const {key: taken, why} = await answer.json();
    if (!taken) return tell(`${file.name} can't be played: ${why}.`);
    runs = await ask("/flights/list");
    filters();
    await open(taken);
    tell("");
    play(true);
  } catch (error) { tell(`${file.name} could not be opened (${error.message}).`); }
}

// How much the page shows. Where that is little, the list has no filters but its own, so none that
// was set before goes on without being seen.
let failed = false;
const answered = () => fill("answer", simple() ? top({run, there: runs && runs.length, trouble: failed}) : "");
function few() {
  $("scr").classList.toggle("few", simple());
  fill("acts", simple() ? "" : acts({simple: false}));
  if (simple()) {
    Object.assign(SHOWN, {track: "", pilot: "", turned: false, by: SHOWN.by === "date" ? "date" : "score"});
    $("f-turn").setAttribute("aria-pressed", "false");
    turnTo("flights");
  }
  answered();
}
function shown() {
  $("f-passed").value = SHOWN.passed;
  $("f-by").value = SHOWN.by;
  if (!runs) return;
  filters();
  folders();
}

// A wide window shows the whole page at once, made as large as it fits under the menu. What is
// left under it goes to the pictures and the lists. A narrow one has a layout of its own.
function fit() {
  const narrow = NARROW.matches, page = $("scr"), root = document.documentElement;
  root.classList.toggle("narrow", narrow);
  // With little on it the page is as wide as the window, and only larger where that is a large one.
  const [wide, high] = [root.clientWidth, root.clientHeight - heading.offsetHeight], fits = Math.min(wide / 1920, high / 1000), scale = simple() ? Math.max(1, fits) : fits, across = simple() ? wide / scale : 1920;
  page.style.width = narrow ? "" : `${across.toFixed(1)}px`;
  page.style.transform = narrow ? "" : `translate(${((wide - across * scale) / 2).toFixed(1)}px,0) scale(${scale})`;
  page.style.height = narrow ? "" : `${(high / scale).toFixed(1)}px`;
  if (run) line();
  sized();
  stale = true;
}

// ---- What the page is asked.

const DOES = {"lap-back": () => lap(-1), "lap-on": () => lap(1), go: () => play(!playing)};
document.addEventListener("click", event => {
  const at = name => event.target.closest(`[data-${name}]`)?.dataset[name];
  if (at("tab")) return show(at("tab"));
  if (at("side")) return turnTo(side === at("side") ? "flights" : at("side"));
  if (at("drive")) return bring(at("drive"), at("key"));
  for (const name of ["passed", "by"]) if (at(name) !== undefined) { SHOWN[name] = at(name); return shown(); }
  if (at("run")) return open(at("run")).then(() => play(true)).catch(trouble);
  if (!run) return;
  if (at("view")) choose(at("view"));
  if (at("pace")) pace(Number(at("pace")));
  if (at("line")) step(run.text[at("line")].at);
  if (at("do")) DOES[at("do")]();
  if (at("step") && !event.detail) step(run.step(time, Number(at("step")), at("fine") !== undefined));  // by a key, or by a program that reads the page out
});
for (const button of document.querySelectorAll("[data-step]")) {
  button.addEventListener("pointerdown", event => { if (run && !event.button) { button.setPointerCapture(event.pointerId); hold(Number(button.dataset.step), "fine" in button.dataset); } });
  for (const name of ["pointerup", "pointercancel"]) button.addEventListener(name, letGo);
  button.addEventListener("contextmenu", event => event.preventDefault());  // which a finger that holds would open
}
$("open").addEventListener("click", () => { if (side === "drive") return turnTo("flights"); turnTo("drive"); drive(); });
$("from-file").addEventListener("click", () => $("file").click());
$("file").addEventListener("change", () => { take($("file").files[0]); $("file").value = ""; });
$("pace").addEventListener("input", () => pace(SLOWEST * (QUICKEST / SLOWEST) ** Number($("pace").value)));
$("usual").addEventListener("click", () => pace(1));
for (const name of ["track", "passed", "pilot", "by"]) $(`f-${name}`).addEventListener("change", event => { SHOWN[name] = event.target.value; event.target.blur(); folders(); });
$("f-find").addEventListener("input", event => { SHOWN.find = event.target.value.trim(); folders(); });
$("f-turn").addEventListener("click", () => { SHOWN.turned = !SHOWN.turned; $("f-turn").setAttribute("aria-pressed", String(SHOWN.turned)); folders(); });
$("folders").addEventListener("toggle", event => { const {track} = event.target.dataset; event.target.open ? shut.delete(track) : shut.add(track); }, true);
addEventListener("dragover", event => { event.preventDefault(); $("scr").classList.add("drop"); });
addEventListener("dragleave", event => { if (!event.relatedTarget) $("scr").classList.remove("drop"); });
addEventListener("drop", event => { event.preventDefault(); $("scr").classList.remove("drop"); take(event.dataTransfer.files[0]); });

const jump = event => { const box = $("line").getBoundingClientRect(); go((event.clientX - box.left) / box.width * run.seconds); };
$("line").addEventListener("pointerdown", event => { if (run) { $("line").setPointerCapture(event.pointerId); const mark = event.target.dataset.at; if (mark) return go(Number(mark)); held = "line"; jump(event); } });
$("line").addEventListener("pointermove", event => { if (held === "line") jump(event); });
for (const name of ["pointerup", "pointercancel"]) $("line").addEventListener(name, () => { held = ""; address(); });

// One finger or the mouse's button turns a picture, two fingers or the wheel go nearer.
function turned(node, {drag, nearer}) {
  const fingers = new Map();
  node.addEventListener("pointerdown", event => { node.setPointerCapture(event.pointerId); fingers.set(event.pointerId, [event.clientX, event.clientY]); });
  node.addEventListener("pointermove", event => {
    const old = fingers.get(event.pointerId);
    if (!old || !run) return;
    const now = [event.clientX, event.clientY], other = [...fingers].find(([id]) => id !== event.pointerId)?.[1];
    fingers.set(event.pointerId, now);
    if (other) nearer(Math.hypot(now[0] - other[0], now[1] - other[1]) / Math.max(1, Math.hypot(old[0] - other[0], old[1] - other[1])), now);
    else drag(now[0] - old[0], now[1] - old[1], event.buttons === 2);
    stale = true;
  });
  for (const name of ["pointerup", "pointercancel"]) node.addEventListener(name, event => fingers.delete(event.pointerId));
  node.addEventListener("wheel", event => { event.preventDefault(); if (run) { nearer(Math.exp(-.0015 * event.deltaY), [event.clientX, event.clientY]); stale = true; } }, {passive: false});
  node.addEventListener("contextmenu", event => event.preventDefault());
}
turned($("view"), {
  drag: (across, down) => { if (point.view === "On board" || point.view === "Chase") choose("Around"); point.drag(across, down); },
  nearer: times => { if (point.view !== "On board") point.nearer(times); },
});
turned($("sky"), {
  drag: (across, down, moves) => moves ? sky.above.move(across, down) : sky.above.turn(.006 * across, .006 * down),
  nearer: (times, [x, y]) => { const box = $("sky").getBoundingClientRect(), scale = box.width / $("sky").clientWidth; sky.above.zoom(times, [(x - box.left) / scale - 12, (y - box.top) / scale - 8]); },
});
$("sky").addEventListener("dblclick", () => { sky?.above.back(); stale = true; });

document.addEventListener("keydown", event => {
  if (!run || event.ctrlKey || event.metaKey || event.target.closest("select,input:not([type=range])")) return;
  if (/^(Key[WASDQE]|ShiftLeft)$/.test(event.code)) keys.add(event.code);
  const one = way => event.repeat ? null : event.shiftKey ? lap(way) : hold(way, event.altKey);
  const does = {ArrowLeft: () => one(-1), ArrowRight: () => one(1), Home: () => go(0)};
  for (const [i, name] of VIEWS.entries()) does[i + 1] = () => choose(name);
  if (event.key === " " && !event.target.closest("button:not(#go),a")) { event.preventDefault(); play(!playing); }
  else if (does[event.key]) { event.preventDefault(); does[event.key](); }
});
document.addEventListener("keyup", event => { keys.delete(event.code); if (/^(Arrow.*|h|l)$/i.test(event.key)) letGo(); });

// And what those of keys.js do here. A row is gone to in the list, so that is brought into sight.
function listed() {
  if (side === "text") return [];
  if (side !== "drive") turnTo("flights");
  show("list");
  return [...document.querySelectorAll("#folders .run,#drive .run")].filter(row => row.offsetParent);
}
const flying = does => () => { if (!run) return false; does(); };
const held_on = way => event => { if (!run) return false; if (!event.repeat) hold(way, false); };
const QUICKER = 1.25;
const paced = times => flying(() => pace(Math.max(SLOWEST, Math.min(QUICKEST, rate * times))));
const OWN = [
  ["Space", "Play and pause"],
  ["h  l", "A frame back and on. Held, it runs on", {h: held_on(-1), l: held_on(1)}],
  ["H  L", "A lap back and on", {H: flying(() => lap(-1)), L: flying(() => lap(1))}],
  ["0  $", "The start and the end of the flight", {0: flying(() => step(0)), $: flying(() => step(run.seconds))}],
  [",  .", "Slower and faster", {",": paced(1 / QUICKER), ".": paced(QUICKER)}],
  ["1 to 6", "From where to look"],
  ["o", "The whole track in view", {o: flying(() => { choose("Free"); point.all(); views(); })}],
  ["W A S D Q E", "Fly the free camera"],
];
moving({
  on: () => "flights", rows: listed, more: () => OWN,
  find: () => { turnTo("flights"); show("list"); return $("f-find"); },
});
addEventListener("blur", () => { keys.clear(); letGo(); });
$("go").addEventListener("keyup", event => { if (event.key === " ") event.preventDefault(); });  // the page has done it
addEventListener("resize", fit);
addEventListener("pagehide", address);
addEventListener("hashchange", () => { const to = asked(), which = to.run || named(to)?.key; if (which && which !== key) open(which, to.t).catch(trouble); else if (run) go(to.t); });
choosing(() => { few(); show(simple() ? "list" : "score"); shown(); views(); fit(); });
document.fonts.ready.then(() => { stale = true; });

function trouble(error) {
  run = null;
  failed = true;
  answered();
  $("scr").classList.add("empty");
  $("none").hidden = false;
  say("none", `The flight could not be read (${error.message}). Reload the page to try again.`);
}

// Without the large picture all the rest is still there to see. `flat` says why it isn't.
function without(error) {
  scene = null;
  flat = error.message === NO_3D
    ? "This browser can't draw in 3D, so there is no large picture. All the rest works. To have it, turn on graphics or hardware acceleration in the browser's settings and start the browser again, or try another browser."
    : `There is no large picture (${error.message}). All the rest works. Reload the page to try again.`;
  $("scr").classList.add("flat-only");
}

// The room, its light and the drone, each from this computer's own files.
async function furnish() {
  scene = new Scene($("view"), NARROW.matches);
  room = await ask("/flights/room");
  const [numbers, drone, picture] = await Promise.all([ask("/flights/room.bin", "arrayBuffer"), ask("/flights/drone", "arrayBuffer"), room.name && ask("/flights/room.jpg", "blob").then(createImageBitmap)]);
  scene.furnish(room, numbers, picture);
  scene.model(new Float32Array(drone));
}

async function start() {
  attendTo("flights");
  remember();
  kept();
  pace(1);
  play(false);
  runs = null;
  few();
  resizable(fit);
  requestAnimationFrame(tick);
  $("folders").innerHTML = '<div class="nothing">Reading the flights.</div>';
  [runs] = await Promise.all([ask("/flights/list"), furnish().catch(without)]);
  filters();
  folders();
  answered();
  const to = asked(), first = named(to) || ordered(runs, SHOWN)[0];
  if (first) { await open(first.key, first.key === to.run ? to.t : 0); return play(true); }
  $("none").hidden = false;
  say("none", "Open a log to play it: a blackbox file of Betaflight, or a flight log of ours. Every flight that the drone logs shows up here by itself.");
}
start().catch(trouble);
