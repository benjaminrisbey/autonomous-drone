// The page that plays flights: it draws one in its room, live, and round that what was so at the
// moment that is shown. Beside it are all flights there are, in one list, which flight-list.js keeps.
// What is said of the flight is in flight-parts.js; nothing here knows what that looks like.

import {Flown} from "./blackbox.js";
import {resizable} from "./boxes.js";
import {detailed} from "./details.js";
import {toast} from "./dialogs.js";
import {dials, gates, motors, tilted} from "./dials.js";
import {esc} from "./draw.js";
import {drawings} from "./drawings.js";
import {FOUND, MISTAKEN, Run, quickly} from "./flight.js";
import {by, listing, when} from "./flight-list.js";
import {against, doing, filed, lapped, laps, lines, moment, plots, power, score, seen, strip, thinks, whole, wholes} from "./flight-parts.js";
import {attendTo, state, tell} from "./heading.js";
import {icon} from "./icons.js";
import {logs} from "./logs.js";
import {VIEWS, Viewpoint, path, see} from "./look.js";
import {ASKED, DRONE, SIMULATED, compared, curves, most} from "./motion.js";
import {remember} from "./parts.js";
import {reading} from "./reading.js";
import {NO_3D, Scene} from "./scene.js";
import {shell} from "./shell.js";
import {length} from "./vectors.js";

const $ = id => document.getElementById(id);
const PACES = [.1, .25, .5, .75, 1, 1.5, 2, 4];  // times as fast as it was flown
const BEHIND_S = 1.6;  // of the way it came
const PAINTS = [[.56, .59, 1], [.91, .71, .3]];  // of the drone's way, and of the simulated one's
const HOLD_S = .35;  // a step that is held goes on after so long, and then ever quicker
const REST_S = 1;  // how long a flight stands still at its end before it begins again
const ONE_COLUMN = matchMedia("(max-width: 1099px)"), PHONE = matchMedia("(max-width: 699px)");  // as in site.css
const TABS = [["numbers", "Numbers"], ["laps", "Laps"], ["movement", "Movement"], ["whole", "Whole flight"], ["text", "Text"]];  // under the picture
const say = (id, text) => { const node = $(id); if (node.textContent !== text) node.textContent = text; };
const fill = (id, html) => { const node = $(id); if (node.said !== html) node.innerHTML = node.said = html; };
const ask = async (path, as = "json") => { const answer = await fetch(path); if (!answer.ok) throw new Error(`${answer.status}`); return answer[as](); };

let run = null, key = null, time = 0, rate = 1, playing = false, last = 0, stale = true, rested = 0, stepping = null;
let scene = null, look = null, tab = "laps", held = "", human = null, over = [];  // over: the curves of the whole flight
let point = new Viewpoint();
const keys = new Set();
const list = listing({chosen: () => key});

// ---- The clock. A flight begins again when it is over.

function tick(now) {
  const passed = Math.min(.1, (now - last) / 1000);
  last = now;
  const down = (more, less) => keys.has(more) - keys.has(less);
  if (run && walks(down("KeyW", "KeyS"), down("KeyD", "KeyA"), down("KeyE", "KeyQ"), passed)) stale = true;
  if (run && playing && held !== "line" && $("one").offsetParent) {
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

function play(on) {
  playing = on;
  stale = true;
  $("go").innerHTML = icon(on ? "pause" : "play");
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
  rate = to;
  $("pace").value = String(to);
}
const quicker = by => pace(PACES[Math.max(0, Math.min(PACES.length - 1, PACES.indexOf(rate) + by))]);

// ---- What the browser keeps for the next visit, where it keeps anything: from where the flight is
// looked at, which holds for the next one too, and what is shown under it.

const keep = (what, value) => { try { localStorage.setItem(`flights ${what}`, value); } catch { /* it is as at first again then */ } };
function kept() {
  try {
    const [name] = JSON.parse(localStorage.getItem("flights view") || "[]"), had = localStorage.getItem("flights tab");
    if (VIEWS.includes(name)) point = new Viewpoint(name);
    if (TABS.some(([id]) => id === had)) tab = had;
  } catch { /* nothing was kept */ }
}

function choose(name) {
  if (run.box && name === "On board") return;  // a blackbox file has no camera
  if (name !== point.view) point.go(name);
  chosen();
}
function chosen() {
  point.jumps = true;
  keep("view", JSON.stringify([point.view]));
  views();
  stale = true;
}
const views = () => {
  fill("views", VIEWS.map(name => `<option${run?.box && name === "On board" ? " disabled" : ""}>${name}</option>`).join(""));
  $("views").value = point.view;
};
function walks(ahead, right, over, passed) {
  if (!ahead && !right && !over) return false;
  if (point.view === "On board") choose("Free");
  const was = point.view;
  point.walk([ahead, right, over], passed, keys.has("ShiftLeft"));
  if (was !== point.view) chosen();
  return true;
}

// What stands under the picture. In one column the numbers are the first of it, and else they have a
// column of their own. A blackbox file has no track, and so neither laps nor gates.
const tabs = () => TABS.filter(([id]) => id === "numbers" ? ONE_COLUMN.matches : !run?.box || !["laps", "whole"].includes(id));
function turnTo(name) {
  tab = name;
  keep("tab", name);
  arrange();
}
function arrange() {
  const there = tabs(), on = there.some(([id]) => id === tab) ? tab : there[0][0];
  (ONE_COLUMN.matches ? $("under") : document.querySelector(".page")).append($("numbers"));
  if (PHONE.matches) $("tabs").before($("tilt")); else $("score").after($("tilt"));
  fill("tabs", there.map(([id, name]) => `<button role="tab" data-tab="${id}" aria-selected="${id === on}">${name}</button>`).join(""));
  for (const part of [...$("under").children, $("numbers")]) part.classList.toggle("on", (part.dataset.of || part.id) === on);
  $("tabs").querySelector("[aria-selected=true]").scrollIntoView({block: "nearest", inline: "nearest"});
  lines.on = -1;
  if (run) line();
  stale = true;
}

// Whether the list is seen where it has no room beside the flight: on a tablet over it, on a phone
// in its place.
function showList(on) {
  $("scr").classList.toggle("listed", on);
  $("picker").setAttribute("aria-expanded", String(on));
  if (on) reread();
  stale = true;
}

// The flight and the moment stand in the address, so that one comes back to them.
const place = () => `#run=${encodeURIComponent(key)}&t=${time.toFixed(3)}`;
function address() { if (key && !(PHONE.matches && $("scr").classList.contains("listed"))) history.replaceState(null, "", place()); }
const asked = () => { const said = new URLSearchParams(location.hash.slice(1)); return {run: said.get("run"), t: Number(said.get("t")) || 0, pilot: said.get("pilot")}; };

// ---- What stands still while a flight plays.

function still() {
  const {told} = run, r = list.find(key), box = Boolean(run.box);
  $("scr").classList.remove("blank");
  $("scr").classList.toggle("box", box);
  $("blank").hidden = true;
  say("total", `of ${run.seconds.toFixed(1)} s`);
  say("title", box ? told.file : list.name(told.track.title));
  $("title").title = box ? "" : told.track.title;
  say("about", box ? `flight ${told.number}, ${told.firmware}` : [by(told) || told.pilot, run.logged ? told.source.toLowerCase() : "simulated", r && when(r)].filter(Boolean).join(", "));
  fill("picker", `<span class="cut">${esc([$("title").textContent, r && when(r)].filter(Boolean).join(", "))}</span>`);
  say("n-speed", box ? "Speed, about" : "Speed");
  say("n-height", box ? "Height, about" : "Height");
  say("n-power", box ? "Battery and file" : "Air and battery");
  fill("t-lines", lines(run));
  if (box) { say("points", ""); fill("score", `<div class="h"><h3>Against the simulator</h3></div>${against(told)}`); return; }
  const {verdict} = told;
  say("points", verdict.most ? String(verdict.points) : "");
  $("points").classList.toggle("bad", !verdict.passed);
  fill("score", score(verdict));
  human = Math.min(...Object.entries(told.track.records).filter(([name]) => /human/i.test(name)).map(([, s]) => s));
  if (!Number.isFinite(human)) human = null;
  over = whole(run);
  fill("whole", wholes(over));
  fill("each", lapped(run));
  say("where", run.knows ? "Where it thinks it is" : "Its own estimate");
  $("seen").getContext("2d").clearRect(0, 0, 320, 240);
  $("unseen").hidden = Boolean(told.sheets);
  say("unseen", run.logged && (!told.hall || /simulated/i.test(told.hall)) ? "Drawn only for the best and the newest flight of a track" : "Its pictures were not kept");
}

// The bar to jump in: the flight's speed, its laps, and a line under the best three.
let playhead = null;
function line() {
  const wide = $("line").clientWidth || 1000, high = $("line").clientHeight || 54, x = t => t / run.seconds * wide, y = v => high - 8 - v / run.fastest * (high - 28);
  const curve = run.speeds.map((v, i) => i % 3 ? "" : `${x(i * run.told.dt).toFixed(1)} ${y(Math.min(v, run.fastest)).toFixed(1)}`).filter(Boolean).join("L");
  const n = run.told.laps.length, [from, to] = run.told.best_laps || [], lines = run.crossings.slice(0, n + 1);
  const room = Math.min(...lines.slice(1).map((t, i) => x(t) - x(lines[i])));  // of the shortest lap
  const called = i => i >= n || room < 18 ? "" : room < 44 ? `${i + 1}` : `Lap ${i + 1}`;
  const at = (t, says, more = "") => `<path d="M${x(t).toFixed(1)} 0V${high}" stroke="var(--edge)"/>${says && `<text${more} x="${(x(t) + 6).toFixed(1)}" y="12" font-size="12" fill="var(--quiet)">${says}</text>`}`;
  const laps = lines.map((t, i) => at(t, called(i), ` data-lap="${i + 1}"`)).join("");
  const back = run.homeward === null ? "" : at(run.homeward, wide - x(run.homeward) > 34 ? "Back" : "");
  const best = !from ? "" : `<rect x="${x(run.crossings[from - 1]).toFixed(1)}" y="${high - 3}" width="${(x(run.crossings[to]) - x(run.crossings[from - 1])).toFixed(1)}" height="3" rx="1.5" fill="var(--accent)" fill-opacity=".5"/>`;
  $("line").setAttribute("viewBox", `0 0 ${wide} ${high}`);
  $("line").innerHTML = `${laps}${back}${best}<path d="M${curve}" stroke="var(--faint)" stroke-width="1.6" fill="none"/><clipPath id="flown"><rect height="${high}" width="0"/></clipPath><path d="M${curve}" stroke="var(--accent)" stroke-width="2.2" fill="none" clip-path="url(#flown)"/><path id="hand" stroke="var(--ink)" stroke-width="1.5"/><circle id="knob" r="6" fill="var(--ink)"/>`;
  $("line").setAttribute("aria-valuemax", run.seconds.toFixed(1));
  playhead = {x, y, high, flown: $("line").querySelector("clipPath rect"), hand: $("hand"), knob: $("knob"), laps: [...$("line").querySelectorAll("[data-lap]")]};
}

// ---- What changes with every moment.

const shows = part => $(part).classList.contains("on") || part === "numbers" && !ONE_COLUMN.matches;
const under = name => $("under").querySelector(`[data-of="${name}"]`).classList.contains("on");

function paint(passed = 0) {
  if (!$("one").offsetParent) return;
  const {rows} = run, i = run.frame(time), now = run.state(time), stand = run.laps(time), next = rows.gate[i];
  const picture = run.box ? null : run.picture(time), homing = !run.box && run.homing(time), [colour, says] = doing(run, time, stand);
  view(now, homing || stand.over, next, passed, picture);
  fill("doing", `<i class="dot ${colour}"></i>${esc(says)}`);
  timeline(stand);
  flying(i, now);
  if (shows("numbers")) {
    fill("motors", run.box ? compared(rows, i) : motors(rows.motors[i]));
    fill("power", run.box ? filed(run, i) : power(run, i));
  }
  if (under("movement")) turning();
  if (under("text")) text(i);
  if (run.box) return;
  fill("strip", gates(strip(run, time, stand, homing ? -1 : next)));
  if (!under("laps")) return;
  fill("laps", laps(run, stand, human));
  gets(picture, i);
}

// The large picture, with the next gate and the one after it over it.
function view(now, over, next, passed, picture) {
  const canvas = $("view"), wide = canvas.clientWidth, high = canvas.clientHeight;
  if (!wide || !scene) return;
  const sharp = Math.min(PHONE.matches ? 1.5 : 2, devicePixelRatio || 1) * (canvas.getBoundingClientRect().width / wide), size = [wide, high].map(x => Math.round(x * sharp));
  if (canvas.width !== size[0] || canvas.height !== size[1]) [canvas.width, canvas.height] = size;
  look = point.from(now, run.told.lens, run.back(time), wide / high, passed);
  const drones = [{...now, paint: PAINTS[0], trail: run.trail(time, BEHIND_S)}];
  if (run.box) drones.push({...run.state(time, "sim_position"), paint: PAINTS[1], ghost: true, trail: run.trail(time, BEHIND_S, "sim_position")});
  scene.draw(look, {drones, size: point.size, empty: run.box, home: run.told.home});
  $("ahead").setAttribute("viewBox", `0 0 ${wide} ${high}`);
  const marked = !run.box && !over, aboard = point.view === "On board", edge = marked ? run.outline(next) : [];
  fill("ahead", !marked ? "" : (aboard ? `<path d="${path(look, run.outline((next + 1) % run.gates), wide, high)}" fill="none" stroke="var(--ink)" stroke-width="2" stroke-dasharray="7 7" opacity=".75"/>` : "") + `<path d="${path(look, edge, wide, high)}" fill="none" stroke="var(--yellow)" stroke-width="${aboard ? 5 : 3}" stroke-linejoin="round"/>` + (aboard && picture ? squares(look, run.known(picture.number), wide, high) : ""));
  const inside = see(look, edge).filter(p => p.ahead > 0 && p.x > 0 && p.x < 1 && p.y > 0 && p.y < 1), label = $("gatename");
  label.hidden = !inside.length;
  if (label.hidden) return;
  const top = inside.reduce((a, b) => b.y < a.y ? b : a);
  say("gatename", `Gate ${next + 1}`);
  label.style.transform = `translate(${Math.max(8, Math.min(wide - 68, top.x * wide - 28)).toFixed(0)}px,${Math.max(46, Math.min(high - 34, top.y * high - 30)).toFixed(0)}px)`;
}

// The joints that it found in its newest picture, where they are in the large one now.
const squares = (look, joints, wide, high) => see(look, joints).filter(p => p.ahead > 0).map(p => `<rect x="${(p.x * wide - 12).toFixed(1)}" y="${(p.y * high - 12).toFixed(1)}" width="24" height="24" rx="2" fill="none" stroke="var(--yellow)" stroke-width="2.5"/>`).join("");

// How it is tilted, where the sticks are, and how fast and high it is.
function flying(i, now) {
  if (!$("tilt").offsetParent) return;
  const tilt = run.tilt(time);
  say("t-says", tilted(tilt));
  fill("dials", dials(tilt, run.rows.sticks[i]));
  say("speed", length(now.velocity).toFixed(1));
  say("height", Math.max(0, -now.position[2]).toFixed(2));
}

// How fast it turns, against how fast the sticks asked it to.
function turning() {
  const node = $("turning"), {asked, turned, rate: real, sim_rate} = run.rows, size = [node.clientWidth, node.clientHeight];
  if (!size[0]) return;
  node.setAttribute("viewBox", `0 0 ${size.join(" ")}`);
  fill("turning", curves(run, time, [[asked, ASKED], ...run.box ? [[sim_rate, SIMULATED], [real, DRONE]] : [[turned, DRONE]]], run.most, size, run.box ? real : turned));
}

function timeline({lap: now}) {
  const x = playhead.x(time), filled = run.filled(time);
  playhead.flown.setAttribute("width", x.toFixed(1));
  playhead.hand.setAttribute("d", `M${x.toFixed(1)} 0V${playhead.high}`);
  playhead.knob.setAttribute("cx", x.toFixed(1));
  playhead.knob.setAttribute("cy", playhead.y(Math.min(run.fastest, run.speeds[run.frame(time)])).toFixed(1));
  for (const [i, name] of playhead.laps.entries()) {
    name.setAttribute("fill", i + 1 === now ? "var(--ink)" : "var(--quiet)");
    name.setAttribute("font-weight", i + 1 === now ? "600" : "400");
  }
  $("line").setAttribute("aria-valuenow", time.toFixed(1));
  say("now", time.toFixed(3));
  // Only every so often something was written down. Between that the drone is on a straight line.
  const number = run.rows.picture?.[run.frame(time)] ?? -1, frame = number < 0 ? "" : `, frame ${number + 1}`;
  say("total", `of ${run.seconds.toFixed(1)} s${playing || PHONE.matches ? "" : filled ? `, ${filled} ms after a record` : frame}`);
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
    ? `<path d="M${(x - 6.5).toFixed(1)} ${(y - 6.5).toFixed(1)}l13 13m0 -13l-13 13" stroke="var(--red)" stroke-width="3"/>`
    : `<rect x="${(x - 7.5).toFixed(1)}" y="${(y - 7.5).toFixed(1)}" width="15" height="15" rx="2" fill="none" stroke-width="2.4" ${kind === FOUND ? 'stroke="var(--yellow)"' : 'stroke="#fff" stroke-dasharray="4 3"'}/>`).join("");

function gets(picture, i) {
  const kept = run.told.sheets, canvas = $("seen").getContext("2d");
  if (kept && picture) {
    const each = kept.across * kept.down, place = picture.number % each, from = sheet(Math.floor(picture.number / each));
    if (from.complete && from.naturalWidth) canvas.drawImage(from, place % kept.across * 320, Math.floor(place / kept.across) * 240, 320, 240, 0, 0, 320, 240);
    sheet(Math.floor(picture.number / each) + 1);
  }
  fill("marks", picture ? marks(picture) : "");
  fill("found", seen(run, i, picture));
  fill("thinks", thinks(run, i, run.rows.doubt?.[i] ?? 0));
}

// ---- The flight as text. The line of this moment stands in the middle.

function text(i) {
  fill("t-now", moment(run, time));
  const at = run.text.findLastIndex(line => line.at <= time + 1e-6);
  if (at === lines.on) return;
  lines.on = at;
  const box = $("t-lines"), all = [...box.children];
  all.forEach((line, k) => { line.classList.toggle("on", k === at); line.classList.toggle("later", k > at); });
  if (all[at] && !box.matches(":hover")) box.scrollTop = all[at].offsetTop - box.offsetTop - box.clientHeight / 2;
}

// ---- Which flight.

async function open(chosen, at = 0) {
  const told = await ask(`/flights/run?run=${encodeURIComponent(chosen)}`);
  run = told.kind === "blackbox" ? new Flown(told) : new Run(told);
  run.most ??= most([told.rows.asked, told.rows.turned]);
  key = chosen;
  time = Math.min(at, run.seconds);
  sheets.clear();
  still();
  scene?.track(run.box ? null : told.track);
  if (run.box && point.view === "On board") point = new Viewpoint("Chase");
  point.watch([...run.rows.position.filter((_, i) => i % 5 === 0), ...(run.told.track?.joints || [])]);
  point.jumps = true;
  point.inside = place => run.box || !scene ? place : scene.inside(place);
  views();
  list.draw();
  arrange();
  address();
}

// Opens one that was chosen, and plays it. On a phone that is a step from the list, which the
// browser's own button leads back from.
async function start(chosen, at = 0) {
  try {
    if (PHONE.matches && $("scr").classList.contains("listed")) history.pushState(null, "", `#run=${encodeURIComponent(chosen)}`);
    showList(false);
    scrollTo(0, 0);
    await open(chosen, at);
    play(true);
  } catch (error) { trouble(error); }
}
const reread = () => ask("/flights/list").then(runs => list.take(runs)).catch(() => {});  // without an answer the list stays as it was
const bring = logs(async brought => { await reread(); await open(brought); showList(false); play(true); });

// There is no flight to show, and why.
function blank(html) {
  run = null;
  $("scr").classList.add("blank");
  $("blank").hidden = false;
  fill("blank", html);
}
const trouble = error => blank(`${icon("warn", "bad")}<b>The flight could not be read</b><span>${esc(error.message)}</span><button class="btn" data-again>Try again</button>`);
const none = () => blank(`${icon("flights")}<b>No flights yet</b>${state()?.only_shows ? "" : `<a class="btn" href="/#tab=fly">Fly</a>`}`);

// ---- What the page is asked.

const DOES = {"lap-back": () => lap(-1), "lap-on": () => lap(1), go: () => play(!playing)};
document.addEventListener("click", event => {
  const at = name => event.target.closest(`[data-${name}]`)?.dataset[name];
  if (at("run")) return start(at("run"));
  if (at("again") != null) return location.reload();
  if (at("tab") && event.target.closest("#tabs")) return turnTo(at("tab"));
  if ($("scr").classList.contains("listed") && !PHONE.matches && !event.target.closest("#list,#picker,dialog")) showList(false);
  if (!run) return;
  if (at("line")) step(run.text[at("line")].at);
  if (at("do")) DOES[at("do")]();
});
$("open").addEventListener("click", bring);
$("picker").addEventListener("click", () => showList(!$("scr").classList.contains("listed")));
$("back").addEventListener("click", () => { play(false); history.pushState(null, "", "#"); showList(true); });
$("pace").addEventListener("change", event => { event.target.blur(); pace(Number(event.target.value)); });
$("views").addEventListener("change", event => { event.target.blur(); if (run) choose(event.target.value); });

const jump = event => { const box = $("line").getBoundingClientRect(); go((event.clientX - box.left) / box.width * run.seconds); };
$("line").addEventListener("pointerdown", event => { if (run) { $("line").setPointerCapture(event.pointerId); held = "line"; jump(event); } });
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

document.addEventListener("keydown", event => {
  if (document.querySelector("dialog[open]")) return;
  if (event.key === "Escape" && !PHONE.matches) showList(false);
  if (!run || event.metaKey || event.target.closest("select,input")) return;
  if (event.ctrlKey) {
    const by = {ArrowLeft: -1, ArrowRight: 1}[event.key];
    if (by) { event.preventDefault(); quicker(by); }
    return;
  }
  if (/^(Key[WASDQE]|ShiftLeft)$/.test(event.code)) keys.add(event.code);
  const one = way => event.repeat ? null : event.shiftKey ? lap(way) : hold(way, event.altKey);
  const does = {ArrowLeft: () => one(-1), ArrowRight: () => one(1), Home: () => go(0)};
  if (event.key === " " && !event.target.closest("button:not(#go),a,[role=tab]")) { event.preventDefault(); play(!playing); }
  else if (does[event.key]) { event.preventDefault(); does[event.key](); }
});
document.addEventListener("keyup", event => { keys.delete(event.code); if (event.key.startsWith("Arrow")) letGo(); });

// And what those of keys.js do here. The list is brought into sight for them, where it isn't.
const beside = () => ONE_COLUMN.matches && !$("scr").classList.contains("listed");
const flies = does => () => { if (!run) return false; does(); };
const OWN = {
  ...Object.fromEntries(VIEWS.map((name, i) => [i + 1, flies(() => choose(name))])),
  o: flies(() => { choose("Free"); point.all(); views(); }),
  t: flies(() => { const all = tabs().map(([id]) => id), now = all.findIndex(id => $("tabs").querySelector(`[data-tab="${id}"]`).ariaSelected === "true"); turnTo(all[(now + 1) % all.length]); }),
};
addEventListener("blur", () => { keys.clear(); letGo(); });
$("go").addEventListener("keyup", event => { if (event.key === " ") event.preventDefault(); });  // the page has done it
document.addEventListener("visibilitychange", () => { if (!document.hidden) reread(); });
addEventListener("pagehide", address);
addEventListener("popstate", () => {
  const to = asked();
  if (to.run && to.run !== key) start(to.run, to.t);
  else if (to.run && run) { showList(false); go(to.t); }
  else if (PHONE.matches) { play(false); showList(true); }
});
for (const width of [ONE_COLUMN, PHONE]) width.addEventListener("change", arrange);
document.fonts.ready.then(() => { stale = true; });
new ResizeObserver(() => { if (run) line(); stale = true; }).observe($("one"));
for (const part of ["eye", "under"]) new ResizeObserver(() => { stale = true; }).observe($(part));

// Without the large picture all the rest is still there to see, and why it isn't stands in its place.
function without(error) {
  scene = null;
  $("flat").hidden = false;
  say("flat", error.message === NO_3D
    ? "This browser can't draw in 3D. Turn on hardware acceleration in its settings and start it again, or try another browser."
    : `There is no large picture (${error.message}). Reload the page to try again.`);
}

// The room, its light and the drone, each from this computer's own files.
async function furnish() {
  scene = new Scene($("view"), PHONE.matches);
  const room = await ask("/flights/room");
  const [numbers, drone, picture] = await Promise.all([ask("/flights/room.bin", "arrayBuffer"), ask("/flights/drone", "arrayBuffer"), room.name && ask("/flights/room.jpg", "blob").then(createImageBitmap)]);
  scene.furnish(room, numbers, picture);
  scene.model(new Float32Array(drone));
}

async function begin() {
  $("open").innerHTML = `${icon("plus")}Open`;
  $("finds").innerHTML = icon("search");
  $("back").innerHTML = icon("back");
  document.querySelector('[data-do="lap-back"]').innerHTML = icon("earlier");
  document.querySelector('[data-do="lap-on"]').innerHTML = icon("later");
  $("pace").innerHTML = PACES.map(x => `<option value="${x}">${x < 1 ? x : x.toFixed(1)}\u00d7</option>`).join("");
  attendTo("flights");
  remember();
  kept();
  pace(1);
  play(false);
  resizable(() => { stale = true; });
  detailed();
  const again = reading(() => run && under("whole") ? plots(over) : {});
  new MutationObserver(again).observe($("whole"), {childList: true});
  shell({
    state, on: () => "flights", own: () => OWN,
    rows: () => { if (beside()) showList(true); return list.rows(); },
    above: () => list.above(),
  });
  const to = asked();
  arrange();
  if (PHONE.matches && !to.run) showList(true);
  requestAnimationFrame(tick);
  const [runs, drawn] = await Promise.all([ask("/flights/list"), ask("/flights/tracks").catch(() => ({})), furnish().catch(without)]);
  $("drawings").innerHTML = drawings(drawn);
  list.take(runs, drawn);
  if (to.pilot) list.of(to.pilot);
  const first = list.find(to.run) || list.first;
  if (!first) return none();
  if (to.run && !list.find(to.run)) toast("That flight is gone", "warn");
  if (PHONE.matches && !to.run) return;
  await open(first.key, first.key === to.run ? to.t : 0);
  play(true);
}
begin().catch(trouble);
