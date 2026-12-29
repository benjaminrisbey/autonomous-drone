// Fly, in the browser: it asks the ground station ten times a second, draws what it says, and
// gives it orders. All drawing is in fly-screen.js.
//
// On the computer that flies, the page talks to the station's own port, so nothing of the
// dashboard is between a press on Esc and the motors, and a flight goes on if the dashboard ends.
// Any other device asks through the dashboard. It can fly a simulated drone, and only look at a
// real one: the station itself refuses it more.
//
// The station ends a flight when the page that started it stops asking. Going to Training keeps
// this page, and so the flight, and the block of Fly in the menu keeps the stop in sight.
// Going to another page would lose both, so no link does while the motors run.

import {agreed, copy, dialog, toast} from "./dialogs.js";
import {drawings} from "./drawings.js";
import {Eyes} from "./fly-eye.js";
import {LIMITS, START, meant, told as read} from "./fly-parts.js";
import {DEAF, FORGET_MS, SILENT, can, commands, deaf, fly, free, heads, keys, leaves, menu, silence, there, tracks} from "./fly-screen.js";
import {heading, tell} from "./heading.js";
import {Lately} from "./lately.js";
import {show} from "./patch.js";
import {choosing} from "./track-picker.js";

const ASK_MS = 100, LOOK_MS = 500;  // between two questions, here and on another device
const QUIET_MS = 500;  // and to a station on the ground that has stopped answering
// For an answer. The station waits 1.5 s for the next question, or 6 s for another device's.
const PATIENCE_MS = {here: 700, away: 3000};
const HOLD_MS = 1000;  // a start is held for so long
const WISH_MS = 8000;  // a choice is shown before the station has it for so long at the most
const SAYS_MS = 5000;
const REST_MS = 500;  // after the last press on a limit, until it is sent
const REFUSED_MS = 1500;  // settings that the station hasn't taken by then were refused
const FLOWN = 8;  // of the newest flights are shown before one is flown
const FILED_MS = 1500;  // between two looks whether a flight that is over is in Flights yet
const GAP = 12;  // px, between what opens and the edge of the window
const LOCAL = ["localhost", "127.0.0.1"];

const root = document.getElementById("fly"), screen = document.getElementById("fly-screen");
const menus = dialog("beside", "Flight"), chooser = dialog("f-tracks", "Track");
menus.setAttribute("data-moves", "");  // for keys.js
const TITLES = {plan: "Plan", pilot: "Pilot", battery: "Battery", limits: "What stops the motors", more: "The drone"};
const eyes = new Eyes(screen);
const nothing = {up: false, starting: false, trouble: ""};
const model = {here: false, station: nothing, state: null, scene: {}, gone: false, held: 0, wish: {}, lately: new Lately(), tracks: {}, tests: [], flights: null, filed: null, best: {}, says: "", view: "", from: "Round", sizes: {}, menu: "", deaf: false};
const typed = matchMedia("(any-hover:hover)");  // whether there is likely a keyboard, whose keys can go astray
let sent = 0, due = 0, tried = null, before = "";  // when limits were sent that the station hasn't taken, and the newest flight before this one
let looksOn = 0, knows = false;  // when Flights was asked last, and whether the tracks were
let shown = false, answered = 0, asking = false, asked = 0, holdFrom = null, wished = 0, said = 0, pictured = -1, picturing = false;
let left = 0;  // when the station was let go from here: for a while after, it is neither asked nor missed
let back = 0;  // when the page last came back into sight

// The name this window has for itself. It keeps it when it is loaded anew, so that it goes on
// watching over its flight.
const name = (() => {
  const fresh = Math.random().toString(36).slice(2);
  try {
    const kept = sessionStorage.getItem("fly page") || fresh;
    sessionStorage.setItem("fly page", kept);
    return kept;
  } catch {
    return fresh;
  }
})();

const from = () => model.here ? "here" : "away";
const base = () => model.here && LOCAL.includes(location.hostname) ? `http://${location.hostname}:${model.station.port}/` : "/station/";

async function ask(what) {
  const reply = await fetch(base() + what, {cache: "no-store", signal: AbortSignal.timeout(PATIENCE_MS[from()])});
  if (!reply.ok) throw new Error(`${what} answered ${reply.status}`);
  return reply;
}

function order(what, told) {
  // A stop goes out bare: with a header of ours the browser would first ask whether it may.
  const sent = what === "stop" ? {method: "POST"} : {method: "POST", headers: {"X-Ground-Station": "page"}, body: told ? JSON.stringify(told) : ""};
  return fetch(base() + what, sent).catch(() => {});
}

// Whether motors run, as far as this page knows.
export const airborne = () => !!model.state?.motors;

// The station was let go from this page a moment ago, with its motors off: that it ends now and says
// no more is what was asked for. Until the dashboard sees that it has ended, none can be started. Should
// it still be there after that time, it is shown again.
const leaving = () => left > 0 && performance.now() - left < FORGET_MS;
function forget() {
  Object.assign(model, {state: null, scene: {}, gone: false, flights: null, view: "", lately: new Lately()});
  menus.close();
}

// What main.js knows: which part of the page is shown, whether it is open on the station's own
// computer, and what the dashboard says of the station.
export function attend(part, state) {
  shown = part === "fly";
  model.here = state.here;
  const {station} = state;
  model.station = leaving() ? leaves(station) : station || nothing;
  model.tests = state.runs || [];
  document.body.classList.toggle("on-fly", shown);
  root.hidden = !shown;
  if (!shown) letGo();
  draw();
}

async function poll() {
  const usual = commands(model) ? ASK_MS : LOOK_MS, now = performance.now();
  const every = model.state && !model.state.motors && now - answered > 3 * usual ? Math.max(usual, QUIET_MS) : usual;
  if (asking || leaving() || now - asked < every - 10 || !model.station.up && !model.state) return;
  asking = true;
  asked = now;
  try {
    const state = await (await ask(commands(model) ? `state?${name}` : "state")).json();
    if (leaving()) return;  // it answered once more on its way out
    if (state.scene !== model.scene.version) {
      model.scene = await (await ask("scene")).json();
      model.wish = {};
      sent = 0;
      pictured = -1;
    }
    if (state.motors && !airborne()) begin();
    if (state.ended && !model.state?.ended) look("track");  // and ends with the way it flew
    if (sent && now - sent > REFUSED_MS) { sent = 0; refused(state.events); }
    model.state = state;
    model.lately.note(state);
    answered = performance.now();
    picture();
  } catch { /* the banner says so once the answers stay away */ } finally { asking = false; }
}

// Brings the newest picture onto the page. It is raw, as the network gets it.
async function picture() {
  const {state, scene} = model, {canvas} = eyes;
  if (!shown || !scene.camera || picturing || state.picture === pictured) return;
  picturing = true;
  try {
    const number = state.picture, [w, h] = scene.camera, bytes = new Uint8Array(await (await ask("picture")).arrayBuffer());
    const to = canvas.getContext("2d");
    if (bytes.length === w * h * 3) {
      const image = to.createImageData(w, h);
      for (let i = 0, j = 0; i < bytes.length; i += 3, j += 4) {
        image.data[j] = bytes[i]; image.data[j + 1] = bytes[i + 1]; image.data[j + 2] = bytes[i + 2]; image.data[j + 3] = 255;
      }
      to.putImageData(image, 0, 0);
    } else to.clearRect(0, 0, w, h);
    pictured = number;
  } catch { /* the next one may come */ }
  picturing = false;
}

// Every flight begins with what the drone sees or, where it is only simulated, with where it is.
const first = () => model.scene.real === false ? "track" : "camera";
function begin() {
  before = model.flights?.[0]?.key || "";
  model.filed = null;
  look(first());
}
function refused(events) {
  const why = (events || []).find(event => event.kind === "bad");
  toast(why ? why.what : "The limits were not taken", "no");
  tried = null;
}

// The newest flights in Flights: before one is flown, and once one is over, until that is there.
async function flown() {
  const over = !!model.state?.ended, now = performance.now();
  if (!shown || now - looksOn < FILED_MS || (over ? model.filed : model.flights)) return;
  looksOn = now;
  try {
    const all = await (await fetch("/flights/list", {cache: "no-store"})).json();
    all.sort((a, b) => b.at - a.at);
    if (over && all[0] && all[0].key !== before) model.filed = all[0];
    model.flights = all.slice(0, FLOWN);
    model.best = {};
    for (const {track, best_s, kind, simulated} of all) if (best_s && kind !== "run" && !simulated) model.best[track] = Math.min(best_s, model.best[track] ?? Infinity);
  } catch (error) { console.warn(error); }
}

// Shows that in the large picture.
function look(view) {
  model.view = view;
  pictured = -1;  // the picture is drawn again on a canvas that is new
  draw();
}

function draw() {
  model.view ||= model.scene.version ? first() : "";
  if (shown) {
    show(screen, fly(model));
    if (measured()) show(screen, fly(model));
    eyes.draw(model);
    if (menus.open) menus.draw(menu(tried ? {...model, scene: {...model.scene, choice: {...model.scene.choice, ...tried}}} : model, can(model, "choose")));
  }
  const up = airborne();
  model.deaf = typed.matches && !document.hasFocus();
  const silent = up && model.gone, note = deaf(model) ? DEAF : silent ? SILENT : model.says;
  tell({station: model.state, gone: model.gone, left: leaving(), note, urgent: deaf(model) || silent, shut: up && commands(model), keys: up && !shown ? keys(model) : "", heads: shown ? heads(model) : null});
}
// Notes the room that each drawing has, and whether any has another than before.
function measured() {
  let other = false;
  for (const box of screen.querySelectorAll("[data-room]")) {
    const {clientWidth: w, clientHeight: h} = box, had = model.sizes[box.dataset.room];
    if (w && h && (had?.w !== w || had?.h !== h)) { model.sizes[box.dataset.room] = {w, h}; other = true; }
  }
  return other;
}

// Opens what belongs to a line of the first column, beside it.
function open(what, by) {
  if (what === "tracks") { pick(); return; }
  model.menu = what;
  menus.setAttribute("aria-label", TITLES[what]);
  menus.className = `beside of-${what}`;
  menus.draw(menu(model, can(model, "choose")));
  const {top, right, left} = by.getBoundingClientRect(), k = by.getBoundingClientRect().width / by.offsetWidth || 1;
  if (!menus.open) menus.showModal();
  // As high as the line it belongs to, as far as the window lets it, and on the side that has room. On whole pixels of
  // the screen: what it holds can be a part of a pixel high, and its edges and words would lie between two rows of them.
  const wide = menus.getBoundingClientRect().width, high = menus.getBoundingClientRect().height, room = right + wide + GAP <= innerWidth;
  menus.style.left = `${Math.round(room ? right + 4 : Math.max(GAP, left - wide - 4)) / k}px`;
  menus.style.top = `${Math.round(Math.max(GAP, Math.min(top - 8, innerHeight - high - GAP))) / k}px`;
  (menus.querySelector("[aria-pressed=true]") || menus.querySelector("[data-shut],button"))?.focus({preventScroll: true});
}
menus.addEventListener("close", () => { model.menu = ""; });

// The tracks, at the one that is chosen: in the picker that Compare and Pilots have too, and only
// while the drone is on the ground.
const tracking = choosing(chooser, {known: () => there(model), chosen: () => model.wish.track ?? model.scene.choice?.track, told: () => tracks(model), picked: id => { if (free(model)) choose("track", id); }});
function pick() { if (free(model)) tracking.open(); }

// What is known of the tracks never changes, so it is asked for once.
async function know() {
  knows = true;
  const told = await (await fetch("/flights/tracks")).json();
  document.getElementById("drawings").innerHTML = drawings(told);
  model.tracks = Object.fromEntries(Object.entries(told).map(([title, track]) => [track.name, {...track, title}]));
}

function tick() {
  const now = performance.now(), {gone, forget: ended} = silence(model, now - answered, now - Math.max(answered, back));
  model.gone = gone;
  if (ended) forget();
  if (chooser.open && (!shown || !free(model))) chooser.close();
  if (menus.open && (!shown || airborne())) menus.close();
  if (!shown || airborne()) document.querySelector("dialog.asks[open]")?.close();  // nothing stays over a flight
  if (due && now > due) { due = 0; send(); }
  if (!knows) know().catch(error => { knows = false; console.warn(error); });
  flown();
  if (holdFrom != null) {
    model.held = Math.min(1, (now - holdFrom) / HOLD_MS);
    if (model.held === 1) { letGo(); if (can(model, "start")) order("start", {page: name}); }
  }
  if (now - wished > WISH_MS && !can(model, "clear")) model.wish = {};  // what is chosen after a flight waits for the next
  if (model.says && now - said > SAYS_MS) model.says = "";
  draw();
}

function hold() { if (can(model, "start") && holdFrom == null) holdFrom = performance.now(); }
function letGo() { holdFrom = null; model.held = 0; }
function tooShort() { if (holdFrom != null) say("Hold Start for a second"); letGo(); }
function say(what) { model.says = what; said = performance.now(); }
function stop() { letGo(); order("stop"); }

function choose(what, value) {
  const told = what === "track" ? {track: value, policy: ""} : what === "plan" ? {plan: value, laps: value === "race" ? 3 : 1} : {[what]: what === "laps" ? Math.max(1, Math.round(+value) || 1) : value};
  model.wish = {...model.wish, ...told};
  wished = performance.now();
  order("choose", told);
  draw();
}
function connect(kind) {
  left = 0;
  model.station = {...model.station, starting: true, trouble: ""};
  draw();
  fetch(`/station/run?kind=${kind}`, {method: "POST"}).catch(console.warn);
}
const laps = () => model.wish.laps ?? model.scene.choice?.laps ?? 1;

// A limit, or the battery to start with, or the number of the simulated drone is changed at once. Many
// presses in a row are sent as one.
function change(key, value) {
  const {choice} = model.scene;
  if (!choice || !can(model, "choose") || !Number.isFinite(value)) return;
  tried ??= {limits: {...choice.limits}, start_volts: choice.start_volts, number: choice.number};
  if (key === "start") tried.start_volts = value;
  else if (key === "number") tried.number = Math.round(value);
  else tried.limits[key] = value;
  due = performance.now() + REST_MS;
  draw();
}
function send() {
  if (!tried) return;
  const {limits, start_volts} = tried;
  order("choose", {start_volts, limits, ...model.scene.real === false && {number: tried.number}});
  sent = performance.now();
}
const kinds = key => key === "start" ? START : LIMITS[key] || {step: 1};
const stands = key => { const {choice} = model.scene, now = tried || choice; return key === "start" ? now.start_volts : key === "number" ? now.number : now.limits[key]; };
function step(key, by) {
  const one = kinds(key), shows = +read(one, stands(key)), next = Math.round((shows + by * one.step) / one.step) * one.step;
  if (next > 0 || key === "number" && next >= 0) change(key, meant(one, +next.toFixed(3)));
}

// What can't be taken back with one press is asked about first: the drone has to be connected anew after it.
async function leave() {
  const sim = model.scene.real === false;
  menus.close();
  if (!await agreed(sim ? "End practice?" : "Disconnect the drone?", sim ? "The simulated drone goes away. Its flights stay in Flights." : "Radio and video are let go. Its flights stay in Flights.", sim ? "End practice" : "Disconnect")) return;
  // It says yes only with its motors off, and ends then: the page shows at once that it is gone.
  if ((await order("close"))?.ok) { left = performance.now(); model.station = {...nothing, ending: true}; forget(); draw(); }
}

function press(event) {
  const at = mark => event.target.closest(`[data-${mark}]`)?.dataset[mark];
  const what = at("order");
  if (what === "stop") stop();
  else if (what === "start") return;  // that is held, not pressed
  else if (what === "save-delay" || what === "room" || what && can(model, what)) order(what);
  else if (at("view")) look(at("view"));
  else if (at("from")) { model.from = at("from"); draw(); }
  else if (at("open")) open(at("open"), event.target.closest("[data-open]"));
  else if (at("plan")) { menus.close(); if (free(model)) choose("plan", at("plan")); }
  else if (at("policy") != null) { menus.close(); if (free(model)) choose("policy", at("policy")); }
  else if (at("step")) step(at("step"), +at("by"));
  else if (at("tested") != null) { const {limits} = model.scene; if (limits && can(model, "choose")) { change("video_s", limits.video_s); Object.assign(tried.limits, limits); draw(); } }
  else if (at("laps")) { if (free(model)) choose("laps", laps() + +at("laps")); }
  else if (at("start")) connect(at("start"));
  else if (at("end")) leave();
  else if (at("copy")) ask("report").then(reply => reply.text()).then(text => copy(text, "Report copied")).catch(() => toast("The ground station did not answer", "no"));
  // Space is to start and Enter to go on, whatever was pressed last.
  if (root.contains(document.activeElement) && document.activeElement.nodeName === "BUTTON" && event.detail) document.activeElement.blur();
}

for (const part of [root, heading, menus]) part.addEventListener("click", press);
root.addEventListener("change", event => {
  if (!event.target.dataset.pick) return;
  choose(event.target.dataset.pick, event.target.value);
  event.target.blur();
});
// Up and down the rows of a menu.
menus.addEventListener("keydown", event => {
  const by = {j: 1, ArrowDown: 1, k: -1, ArrowUp: -1}[event.key], all = [...menus.querySelectorAll("button:enabled")];
  if (!by || event.target.matches("input") || !all.length) return;
  event.preventDefault();
  all[Math.max(0, Math.min(all.length - 1, all.indexOf(document.activeElement) + by))].focus();
});
menus.addEventListener("change", ({target}) => { const {limit} = target.dataset; if (limit) change(limit, meant(kinds(limit), +target.value)); });
root.addEventListener("pointerdown", event => { if (event.target.closest('[data-order="start"]')) hold(); });
addEventListener("pointerup", tooShort);
for (const end of ["pointercancel", "blur"]) addEventListener(end, letGo);
root.addEventListener("pointerout", event => { if (event.target.closest?.('[data-order="start"]') && !event.relatedTarget?.closest?.('[data-order="start"]')) letGo(); });

// Before anything else on the page has a say: no link to another page while the motors run.
document.addEventListener("click", event => {
  const link = event.target.closest("a[href]");
  if (!link || !commands(model) || !airborne() || link.origin === location.origin && link.pathname === location.pathname) return;
  event.preventDefault();
  event.stopPropagation();
  say("That opens after landing");
  draw();
}, true);

addEventListener("keydown", event => {
  const over = document.querySelector("dialog[open]"), typing = over || event.target.matches("input,select") || event.ctrlKey || event.metaKey || event.altKey;
  if (!model.state) {  // nothing is connected yet
    const starts = shown && !typing && {enter: "drone", p: "stand-in"}[event.key.toLowerCase()], button = starts && root.querySelector(`[data-start="${starts}"]:enabled`);
    if (button && !event.target.closest("a,button")) { event.preventDefault(); button.click(); }
    return;
  }
  if (shown && !typing && event.key.toLowerCase() === "c") return look(model.view === "track" ? "camera" : "track");  // also for who only watches
  if (shown && !typing && event.key.toLowerCase() === "p" && !airborne()) return root.querySelector("[data-play]")?.click();
  if (!commands(model)) return;
  if (event.key === "Escape") {  // the motors first, whatever is open
    if (shown || airborne()) stop();
    return;
  }
  if (typing) return;
  const key = event.key.toLowerCase();
  if (key === "l" && can(model, "land")) order("land");
  if (!shown) return;
  if (key === " ") { event.preventDefault(); hold(); }
  else if (key === "r" && !airborne()) order("room");
  else if (key === "t") pick();
  else if (key === "enter" && can(model, "clear")) { event.preventDefault(); order("clear"); }
}, true);
addEventListener("keyup", event => {
  if (event.key !== " " || !model.state || !shown || document.querySelector("dialog[open]")) return;
  if (!event.target.matches("input,select")) event.preventDefault();  // it presses no button that has the keyboard
  tooShort();
});

document.addEventListener("visibilitychange", () => { if (!document.hidden) back = performance.now(); });
setInterval(poll, ASK_MS);
setInterval(tick, ASK_MS);
