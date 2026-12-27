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

import {drawings} from "./drawings.js";
import {DEAF, VIEWS, can, commands, deaf, fly, keys, screens, settings} from "./fly-screen.js";
import {heading, tell} from "./heading.js";
import {show} from "./patch.js";
import {EVERY, sifted} from "./tracks.js";

const ASK_MS = 100, LOOK_MS = 500;  // between two questions, here and on another device
// For an answer. The station waits 1.5 s for the next question, or 6 s for another device's.
const PATIENCE_MS = {here: 700, away: 3000};
const GONE_MS = {here: 1500, away: 6000};  // without an answer, until the page says so
const FORGET_MS = 7000;  // and until it takes a station that is not running for gone
const HOLD_MS = 1000;  // a start is held for so long
const WISH_MS = 8000;  // a choice is shown before the station has it for so long at the most
const SAYS_MS = 5000;
const LOCAL = ["localhost", "127.0.0.1"];

const root = document.getElementById("fly"), screen = document.getElementById("fly-screen"), set = document.getElementById("fly-settings");
const nothing = {up: false, starting: false, trouble: ""};
const model = {here: false, station: nothing, state: null, scene: {}, gone: false, held: 0, wish: {}, past: null, set: false, picking: false, tracks: {}, sift: EVERY, says: "", copied: false, sent: false, view: "camera", deaf: false};
const typed = matchMedia("(any-hover:hover)");  // whether there is likely a keyboard, whose keys can go astray
let shown = false, answered = 0, asking = false, asked = 0, holdFrom = null, wished = 0, said = 0, pictured = -1, picturing = false;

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

// What main.js knows: which part of the page is shown, whether it is open on the station's own
// computer, and what the dashboard says of the station.
export function attend(part, state) {
  shown = part === "fly";
  model.here = state.here;
  model.station = state.station || nothing;
  document.body.classList.toggle("on-fly", shown);
  root.hidden = !shown;
  if (!shown) letGo();
  draw();
}

async function poll() {
  const every = commands(model) ? ASK_MS : LOOK_MS, now = performance.now();
  if (asking || now - asked < every - 10 || !model.station.up && !model.state) return;
  asking = true;
  asked = now;
  try {
    const state = await (await ask(commands(model) ? `state?${name}` : "state")).json();
    if (state.scene !== model.scene.version) {
      model.scene = await (await ask("scene")).json();
      model.wish = {};
      model.sent = false;
      pictured = -1;
      if (model.set) options();
    }
    if (state.motors && !airborne()) look("camera");  // every flight begins with what the drone sees
    model.state = state;
    answered = performance.now();
    picture();
  } catch { /* the banner says so once the answers stay away */ }
  asking = false;
}

// Brings the newest picture onto the page. It is raw, as the network gets it.
async function picture() {
  const {state, scene} = model, canvas = document.getElementById("picture");
  if (!shown || !canvas || !scene.camera || picturing || state.picture === pictured) return;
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

// Shows that in the large picture.
function look(view) {
  model.view = view;
  pictured = -1;  // the picture is drawn again on a canvas that is new
  draw();
}

function draw() {
  if (shown) show(screen, fly(model));
  const row = model.picking && screen.querySelector(".readings");
  if (row) root.style.setProperty("--strip", `${row.offsetHeight}px`);
  // Past flights hide the stop that Fly has, so the menu has it then too.
  const up = airborne(), needs = up && (!shown || !!model.past);
  model.deaf = typed.matches && !document.hasFocus();
  tell({station: model.state, gone: model.gone, note: deaf(model) ? DEAF : model.says, urgent: deaf(model), shut: up && commands(model), keys: needs ? keys(model) : "", ...(shown && {inside: screens(model)})});
}

function options() {
  set.innerHTML = settings(model);
}
function open(on) {
  model.set = on;
  set.hidden = !on;
  if (on) options();
}

// Opens the tracks to choose from, at the one that is chosen. What is known of them never
// changes, so it is asked for once.
async function pick(on) {
  if (on && !Object.keys(model.tracks).length) await know().catch(console.warn);
  model.picking = on;
  draw();
  const list = screen.querySelector(".tracks"), chosen = list?.querySelector(".on");
  if (chosen) list.scrollTop = chosen.offsetTop - (list.clientHeight - chosen.offsetHeight) / 2;
}
async function know() {
  const told = await (await fetch("/flights/tracks")).json();
  document.getElementById("fly-drawings").innerHTML = drawings(told);
  model.tracks = Object.fromEntries(Object.entries(told).map(([title, track]) => [track.name, {...track, title}]));
}

function tick() {
  const now = performance.now(), quiet = now - answered;
  model.gone = !!model.state && quiet > GONE_MS[from()];
  if (model.state && !model.station.up && quiet > FORGET_MS) {
    Object.assign(model, {state: null, scene: {}, past: null, gone: false});
    open(false);
  }
  if (model.picking && (!shown || model.past || !can(model, "choose"))) pick(false);
  if (holdFrom != null) {
    model.held = Math.min(1, (now - holdFrom) / HOLD_MS);
    if (model.held === 1) { letGo(); if (can(model, "start")) order("start", {page: name}); }
  }
  if (now - wished > WISH_MS) model.wish = {};
  if (model.says && now - said > SAYS_MS) model.says = "";
  draw();
}

function hold() { if (can(model, "start") && holdFrom == null) holdFrom = performance.now(); }
function letGo() { holdFrom = null; model.held = 0; }
function stop() { letGo(); order("stop"); }

async function pastFlights(on) {
  model.past = on ? {list: [], open: null} : null;
  if (!on) return;
  try {
    const list = await (await fetch(base() + "flights")).json();
    if (!model.past) return;
    model.past.list = list;
    if (list.length) await flight(list[0].name);
  } catch (error) { console.warn(error); }
}
async function flight(which) {
  const reply = await fetch(base() + "flight?" + encodeURIComponent(which));
  if (reply.ok && model.past) model.past.open = await reply.json();
}

async function copy() {
  const text = await (await ask("report")).text();
  try {
    await navigator.clipboard.writeText(text);
    model.copied = true;
    setTimeout(() => { model.copied = false; }, 2000);
  } catch { window.open(base() + "report", "_blank"); }
}

function choose(what, value) {
  const told = what === "track" ? {track: value, policy: ""} : what === "plan" ? {plan: value, laps: value === "race" ? 3 : 1} : {laps: +value};
  model.wish = {...model.wish, ...told};
  wished = performance.now();
  order("choose", told);
}

function use() {
  const at = id => document.getElementById(id), limits = {};
  for (const field of set.querySelectorAll("[data-limit]")) limits[field.dataset.limit] = +field.value;
  const told = {policy: at("policy").value, start_volts: +at("start-volts").value, limits};
  if (at("number")) told.number = +at("number").value;
  order("choose", told);
  model.sent = true;
  set.querySelector("[data-use]+.k").textContent = "Sent. What happened, on Fly, says so if it was refused.";
}

function press(event) {
  const at = mark => event.target.closest(`[data-${mark}]`)?.dataset[mark];
  const what = at("order");
  if (what === "stop") stop();
  else if (what === "start") return;  // that is held, not pressed
  else if (what === "save-delay" || what === "room" || what && can(model, what)) order(what);
  else if (at("view")) look(at("view"));
  else if (at("open") === "settings") open(!model.set);
  else if (at("open") === "tracks") { document.activeElement.blur(); pick(!model.picking); }  // Space is to start again
  else if (at("maker") != null) model.sift = sifted(model.sift, "maker", at("maker"));
  else if (at("track")) { pick(false); choose("track", at("track")); }
  else if (at("open") === "past") { open(false); pastFlights(!model.past); }
  else if (at("start")) { model.station = {...model.station, starting: true, trouble: ""}; fetch(`/station/run?kind=${at("start")}`, {method: "POST"}).catch(console.warn); }
  else if (at("end")) { open(false); order("close"); }
  else if (at("flight")) flight(at("flight"));
  else if (at("copy")) copy();
  else if (at("use")) use();
}

for (const part of [root, heading]) part.addEventListener("click", press);
root.addEventListener("change", event => {
  const {pick: what, season} = event.target.dataset;
  if (season != null) model.sift = sifted(model.sift, "season", event.target.value);
  else if (what) choose(what, event.target.value);
  else return;
  event.target.blur();
});
root.addEventListener("pointerdown", event => { if (event.target.closest('[data-order="start"]')) hold(); });
for (const end of ["pointerup", "pointercancel", "blur"]) addEventListener(end, letGo);
root.addEventListener("pointerout", event => { if (event.target.closest?.('[data-order="start"]') && !event.relatedTarget?.closest?.('[data-order="start"]')) letGo(); });

// Before anything else on the page has a say: no link to another page while the motors run, and
// a click beside the settings or the tracks shuts them.
document.addEventListener("click", event => {
  if (model.set && !event.target.closest('#fly-settings,[data-open="settings"]')) open(false);
  if (model.picking && !event.target.closest('.f-tracks,[data-open="tracks"]')) pick(false);
  const link = event.target.closest("a[href]");
  if (!link || !commands(model) || !airborne() || link.origin === location.origin && link.pathname === location.pathname) return;
  event.preventDefault();
  event.stopPropagation();
  model.says = "That opens once the drone is down: the stop and Esc are only on this page.";
  said = performance.now();
  draw();
}, true);

addEventListener("keydown", event => {
  if (!model.state) return;
  const typing = event.target.matches("input,select") || event.ctrlKey || event.metaKey || event.altKey;
  if (shown && !model.past && !typing && VIEWS[event.key - 1]) return look(VIEWS[event.key - 1][0]);  // also for who only watches
  if (!commands(model)) return;
  if (event.key === "Escape") {  // the motors first, whatever is open
    if (shown || airborne()) { event.preventDefault(); stop(); }
    if (model.set) open(false);
    if (model.picking) pick(false);
    return;
  }
  if (typing) return;
  const key = event.key.toLowerCase();
  if (key === "l" && can(model, "land")) order("land");
  if (!shown || model.past || model.picking) return;  // Space and Enter choose a track there
  if (key === " ") { event.preventDefault(); hold(); }
  else if (key === "r") order("room");
  else if (key === "enter" && can(model, "clear")) { event.preventDefault(); order("clear"); }
}, true);
addEventListener("keyup", event => { if (event.key === " ") letGo(); });

setInterval(poll, ASK_MS);
setInterval(tick, ASK_MS);
