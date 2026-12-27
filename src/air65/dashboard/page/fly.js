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

import {copy, dialog, toast} from "./dialogs.js";
import {drawings} from "./drawings.js";
import {DEAF, SILENT, VIEWS, can, commands, deaf, fly, free, keys, settings, tracks} from "./fly-screen.js";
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
const REFUSED_MS = 1500;  // settings that the station hasn't taken by then were refused
const FLOWN = 3;  // of the newest flights are shown before one is flown
const FILED_MS = 1500;  // between two looks whether a flight that is over is in Flights yet
const LOCAL = ["localhost", "127.0.0.1"];

const root = document.getElementById("fly"), screen = document.getElementById("fly-screen");
const drawer = dialog("drawer", "Flight settings"), chooser = dialog("f-tracks", "Track");
const nothing = {up: false, starting: false, trouble: ""};
const model = {here: false, station: nothing, state: null, scene: {}, gone: false, held: 0, wish: {}, tracks: {}, sift: EVERY, flights: null, filed: null, says: "", view: "", sizes: {}, deaf: false};
const typed = matchMedia("(any-hover:hover)");  // whether there is likely a keyboard, whose keys can go astray
let sent = 0, before = "";  // when settings were sent that the station hasn't taken, and the newest flight before this one
let looksOn = 0, knows = false;  // when Flights was asked last, and whether the tracks were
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
      if (sent) toast("Settings saved");
      sent = 0;
      pictured = -1;
      if (drawer.open) drawer.draw(settings(model));
    }
    if (state.motors && !airborne()) begin();
    if (state.ended && !model.state?.ended) look("track");  // and ends with the way it flew
    if (sent && now - sent > REFUSED_MS) { sent = 0; refused(state.events); }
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

// Every flight begins with what the drone sees or, where it is only simulated, with where it is.
const first = () => model.scene.real === false ? "track" : "camera";
function begin() {
  before = model.flights?.[0]?.key || "";
  model.filed = null;
  look(first());
}
function refused(events) {
  const why = (events || []).find(event => event.kind === "bad");
  toast(why ? why.what : "The settings were not taken", "no");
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
  }
  const up = airborne();
  model.deaf = typed.matches && !document.hasFocus();
  const silent = up && model.gone, note = deaf(model) ? DEAF : silent ? SILENT : model.says;
  tell({station: model.state, gone: model.gone, note, urgent: deaf(model) || silent, shut: up && commands(model), keys: up && !shown ? keys(model) : ""});
}
// Notes the room that both pictures have, and whether either has another than before.
function measured() {
  let other = false;
  for (const box of screen.querySelectorAll("[data-room]")) {
    const {clientWidth: w, clientHeight: h} = box, had = model.sizes[box.dataset.room];
    if (w && h && (had?.w !== w || had?.h !== h)) { model.sizes[box.dataset.room] = {w, h}; other = true; }
  }
  return other;
}

function open(box, says) {
  if (box.open) return;
  box.draw(says(model));
  box.showModal();
}
// The tracks, at the one that is chosen.
function pick() {
  open(chooser, tracks);
  chooser.querySelector(".tracks .on")?.scrollIntoView({block: "center"});
}
// What is known of the tracks never changes, so it is asked for once.
async function know() {
  knows = true;
  const told = await (await fetch("/flights/tracks")).json();
  document.getElementById("drawings").innerHTML = drawings(told);
  model.tracks = Object.fromEntries(Object.entries(told).map(([title, track]) => [track.name, {...track, title}]));
}

function tick() {
  const now = performance.now(), quiet = now - answered;
  model.gone = !!model.state && quiet > GONE_MS[from()];
  if (model.state && !model.station.up && quiet > FORGET_MS) {
    Object.assign(model, {state: null, scene: {}, gone: false, flights: null, view: ""});
    drawer.close();
  }
  if (chooser.open && (!shown || !free(model))) chooser.close();
  if (drawer.open && !shown) drawer.close();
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
const laps = () => model.wish.laps ?? model.scene.choice?.laps ?? 1;

function use() {
  if (!drawer.querySelector("form").reportValidity()) return;
  const limits = {}, number = drawer.querySelector("#number");
  for (const field of drawer.querySelectorAll("[data-limit]")) limits[field.dataset.limit] = +field.value;
  order("choose", {start_volts: +drawer.querySelector("#start-volts").value, limits, ...number && {number: +number.value}});
  sent = performance.now();
  drawer.close();
}

function press(event) {
  const at = mark => event.target.closest(`[data-${mark}]`)?.dataset[mark];
  const what = at("order");
  if (what === "stop") stop();
  else if (what === "start") return;  // that is held, not pressed
  else if (what === "save-delay" || what === "room" || what && can(model, what)) order(what);
  else if (at("view")) look(at("view"));
  else if (at("open") === "settings") open(drawer, settings);
  else if (at("open") === "tracks") pick();
  else if (at("plan")) { if (free(model)) choose("plan", at("plan")); }
  else if (at("laps")) { if (free(model)) choose("laps", laps() + +at("laps")); }
  else if (at("maker") != null) { model.sift = sifted(model.sift, "maker", at("maker")); chooser.draw(tracks(model)); }
  else if (at("track")) { chooser.close(); choose("track", at("track")); }
  else if (at("start")) { model.station = {...model.station, starting: true, trouble: ""}; draw(); fetch(`/station/run?kind=${at("start")}`, {method: "POST"}).catch(console.warn); }
  else if (at("end")) { drawer.close(); order("close"); }
  else if (at("copy")) ask("report").then(reply => reply.text()).then(text => copy(text, "Report copied")).catch(() => toast("The ground station did not answer", "no"));
  else if (at("use")) use();
  // Space is to start and Enter to go on, whatever was pressed last.
  if (root.contains(document.activeElement) && document.activeElement.nodeName === "BUTTON" && event.detail) document.activeElement.blur();
}

for (const part of [root, heading, drawer, chooser]) part.addEventListener("click", press);
root.addEventListener("change", event => {
  if (!event.target.dataset.pick) return;
  choose(event.target.dataset.pick, event.target.value);
  event.target.blur();
});
chooser.addEventListener("change", event => {
  if (event.target.dataset.season == null) return;
  model.sift = sifted(model.sift, "season", event.target.value);
  chooser.draw(tracks(model));
});
// A limit that is another than the one it was tested with says so.
drawer.addEventListener("input", ({target}) => target.closest(".f-field")?.classList.toggle("tried", +target.value !== +target.dataset.tested));
drawer.addEventListener("submit", event => { event.preventDefault(); use(); });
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
  if (!model.state) return;
  const over = document.querySelector("dialog[open]"), typing = over || event.target.matches("input,select") || event.ctrlKey || event.metaKey || event.altKey;
  if (shown && !typing && VIEWS[event.key - 1]) return look(VIEWS[event.key - 1][0]);  // also for who only watches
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
  else if (key === "r") order("room");
  else if (key === "enter" && can(model, "clear")) { event.preventDefault(); order("clear"); }
}, true);
addEventListener("keyup", event => {
  if (event.key !== " " || !model.state || !shown || document.querySelector("dialog[open]")) return;
  if (!event.target.matches("input,select")) event.preventDefault();  // it presses no button that has the keyboard
  tooShort();
});

setInterval(poll, ASK_MS);
setInterval(tick, ASK_MS);
