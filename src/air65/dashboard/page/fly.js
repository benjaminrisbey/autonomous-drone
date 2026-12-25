// Fly, in the browser: it asks the ground station ten times a second, draws what it says, and
// gives it orders. All drawing is in fly-simple.js, which has fly-screen.js draw all there is, and
// in fly-settings.js.
//
// On the computer that flies, the page talks to the station's own port, so nothing of the
// dashboard is between a press on Esc and the motors, and a flight goes on if the dashboard ends.
// Any other device asks through the dashboard. It can fly a simulated drone, and only look at a
// real one: the station itself refuses it more.
//
// The station ends a flight when the page that started it stops asking. Going to Training keeps
// this page, and so the flight, and the block of Fly in the menu keeps the stop in sight.
// Going to another page would lose both, so no link does while the motors run.

import {DEAF, VIEWS, can, commands, deaf, keys, screens} from "./fly-screen.js";
import {LAPS} from "./fly-says.js";
import {chosen, replaced, settings, unusual} from "./fly-settings.js";
import {whole} from "./fly-simple.js";
import {heading, tell} from "./heading.js";
import {helping} from "./keys.js";
import {patch} from "./patch.js";
import {choosing, simple} from "./simple.js";

const ASK_MS = 100, LOOK_MS = 500;  // between two questions, here and on another device
// For an answer. The station waits 1.5 s for the next question, or 6 s for another device's.
const PATIENCE_MS = {here: 700, away: 3000};
const GONE_MS = {here: 1500, away: 6000};  // without an answer, until the page says so
const FORGET_MS = 7000;  // and until it takes a station that is not running for gone
const HOLD_MS = 1000;  // a start is held for so long
const WISH_MS = 8000;  // a choice is shown before the station has it for so long at the most
const SAYS_MS = 5000;
const SURE_MS = 1000;  // an answer that is older doesn't prove that the motors are off
const BEGINS_MS = 3000;  // nor does any for so long after a start was asked for
const LOCAL = ["localhost", "127.0.0.1"];

const root = document.getElementById("fly"), screen = document.getElementById("fly-screen"), set = document.getElementById("fly-settings");
const nothing = {up: false, starting: false, trouble: ""};
const model = {here: false, station: nothing, state: null, scene: {}, gone: false, held: 0, wish: {}, past: null, set: false, says: "", copied: false, view: "", first: "", more: false, before: [], simple: simple(), deaf: false};
const typed = matchMedia("(any-hover:hover)");  // whether there is likely a keyboard, whose keys can go astray
let shown = false, answered = 0, asking = false, asked = 0, holdFrom = null, wished = 0, said = 0, begun = -Infinity, pictured = -1, picturing = false;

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
      pictured = -1;
    }
    if (state.motors && !airborne()) { look(""); open(false); }  // every flight begins with what is usually shown
    model.state = state;
    answered = performance.now();
    if (model.first && can(model, "choose") && model.scene.choice) {  // it was chosen before there was a station
      const first = model.first;
      model.first = "";
      if (first !== model.scene.choice.plan) choose("plan", first);
    }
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

function show(where, html) {
  if (where.said === html) return;
  where.said = html;
  const now = document.createElement("template");
  now.innerHTML = html;
  patch(where, now.content);
}

function draw() {
  model.simple = simple();
  if (shown) show(screen, whole(model));
  if (model.set) show(set, settings(model));
  // Past flights hide the stop that Fly has, so the menu has it then too.
  const up = airborne(), needs = up && (!shown || !!model.past);
  model.deaf = typed.matches && !document.hasFocus();
  // For somebody new the line at the top of Fly says it.
  const lost = deaf(model) && !(shown && model.simple);
  tell({station: model.state, gone: model.gone, note: lost ? DEAF : model.says, urgent: lost, shut: up && commands(model), keys: needs ? keys(model) : "", ...(shown && {inside: screens(model)})});
}

function open(on) {
  if (model.set === on || on && airborne()) return;
  model.set = on;
  model.more = false;
  set.hidden = !on;
  // What lies under the settings is out of reach until they shut. They never stay open in the air.
  screen.inert = on;
  if (on) { draw(); set.querySelector("[data-shut]")?.focus({preventScroll: true}); }
}

function tick() {
  const now = performance.now(), quiet = now - answered;
  model.gone = !!model.state && quiet > GONE_MS[from()];
  if (model.state && !model.station.up && quiet > FORGET_MS) {
    Object.assign(model, {state: null, scene: {}, past: null, gone: false, before: []});
    open(false);
  }
  if (holdFrom != null) {
    model.held = Math.min(1, (now - holdFrom) / HOLD_MS);
    if (model.held === 1) { letGo(); if (can(model, "start") && !model.set && !helping()) { begun = now; order("start", {page: name}); } }
  }
  if (now - wished > WISH_MS) model.wish = {};
  if (model.says && now - said > SAYS_MS) model.says = "";
  draw();
}

// Whether the motors are off for certain, so that Esc need not stop them.
const rests = () => !airborne() && !model.gone && performance.now() - answered < SURE_MS && performance.now() - begun > BEGINS_MS;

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

// Has the station take that for the next flight. It is shown at once, and what it replaces is kept.
function change(told, kept = true) {
  if (!can(model, "choose") && !can(model, "clear") || !model.scene.choice) return;
  if (kept) model.before.push(replaced(model, told));
  model.wish = {...model.wish, ...told, ...(told.limits && {limits: {...model.wish.limits, ...told.limits}})};
  wished = performance.now();
  order("choose", told);
  draw();
}

const within = (low, high, step = 1) => value => Math.min(high, Math.max(low, Math.round(+value / step) * step));
const RATHER = {policy: value => value, start_volts: value => +within(3, 4.4, .01)(value).toFixed(2), number: within(0, 999), laps: within(1, 50)};
function choose(what, value) {
  if (what === "track") change({track: value, find_gates: false, policy: ""});
  else if (what === "plan") change({plan: value, laps: LAPS[value] || 1, find_gates: false}, false);
  else if (what === "find_gates") change({find_gates: value});
  else if (value !== "" || what === "policy") change({[what]: RATHER[what](value)});
}

// Puts one value back to the usual one, or all of them.
function restore(which) {
  const back = unusual(model).filter(one => which === "all" || which in one || which in (one.limits || {}));
  if (back.length) change(back.reduce((all, one) => ({...all, ...one, limits: {...all.limits, ...one.limits}}), {limits: {}}));
}

function press(event) {
  const at = mark => event.target.closest(`[data-${mark}]`)?.dataset[mark];
  if (event.detail) event.target.closest("button")?.blur();  // after a click with the mouse, Space and Enter are the page's again
  const what = at("order");
  if (what === "stop") stop();
  else if (what === "start") return;  // that is held, not pressed
  else if (what === "save-delay" || what === "room" || what && can(model, what)) order(what);
  else if (at("view")) look(at("view"));
  else if (at("plan")) { if (model.state) { if (at("plan") !== chosen(model).plan) choose("plan", at("plan")); } else { model.first = at("plan"); draw(); } }
  else if (at("next")) { choose("plan", at("next")); if (can(model, "clear")) order("clear"); }
  else if (at("open") === "settings") open(!model.set);
  else if (at("shut") === "settings") open(false);
  else if (at("more") != null) { model.more = !!at("more"); draw(); }
  else if (at("usual")) restore(at("usual"));
  else if (at("undo")) { const had = model.before.pop(); if (had) change(had, false); }
  else if (at("open") === "past") { open(false); pastFlights(!model.past); }
  else if (at("start")) { if (at("start") !== "stand-in") model.first = ""; model.station = {...model.station, starting: true, trouble: ""}; fetch(`/station/run?kind=${at("start")}`, {method: "POST"}).catch(console.warn); }
  else if (at("end")) { open(false); order("close"); }
  else if (at("flight")) flight(at("flight"));
  else if (at("copy")) copy();
}

for (const part of [root, heading]) part.addEventListener("click", press);
root.addEventListener("change", event => {
  const {pick, limit} = event.target.dataset, {value, checked, type} = event.target;
  if (!pick && !limit) return;
  if (pick) choose(pick, type === "checkbox" ? checked : value);
  else if (+value > 0) change({limits: {[limit]: +value}});
  event.target.blur();
});
root.addEventListener("pointerdown", event => { if (event.target.closest('[data-order="start"]')) hold(); });
for (const end of ["pointerup", "pointercancel", "blur"]) addEventListener(end, letGo);
root.addEventListener("pointerout", event => { if (event.target.closest?.('[data-order="start"]') && !event.relatedTarget?.closest?.('[data-order="start"]')) letGo(); });

// Before anything else on the page has a say: no link to another page while the motors run, and
// a click beside the settings shuts them.
document.addEventListener("click", event => {
  if (model.set && !event.target.closest('.dialog,[data-open="settings"]') && event.target.isConnected) open(false);
  const link = event.target.closest("a[href]");
  if (!link || !commands(model) || !airborne() || link.origin === location.origin && link.pathname === location.pathname) return;
  event.preventDefault();
  event.stopPropagation();
  model.says = "That opens once the drone is down: the stop and Esc are only on this page.";
  said = performance.now();
  draw();
}, true);

addEventListener("keydown", event => {
  const {target, key} = event, covered = model.set || helping();
  if (!model.state) return;
  const typing = target.matches("input,select") || event.ctrlKey || event.metaKey || event.altKey;
  if (!commands(model) && key === "Escape") return;
  if (key === "Escape") {
    // The motors first, whatever is open. Only where they are off for certain does Esc do no more
    // than shut what lies over the page.
    if (!(covered && rests()) && (shown || airborne())) { event.preventDefault(); stop(); }
    if (model.set) open(false);
    return;
  }
  const letter = key.toLowerCase();
  if (!typing && letter === "l" && can(model, "land")) order("land");
  if (!shown || model.past || typing || covered) return;
  if (VIEWS[key - 1]) { look(VIEWS[key - 1][0]); return; }  // also for who only watches
  if (!commands(model)) return;
  const pressing = target.closest("a,button");  // what was gone to with Tab takes both keys itself
  if (key === " " && !pressing?.matches(':not([data-order="start"])')) { event.preventDefault(); if (!event.repeat) hold(); }
  else if (letter === "r") order("room");
  else if (key === "Enter" && !pressing && can(model, "clear")) { event.preventDefault(); order("clear"); }
}, true);
addEventListener("keyup", event => { if (event.key === " ") letGo(); });

choosing(() => { pictured = -1; if (!simple()) model.view = ""; draw(); });
setInterval(poll, ASK_MS);
setInterval(tick, ASK_MS);
