// Fly's settings, as text. What the usual value is stands beside each one that has another, with the
// way back to it. Every change is with the station at once, so there is nothing to forget to send.
// `model` is as in fly-screen.js, and besides holds `more`, whether the limits for experts are
// open too, and `before`, what each change so far has replaced.

import {esc, fix, real} from "./draw.js";
import {can, find, kv, BAD} from "./fly-screen.js";
import {large, number} from "./fly-says.js";

const RACING_M_S = 5;  // about how fast it races, to say how far a lost drone gets
const far = s => `At racing speed a lost drone flies about ${fix(RACING_M_S * s, 1).replace(/\.0$/, "")} m in that time.`;
const later = () => "A drone in trouble flies on for longer before its motors stop.";
// When a flight is stopped by itself: what it is called, what it is, its unit, and what comes of a
// value that is less careful than the usual one. That is a higher one, but where `low` is set.
const LIMITS = {
  video_s: {name: "No picture for", unit: "s", says: "The video has stopped arriving.", risk: far},
  unsure_s: {name: "Lost in a race for", unit: "s", says: "No picture agrees with where it believes it is.", risk: far},
  unsure_slowly_s: {name: "Lost in a slow lap for", unit: "s", says: "The same, when no racing pilot flies.", risk: later},
  stuck_s: {name: "No gate passed for", unit: "s", says: "It gets through no gate while racing.", risk: later},
  silent_s: {name: "No word from the drone for", unit: "s", says: "Nothing is heard from the drone over the radio.", risk: later},
  volts: {name: "Battery under", unit: "V", says: "With the motors running.", low: true, risk: () => "A battery that is emptied further can be spoilt for good.", expert: true},
  volts_s: {name: "and that for", unit: "s", says: "A moment of full throttle pulls the voltage down without the battery being empty.", risk: () => "A battery that is emptied further can be spoilt for good.", expert: true},
  fit: {name: "Corners that agree with its map", unit: "", says: "The share that counts as knowing where it is, from 0 to 1.", low: true, risk: later, expert: true},
  slow_s: {name: "Computer too slow for", unit: "s", says: "The sticks leave later than they should.", risk: later, expert: true},
  outside_m: {name: "Outside the room by", unit: "m", says: "It believes it is beyond the walls by this much.", risk: later, expert: true},
  tilt_deg: {name: "Tilt that doesn't agree", unit: "°", says: "What the drone says of its tilt is this far from what the pilot believes: it has crashed.", risk: later, expert: true},
  flight_s: {name: "In the air for", unit: "s", says: "The longest a flight may last.", risk: later, expert: true}};

// What is chosen for the next flight, with what was changed a moment ago.
export const chosen = ({scene, wish = {}}) => ({...scene.choice, ...wish, limits: {...scene.choice?.limits, ...wish.limits}});
// Every value that isn't the usual one, as what would put it back.
export function unusual(model) {
  const {scene} = model, now = chosen(model), usual = scene.usual || {}, found = [];
  for (const key of ["policy", "start_volts", "number", "find_gates"]) if (key in usual && now[key] !== usual[key]) found.push({[key]: usual[key]});
  for (const key in scene.limits) if (key in LIMITS && now.limits[key] !== scene.limits[key]) found.push({limits: {[key]: scene.limits[key]}});
  return found;
}
// What `told` is about to replace, so that it can be undone.
export function replaced(model, told) {
  const now = chosen(model), had = {};
  for (const key in told) had[key] = key === "limits" ? Object.fromEntries(Object.keys(told.limits).map(limit => [limit, now.limits[limit]])) : now[key];
  return had;
}

const back = (what, says) => `<button class="link" data-usual="${what}">${says}</button>`;

function limit(model, key, free) {
  const {name, unit, says, low, risk} = LIMITS[key], now = chosen(model).limits[key], usual = model.scene.limits[key], own = now !== usual;
  // What comes of it, only where it was made less careful.
  const warns = (low ? now < usual : now > usual) ? `<p class="warn"><b>${now}${unit && unit !== "°" ? " " : ""}${unit} is less careful than usual.</b> ${risk(now)}</p>` : "";
  return `<div class="limit${own ? " mine" : ""}" data-limit-of="${key}"><label for="limit-${key}" title="${says}">${name}</label><input id="limit-${key}" data-limit="${key}" type="number" step="any" min="0" value="${now}"${free ? "" : " disabled"}><i>${unit}</i>${own ? `<strong>usual ${usual}</strong>${back(key, "Put back")}` : ""}</div>${warns}`;
}

// The drone and its setup file, as far as anything is known of them.
function drone(model) {
  const {state, scene} = model, about = scene.setup || {}, wrong = state?.settings || [];
  const facts = [
    ["Setup file", about.file], ["Video from", about.video], ["Radio on", about.port && `${about.port} at ${about.baud} baud`],
    ["Video is late by", real(about.late_ms) ? `${about.late_ms} ms, as the setup file says` : null],
    ["It obeys after", about.file ? (real(about.loop_ms) ? `${about.loop_ms} ms, measured` : "not measured yet: fly a hover") : null],
    ["Camera looks up by", real(about.camera_deg) ? `${about.camera_deg}°` : null],
    ["It starts at", about.place ? `${about.place[0]} m north, ${about.place[1]} m east, facing ${about.place[2]}°` : about.file ? "the track's own start place" : null],
    ["Room", about.room ? `${about.room.join(" × ")} m` : null]].filter(([, value]) => value != null);
  if (scene.real === false && !facts.length) return "";
  return `<div class="h">This drone</div>${facts.map(([name, value]) => kv(name, value)).join("") || `<p class="note">No setup file is read yet.</p>`}`
    + (wrong.length ? `<div class="h">What doesn't fit in the drone's settings</div>${wrong.map(says => find(BAD, esc(says))).join("")}` : "");
}

const field = (id, name, body, says = "") => `<div class="field"><label for="${id}">${name}</label><div>${body}</div>${says && `<p class="note">${says}</p>`}</div>`;

// What the next flight is to be. Until the station has loaded a track there is nothing to choose.
function flight(model, free) {
  const {scene} = model, now = chosen(model), off = free ? "" : " disabled", {usual = {}} = scene;
  const title = name => name === "practice" ? `Practice gates ${now.number}` : name === "gates" ? "Gates in the setup file" : name === scene.choice.track && scene.title ? scene.title : `Pipes: ${name}`;
  const options = (rows, on) => rows.map(([id, name]) => `<option value="${esc(id)}"${id === on ? " selected" : ""}>${esc(name)}</option>`).join("");
  const own = now.start_volts !== usual.start_volts;
  return `<div class="h">The next flight</div>`
    + field("set-track", "Track", `<select id="set-track" data-pick="track"${off}>${options((scene.tracks || []).map(name => [name, title(name)]), now.track)}</select>`)
    + (now.plan === "hover" ? "" : field("set-laps", "Laps", `<input id="set-laps" data-pick="laps" type="number" min="1" max="50" value="${now.laps}"${off}>`))
    + field("set-policy", "Pilot for a race", `<select id="set-policy" data-pick="policy"${off}>${options([["", "The usual one for this track"], ...(scene.policies || []).map(name => [name, name.replace(/\.pt$/, "")])], now.policy)}</select>`)
    + field("set-volts", "Start only with a battery above", `<input id="set-volts" data-pick="start_volts" type="number" step="0.05" min="3" max="4.4" value="${now.start_volts}"${off}${own ? ` class="mine"` : ""}><i>V</i>${own ? `<strong>usual ${usual.start_volts}</strong>${back("start_volts", "Put back")}` : ""}`)
    + (scene.real === false ? field("set-number", "Practice drone number", `<input id="set-number" data-pick="number" type="number" min="0" max="999" value="${now.number}"${off}>`) : "");
}

function stops(model, free) {
  const {scene} = model, now = chosen(model), known = Object.keys(LIMITS).filter(key => key in now.limits), some = known.filter(key => !LIMITS[key].expert), rest = known.filter(key => LIMITS[key].expert);
  const gates = now.plan === "race" && (now.track === "gates" || now.track === "practice");
  return `<div class="h">When it stops by itself</div>${some.map(key => limit(model, key, free)).join("")}${model.more ? rest.map(key => limit(model, key, free)).join("") : ""}`
    + (model.more && gates ? `<label class="tick"><input type="checkbox" id="set-gates" data-pick="find_gates"${now.find_gates ? " checked" : ""}${free ? "" : " disabled"}><b>Before a race, find the gates on a slow lap</b></label>` : "")
    + `<button class="link" data-more="${model.more ? "" : "yes"}" aria-expanded="${!!model.more}">${model.more ? "Fewer" : `${large(number(rest.length))} more, for experts`}</button>`;
}

export function settings(model) {
  const {state, scene} = model, free = can(model, "choose") && !!scene.choice, own = scene.choice ? unusual(model).length : 0;
  const close = `<div class="ends-it"><button class="mk" data-end="station"${state?.motors ? " disabled" : ""}>${scene.real === false ? "End practice" : "Disconnect the drone"}</button></div>`;
  return `<div class="dialog"><header><h2>Flight settings</h2>${free || !scene.choice ? "" : "<p>For changes, get ready again first.</p>"}<button data-shut="settings">Close<kbd>Esc</kbd></button></header>`
    + `<div class="halves"><div>${scene.choice ? flight(model, free) : `<div class="h">The next flight</div><p class="note">Its settings appear here once the track is loaded.</p>`}${drone(model)}${close}</div><div>${scene.choice ? stops(model, free) : ""}</div></div>`
    + `<footer>${model.before?.length ? `<button class="mk" data-undo="last">Undo</button>` : ""}${own ? `<button class="mk" data-usual="all">All back to usual</button>` : ""}<button class="mk was" data-shut="settings">Done</button></footer></div>`;
}
