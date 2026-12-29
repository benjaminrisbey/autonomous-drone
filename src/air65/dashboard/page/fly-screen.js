// Fly, as text: the drone that is flown, or that is made ready for it, from what the ground
// station answered. `model` holds:
//   here      whether the page is open on the computer that flies, where alone a real drone obeys
//   station   what the dashboard knows of the station's program: up, starting, ending, trouble
//   state     the station's answer to /state, or null
//   scene     its answer to /scene: the track, the choices, the drone
//   gone      true once its answers stay away
//   held      how far the button or the key for a start was held, from 0 to 1
//   wish      what was just chosen for the next flight, until the station has it
//   lately    what the page remembers of this flight, as lately.js has it
//   tracks    what the dashboard knows of each track, by its name, once it was asked
//   tests     the runs, each with how its pilot did in practice
//   flights   the newest flights in Flights, or null until they were asked for
//   filed     which of those is the flight that has just ended, once it is there
//   view      what the large picture shows: "camera", or "track"
//   from      from where the track is looked at, one of ANGLES
//   sizes     the room that a drawing has, by its name
//   menu      what is open beside the first column, one of those in fly-menus.js
//   deaf      true while the keyboard is another window's, so that Esc doesn't reach this page
//   says      a word to whoever pressed something that can't be done now
// Nothing here needs a browser, so a test can draw every state.

import {esc, fix, real} from "./draw.js";
import {drawing} from "./drawings.js";
import {MOST_LAPS, PLANS, called, next, titled, usual} from "./fly-menus.js";
import {attitude, battery, before, charged, checks, done, flown, human, lastFlights, laps, limits, log, number, passing, plain, radio, sent, stops, thisLap} from "./fly-parts.js";
import {icon, mark} from "./icons.js";
import {gist, stated} from "./parts.js";
import {big, button, head, panel, plate, stat, tabs} from "./plates.js";

export {menu, there, tracks} from "./fly-menus.js";

// Whether this page may do anything: on the computer that flies always, elsewhere to practise.
export const commands = model => model.here || model.scene.real === false;
export const can = (model, what) => commands(model) && !model.gone && (model.state?.can || []).includes(what);
// What flies next is chosen on the ground, and also while a flight that is over is still shown.
export const free = model => can(model, "choose") || can(model, "clear");

// ---- What goes on: one word for it, and its colour. The words are in parts.js, for the menu says them too.

const clock = s => `${Math.floor(s / 60)}:${String(Math.floor(s % 60)).padStart(2, "0")}`;
const planned = ({plan, laps}) => !plan ? "" : plan === "hover" ? "Hover" : `${PLANS.find(([id]) => id === plan)?.[1] || plan}, ${laps} lap${laps === 1 ? "" : "s"}`;

function state(model) {
  const {state: s, scene, gone} = model;
  if (gone) return plate({word: "No answer", colour: "red", name: number(s), says: s.motors ? "A flight ends by itself then" : "The ground station is silent"});
  const sim = scene.real === false, [word, usual] = stated(s.state), colour = sim && s.motors ? "cyan" : usual, {plan, laps: want = 0} = scene.choice || {}, all = s.checks || [], left = all.filter(c => !c.ok);
  const lap = plan === "hover" ? `${fix(s.height, 2)} m` : `Lap ${Math.min((s.laps || []).length + 1, want || 1)} of ${want || 1}`, gate = plan === "hover" ? clock(s.t || 0) : real(s.next_gate) && s.gates ? `Gate ${s.next_gate + 1} of ${s.gates}` : "";
  const over = plan === "hover" ? "Hover" : `${(s.laps || []).length} lap${(s.laps || []).length === 1 ? "" : "s"}`, time = s.best_three ? `${fix(s.best_three, 2)} s` : clock(s.t || 0);
  const says = {
    "ready": commands(model) ? "Hold Space for one second to start" : "Ready at the flying computer",
    "not ready": left.length ? plain(left.find(c => !c.waits)?.fix || left[0].says) : gist(s.why),
    "racing": sim ? "Practice. No real motors run" : "Stop cuts the motors. The drone falls",
  }[s.state] || (s.motors && sim ? "Practice. No real motors run" : "") || (s.ended && can(model, "clear") ? "Enter makes ready for the next flight" : gist(s.why));
  const [name, value] = s.ended ? [s.state === "landed" ? over : `${plan === "hover" ? "Hover" : `After ${over}`}`, time] : s.state === "ready" ? [planned(next(model)), `${all.length - left.length} of ${all.length} checks`]
    : s.checks ? [planned(next(model)), left.length ? `${left.length} to do` : ""] : ["slow lap", "racing"].includes(s.state) ? [lap, gate] : ["flying back", "landing"].includes(s.state) ? [plan === "hover" ? over : `${over} flown`, time] : s.motors ? [`${fix(s.height, 2)} m`, clock(s.t || 0)] : [planned(next(model)), ""];
  return `<div class="is${s.state === "racing" && !sim ? " warned" : ""}">${plate({word, colour, name, value, says, more: s.why})}</div>`;
}

// ---- The menu's own part on Fly: the track, what flies, and how each of its links is.

const fact = (name, says) => `<div class="fact"><span>${name}</span><b>${esc(says)}</b></div>`;
export function heads(model) {
  const {state: s, scene, station} = model, on = next(model), title = s ? titled(model, on.track) : "", sim = scene.real === false, video = s?.video || {}, least = limits(model).volts || 3;
  const track = title ? fact("Track", title) : "";
  const facts = s ? fact("Drone", sim ? `Sim ${scene.choice?.number ?? ""}` : "Air65") + fact("Pilot", !on.plan ? "–" : on.plan === "race" ? called(on.policy) || usual(model) || "usual" : "careful") : fact("Drone", station.up || station.starting ? "connecting" : "none");
  const chip = (name, says, look) => `<span class="number ${look}"><span>${name}</span><b>${says}</b></span>`, good = (v, fine, fair) => v >= fine ? "green" : v >= fair ? "orange" : "red";
  if (!s) return {facts: track + facts, chips: ["Video", "Radio", "Battery", "Motors"].map(name => chip(name, "–", "grey")).join("")};
  return {facts: track + facts, chips: chip("Video", sim ? "None" : real(video.rate) ? `${Math.round(video.rate)}/s` : "–", sim || !real(video.rate) ? "grey" : good(video.rate, 41, 21))
    + chip("Radio", real(s.link) ? `${fix(s.link, 0)} %` : "–", real(s.link) ? good(s.link, 70, 40) : "grey") + chip("Battery", real(s.volts) ? `${fix(s.volts, 2)} V` : "–", charged(s.volts, least))
    + chip("Log", s.motors ? clock(s.t || 0) : s.ended ? "Saved" : s.state === "ready" ? "Ready" : "–", s.motors || s.ended || s.state === "ready" ? "green" : "grey")
    + chip("Motors", model.gone ? "?" : s.motors ? "On" : "Off", model.gone ? "red" : s.motors ? "lime" : "grey")};
}

// ---- The column at the left.

// What flies next, to choose from or, on a page that only watches, to read.
function plan(model) {
  const {scene, state: s} = model, on = next(model), title = titled(model, on.track), open = free(model) ? "" : " disabled", racing = on.plan === "race", track = (model.tracks || {})[on.track], record = human(track?.records || (on.track === scene.choice?.track ? scene.records : null));
  const pilot = !on.plan ? "–" : racing ? called(on.policy) || usual(model) || "Usual" : "Careful", kind = PLANS.find(([id]) => id === on.plan)?.[1] || "–", volts = real(s.volts) ? `${fix(s.volts, 2)} V` : "–";
  const line = (what, name, says, look = "", sign = icon("next", "small")) => commands(model) ? `<button class="choice${look}" data-open="${what}" aria-haspopup="dialog"${what === "battery" ? "" : open}><span>${name}</span><b class="big cut">${esc(says)}</b>${sign}</button>` : `<div class="choice${look}"><span>${name}</span><b class="big cut">${esc(says)}</b></div>`;
  const step = (by, says, name) => `<button data-laps="${by}" aria-label="${name}"${!open && on.laps + by >= 1 && on.laps + by <= MOST_LAPS ? "" : " disabled"}>${says}</button>`;
  const laps = !on.plan || on.plan === "hover" ? "" : commands(model) ? `<div class="choice"><label for="laps">Laps</label><input id="laps" class="big" data-pick="laps" type="number" inputmode="numeric" min="1" max="${MOST_LAPS}" value="${on.laps}"${open}>${step(-1, "−", "One lap fewer")}${step(1, "+", "One lap more")}</div>` : line("", "Laps", String(on.laps));
  return panel("next-flight", commands(model) ? "Next flight" : "Flight", "indigo", record ? `human ${fix(record, 2)}` : "", `<div class="in lines">${line("tracks", "Track", title || "–", " first", "<kbd>T</kbd>")}${line("plan", "Plan", kind)}${laps}${racing ? line("pilot", "Pilot", pilot) : ""}${line("battery", "Battery", volts)}</div>${commands(model) ? `<div class="foots">${button(scene.real === false ? "Simulated drone" : "The drone", ` data-open="more" aria-haspopup="dialog"`, {look: "small", sign: "gear"})}</div>` : ""}`);
}

// Stop, Land and Start. They stand at the foot, as high in every state, so that none ever moves.
const STOP = `<button class="halt" data-order="stop"><span>All motors</span><b class="big">Stop</b><kbd>Esc</kbd></button>`;
const land = model => button("Land", ` data-order="land"${can(model, "land") ? "" : " disabled"}`, {look: "main", sign: "L"});
function acts(model) {
  if (!commands(model)) return `<div class="acts-of watch">${icon("eye")}<div><b>You are watching</b><span>Stop and Land are at the flying computer</span></div></div>`;
  const start = can(model, "start"), {motors} = model.state;
  const go = can(model, "clear") ? button("Next", ` data-order="clear"`, {look: "main", sign: "Enter"})
    : `<button class="btn two go word spelt" data-order="start"${start ? "" : " disabled"}><i class="holds" style="width:${start ? Math.round(100 * model.held) : 0}%"></i><span>${start && model.held ? "Hold" : "Start"}</span><span class="end"><kbd>Space</kbd></span></button>`;
  return `<div class="acts-of"><div class="pairs${motors ? " alone" : ""}">${motors ? "" : go}${land(model)}</div>${STOP}</div>`;
}
// What the menu holds for as long as motors run and another part of the page is open: Land and Stop
// as they stand here, so that neither is anywhere else on another page.
export const keys = model => !model.state || !commands(model) ? "" : `<div class="acts-of"><div class="pairs alone">${land(model)}</div>${STOP}</div>`;

// ---- The middle: what the drone sees, or the track with the drone in it. The other one is small.

export const VIEWS = [["camera", "Camera"], ["track", "Track"]];
const ANGLES = [["Round", "Free"], ["Above", "Top"], ["Trackside", "Side"], ["Chase", "Follow"]];
const swaps = view => button("Large", ` data-view="${view}" title="Make it the large picture"`, {look: "small swaps", sign: "C"});
const holds = (view, room) => `<div data-own="${view}" data-room="${room}"></div>`;
const angles = model => tabs(ANGLES, model.from, "from", "From where the track is looked at");

// How the picture is, and what is found in it.
const aged = ({state: s, scene}) => scene.real === false ? "simulated, no picture" : real(s.video?.late_ms) ? `${Math.round(s.video.rate || 0)} a second, ${s.video.late_ms} ms old` : "";
const sees = ({state: s, scene}) => { const n = s.video?.things?.length; return s.video ? `<span class="sees">${scene.real === false ? "Would find" : "Sees"} ${n || "no"} joint${n === 1 ? "" : "s"}${n && s.motors ? `, ${s.video.used ?? 0} fit` : ""}</span>` : ""; };
const sure = ({state: s, scene}) => real(s.doubt_cm) ? `known to ±${fix(s.doubt_cm, 0)} cm` : scene.gates?.length ? `${scene.gates.length} gates` : "";

function large(model) {
  const {state: s, scene} = model, on = model.view === "track" ? "track" : "camera", hud = (name, colour, body) => `<div class="hud ${name} ${colour}">${body}</div>`;
  const gate = s.motors && real(s.next_gate) && s.gates && scene.choice?.plan !== "hover" ? hud("next", "lime", `${big(s.next_gate + 1)}<span><b>Next</b><b>gate</b></span>`) : "";
  const over = s.motors || on === "camera" ? hud("speed", "cyan", stat("Speed", fix(s.speed || 0), "m/s")) + hud("height", "orange", stat("Height", fix(s.height || 0, 2), "m")) : "";
  const power = real(s.volts) || real(s.link) ? hud(`power ${charged(s.volts, limits(model).volts || 3)}`, "", stat("Battery", fix(s.volts, 1), "V") + (real(s.charge) ? stat("Left", String(Math.round(100 * s.charge)), "%") : "") + stat("Radio", fix(s.link, 0), "%")) : "";
  return `<section class="p sight ${on === "camera" ? "stage" : ""} ${on}" aria-label="${on === "camera" ? "What the drone sees" : "The track"}">${holds(on, "large")}<div class="h"><h2 class="tag pink">${on === "camera" ? "Camera" : "Track"}</h2><span class="unit">${on === "camera" ? aged(model) : esc(sure(model))}</span><div class="right">${on === "camera" ? sees(model) : angles(model)}</div></div>${gate}${over}${power}${s.ended ? done(model, commands(model)) : ""}</section>`;
}
function little(model) {
  const on = model.view === "track" ? "camera" : "track", {scene} = model;
  return `<section class="p little">${head(on === "track" ? "Track" : "Camera", "pink", on === "track" ? esc(sure(model)) : scene.real === false ? "no picture" : real(model.state.video?.late_ms) ? `${model.state.video.late_ms} ms old` : "")}<div class="${on}">${holds(on, "small")}${swaps(on)}</div>${on === "track" ? angles(model) : ""}</section>`;
}

// ---- Before the station's program runs: how to start it, or where. One that was let go a moment ago
// still ends: until it has, none can be started, and the page says so.

function start({here, station, flights}) {
  const busy = station.starting || station.up, waits = busy || station.ending, needs = [["Radio module", "in a USB port"], ["Video receiver", "in a USB port"], ["my-drone.toml", "in the site's folder"]];
  const word = busy ? plate({word: "Starting", colour: "lilac", name: "The ground station", says: "This takes some seconds"}) : station.trouble ? plate({word: "Ended", colour: "red", name: "It did not stay on", says: "Why is written below"}) : plate({word: "No drone", colour: "lilac", name: "Nothing connected", says: here ? "Connecting starts no motors" : "The real one starts at its computer"});
  const flown = lastFlights(flights, 8);
  const left = (station.trouble ? panel("trouble", "What it said", "red", "", `<div class="in"><div class="code">${esc(station.trouble)}</div></div>`) : "")
    + (here ? panel("needs", "Needed", "orange", "", `<div class="in lines">${needs.map(([name, where]) => `<div class="choice"><b class="big">${name}</b><span>${where}</span></div>`).join("")}</div>`) : "")
    + (flown ? panel("lasts", "Last flights", "lilac", `<a href="/flights">all</a>`, `<div class="scroll">${flown}</div>`) : "");
  const go = (kind, look, name, says, key) => `<button class="starts ${look}" data-start="${kind}"${waits ? " disabled" : ""}><b class="big">${name}</b><kbd>${key}</kbd><span>${says}</span></button>`;
  return `<div class="page fly idle"><div class="side">${word}${left}</div><section class="p dark hangar" aria-label="The Air65"><div data-own="hangar"></div><div class="named"><b class="big">Air65</b><span>25 g, simulated or real</span></div>${waits ? `<div class="waits-for">${mark("busy")}<b>${busy ? "Starting the ground station" : "The ground station is ending"}</b></div>` : ""}<div class="ways">${here ? go("drone", "lime", "Connect the drone", "Radio and video, no motors", "Enter") : ""}${go("stand-in", "white", "Practise", "Simulated drone, no video", "P")}</div></section></div>`;
}

// ---- The whole of Fly.

export function fly(model) {
  if (!model.state) return start(model);
  const {state: s} = model, air = s.motors || s.trail && !s.ended, flew = air || s.ended, at = air ? "flying" : s.ended ? "over" : "ground";
  const left = flew ? laps(model) + sent(model) + flown(model) : plan(model);
  const low = flew ? thisLap(model) + passing(model) : attitude(model) + before(model);
  const right = little(model) + (flew ? attitude(model) + battery(model) + radio(model) + log(model, commands(model)) : (s.checks ? checks(model, commands(model)) : panel("checks", "Checks", "lilac", "", `<div class="in"><div class="check">${mark("busy")}<span>${esc(plain(s.why) || "Loading")}</span></div></div>`)) + stops(model, commands(model)) + (s.checks ? "" : log(model, commands(model))));
  return `<div class="page fly ${at}"><div class="side">${state(model)}<div class="scroll parts-of">${left}</div>${acts(model)}</div><div class="mid">${large(model)}<div class="low">${low}</div></div><div class="rail">${right}</div></div>`;
}

// ---- A station that says no more.

// A station whose motors run ends its flight by itself when the page that started it stops asking, so
// the page says soon that it hears nothing. On the ground nothing is at stake. There the page waits
// until the dashboard, which is looked at every two seconds, has had the time to say that the station
// has ended, also where it is slow to answer: one that was ended from another page, or by itself, is
// then gone, and no alarm was shown.
const GONE_MS = {here: 1500, away: 6000}, GROUND_MS = 3500;  // without an answer, until the page says so
const ENDED_MS = {here: 400, away: 1500};  // and until a station that no longer runs is taken for gone
export const FORGET_MS = 7000;  // the same for one whose motors ran when it was last heard
// What to make of a station that has not answered for `quiet` ms: `gone` is whether to say so, `forget`
// whether to take it for ended. `awake` is for how long of that the page was in sight: one that comes
// back into sight has not yet asked the dashboard anew.
export function silence(model, quiet, awake = quiet) {
  if (!model.state) return {gone: false, forget: false};
  const where = model.here ? "here" : "away", flies = !!model.state.motors;
  const forget = !model.station.up && quiet > (flies ? FORGET_MS : ENDED_MS[where]);
  return {gone: !forget && (flies ? quiet > GONE_MS[where] : awake > Math.max(GONE_MS[where], GROUND_MS)), forget};
}

// What the page takes a station for that it has let go a moment ago, whatever the dashboard still says
// of it: one that is ending, until nothing of it runs any more. None can be started until then.
export const leaves = station => ({up: false, starting: false, trouble: "", ending: Boolean(station?.up || station?.starting || station?.ending)});

// Said over the page while a drone is in the air and its keys go to another window, and once the
// station has gone silent during a flight.
export const DEAF = "Esc and L do not reach this page. Click here", SILENT = "No answer from the ground station. The flight ends by itself";
export const deaf = model => !!model.deaf && commands(model) && !!model.state?.motors;
