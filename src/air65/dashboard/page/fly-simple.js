// Fly for somebody who has never flown it: what to do next stands in one column, from choosing a
// flight to the take-off, and only what is still to do asks for anything. Stop is at its top in
// every state, and as the line over it is always as high, it never moves. All there is besides
// is in fly-screen.js, one press on Everything away. `model` is as described there, and besides
// holds `first`, the flight that was chosen before there was a station to tell it to.

import {answer, does} from "./answer.js";
import {BLU_TEXT, CROSS, GRN, INK, MAG, RED, RED_TEXT, TICK, YEL, esc, fix, real} from "./draw.js";
import {EMPTY_V, FULL_V, arrow, by, can, commands, delay, fly, gateMarks, limits, projection, seenFrom, things} from "./fly-screen.js";
import {HOVER_S, LAPS, PLANS, counted, landed, large, missing, stopped, toDo, told} from "./fly-says.js";

const W = 800, H = 600;  // of the drawing of the track, which its panel shows as large as it can
const panel = (cls, name, says, body) => `<div class="p ${cls}">${name && `<div class="h">${name}${says && `<span>${says}</span>`}</div>`}${body}</div>`;
const order = (what, off = false) => `data-order="${off ? "" : what}"`;

// ---- The left column.

// Stop is there in every state. With the motors off it is only an outline: there is nothing to stop.
const stop = on => does(`stop${on ? "" : " off"}`, "Stop motors", `data-order="stop"`, {key: "Esc", more: on ? "The drone drops" : ""});

function plans(chosen, laps, free) {
  return `<div class="plans" role="radiogroup" aria-label="What to fly">${Object.entries(PLANS).map(([id, plan]) => {
    const on = id === chosen, says = plan.says(on && laps || LAPS[id]);
    return `<button class="plan${on ? " on" : ""}" role="radio" aria-checked="${on}" data-plan="${id}"${free ? "" : " disabled"}><i></i><span><b>${plan.name}</b>${says && `<small>${says}</small>`}</span></button>`;
  }).join("")}</div>`;
}

const step = (n, look, name, says = "") => `<div class="titled-step"><i class="${look}">${look === "g" ? TICK : n}</i><b>${name}</b>${says && `<span>${says}</span>`}</div>`;
const SPIN = `<div class="spin"></div>`;

// From choosing to the take-off, from top to bottom.
function steps(model) {
  const {state: s, scene} = model, choice = {...scene.choice, ...model.wish}, all = s.checks || [], left = toDo(model), waits = missing(model).length - left.length;
  const ready = can(model, "start"), others = left.filter(row => row.name !== "Room"), room = left.some(row => row.name === "Room");
  const list = others.map(row => `<div class="todo"><i class="r">${CROSS}</i><div><b>${esc(row.name)}</b><span>${esc(row.fix || row.says)}</span></div></div>`).join("");
  const said = !all.length ? `<div class="todo">${SPIN}<div><span>${esc(s.why || "Loading the track and the pilot.")}</span></div></div>`
    : ready ? "" : list + (room ? does("g", "Nobody is near", order("room"), {key: "R"}) : "") + (waits && !left.length ? `<div class="todo">${SPIN}</div>` : "");
  return `<div class="p todos">${step(1, "g", "What to fly")}${plans(choice.plan, choice.laps, can(model, "choose"))}`
    + `${step(2, ready ? "g" : "ink", "Checks", all.length ? `${all.length - missing(model).length} of ${all.length}` : "")}${said}`
    + `${step(3, ready ? "ink" : "off", "Take off")}${does(ready ? "g start" : "n start", "Hold to start", order("start"), {key: "Space", off: !ready, fill: ready ? Math.round(100 * model.held) : 0})}</div>`;
}

function battery(model) {
  const s = model.state, least = limits(model).volts || 3, at = v => 100 * Math.max(0, Math.min(1, (v - EMPTY_V) / (FULL_V - EMPTY_V)));
  const low = real(s.volts) && s.volts < least + .15, fair = real(s.volts) && s.volts < least + .4;
  return panel("cell-of", "Battery", real(s.volts) ? `${fix(s.volts, 2)} V, ${low ? "land now" : fair ? "land soon" : "fine"}` : "not known", `<div class="bar"><i style="width:${real(s.volts) ? at(s.volts) : 0}%;background:${low ? RED_TEXT : fair ? YEL : INK}"></i></div>`);
}

const flying = model => `<div class="halt">${stop(true)}${does(can(model, "land") ? "b land" : "n land", "Land", order("land"), {key: "L", more: can(model, "land") ? "It comes down gently" : "", off: !can(model, "land")})}</div>`
  + `<div class="room"></div>${battery(model)}`;

// What there is to do once a flight is over.
function next(model) {
  const {state: s, scene} = model, last = s.last || {}, plan = PLANS[scene.choice?.plan] || PLANS.hover;
  if (!s.ended) return panel("after", "", "", does("g", "Get ready again", order("clear"), {key: "Enter"}));
  const why = !landed(model) && !stopped(model) && last.look_at ? `<p class="hint">${esc(last.look_at)}</p>` : "";
  return panel("after", "What next?", "", why + does("g", "Fly again", order("clear"), {key: "Enter"})
    + (last.name ? `<a class="does w" href="/flights#log=${encodeURIComponent(last.name)}"><span><b>Watch it again</b></span></a>` : "")
    + does("w", `Fly a ${PLANS[plan.next].name.toLowerCase()}`, `data-next="${plan.next}"`) + delay(s.delay, model.here));
}

// ---- The middle: what the drone sees, or the track from above.

function camera(model) {
  const {state: s, scene} = model, found = s.video?.things || [], [w, h] = scene.camera || [320, 240], practice = scene.real === false, blind = !s.picture;
  const row = (s.checks || []).find(check => check.name === "Video");
  const marks = found.map(([x, y]) => `<rect x="${(x - 3.5).toFixed(1)}" y="${(y - 3.5).toFixed(1)}" width="7" height="7" fill="none" stroke="${YEL}" stroke-width="1.2"/>`).join("");
  const why = practice ? "" : row?.fix || "";
  return `<div class="f-view f-video"><canvas id="picture" width="${w}" height="${h}"></canvas><svg viewBox="0 0 ${w} ${h}">${marks}</svg>${blind ? `<div class="f-blind"><b>${practice ? "A practice drone sends no pictures" : "No picture yet"}</b>${esc(why)}</div>` : ""}</div>`;
}

// The track alone, as large as it can be drawn: what is flown lies a little around it.
function close(scene) {
  const all = [...scene.line || [], ...(scene.pipes || []).flat(), ...scene.gates || [], ...(scene.start ? [scene.start] : [])], most = Math.max, least = Math.min;
  const side = i => { const some = all.map(p => p[i]); return [some.reduce((a, b) => least(a, b)) - .5, some.reduce((a, b) => most(a, b)) + .5]; };
  return all.length ? {...scene, view: [...side(0), ...side(1)]} : scene;
}
const named = (x, y, says, colour = INK) => `<text x="${x}" y="${y}" fill="${colour}" class="said">${says}</text>`;

function fromAbove(model) {
  const {state: s, scene} = model, pr = projection(close(scene), W, H, 34), own = s.own_map, gates = own ? own.gates : scene.gates || [], plan = scene.choice?.plan, trail = s.trail || [];
  const faint = s.motors || s.ended ? .35 : plan === "hover" ? .22 : .9;
  let o = `<svg viewBox="0 0 ${W} ${H}">`;
  if (scene.line) o += `<path d="${seenFrom(scene.line, pr.at)}Z" fill="none" stroke="${BLU_TEXT}" stroke-width="5" stroke-opacity="${faint}"/>`;
  for (const pipe of scene.pipes || []) o += `<path d="${seenFrom(pipe, pr.at)}" stroke="${INK}" stroke-width="8"/>`;
  for (const joint of scene.joints || []) { const [x, y] = pr.at(joint[0], joint[1]); o += `<circle cx="${x}" cy="${y}" r="10" fill="${MAG}"/>`; }
  if (!scene.pipes) o += gateMarks(scene, gates, pr, own?.sure);
  if (trail.length) o += `<path d="${seenFrom(trail, pr.at)}" fill="none" stroke="${YEL}" stroke-width="5"/>`;
  const gate = s.motors && plan !== "hover" && real(s.next_gate) ? gates[s.next_gate] : null;
  if (gate) {
    const [x, y] = pr.at(gate[0], gate[1]), says = `Gate ${s.next_gate + 1}`, wide = 11 * says.length + 16;
    o += `<rect x="${x - wide / 2}" y="${y - 50}" width="${wide}" height="30" fill="${YEL}"/><text x="${x}" y="${y - 28}" text-anchor="middle" class="said dark">${says}</text>`;
  }
  if (scene.start) {
    const [x, y] = pr.at(scene.start[0], scene.start[1]), ahead = pr.at(scene.start[0] + Math.cos(scene.start[2] * Math.PI / 180), scene.start[1] + Math.sin(scene.start[2] * Math.PI / 180));
    // As it is painted on the floor of Flights: a yellow X, turned as the drone stands on it.
    o += `<path transform="translate(${x} ${y}) rotate(${Math.atan2(ahead[0] - x, y - ahead[1]) * 180 / Math.PI})" d="M-20 -20L20 20M20 -20L-20 20" stroke="${YEL}" stroke-width="10" stroke-opacity="${s.motors ? .6 : 1}"/>${s.motors || s.ended ? "" : named(x + 40, y + 7, "Start spot")}`;
  }
  if (s.ended && s.place) {
    const [x, y] = pr.at(s.place[0], s.place[1]), good = landed(model);
    o += `<circle cx="${x}" cy="${y}" r="13" fill="${good ? GRN : RED}" stroke="${INK}" stroke-width="4"/>${named(x + 40, y + 7, good ? "It landed here" : "It stopped here")}`;
  } else if (s.motors && s.place) o += arrow(pr, [s.place[0], s.place[1], s.heading || 0], INK, 1.5);
  return `<div class="f-view overhead">${o}</svg></div>`;
}

const SEEN = [["camera", "Camera", camera], ["track", "Track from above", fromAbove]];
// What the large picture shows until somebody chooses: a practice drone sends none.
export const usual = model => model.view || (model.scene.real === false ? "track" : "camera");

function stage(model) {
  const on = usual(model), shows = SEEN.find(([id]) => id === on)[2];
  const tabs = SEEN.map(([id, name]) => `<button class="${id === on ? "on" : ""}" data-view="${id}" aria-pressed="${id === on}">${name}</button>`).join("");
  return `<div class="looks-at"><div class="tabbed"><div class="seg" role="group" aria-label="What the large picture shows">${tabs}</div></div>${shows(model)}${model.state.ended ? facts(model) : ""}</div>`;
}

function facts(model) {
  const {state: s, scene} = model, laps = s.laps || [], one = (name, value) => `<div class="p"><span>${name}</span><b>${value}</b></div>`;
  const flown = scene.choice?.plan === "hover" ? "" : one("Laps with a time", `${laps.length} of ${scene.choice?.laps ?? "–"}`) + one("Best lap", laps.length ? `${Math.min(...laps).toFixed(2)} s` : "–");
  return `<div class="facts">${one("In the air", `${fix(s.last?.seconds)} s`)}${flown}${one("Battery left", real(s.charge) ? `${fix(100 * s.charge, 0)} %` : "–")}</div>`;
}

// ---- The right column, while it flies.

function progress(model) {
  const {state: s, scene} = model, plan = scene.choice?.plan;
  const row = (n, says, value, look) => `<div class="lap ${look}"><b>${n}</b><span>${says}</span><b>${value}</b></div>`;
  if (plan === "hover") {
    const at = {"taking off": 0, "looking round": 1, "hovering": 1, "flying back": 2, "landing": 2}[s.state] ?? 0;
    return panel("lap-times", "This flight", "", ["Goes up", `Holds still for ${HOVER_S} s`, "Lands"].map((says, i) => row(i + 1, says, "", i < at ? "was" : i === at ? "flies" : "")).join(""));
  }
  const laps = s.laps || [], want = Math.max(scene.choice?.laps || 1, laps.length), now = laps.length, back = s.state === "flying back" || s.state === "landing", from = Math.max(0, Math.min(now - 1, want - 4));
  const rows = Array.from({length: Math.min(want, from + 4) - from}, (_, k) => {
    const i = from + k, mine = i === now && !back;
    return real(laps[i]) ? row(i + 1, "", laps[i].toFixed(2), "was") : row(i + 1, back ? "Lands" : "", mine ? fix(s.this_lap, 2) : "", mine ? "flies" : "");
  }).join("");
  return panel("lap-times", "Laps", want > 4 ? `${want} in all` : "seconds", rows);
}

function gates(model) {
  const s = model.state, n = s.gates || (model.scene.gates || []).length, now = s.splits || [];
  if (!n || model.scene.choice?.plan === "hover") return "";
  const is = i => i === s.next_gate ? "y" : s.passed && (i === 0 || i <= now.length) ? "g" : "n", done = Array.from({length: n}, (_, i) => is(i)).filter(look => look === "g").length;
  return panel("lap-gates", "Gates of this lap", `${done} of ${n}`, `<div class="gates">${Array.from({length: n}, (_, i) => `<b class="${is(i)}">${i + 1}</b>`).join("")}</div>`);
}

// ---- What stands beside the answer in the air: the link that isn't fine, if there is one.
function links(model) {
  const s = model.state, video = s.video || {}, least = limits(model).volts || 3;
  const rows = [["Radio", s.link, `${fix(s.link, 0)} %`, by(s.link, 70, 40)], ["Video", video.rate, `${video.rate} a second`, by(video.rate, 41, 21)], ["Position", s.doubt_cm, `± ${fix(s.doubt_cm, 0)} cm`, by(-s.doubt_cm, -15, -30)], ["Battery", s.volts, `${fix(s.volts, 2)} V`, by(s.volts, least + .4, least + .15)]];
  const bad = rows.filter(([, value, , look]) => real(value) && look === "r");
  return bad.length ? `<div class="links">${bad.map(([name, , says]) => `${name}: ${says}`).join("<br/>")}</div>` : "";
}

// ---- Before the station's program runs: practice first, and what the real drone needs.
const NEEDS = [["Radio module", "In a USB socket"], ["Video receiver", "In another USB socket"], ["Setup file", "my-drone.toml"], ["Drone", "On its start spot, battery in"]];
function nothing(model) {
  const {here, station} = model;
  if (station.starting || station.up) return `<div class="before"><div class="p starts">${SPIN}</div></div>`;
  const trouble = station.trouble ? `<div class="f-trouble"><div class="code">${esc(station.trouble)}</div></div>` : "";
  const practise = `<div class="p practise"><img src="/page/track.svg" alt="A track of pipes from above, and the way through it"/><div class="in"><div class="h">Practise with a simulated drone</div>${plans(model.first || "hover", 0, true)}${does("g", "Start practising", `data-start="stand-in"`)}</div></div>`;
  const drone = here
    ? NEEDS.map(([name, says]) => `<div class="todo"><i class="off"></i><div><b>${name}</b><span>${says}</span></div></div>`).join("") + `<div class="room"></div>${does("w", "Connect the real drone", `data-start="drone"`)}`
    : `<p class="note">Only on the computer that the radio module is plugged into.</p>`;
  return `<div class="before">${trouble}${practise}<div class="p connect"><div class="h">Fly the real drone</div>${drone}</div></div>`;
}

const watching = `<div class="p"><p class="note">You are watching. The real drone obeys only the computer that flies it.</p></div>`;

// The part of the page under the line at the top, for somebody new.
function simply(model) {
  const s = model.state, mine = commands(model);
  const left = !mine ? watching : s.motors || model.gone ? flying(model) : `<div class="halt">${stop(false)}</div>` + (s.ended || s.state === "motors stopped" ? next(model) : steps(model));
  if (!s.motors) return `<div class="ground deck"><div class="steer">${left}</div>${stage(model)}</div>`;
  return `<div class="flight deck up"><div class="steer">${left}</div>${stage(model)}<div class="beside">${progress(model)}${gates(model)}</div></div>`;
}

// The whole of Fly.
export function whole(model) {
  const {state: s, simple} = model, up = !!s?.motors;
  if (s && !simple) return fly(model);
  return answer({...told(model), simple, help: !up, beside: up ? links(model) : ""}) + (s ? simply(model) : nothing(model));
}
