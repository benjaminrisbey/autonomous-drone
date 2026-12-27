// Fly, as text: the drone that is flown, or that is made ready for it, from what the ground
// station answered. `model` holds:
//   here      whether the page is open on the computer that flies, where alone a real drone obeys
//   station   what the dashboard knows of the station's program: up, starting, trouble
//   state     the station's answer to /state, or null
//   scene     its answer to /scene: the track, the choices, the drone
//   gone      true once its answers stay away
//   held      how far the button or the key for a start was held, from 0 to 1
//   wish      what was just chosen for the next flight, until the station has it
//   tracks    what the dashboard knows of each track, by its name, once it was asked
//   sift      which of them are shown, as in tracks.js
//   flights   the newest flights in Flights, or null until they were asked for
//   filed     which of those is the flight that has just ended, once it is there
//   view      what the large picture shows: "camera", or "track" from above
//   sizes     the room that the large and the small picture have, by those names
//   deaf      true while the keyboard is another window's, so that Esc doesn't reach this page
//   says      a word to whoever pressed something that can't be done now
// Nothing here needs a browser, so a test can draw every state.

import {dials, gates as marked, tilted} from "./dials.js";
import {head} from "./dialogs.js";
import {drawing} from "./drawings.js";
import {ACCENT, FAINT, GRN, INK, LINE, RED, YEL, esc, fix, kv, real} from "./draw.js";
import {by, when} from "./flight-list.js";
import {icon, mark} from "./icons.js";
import {gist} from "./parts.js";
import {sieve, tiles} from "./tracks.js";

// The colour of each state of a flight.
const LOOKS = {
  "getting ready": "q", "not ready": "warn", "ready": "good", "taking off": "warn", "hovering": "warn", "looking round": "hot",
  "slow lap": "warn", "racing": "warn", "flying back": "hot", "landing": "warn", "landed": "good", "motors stopped": "bad", "link lost": "bad", "not started": "bad"};
// What stops the motors, with its unit, and what is behind the short name.
const LIMITS = {
  video_s: ["No picture for", "s"],
  unsure_s: ["Lost, racing", "s"],
  unsure_slowly_s: ["Lost, slow", "s"],
  stuck_s: ["Stuck for", "s"],
  behind_m: ["Behind by, slow", "m", "This far from where it steers"],
  behind_s: ["Behind for, slow", "s"],
  fit: ["Joints that fit", "", "The share of the joints it sees that have to agree with its map"],
  silent_s: ["Drone silent for", "s"],
  slow_s: ["Computer late by", "s"],
  outside_m: ["Outside the room by", "m"],
  tilt_deg: ["Tilt disagrees by", "\u00b0", "Between the drone and the pilot, as after a crash"],
  volts: ["Battery under", "V"],
  volts_s: ["Battery under it for", "s"],
  flight_s: ["In the air for", "s"]};
const PLANS = [["hover", "Hover"], ["slow", "Slow lap"], ["race", "Race"]];
const EMPTY_V = 2.8, FULL_V = 4.35;  // the ends of the battery's bar
const ROOM = [-5, 5, -3.5, 3.5];  // drawn until a track is known
const LARGE = {w: 624, h: 468}, SMALL = {w: 260, h: 212};  // a picture's room until the browser has told it
const MOST_LAPS = 50, MOST_SAID = 14;  // more gates than that have no room for their times

// Whether this page may do anything: on the computer that flies always, elsewhere to practise.
export const commands = model => model.here || model.scene.real === false;
export const can = (model, what) => commands(model) && !model.gone && (model.state?.can || []).includes(what);
// What flies next is chosen on the ground, and also while a flight that is over is still shown.
export const free = model => can(model, "choose") || can(model, "clear");
const limits = model => model.scene.choice?.limits || {};
const large = words => words ? words[0].toUpperCase() + words.slice(1) : "";
const rows = some => kv(some.filter(Boolean).map(([name, value]) => ({name, value})));
const button = (what, look, says, key, works = true) => `<button class="btn big ${look}" data-order="${what}"${works ? "" : " disabled"}>${says}<kbd>${key}</kbd></button>`;
const human = records => Object.entries(records || {}).filter(([name]) => /human/i.test(name)).map(([, s]) => +s).sort((a, b) => a - b)[0];
const cells = some => `<div class="cells">${some.filter(Boolean).map(([name, value, unit = "", look = ""]) => `<div><span class="q s">${name}</span><div class="n2 ${look}">${value}${unit && value !== "\u2013" ? `<small> ${unit}</small>` : ""}</div></div>`).join("")}</div>`;
const spot = look => `<i class="dot" style="background:${{g: GRN, y: YEL, r: RED}[look] || FAINT}"></i>`;

// The line over all: the state, how the drone and its links are, and the way to the settings. A narrow
// window has no other place for what the drone does now.
function top(model) {
  const {state: s, gone} = model, name = gone ? "no answer" : s.state || "getting ready", look = gone ? "bad" : LOOKS[name] || "q", air = s.motors;
  const motors = gone ? "Motors unknown" : air ? "Motors on" : "Motors off";
  const title = air && !gone ? `<span class="wide">In the air</span><span class="slim">${esc(large(name))}</span>` : esc(large(name));
  return `<div class="hh f-top"><h1 class="n3 ${look}">${title}</h1><span class="${air || gone ? look : "q"} s f-motors">${motors}</span>${air && !gone ? `<span class="slim cut">${esc(gist(s.why))}</span><b class="slim n3 warn f-time">${fix(real(s.this_lap) ? s.this_lap : s.t, 2)} s</b>` : ""}`
    + `<div class="f-chips">${chips(model)}</div>${commands(model) && !air ? `<button class="btn" data-open="settings" aria-haspopup="dialog">${icon("gear", "small")}<span>Settings</span></button>` : ""}</div>`;
}

function chips(model) {
  const {state: s, scene} = model, video = s.video || {}, least = limits(model).volts || 3, none = ["\u2013", ""];
  const rate = (value, good, fair) => value >= good ? "g" : value >= fair ? "y" : "r";
  const told = [
    ["Radio", ...(real(s.link) ? [`${fix(s.link, 0)} %`, rate(s.link, 70, 40)] : none)],
    ["Video", ...(scene.real === false ? ["None", ""] : real(video.rate) ? [`${video.rate}/s`, rate(video.rate, 41, 21)] : none)],
    ["Joints", ...(video.things ? [`${video.things.length}`, rate(video.things.length, 3, 1)] : none)],
    ["Position", ...(real(s.doubt_cm) ? [`\u00b1${fix(s.doubt_cm, 0)} cm`, rate(-s.doubt_cm, -15, -30)] : none)],
    ["Battery", ...(real(s.volts) ? [`${fix(s.volts, 2)} V`, rate(s.volts, least + 0.4, least + 0.15)] : none)],
    s.motors ? ["Recording", clock(s.t || 0), "r"] : ["Log", ...(s.ended ? ["Saved", "g"] : s.state === "ready" ? ["Ready", "g"] : none)]];
  return told.map(([name, value, look]) => `<span>${spot(model.gone ? "" : look)}<span class="q">${name}</span><b>${esc(value)}</b></span>`).join("");
}
const clock = s => `${Math.floor(s / 60)}:${String(Math.floor(s % 60)).padStart(2, "0")}`;

// What flies next, to choose from or, on a page that only watches, to read.
const next = ({scene, wish}) => ({...scene.choice, ...wish});
const titled = ({scene, tracks = {}}, id) => tracks[id]?.short || (id === scene.choice?.track ? scene.title : tracks[id]?.title || id);
function plan(model) {
  const {scene, tracks = {}} = model, on = next(model), title = titled(model, on.track), known = tracks[on.track], open = free(model), racing = on.plan === "race";
  const best = human(known?.records || (on.track === scene.choice?.track ? scene.records : null)), gates = known?.gates || (on.track === scene.choice?.track ? scene.gates?.length : 0);
  const says = [gates && `${gates} gates`, best && `human ${fix(best, 2)} s`].filter(Boolean).join(", ");
  const usual = racing && scene.choice?.plan === "race" && !scene.choice.policy && on.track === scene.choice.track && scene.pilot;
  const pilot = !on.plan ? "\u2013" : racing ? on.policy || (usual ? `Usual, ${usual}` : "Usual") : "Careful";
  const track = `${known ? drawing(known.title) : icon("fly")}<span class="grow"><b class="cut">${esc(title || "\u2013")}</b><span class="q s cut">${says || "&nbsp;"}</span></span>`;
  if (!commands(model)) return `<section class="p f-plan"><h2>Flight</h2><div class="f-track">${track}</div>${rows([["Plan", PLANS.find(([id]) => id === on.plan)?.[1] || "\u2013"], on.plan !== "hover" && on.laps && ["Laps", on.laps], ["Pilot", pilot]])}</section>`;
  const shut = open ? "" : " disabled";
  const seg = PLANS.map(([id, name]) => `<button data-plan="${id}" class="${id === on.plan ? "on" : ""}" aria-pressed="${id === on.plan}"${shut}>${name}</button>`).join("");
  const step = (more, says, name) => `<button data-laps="${more}" aria-label="${name}"${open && on.laps + more >= 1 && on.laps + more <= MOST_LAPS ? "" : " disabled"}>${says}</button>`;
  const many = on.plan && on.plan !== "hover" ? `<div class="between"><label class="q" for="laps">Laps</label><div class="seg f-laps-of">${step(-1, "\u2212", "One lap fewer")}<input id="laps" data-pick="laps" type="number" inputmode="numeric" min="1" max="${MOST_LAPS}" value="${on.laps}"${shut}>${step(1, "+", "One lap more")}</div></div>` : "";
  const choose = racing && on.track === scene.choice?.track ? `<select id="policy" data-pick="policy" aria-label="Pilot"${shut}><option value="">${esc(usual ? `Usual, ${usual}` : "Usual")}</option>${(scene.policies || []).map(name => `<option${name === on.policy ? " selected" : ""}>${esc(name)}</option>`).join("")}</select>` : `<span>${esc(pilot)}</span>`;
  return `<section class="p f-plan"><h2>Next flight</h2><button class="f-track" data-open="tracks" aria-haspopup="dialog"${shut}>${track}${icon("down", "small")}</button><div class="seg" role="group" aria-label="What it is to fly">${seg}</div>${many}<div class="between"><span class="q">Pilot</span>${choose}</div></section>`;
}

// The tracks to choose from. Until the dashboard has told of them, or where it can't, they have only
// their names.
export function tracks(model) {
  const {scene, tracks: known = {}, sift} = model, chosen = next(model).track, there = (scene.tracks || []).map(id => ({title: id, ...known[id], id})), it = there.find(t => t.id === chosen), best = human(it?.records);
  return `${head("Track")}<div class="body"><div class="sieve">${sieve(there, sift)}</div><div class="tracks">${tiles(there, sift, {id: t => t.id, on: t => t.id === chosen})}</div></div>`
    + (it?.gates ? `<div class="ends between"><b>${esc(it.title)}</b><span class="q">${it.gates} gates${best ? `, human ${fix(best, 2)} s` : ""}</span></div>` : "");
}

// Stop, Land and Start. They stand at the foot, as high in every state, so that none ever moves.
function acts(model) {
  if (!commands(model)) return `<div class="f-acts f-watch">${icon("eye")}<div><b>You are watching</b><span class="q s">Stop and Land are on the flying computer</span></div></div>`;
  const over = can(model, "clear"), start = can(model, "start"), {motors} = model.state;
  const go = over ? button("clear", "main", "Next", "Enter")
    : `<button class="btn big go" data-order="start"${start ? "" : " disabled"}><i style="width:${start ? Math.round(100 * model.held) : 0}%"></i><span>${start && model.held ? "Hold" : "Start"}</span><kbd>Space</kbd></button>`;
  return `<div class="f-acts">${stop}${button("land", "", "Land", "L", can(model, "land"))}${motors ? "" : go}</div>`;
}
const stop = button("stop", "stop", "Stop motors", "Esc");

// In the air: what it does now, its battery, its tilt and its sticks.
const now = ({state: s, gone}) => `<section class="p f-now" aria-live="polite"><div class="n1 ${gone ? "bad" : LOOKS[s.state] || ""}">${esc(gone ? "No answer" : large(s.state))}</div><div class="f-why">${esc(gone ? "If a flight was on, it ends by itself" : gist(s.why))}</div></section>`;

function power(model) {
  const s = model.state, least = limits(model).volts || 3, at = v => 100 * Math.max(0, Math.min(1, (v - EMPTY_V) / (FULL_V - EMPTY_V)));
  const look = !real(s.volts) ? "n" : s.volts < least + 0.15 ? "r" : s.volts < least + 0.4 ? "y" : "g";
  return `<section class="p f-power"><div class="h"><h2>Battery</h2><span><b>${fix(s.volts, 2)} V</b>${real(s.charge) ? `<span class="q"> ${fix(100 * s.charge, 0)} % left</span>` : ""}</span></div><div class="f-cell"><div class="bar ${look}"><i style="width:${real(s.volts) ? at(s.volts).toFixed(1) : 0}%"></i></div><s style="left:${at(least).toFixed(1)}%"></s></div><div class="q s">Stops at ${fix(least, 2)} V</div></section>`;
}

const attitude = ({state: s}) => `<section class="p f-tilt"><div class="h"><h2>Tilt and sticks</h2><span class="s">${tilted({roll: s.roll || 0, pitch: s.pitch || 0})}</span></div><div class="f-dials">${dials({roll: s.roll || 0, pitch: s.pitch || 0}, s.sticks || [0, 0, 0, 0])}</div>${cells([["Speed", fix(s.speed), "m/s"], ["Height", fix(s.height, 2), "m"]])}</section>`;

// What the drone sees. In practice there is no picture, only where it finds the joints.
const SEEN_PX = 14;  // of the square round a joint, on a picture that is 320 wide
function video({state: s, scene}, size) {
  const found = s.video?.things || [], [w, h] = scene.camera || [320, 240], half = SEEN_PX / 640 * w * (size === "small" ? 1.6 : 1), practice = scene.real === false, row = (s.checks || []).find(check => check.name === "Video");
  const squares = found.map(([x, y]) => `<rect x="${(x - half).toFixed(1)}" y="${(y - half).toFixed(1)}" width="${(2 * half).toFixed(1)}" height="${(2 * half).toFixed(1)}" rx="1.5"/>`).join("");
  return `<div class="f-video"><canvas id="picture" width="${w}" height="${h}"></canvas><svg viewBox="0 0 ${w} ${h}" fill="none" stroke="${YEL}" stroke-width="${(w / 220).toFixed(2)}">${squares}</svg>${s.picture ? "" : `<div class="f-blind">${practice ? "" : icon("eye")}<b>${practice ? "No video in practice" : "No video yet"}</b>${practice || size === "small" ? "" : `<span>${esc(row?.fix || "Waiting for the video receiver")}</span>`}</div>`}</div>`;
}

// The track from above. A room that is longer to the north than to the east is drawn lying down.
function projection(scene, {w, h}, pad) {
  const [n0, n1, e0, e1] = scene.view || ROOM, turned = n1 - n0 > e1 - e0;
  const across = turned ? n1 - n0 : e1 - e0, down = turned ? e1 - e0 : n1 - n0;
  const k = Math.max(1, Math.min((w - 2 * pad) / across, (h - 2 * pad) / down)), nm = (n0 + n1) / 2, em = (e0 + e1) / 2;
  return {k, at: (n, e) => turned ? [w / 2 + (n - nm) * k, h / 2 + (e - em) * k] : [w / 2 + (e - em) * k, h / 2 - (n - nm) * k]};
}
const line = points => points.length < 2 ? "" : "M" + points.map(p => p.map(v => v.toFixed(1)).join(" ")).join("L");
const seenFrom = (points, at) => line(points.map(p => at(p[0], p[1])));

// The gates' numbers, outside of the track. Gates of a circuit can share an opening.
function numbers(gates, pr, next) {
  const places = new Map();
  gates.forEach((gate, i) => {
    const key = `${gate[0].toFixed(1)} ${gate[1].toFixed(1)}`;
    places.set(key, {at: pr.at(gate[0], gate[1]), names: [...places.get(key)?.names || [], i + 1]});
  });
  const all = [...places.values()], mean = i => all.reduce((sum, p) => sum + p.at[i], 0) / all.length, mx = mean(0), my = mean(1);
  return all.map(({at: [gx, gy], names}) => {
    const text = names.join(", "), w = 7 * text.length + 12, away = Math.hypot(gx - mx, gy - my) || 1, on = names.includes(next);
    const x = gx + (gx - mx) / away * (w / 2 + 12), y = gy + (gy - my) / away * 22;
    return `${on ? `<rect x="${(x - w / 2).toFixed(1)}" y="${(y - 10).toFixed(1)}" width="${w}" height="20" rx="5" fill="${YEL}"/>` : ""}<text x="${x.toFixed(1)}" y="${(y + 4.5).toFixed(1)}" text-anchor="middle" fill="${on ? "var(--dark)" : INK}">${text}</text>`;
  }).join("");
}

function map({state: s, scene, sizes = {}}, size) {
  const small = size === "small", room = sizes[size] || (small ? SMALL : LARGE), {w, h} = room, pr = projection(scene, room, small ? 14 : 30), thick = small ? .7 : 1;
  const [cx, cy] = [w / 2, h / 2];
  let grid = "";
  for (let x = cx % pr.k; x < w; x += pr.k) grid += `M${x.toFixed(1)} 0V${h}`;
  for (let y = cy % pr.k; y < h; y += pr.k) grid += `M0 ${y.toFixed(1)}H${w}`;
  let o = `<svg viewBox="0 0 ${w} ${h}" fill="none" stroke-linecap="round" stroke-linejoin="round" role="img" aria-label="The track from above"><path d="${grid}" stroke="${LINE}"/>`;
  if (scene.line) o += `<path d="${seenFrom(scene.line, pr.at)}Z" stroke="${ACCENT}" stroke-opacity=".45" stroke-width="${2 * thick}"/>`;
  o += `<path d="${(scene.pipes || []).map(pipe => seenFrom(pipe, pr.at)).join("")}" stroke="var(--pipe)" stroke-width="${5 * thick}"/>`;
  for (const joint of scene.joints || []) { const [x, y] = pr.at(joint[0], joint[1]); o += `<circle cx="${x.toFixed(1)}" cy="${y.toFixed(1)}" r="${5 * thick}" fill="var(--joint)"/>`; }
  o += `<path d="${seenFrom(s.trail || [], pr.at)}" stroke="${YEL}" stroke-width="${3 * thick}"/>`;
  if (!small && scene.gates?.length) o += numbers(scene.gates, pr, s.motors && real(s.next_gate) ? s.next_gate + 1 : 0);
  if (s.place) {
    const [north, east] = s.place, turn = (s.heading || 0) * Math.PI / 180, [x, y] = pr.at(north, east), to = pr.at(north + Math.cos(turn), east + Math.sin(turn));
    o += `<g transform="translate(${x.toFixed(1)} ${y.toFixed(1)}) rotate(${(Math.atan2(to[0] - x, y - to[1]) * 180 / Math.PI).toFixed(1)}) scale(${thick})"><circle r="17" fill="${YEL}" fill-opacity=".3"/><path d="M0 -13L10 10L0 5L-10 10Z" fill="${LOOKS[s.state] === "bad" ? RED : "var(--white)"}"/></g>`;
  }
  return `<div class="f-map">${o}</svg></div>`;
}

// What the large picture can show, each on the key of its place. The other one is small, further down.
export const VIEWS = [["camera", "Camera", video], ["track", "Track", map]];
const looked = model => Math.max(0, VIEWS.findIndex(([id]) => id === model.view));
function stage(model) {
  const {state: s, scene} = model, on = looked(model), late = s.video?.late_ms;
  const tabs = VIEWS.map(([id, name], i) => `<button class="${i === on ? "on" : ""}" data-view="${id}" aria-pressed="${i === on}">${name}</button>`).join("");
  const says = on ? "Its own estimate" : scene.real !== false && real(late) ? `${late} ms old` : "";
  return `<section class="f-stage"><div class="hh f-views"><div class="tabs grow" role="group" aria-label="What the picture shows">${tabs}</div><span class="q s">${says}</span></div><div class="f-view" data-room="large">${VIEWS[on][2](model, "large")}</div>${passing(model)}</section>`;
}

function passing(model) {
  const s = model.state, n = s.gates || model.scene.gates?.length || 0;
  if (!n) return "";
  const lap = s.splits || [], before = s.last_splits || [], times = lap.length ? lap : before;
  return `<div class="gates">${marked(Array.from({length: n}, (_, i) => {
    const coming = s.motors && i === s.next_gate, flown = s.passed && (i === 0 || i <= (s.motors ? lap : times).length), t = lap[i - 1] ?? before[i - 1];
    return [coming ? "y" : flown ? "g" : "n", n > MOST_SAID ? "" : coming ? "next" : i === 0 && flown ? "start" : i ? fix(t, 2) : "\u2013"];
  }))}</div>`;
}

function low(model) {
  const {state: s} = model, [, , shows] = VIEWS[1 - looked(model)], found = s.video?.things?.length;
  return `<section class="f-low"><div class="f-small" data-room="small">${shows(model, "small")}</div><div class="p"><h2>Joint finder</h2>${rows([["Found", found ?? "\u2013"], ["Match the map", s.video?.used ?? "\u2013"], ["Position", real(s.doubt_cm) ? `\u00b1${fix(s.doubt_cm, 0)} cm` : "\u2013"], ["Flies towards", real(s.next_gate) ? `Gate ${s.next_gate + 1}` : "\u2013"]])}</div></section>`;
}

// The right column before a flight. What is missing stands first.
function checks(model) {
  const {state: s, scene} = model, all = s.checks || [], left = all.filter(row => !row.ok), last = left.every(row => row.name === "Room");
  const room = commands(model) && left.some(row => row.name === "Room") ? `<button class="btn${last ? " main" : ""}" data-order="room"${last ? "" : " disabled"}>Room is clear<kbd>R</kbd></button>` : "";
  const row = c => `<div class="f-check">${mark(c.ok ? "ok" : c.waits ? "busy" : "no")}<div><b>${esc(c.name)}</b><span class="s ${c.ok || c.waits ? "q" : "bad"}">${esc(c.ok || c.waits || !c.fix ? c.says : c.fix)}</span></div></div>${c.name === "Room" && !c.ok ? room : ""}`;
  const about = scene.setup || {}, wrong = s.settings || [];
  return `<section class="p f-checks"><div class="h"><h2>Before take-off</h2><b class="${left.length ? "warn" : "good"}">${left.length ? `${left.length} to do` : "All there"}</b></div>${[...left, ...all.filter(c => c.ok)].map(row).join("")}</section>`
    + (wrong.length ? `<section class="p"><h2>Drone settings to change</h2>${wrong.map(says => finding("no", esc(says))).join("")}</section>` : "")
    + `<section class="p f-drone"><h2>Drone</h2>${rows([scene.real === false ? ["Simulated", `number ${scene.choice?.number ?? "\u2013"}`] : ["Setup file", about.file?.split(/[\\/]/).at(-1) || "\u2013"], about.file && ["Obeys after", real(about.loop_ms) ? `${about.loop_ms} ms` : "fly a hover first"], ["Flight", s.flight ? String(s.flight).padStart(4, "0") : "\u2013"]])}</section>`;
}
const waiting = ({state: s}) => `<section class="p f-checks">${finding((s.can || []).includes("clear") ? "no" : "busy", esc(s.why || "Loading"))}</section>`;

// And during one: its laps, and how its links and the computer do.
function lapped({state: s, scene}) {
  const done = s.laps || [], {plan: kind, laps: want = 0} = scene.choice || {}, best = done.length ? Math.min(...done) : null, health = s.health || {};
  const told = kind === "hover" ? "" : `<section class="f-times">${cells([["This lap", real(s.this_lap) ? fix(s.this_lap, 2) : "\u2013", "s", "warn"], ["Last lap", fix(done.at(-1), 2), "s"], ["Best lap", fix(best, 2), "s"], ["Best three", fix(s.best_three, 2), "s"]])}</section>`;
  return `${told}<section class="p f-numbers">${want > 1 && kind !== "hover" ? bars(done, want) : ""}${rows([kind !== "hover" && ["Laps", `${done.length} of ${want}`], real(human(scene.records)) && kind !== "hover" && ["Best human, three", `${fix(human(scene.records), 2)} s`], ["Used", real(s.used_mah) ? `${s.used_mah} mAh` : "\u2013"], ["Tilt, by the drone", real(s.said_tilt) ? `${fix(s.said_tilt, 0)}\u00b0` : "\u2013"], real(health.worst_ms) && ["Sticks late", `${fix(health.loop_ms, 0)} ms, ${fix(health.worst_ms, 0)} at worst`], real(health.dropped) && ["Pictures dropped", health.dropped], health.too_late && ["Pictures too late", health.too_late]])}</section>`;
}

// A bar for each lap, higher the longer it took.
function bars(done, want) {
  const shown = Math.max(want, done.length), best = Math.min(...done), most = Math.max(...done, .1), least = Math.min(...done, most) * .8;
  return `<div class="f-bars">${Array.from({length: shown}, (_, i) => {
    const t = done[i], high = real(t) ? 14 + 86 * (t - least) / (most - least || 1) : 4;
    return `<div><span class="${t === best ? "good" : "q"}">${real(t) && shown <= 6 ? t.toFixed(2) : ""}</span><i style="height:${high.toFixed(0)}%;background:${!real(t) ? LINE : t === best ? GRN : ACCENT}"></i><span class="q">${shown <= 16 || (i + 1) % 5 === 0 ? i + 1 : ""}</span></div>`;
  }).join("")}</div>`;
}

// After one: how it went, over the picture, and what to look at, beside it.
const plain = says => (says || "").replace(/\.$/, "");
function done(model) {
  const {state: s, scene, filed} = model, last = s.last || {}, flown = s.laps || [], good = s.state === "landed", {plan: kind} = scene.choice || {};
  const all = (scene.choice?.laps || 0) * (s.gates || 0), passed = Math.min(s.passed || 0, all), slow = kind === "slow" ? "slow " : "", want = scene.choice?.laps;
  const what = kind === "hover" ? "Hover, landed" : passed < all ? `Landed after ${passed} of ${all} gates` : `${want} ${slow}lap${want === 1 ? "" : "s"}, landed`;
  const score = filed?.most ? `<b class="n2 ${filed.passed ? "good" : "bad"}" title="Its score in Flights, of ${filed.most}">${filed.points}</b>` : "";
  return `<section class="f-done"><div class="p">${mark(good ? "ok" : "no")}<div class="grow"><div class="n3">${good ? what : esc(plain(last.happened) || "Not flown")}</div><div class="q">${last.name ? `${fix(last.seconds)} s in the air` : "No log was written"}</div></div>${score}${filed ? `<a class="btn" href="/flights#run=${encodeURIComponent(filed.key)}">${icon("flights", "small")}Play it</a>` : ""}</div>`
    + `${cells([flown.length && ["Best lap", fix(Math.min(...flown), 2), "s"], real(s.best_three) && ["Best three", fix(s.best_three, 2), "s"], all > 0 && ["Gates", passed], ["Battery", fix(s.volts, 2), "V"], ["Used", real(s.used_mah) ? s.used_mah : "\u2013", "mAh"]])}</section>`;
}

const finding = (look, says) => `<div class="f-found">${look === "next" ? icon("next", "small") : mark(look)}<div>${says}</div></div>`;
function look(model) {
  const {state: s, here} = model, last = s.last || {};
  const found = (last.findings || []).map(row => finding(row.bad ? "no" : "ok", esc(plain(row.what)))).join("") + (last.film ? finding("ok", `Video kept: ${esc(last.film)}`) : "");
  const flown = s.laps || [], timed = flown.length > 1 ? `<section class="p f-lapped"><h2>Laps</h2>${bars(flown, flown.length)}</section>` : "";
  return `<section class="p f-look"><h2>What to look at</h2>${last.look_at ? `<p>${esc(last.look_at)}</p>` : ""}${found}</section>${timed}${delay(s.delay, here)}${last.next ? `<section class="p f-next"><h2>Next</h2>${finding("next", esc(plain(last.next)))}</section>` : ""}`;
}

// What the last hover told of how late the drone obeys.
function delay(told, here) {
  if (!told) return "";
  const loop = fix(1000 * told.loop_s, 0), unsure = fix(told.unsure_ms, 0), part = body => `<section class="p f-delay"><h2>Obeys after</h2>${body}</section>`;
  if (told.state === "working") return part(finding("busy", "Working it out, which takes a few minutes"));
  if (told.state === "failed") return part(finding("no", esc(plain(told.why))));
  const says = `<div><span class="n1">${loop}</span> <span class="q">ms, \u00b1${unsure}</span></div>`;
  if (told.state === "vague") return part(says + finding("warn", "Too unsure to use. Fly another hover"));
  if (told.state === "saved") return part(says + finding("ok", "In the setup file. The old file ends in .before"));
  return part(`${says}<div class="between"><span class="q">Setup file: ${real(told.was_s) ? `${fix(1000 * told.was_s, 0)} ms` : "not measured"}</span>${here ? `<button class="btn" data-order="save-delay">Save ${loop} ms</button>` : ""}</div>`);
}

const EVENTS = {good: "g", bad: "r", live: "y"};
const log = model => `<section class="p f-log"><div class="h"><h2>What happened</h2>${commands(model) ? `<button class="btn bare" data-copy="report">${icon("copy", "small")}Copy report</button>` : ""}</div><div class="scroll" data-keep="happened">${(model.state.events || []).map(e => `<div class="f-event"><time class="q">${esc(e.at)}</time>${spot(EVENTS[e.kind])}<span>${esc(e.what)}</span></div>`).join("") || `<p class="q">Nothing yet</p>`}</div></section>`;

// Said over the page while a drone is in the air and its keys go to another window, and once the
// station has gone silent during a flight.
export const DEAF = "Esc and L do not reach this page. Click here", SILENT = "No answer from the ground station. The flight ends by itself";
export const deaf = model => !!model.deaf && commands(model) && !!model.state?.motors;

// Before the station's program runs: how to start it, or where.
function start({here, station, flights}) {
  if (station.starting || station.up) return `<div class="hh"><h1 class="n3 grow">Fly</h1><span class="q">Starting</span></div><div class="empty">${mark("busy")}<b>Starting the ground station</b></div>`;
  const trouble = station.trouble ? `<section class="p f-trouble"><div class="key">${mark("no")}<b>It did not stay on</b></div><div class="code">${esc(station.trouble)}</div></section>` : "";
  const needs = rows([["Radio module", "in a USB port"], ["Video receiver", "in a USB port"], ["my-drone.toml", "in the site's folder"]]);
  const drone = here
    ? `<button class="btn big main" data-start="drone">${icon("fly")}Connect the drone</button><div class="ruled">${needs}</div><p class="q">Connecting starts no motors</p>`
    : `<p class="q">The real drone starts at the computer with the radio</p>`;
  const practise = `<h2 class="n3">Practise</h2><p class="q">Simulated drone, no video</p><button class="btn big${here ? "" : " main"}" data-start="stand-in">Practise</button>`;
  const flown = (flights || []).map(f => `<a class="f-flown" href="/flights#run=${encodeURIComponent(f.key)}">${f.track ? drawing(f.track) : icon("file")}<span class="grow"><b class="cut">${esc((/\.pt$/.test(by(f)) ? by(f) : large(by(f))) || f.file || "Flight")}</b><span class="q s cut">${esc([f.track, when(f)].filter(Boolean).join(", "))}</span></span>${f.most ? `<b class="${f.passed ? "good" : "bad"}">${f.points}</b>` : ""}</a>`).join("");
  return `<div class="hh"><h1 class="n3 grow">Fly</h1><span class="q">No drone</span></div>${trouble}<div class="f-start${here ? "" : " afar"}"><section class="f-real"><img src="/page/air65.webp" width="460" height="282" alt="The Air65"><h2 class="n2">Air65</h2>${drone}</section><section>${practise}${flown ? `<h2 class="f-last">Last flights</h2>${flown}` : ""}</section></div>`;
}

// The whole of Fly.
export function fly(model) {
  if (!model.state) return start(model);
  const {state: s} = model, air = s.motors || s.trail && !s.ended, at = air ? "flying" : s.ended ? "over" : "ground";
  const left = air ? now(model) + power(model) + attitude(model) : plan(model);
  const mid = air ? stage(model) + low(model) : (s.ended ? done(model) : "") + stage(model) + log(model);
  const right = air ? lapped(model) + log(model) : s.ended ? look(model) : s.checks ? checks(model) : waiting(model);
  return `${top(model)}<div class="page f-deck ${at}"><div class="f-one"><div class="scroll">${left}</div>${acts(model)}</div><div class="f-mid">${mid}</div><div class="rail f-right">${right}</div></div>`;
}

// What the menu holds for as long as motors run and another part of the page is open.
export const keys = model => !model.state || !commands(model) ? "" : `<button class="btn stop" data-order="stop">Stop motors<kbd>Esc</kbd></button><button class="btn land" data-order="land"${can(model, "land") ? "" : " disabled"}>Land<kbd>L</kbd></button>`;

// What is rarely changed, in a drawer. It is drawn only when it is opened and when the station has
// another choice, so that what is being typed in it stays. Until the station has loaded a track there
// is no choice to change, and only what is known of the drone is told.
export function settings(model) {
  const {state, scene} = model, {choice, limits: tested = {}, setup: about = {}} = scene, open = can(model, "choose");
  const field = (name, marks, value, unit = "", hint = "", was = value) => `<label class="f-field${was === value ? "" : " tried"}"${hint ? ` title="${esc(hint)}"` : ""}><span>${name}<em class="s">tested with ${esc(was)}</em></span><span class="field"><input ${marks} type="number" inputmode="decimal" required value="${value}" data-tested="${esc(was)}"></span><span class="q">${unit}</span></label>`;
  const facts = [
    ["Setup file", about.file], ["Video from", about.video], ["Video is late by", real(about.late_ms) ? `${about.late_ms} ms` : null], ["Radio", about.port && `${about.port}, ${about.baud} baud`],
    ["Camera looks up", real(about.camera_deg) ? `${about.camera_deg}\u00b0` : null],
    ["Obeys after", about.file ? (real(about.loop_ms) ? `${about.loop_ms} ms, measured` : "not measured") : null],
    ["Starts at", about.place ? `${about.place[0]} m north, ${about.place[1]} m east, facing ${about.place[2]}\u00b0` : about.file ? "the track's own place" : null],
    ["Room", about.room ? `${about.room.join(" \u00d7 ")} m` : null]].filter(([, value]) => value != null);
  const drone = `<h3>This drone</h3>${rows(facts.length ? facts : [["Setup file", scene.real === false ? "none, it is simulated" : "not read yet"]])}`;
  const change = choice ? `${field("Battery to start", `id="start-volts" step="0.05" min="3" max="4.4"`, choice.start_volts, "V")}${scene.real === false ? field("Simulated drone, number", `id="number" step="1" min="0" max="999"`, choice.number) : ""}`
    + `<h3>Motors stop when</h3>${Object.entries(LIMITS).filter(([key]) => key in choice.limits).map(([key, [name, unit, hint]]) => field(name, `data-limit="${key}" step="any" min="0"`, choice.limits[key], unit, hint, tested[key] ?? choice.limits[key])).join("")}<div class="f-field"><span>This page is closed</span></div><div class="f-field"><span>Esc is pressed</span></div>` : `<p class="q">The track is still loading</p>`;
  return `${head("Flight settings")}<form class="body" id="fly-form">${change}${drone}</form><div class="ends"><button class="btn bare" data-end="station"${state?.motors ? " disabled" : ""}>Close the ground station</button><span class="grow"></span><button class="btn" data-shut>Cancel</button>${choice ? `<button class="btn main" data-use="these"${open ? "" : " disabled"}>Save</button>` : ""}</div>`;
}
