// What opens over Fly: the plan, the pilot, the battery, the limits, the drone itself, and the tracks to
// choose from. Each shows how close the last flight, or the practice, came to what counts. Nothing here
// is open while motors run. `model` is what fly-screen.js says it is.

import {esc, fix, percent, real} from "./draw.js";
import {mark} from "./icons.js";
import {when} from "./flight-list.js";
import {EMPTY_V, FULL_V, LIMITS, START, charged, human, limits, told} from "./fly-parts.js";
import {foot, head} from "./dialogs.js";
import {bar, big, button, keys} from "./plates.js";
import {OWN} from "./tracks.js";

const NONE = "–", MOST_LAPS = 50, PIPE_M = .6096;  // as long as a pipe is with its joints, which is what a track is told in
export const PLANS = [["hover", "Hover", "M4 40L18 12H82L96 40"], ["slow", "Slow lap", "M4 40L14 18L30 12L46 20L62 12L78 18L86 14L96 40"], ["race", "Race", "M4 40L14 8L24 24L34 6L46 26L56 5L66 22L78 6L88 20L96 40"]];

const top = (name, says = "") => head(name, says && `<span class="q">${says}</span>`);
const LIST = foot(keys([["j k", "move"], ["Enter", "choose"]]));
export const next = ({scene, wish}) => ({...scene.choice, ...wish});
export const titled = ({scene, tracks = {}}, id) => tracks[id]?.short || (id === scene.choice?.track ? scene.title : tracks[id]?.title || id);
// What a pilot is called: without the end of its file's name, and without what the usual one is told
// to be, as in "wild29 of 27 December, by camera".
export const called = name => (name || "").replace(/\.pt$| of \d.*$/, "");
export const usual = ({scene}) => called(scene.policies?.[0]);
// How it did in practice on that track, from its tests.
export const practised = ({tests = []}, name, track) => tests.find(run => run.name === called(name))?.tests.find(t => t.circuit === track) || null;

const plan = (model, open) => `${top("Plan")}<div class="options">${PLANS.map(([id, name, way]) => { const on = id === next(model).plan, {laps} = next(model); return `<button data-plan="${id}" aria-pressed="${on}"${open ? "" : " disabled"}><b class="big">${name}</b><span>${id === "hover" ? "On the spot, then down" : on ? `${laps} lap${laps === 1 ? "" : "s"}` : id === "race" ? "Three laps" : "One lap"}</span><svg viewBox="0 0 100 44" aria-hidden="true"><path d="M0 42H100" stroke="var(--edge)"/><path d="${way}" fill="none" stroke="${on ? "currentColor" : "var(--blue)"}" stroke-width="2.500"/></svg></button>`; }).join("")}</div>${LIST}`;

// The pilots that can race here, each with how it did in practice.
function pilot(model, open) {
  const {scene} = model, on = next(model), known = on.track === scene.choice?.track ? scene.policies || [] : [];
  const record = human(model.tracks?.[on.track]?.records || scene.records), best = 1.150 * (record || 15);
  const line = (name, value, title, says) => {
    const t = practised(model, name, on.track), chosen = (on.policy || "") === value;
    const some = t ? [[big(percent(t.share)), bar(t.share, t.share > .95 ? "green" : "orange")], [big(fix(t.run_s ?? t.best_run_s, 2), "s"), bar((t.run_s ?? t.best_run_s) / best, "blue", record && record / best)], [big(fix(t.fastest_mps), "m/s"), bar(t.fastest_mps / 16, "cyan")]] : [];
    return `<button data-policy="${esc(value)}" aria-pressed="${chosen}"${open ? "" : " disabled"}><span class="who"><b class="big">${esc(title)}</b><span>${says}</span></span>${t ? some.map(([n, b]) => `<span>${n}${b}</span>`).join("") : `<span class="none">Never tested on this track</span>`}</button>`;
  };
  const [first, ...others] = known;
  return `${top("Pilot", `in practice on ${esc(titled(model, on.track))}`)}<div class="options flyers"><p><span></span><span>Lands</span><span>Three laps${record ? `, human ${fix(record, 2)}` : ""}</span><span>Fastest</span></p>${first ? line(first, "", called(first), esc(first.slice(called(first).length + 1) || "The usual one")) : ""}${others.map(name => line(name, name, called(name), name === "any-pipes.pt" ? "For any track" : "Another one")).join("")}${known.length ? "" : `<div class="empty">${mark("wait")}<b>Its pilots are known once the track is loaded</b></div>`}</div>${LIST}`;
}

// ---- The battery, and what stops the motors.

// A number that is changed in steps, or by typing one.
const stepper = (key, one, value, was, open, says = one.name) => `<div class="step${was != null && told(one, value) !== told(one, was) ? " tried" : ""}"><button data-step="${key}" data-by="-1" aria-label="${says}: less"${open ? "" : " disabled"}>−</button><label><input data-limit="${key}" type="number" inputmode="decimal" step="any" min="0" value="${told(one, value)}" aria-label="${says}"${open ? "" : " disabled"}><i>${one.unit}</i></label><button data-step="${key}" data-by="1" aria-label="${says}: more"${open ? "" : " disabled"}>+</button></div>`;

function battery(model, open) {
  const {state: s, scene, flights} = model, {start_volts: start} = scene.choice || {}, least = limits(model).volts || 3, at = v => 100 * Math.max(0, Math.min(1, (v - EMPTY_V) / (FULL_V - EMPTY_V))), look = charged(s.volts, least), some = (flights || []).filter(f => real(f.least_volts));
  const mark = (v, says, more = "") => `<s style="left:${at(v).toFixed(1)}%"></s><span class="${more}" style="left:${at(v).toFixed(1)}%">${says}</span>`;
  return `${top("Battery")}<div class="front ${look === "grey" ? "lilac" : look === "green" ? "lime" : look}"><div class="between"><span class="grow">${s.volts == null ? "No drone answers yet" : s.volts >= start ? "Full enough to start" : "Too low to start"}${real(s.charge) ? `<br>about ${Math.round(100 * s.charge)} % left` : ""}</span>${big(fix(s.volts, 2), "V")}</div><div class="gauge-of"><i class="danger" style="width:${at(least).toFixed(1)}%"></i><i class="full" style="left:${at(least).toFixed(1)}%;width:${Math.max(0, at(s.volts || 0) - at(least)).toFixed(1)}%"></i>${mark(least, `stops ${fix(least, 1)}`)}${start ? mark(start, `starts ${fix(start, 2)}`, at(start) > 80 ? "back" : "") : ""}</div></div>`
    + `<div class="told">${start ? `<div class="between"><span title="${START.more}">${START.name}</span>${stepper("start", START, start, null, open)}</div>` : ""}${some.length ? `<div class="between q s"><span>Lowest in the last flights</span></div>${some.map(f => `<div class="low-of"><b class="cut">${esc(f.track || "Flight")}</b><span class="q">${esc(when(f))}</span>${bar(at(f.least_volts) / 100, charged(f.least_volts, least), at(least) / 100)}<b>${fix(f.least_volts, 2)} V</b></div>`).join("")}` : ""}</div>`;
}

// How far a limit is, and how near the last flight came to it: what is beyond it is hatched.
function close(one, limit, near) {
  const {under, least = 0, most, colour} = one;
  if (under) {
    const at = v => 100 * Math.max(0, Math.min(1, (v - least) / (most - least))), edge = at(limit);
    return `<div class="close"><i class="danger" style="width:${edge.toFixed(1)}%"></i>${real(near) ? `<i class="${colour}" style="left:${at(near).toFixed(1)}%;right:0"></i><span style="right:${(100 - at(near) + 2).toFixed(1)}%">${told(one, near)}</span>` : ""}<s style="left:${edge.toFixed(1)}%"></s></div>`;
  }
  const reach = 1.600 * (limit || 1), at = v => 100 * Math.min(1, v / reach), far = real(near) ? at(near) : 0;
  return `<div class="close"><i class="danger" style="left:${at(limit).toFixed(1)}%;right:0"></i>${real(near) ? `<i class="${colour}" style="width:${far.toFixed(1)}%"></i><span${far > 36 ? ` class="in-it" style="right:${(100 - far + 2).toFixed(1)}%"` : ` style="left:${(far + 2).toFixed(1)}%"`}>${told(one, near)}</span>` : ""}<s style="left:${at(limit).toFixed(1)}%"></s></div>`;
}
function stops(model, open) {
  const {scene, state} = model, on = limits(model), tested = scene.limits || {}, near = state.last?.nearest || {}, rows = Object.entries(LIMITS).filter(([key]) => key in on);
  if (!rows.length) return `${top("Motors stop at")}<div class="empty">${mark("busy")}<b>The track is loading</b></div>`;
  const line = (key, one, value, was, came) => `<div class="limit" title="${esc(one.more)}"><span>${one.name}${was != null && told(one, value) !== told(one, was) ? `<em>tested ${told(one, was)}</em>` : ""}</span>${close(one, value, came)}${stepper(key, one, value, was, open)}</div>`;
  const other = rows.some(([key, one]) => tested[key] != null && told(one, on[key]) !== told(one, tested[key]));
  return `${top("Motors stop at", state.last?.nearest ? "filled: the last flight" : "")}<div class="told limits">${rows.map(([key, one]) => line(key, one, on[key], tested[key] ?? null, near[key])).join("")}${line("start", START, scene.choice.start_volts, null, state.volts)}</div>`
    + foot(`<span class="q s">And whenever Esc is pressed or this page is closed</span>`, button("Back to tested", " data-tested", {sign: "back"}).replace(">", other && open ? ">" : " disabled>"));
}

// ---- The drone.

function drone(model, open) {
  const {state, scene} = model, {choice, setup: about = {}} = scene, sim = scene.real === false;
  const facts = [
    ["Camera", real(about.camera_deg ?? scene.lens?.tilt_deg) ? `${fix(about.camera_deg ?? scene.lens.tilt_deg, 0)}° up` : null], ["Obeys after", about.file ? real(about.loop_ms) ? `${about.loop_ms} ms` : "not measured" : null],
    ["Video from", about.video], ["Video late by", real(about.late_ms) ? `${about.late_ms} ms` : null], ["Radio", about.port], ["Its speed", about.baud && `${about.baud} baud`],
    ["Room", about.room ? `${about.room.join(" × ")} m` : null], ["Starts at", about.place ? `${about.place[0]} m N, ${about.place[1]} m E, ${about.place[2]}°` : about.file ? "the track's place" : null],
  ].filter(([, value]) => value != null && value !== "");
  return `${top(sim ? "Simulated drone" : "Drone")}<div class="front lime"><div class="between"><b class="big">Air65</b><span class="cut" title="${esc(about.file || "")}">${sim ? "simulated" : esc(about.file?.split(/[\\/]/).at(-1) || "no setup file read yet")}</span></div></div>`
    + `<div class="told"><div class="twos">${facts.map(([name, value]) => `<div class="kv"><span>${name}</span><b class="cut" title="${esc(value)}">${esc(value)}</b></div>`).join("")}</div>`
    + (sim && choice ? `<div class="between"><span title="Each number is a drone that is a little different">Simulated drone, number</span>${stepper("number", {name: "Number", unit: "", step: 1}, choice.number, null, open)}</div>` : "")
    + `</div>`
    + foot("", button(sim ? "End practice" : "Disconnect", ` data-end="station"${state?.motors ? " disabled" : ""}`, {look: "danger", sign: "shut"}));
}

const MENUS = {plan, pilot, battery, limits: stops, more: drone};
export const menu = (model, open) => MENUS[model.menu](model, open);

// ---- The tracks, in the picker that the whole site chooses a track with (track-picker.js).

export const there = ({scene, tracks: known = {}}) => (scene.tracks || []).map(id => ({title: id, ...known[id], id}));
// What that picker says of them on Fly: the word at a poster's top, the time at its foot, and what is
// known of the one that is marked.
export function tracks(model) {
  const usually = usual(model);
  const about = it => {
    const record = human(it.records), test = practised(model, usually, it.id), mine = (model.best || {})[it.title], most = 1.080 * Math.max(record || 0, test?.run_s || 0, mine || 0, 1);
    const time = (says, s, colour) => real(s) ? `<div class="time"><span>${says}</span><b class="big">${fix(s, 2)}</b>${bar(s / most, colour)}</div>` : "";
    const size = it.pipes ? [0, 1, 2].map(i => { const some = it.pipes.flat().map(p => p[i]); return (PIPE_M * (Math.max(...some) - Math.min(...some))).toFixed(1); }).join(" × ") : "";
    return `<p class="q">${it.maker === OWN ? "Mine" : it.season ? `RaceGOW, season ${it.season}` : ""}</p><h3 class="big">${esc(it.number ? `Track ${it.number}` : it.title)}</h3>${time("Best human", record, "lilac")}${time("My best", mine, "blue")}${time("Practice", test?.run_s, "cyan")}<div class="rows">${[["Gates", it.gates], ["Pipes", it.pipes?.length], ["Size", size && `${size} m`], ["Lands in practice", test && percent(test.share)]].filter(([, v]) => v).map(([n, v]) => `<div class="kv"><span>${n}</span><b>${v}</b></div>`).join("")}</div>`;
  };
  return {about, note: t => t.maker === OWN ? "mine" : practised(model, usually, t.id) ? "practised" : "", figure: t => fix(human(t.records), 2).replace(NONE, "")};
}
export {MOST_LAPS};
