// The panels of Fly, as text: what is checked before a flight, how the one in the air does, and how it
// went. `model` is what fly-screen.js says it is. What is drawn on a canvas, the picture, the track and
// the drone itself, fly-eye.js puts where a `data-own` leaves room for it.

import {degrees, facts, gates as arrows, sticks, turns} from "./dials.js";
import {BLUE, CYAN, LIME, ORANGE, esc, fix, real, signed} from "./draw.js";
import {when} from "./flight-list.js";
import {tilted} from "./flight.js";
import {by} from "./finding.js";
import {icon, mark} from "./icons.js";
import {bar, big, button, chip, link, panel, stat} from "./plates.js";

const NONE = "–", SHOWN = 6;  // laps, in the column at the left
export const EMPTY_V = 2.8, FULL_V = 4.35;  // the ends of the battery's bar
export const LEFT = .14;  // of its charge that a flight should leave in it

// What stops the motors, with its unit, how it is changed, and what is behind the short name. `under`
// marks what must not get too small. Those that are "main" stand on the page itself.
export const LIMITS = {
  video_s: {name: "No picture", unit: "s", step: .1, colour: "pink", main: true, more: "Seconds without a picture"},
  unsure_s: {name: "Lost, racing", unit: "s", step: .1, colour: "blue", main: true, more: "Seconds without a picture that fits where it believes it is, in a race"},
  unsure_slowly_s: {name: "Lost, slow", unit: "s", step: .1, colour: "blue", more: "The same while it flies slowly"},
  fit: {name: "Joints that fit", unit: "%", step: 5, times: 100, under: true, most: 1, colour: "pink", more: "The share of the joints it sees that have to agree with its map"},
  stuck_s: {name: "No gate", unit: "s", step: .5, colour: "lime", main: true, more: "Seconds without getting through a gate, in a race"},
  behind_m: {name: "Behind, slow", unit: "m", step: .1, colour: "blue", more: "How far it may be from where it steers"},
  behind_s: {name: "Behind for", unit: "s", step: .1, colour: "blue", more: "And for how long"},
  tilt_deg: {name: "Tilt is wrong", unit: "°", step: 5, colour: "cyan", main: true, more: "Between what the drone and the pilot say, as after a crash"},
  silent_s: {name: "Drone silent", unit: "s", step: .5, colour: "violet", main: true, more: "Seconds without a word from the drone"},
  slow_s: {name: "Computer late", unit: "ms", step: 10, times: 1000, colour: "violet", main: true, more: "How late the sticks may be"},
  volts: {name: "Battery under", unit: "V", step: .1, under: true, least: EMPTY_V, most: FULL_V, colour: "green", main: true, more: "With the motors running"},
  volts_s: {name: "Under it for", unit: "s", step: .5, colour: "green", more: "Full throttle pulls the battery down for a moment"},
  outside_m: {name: "Outside room", unit: "m", step: .1, colour: "cyan", main: true, more: "How far it may believe it is behind a wall"},
  flight_s: {name: "In the air", unit: "s", step: 10, colour: "orange", main: true, more: "The longest flight"}};
export const START = {name: "Start only from", unit: "V", step: .05, under: true, least: EMPTY_V, most: FULL_V, colour: "green", more: "What the battery needs before a flight"};
// A limit as it is read, and back.
export const told = ({times = 1, step}, value) => { const shown = +(value * times).toFixed(3); return shown.toFixed(Math.max(step < .1 ? 2 : step < 1 ? 1 : 0, Math.min(2, String(shown).split(".")[1]?.length || 0))); };
export const meant = ({times = 1}, value) => +(value / times).toPrecision(6);

export const plain = says => (says || "").replace(/\.$/, "");
const clock = s => `${Math.floor((s || 0) / 60)}:${String(Math.floor((s || 0) % 60)).padStart(2, "0")}`;
const cm = m => (100 * m).toFixed(0);
export const human = records => Object.entries(records || {}).filter(([name]) => /human/i.test(name)).map(([, s]) => +s).sort((a, b) => a - b)[0];
export const limits = model => model.scene.choice?.limits || {};
export const number = s => s?.flight ? `Flight ${String(s.flight).padStart(4, "0")}` : "Flight";
// How a battery does against what stops the motors.
export const charged = (volts, least) => !real(volts) ? "grey" : volts < least + .15 ? "red" : volts < least + .4 ? "orange" : "green";
const row = (name, value, look = "") => `<div class="kv"><span>${name}</span><b${look && ` class="${look}"`}>${value}</b></div>`;

// ---- Before a flight.

// What is missing stands first, each with what to do about it.
export function checks(model, commands, open) {
  const all = model.state.checks || [], left = all.filter(c => !c.ok), waits = left.filter(c => c.waits), wrong = left.filter(c => !c.waits), fine = all.filter(c => c.ok), last = left.every(c => c.name === "Room");
  const room = left.some(c => c.name === "Room") && commands ? button("Room is clear", ` data-order="room"${last ? "" : " disabled"}`, {look: "small", sign: "R"}) : "";
  const cards = wrong.map(c => `<div class="todo ${c.name === "Room" ? "orange" : "red"}"><b class="big">${esc(c.name)}</b><span>${esc(c.fix || c.says)}</span></div>`).join("");
  const told = [...waits, ...(wrong.length > 2 ? [] : fine)].map(c => `<div class="check">${mark(c.ok ? "ok" : "busy")}<span>${esc(c.name)}</span><span class="cut q" title="${esc(c.says)}">${esc(plain(c.says))}</span></div>`).join("");
  const settings = model.state.settings || [];
  return panel("checks", "Checks", left.length ? "orange" : "green", left.length ? `${left.length} to do` : `${fine.length} of ${all.length}`,
    `<div class="in scroll" data-keep="checks">${cards}${room}${told}${wrong.length > 2 && fine.length ? `<div class="check">${chip("green")}<span>The other ${fine.length} are all right</span></div>` : ""}${settings.length ? `<h3 class="s">Drone settings to change</h3>${settings.map(says => `<div class="found">${chip("red")}<span>${esc(says)}</span></div>`).join("")}` : ""}</div>`, open);
}

export function stops(model, change) {
  const on = limits(model), rows = Object.entries(LIMITS).filter(([key, {main}]) => main && key in on);
  if (!rows.length) return "";
  const start = model.scene.choice.start_volts;
  return panel("stops", "Limits", "red", "motors stop at", `<div class="in">${rows.map(([key, one]) => row(one.name, one.unit === "°" ? big(`${told(one, on[key])}°`) : big(told(one, on[key]), one.unit))).join("")}${row(START.name, big(told(START, start), "V"))}</div>${change ? `<div class="foots">${button("Change limits", ` data-open="limits" aria-haspopup="dialog"`, {look: "small"})}</div>` : ""}`);
}

// ---- The drone.

const holding = (name, more = "") => `<div data-own="${name}"${more}></div>`;
export function attitude({state: s, scene}, wide = false) {
  const tilt = {roll: s.roll || 0, pitch: s.pitch || 0, yaw: s.heading ?? null}, lean = tilted(turned(s)).lean, power = s.motors ? s.sticks?.[3] || 0 : 0, up = scene.setup?.camera_deg ?? scene.lens?.tilt_deg;
  return panel(`attitude${wide ? " grows" : ""}`, "Attitude", "cyan", real(up) ? `camera ${Math.round(up)}°` : "", `<div class="dark holo">${holding("drone")}${stat("Power", Math.round(100 * power), "%")}${stat("Tilt", `${Math.round(lean)}°`)}</div>${turns(tilt, ["Its gyro", real(s.said_tilt) ? degrees(s.said_tilt) : NONE])}`);
}
// How it is turned, as the four numbers that drawing needs, from its three angles.
export function turned({roll = 0, pitch = 0, heading = 0}) {
  const [r, p, y] = [roll, pitch, heading].map(a => (a || 0) * Math.PI / 360), [cr, sr, cp, sp, cy, sy] = [r, p, y].flatMap(a => [Math.cos(a), Math.sin(a)]);
  return [cr * cp * cy + sr * sp * sy, sr * cp * cy - cr * sp * sy, cr * sp * cy + sr * cp * sy, cr * cp * sy - sr * sp * cy];
}

export function battery(model) {
  const {state: s, lately} = model, least = limits(model).volts || 3, at = v => 100 * Math.max(0, Math.min(1, (v - EMPTY_V) / (FULL_V - EMPTY_V))), look = charged(s.volts, least), more = s.motors ? lately?.more(s, LEFT) : null;
  return panel("battery", "Battery", look === "grey" ? "green" : look, more == null ? "" : `<span title="An estimate from what a lap took so far">about ${more} lap${more === 1 ? "" : "s"}</span>`,
    facts([["Now", fix(s.volts, 2), "V"], ["Left", real(s.charge) ? Math.round(100 * s.charge) : NONE, "%"], ["Lowest", fix(lately?.least, 2), "V"], ["Used", s.used_mah || NONE, "mAh"]])
    + `<div class="cell"><div class="slab ${look}"><i style="width:${real(s.volts) ? at(s.volts).toFixed(1) : 0}%"></i></div><i class="stops-at" style="width:${at(least).toFixed(1)}%"></i><p><span>${EMPTY_V}</span><b class="bad" style="left:${at(least).toFixed(1)}%">stops at ${fix(least, 1)}</b><span>${FULL_V}</span></p></div>`);
}

export function radio({state: s, scene, lately}) {
  const health = s.health || {}, video = s.video || {}, links = lately?.links || [];
  return panel("radio", "Radio", "violet", health.dropped || health.too_late ? `${(health.dropped || 0) + (health.too_late || 0)} pictures lost` : "",
    facts([["Link", fix(s.link, 0), "%"], ["Sticks late", fix(health.loop_ms, 0), "ms"], ["At worst", fix(health.worst_ms, 0), "ms"], ["Picture", scene.real === false || !real(video.late_ms) ? NONE : video.late_ms, "ms"]])
    + `<svg class="links" viewBox="0 0 240 24" preserveAspectRatio="none" aria-hidden="true">${links.map((v, i) => `<path d="M${5 * i} 24h3.6V${(24 - Math.max(2, 24 * v / 100)).toFixed(1)}h-3.6z" fill="var(--${v < 40 ? "red" : v < 70 ? "orange" : "violet"})"/>`).join("")}</svg>`);
}

export function flown(model) {
  const {state: s, lately, filed} = model, over = s.ended;
  const near = real(filed?.closest_m) ? ["Nearest pipe", cm(filed.closest_m), "cm"] : ["Joints fit", s.video?.things ? `${s.video.used ?? 0}/${s.video.things.length}` : NONE];
  return panel("flown-now", number(s), "orange", clock(over ? s.last?.seconds : s.t), facts([["Top speed", fix(Math.max(lately?.top || 0, s.speed || 0)), "m/s"], near, ["Sure to", fix(s.doubt_cm, 0), "cm"], ["Slowest", fix(lately?.slowest || s.health?.worst_ms, 0), "ms"]]));
}

const CENTRED = [0, 0, 0, 0];
export const sent = ({state: s, lately}) => panel("sent", "Sticks sent", "violet", s.motors ? "" : "none", sticks(s.motors && lately?.sticks.length ? lately.sticks : [s.motors ? s.sticks || CENTRED : CENTRED], !s.motors));

// ---- Its laps.

export function laps({state: s, scene, lately}) {
  const done = s.laps || [], {plan, laps: want = 0} = scene.choice || {}, best = done.length ? Math.min(...done) : null, over = !s.motors;
  if (plan === "hover") return panel("laps", "Hover", "indigo", "", facts([["Height", fix(s.height, 2), "m"], ["Off its spot", off(s, scene), "cm"], ["Speed", fix(s.speed), "m/s"]]));
  const n = s.splits?.length || 0, before = lately?.best?.splits?.[n - 1] ?? s.last_splits?.[n - 1], ahead = over ? null : n && real(before) ? s.splits[n - 1] - before : null, first = over ? best : s.this_lap, record = human(scene.records);
  const top = 1.05 * Math.max(...done, s.this_lap || 0, .1), total = Math.max(want, done.length + (over ? 0 : 1)), rows = Math.min(SHOWN, total), from = Math.max(0, Math.min(total - rows, done.length + 1 - rows));
  const line = i => { const t = done[i], now = !over && i === done.length && real(s.this_lap), shown = t ?? (now ? s.this_lap : null); return `<div class="lap${now ? " on" : ""}"><span>Lap ${i + 1}</span>${bar((shown || 0) / top, t != null && t === best ? "green" : now ? "blue" : "lilac")}<b>${fix(shown, 2)}</b></div>`; };
  const gap = over ? real(s.best_three) && real(record) ? s.best_three - record : null : ahead;
  return panel("laps", "Laps", "indigo", want > 1 ? `${done.length} of ${want}` : "",
    `<div class="pair"><div class="blue"><span>${over ? "Best lap" : "This lap"}</span>${big(fix(first, 2))}</div><div class="${gap == null ? "grey" : gap > .005 ? "orange" : "green"}"><span>${over ? "To the human" : lately?.best ? "To the best lap" : "To the last lap"}</span>${big(gap == null ? NONE : signed(gap, 2))}</div></div>`
    + `<div class="lap-rows">${Array.from({length: rows}, (_, i) => line(from + i)).join("")}</div>${facts([["Best lap", fix(best, 2)], ["Best three", fix(s.best_three, 2)], ["Best human", fix(record, 2)]])}`);
}
// How far a hover is from where it stands on the floor.
const off = (s, scene) => { const from = s.trail?.[0] || scene.setup?.place; return from && s.place ? cm(Math.hypot(s.place[0] - from[0], s.place[1] - from[1])) : NONE; };

// The speed and the height of this lap, over the speed of the best one, which also tells how long it
// will take. `size` is the room that it has.
const CELL = 6;
export function curves(model, {w, h}) {
  const {state: s, lately} = model, rows = lately?.rows || [], over = !s.motors, now = over && lately?.best ? lately.best.rows : rows, best = over ? null : lately?.best;
  const start = now[0]?.t || 0, end = Math.max(best?.s || 0, (now.at(-1)?.t || 0) - start, 1), x = t => (t - start) / end * w, most = 1.08 * Math.max(3, ...now.map(r => r.speed), ...best?.rows.map(r => r.speed) || []), high = Math.max(.6, ...now.map(r => r.height));
  const split = Math.round(h * .56), foot = h - 4, to = x(now.at(-1)?.t ?? start), at = xs => { let i = now.findIndex(r => x(r.t) >= xs); return now[i < 0 ? now.length - 1 : i]; };
  let cells = "";
  for (let left = 0; left < to; left += CELL) for (let y = 0, v = at(left).speed / most * split; y < v; y += 5) cells += `M${left} ${(split - y).toFixed(1)}h4.600v-3.600h-4.600z`;
  const drawn = (some, y) => some.length > 1 ? `M${some.map(r => `${x(r.t).toFixed(1)} ${y(r).toFixed(1)}`).join("L")}` : "", speed = r => split - r.speed / most * split, height = r => foot - Math.max(0, r.height) / high * (foot - split - 22);
  const marks = (over ? lately?.best?.splits : best?.splits || s.last_splits) || [], next = s.motors && real(s.next_gate) ? s.next_gate : -1;
  const plates = marks.map((t, i) => [t, i + 1]).filter(([t], i) => i < marks.length - 1 || marks.length === 1).map(([t, gate]) => ({at: x(t + start), gate})).reduce((some, one) => some.length && one.at - some.at(-1).at < 17 ? some : [...some, one], []);
  const line = drawn(now, height);
  return `<svg viewBox="0 0 ${w} ${h}" role="img" aria-label="Speed and height in this lap"><defs><linearGradient id="fast" gradientUnits="userSpaceOnUse" x1="0" x2="0" y1="${split}" y2="0"><stop offset="0" stop-color="${BLUE}"/><stop offset=".55" stop-color="${CYAN}"/><stop offset="1" stop-color="${LIME}"/></linearGradient></defs>`
    + (best ? `<path d="${drawn(best.rows.map(r => ({...r, t: r.t + start})), speed)}" fill="none" stroke="var(--dim)" stroke-width="1.500"/>` : "")
    + `<path d="${cells}" fill="url(#fast)"/><path d="${drawn(now, speed)}" fill="none" stroke="var(--white)" stroke-width="1.800"/>`
    + plates.map(({at, gate}) => { const on = gate === next; return `<g transform="translate(${at.toFixed(1)} ${split + 4})"><path d="M-6 0H9L6 14H-9z" fill="${on ? LIME : at <= to ? "var(--white)" : "none"}" stroke="${on || at <= to ? "none" : "var(--dim)"}"/><text x="0" y="11" text-anchor="middle" fill="${on || at <= to ? "var(--dark)" : "var(--dim)"}">${gate + 1}</text></g>`; }).join("")
    + (line ? `<path d="${line}V${foot}H0z" fill="${ORANGE}" fill-opacity=".35"/><path d="${line}" fill="none" stroke="${ORANGE}" stroke-width="2"/>` : "") + (over || !now.length ? "" : `<path d="M${to.toFixed(1)} 0V${foot}" stroke="${LIME}" stroke-width="2"/>`) + "</svg>";
}
export function thisLap(model) {
  const {state: s, lately, sizes = {}} = model, over = !s.motors, kept = over && lately?.best, last = over ? (kept ? lately.best.rows : lately?.rows || []).at(-1) : null, hover = model.scene.choice?.plan === "hover";
  return panel("this-lap", over ? kept ? "Best lap" : "Flight" : hover || !real(s.this_lap) ? "Lately" : "This lap", "cyan", lately?.top ? `top ${fix(lately.top)} m/s` : "",
    `<div class="dark curves"><div class="now-of">${stat("Speed", fix(over ? last?.speed : s.speed), "m/s")}${stat("Height", fix(over ? last?.height : s.height, 2), "m")}</div><div data-room="curves">${curves(model, sizes.curves || {w: 330, h: 110})}</div></div>`);
}

// ---- The gates of the lap: when each was passed, and by how much that was sooner or later than in the
// best lap.
export function passing(model) {
  const {state: s, scene, lately} = model, n = s.gates || scene.gates?.length || 0;
  if (!n || scene.choice?.plan === "hover") return finder(model);
  const over = !s.motors, lap = over && !s.splits?.length ? s.last_splits || [] : s.splits || [], best = lately?.best?.splits || s.last_splits || [], begun = s.passed > 0;
  const all = Array.from({length: n}, (_, i) => {
    if (!over && i === s.next_gate) return {colour: "lime", says: "next", more: s.place ? `${far(s, scene, i).toFixed(1)} m` : "", next: true};
    if (i === 0) return begun ? {colour: "lilac", says: "0.00", more: "start"} : {colour: "", says: NONE};
    const t = lap[i - 1], was = best[i - 1];
    if (t == null) return {colour: "", says: fix(was, 2)};
    const by = was == null || best === lap ? null : t - was;
    return {colour: by != null && by > .005 ? "orange" : "green", says: t.toFixed(2), more: by == null ? "" : Math.abs(by) < .005 ? "best" : signed(by, 2)};
  });
  return panel("passed", "Gates", "lime", over ? `${s.passed || 0} passed` : `${n} in a lap`, arrows(all));
}
const far = (s, scene, i) => { const gate = scene.gates?.[i]; return gate ? Math.hypot(gate[0] - s.place[0], gate[1] - s.place[1], -gate[2] - (s.height || 0)) : 0; };

// What the camera's pictures tell, where there are no gates to count.
export const finder = ({state: s}) => panel("finder", "Joint finder", "pink", "", `<div class="in">${row("Found", s.video?.things?.length ?? NONE)}${row("Fit the map", s.video?.used ?? NONE)}${row("Sure of its place to", real(s.doubt_cm) ? `${fix(s.doubt_cm, 0)} cm` : NONE)}</div>`);

// ---- After it.

const finding = (colour, says) => `<div class="found">${chip(colour)}<span>${says}</span></div>`;
// How it went, over the picture.
export function done(model, commands) {
  const {state: s, scene, filed, here} = model, last = s.last || {}, good = s.state === "landed", {plan, laps: want = 0} = scene.choice || {}, all = want * (s.gates || 0), passed = Math.min(s.passed || 0, all), record = human(scene.records);
  const word = good ? s.best_three ? fix(s.best_three, 2) : "Landed" : {"link lost": "Link lost", "not started": "Not flown"}[s.state] || reason(last.why);
  const what = good ? plan === "hover" ? "Hover" : passed < all ? `After ${passed} of ${all} gates` : `${want} ${plan === "slow" ? "slow " : ""}lap${want === 1 ? "" : "s"}, landed` : plain(last.happened) || "Not flown";
  const by = good && s.best_three && real(record) ? record - s.best_three : null, more = by != null ? `${Math.abs(by).toFixed(2)} s ${by > 0 ? "faster" : "slower"} than the best human` : good ? "" : last.look_at || "";
  const times = s.laps || [], top = 1.05 * Math.max(...times, .1), best = Math.min(...times), found = last.findings || [], bad = found.filter(f => f.bad), delay = obeys(s.delay, here);
  const lines = good && times.length ? `<div class="lap-rows">${times.slice(-SHOWN).map((t, i) => `<div class="lap"><span>Lap ${Math.max(0, times.length - SHOWN) + i + 1}</span>${bar(t / top, t === best ? "blue" : "lilac")}<b>${t.toFixed(2)}</b></div>`).join("")}</div>` : `<div class="findings">${(bad.length ? bad : found).slice(0, 4).map(f => finding(f.bad ? "orange" : "green", esc(plain(f.what)))).join("")}</div>`;
  const film = last.film ? finding("green", `Video kept: ${esc(last.film)}`) : "", next = last.next ? finding("lime", `Next: ${esc(plain(last.next))}`) : "";
  const some = [!good && all > 0 && ["Gates", `${passed}/${all}`], ["Top speed", fix(Math.max(model.lately?.top || 0, filed?.top_mps || 0)), "m/s"], real(filed?.closest_m) && ["Nearest pipe", cm(filed.closest_m), "cm"], !good && times.length && ["Best lap", fix(best, 2), "s"], ["Battery", fix(s.volts, 2), "V"], s.used_mah && ["Used", s.used_mah, "mAh"], ["In the air", fix(last.seconds), "s"]].filter(Boolean).slice(0, 5);
  return `<section class="done ${good ? "green" : "red"}" aria-label="How it went"><header><b class="big">${esc(word)}</b><div class="grow"><b>${esc(what)}</b><span>${esc(more)}</span></div>${filed?.most ? `<div class="scores"><b class="big">${filed.points}</b><span>of ${filed.most}</span></div>` : ""}</header>
<div class="told">${lines}${film}${next}${delay}${facts(some)}<div class="acts">${filed ? link("Play it", `/flights#run=${encodeURIComponent(filed.key)}`, {look: "main", sign: "P", marks: " data-play"}) : ""}${commands ? button("Copy report", ` data-copy="report"`, {sign: "copy"}) : ""}</div></div></section>`;
}
// What ended it, in a word.
const reason = why => /lost/.test(why || "") ? /gates/.test(why) ? "Stuck" : "Lost" : /crash|fallen/i.test(why || "") ? "Crashed" : /battery/.test(why || "") ? "Empty" : /video/.test(why || "") ? "No video" : "Stopped";

// What the last hover told of how late the drone obeys.
function obeys(delay, here) {
  if (!delay) return "";
  const loop = fix(1000 * delay.loop_s, 0), says = `Obeys after ${loop} ms, ±${fix(delay.unsure_ms, 0)}`;
  if (delay.state === "working") return finding("lilac", "Working out how late it obeys, which takes a few minutes");
  if (delay.state === "failed") return finding("red", `How late it obeys is not known: ${esc(plain(delay.why))}`);
  if (delay.state === "vague") return finding("orange", `${says}. Too unsure to use: fly another hover`);
  if (delay.state === "saved") return finding("green", `${says}. In the setup file, and the old one ends in .before`);
  return `<div class="found saves">${chip("lime")}<span>${says}. The setup file has ${real(delay.was_s) ? `${fix(1000 * delay.was_s, 0)} ms` : "nothing"}</span>${here ? button(`Keep ${loop} ms`, ` data-order="save-delay"`, {look: "small", sign: "enter"}) : ""}</div>`;
}

// The flight before, while the next one is made ready.
export function before(model) {
  const [last] = model.flights || [];
  if (!last) return panel("before", "Last flight", "orange", "", `<div class="empty">${icon("flights")}<b>No flight yet</b></div>`);
  const colour = last.passed ? "green" : "red";
  return panel("before", "Last flight", "orange", esc(when(last)), `<div class="in was"><div>${big(last.best_s ? last.best_s.toFixed(2) : last.passed ? "Landed" : "Ended")}<span class="cut">${chip(colour)} ${esc([by(last), last.track].filter(Boolean).join(", "))}</span></div>${facts([["Score", last.most ? last.points : NONE], ["Top speed", fix(last.top_mps), "m/s"], ["Nearest pipe", real(last.closest_m) ? cm(last.closest_m) : NONE, "cm"], ["Lowest", fix(last.least_volts, 2), "V"]])}<div class="acts">${link("Play it", `/flights#run=${encodeURIComponent(last.key)}`, {look: "main", sign: "P", marks: " data-play"})}${link("All flights", "/flights", {})}</div></div>`);
}
export const lastFlights = (flights, most) => (flights || []).slice(0, most).map(f => `<a class="row" href="/flights#run=${encodeURIComponent(f.key)}"><i class="chip ${f.passed ? "green" : "red"}"></i><span class="grow"><b class="cut">${esc(f.track || f.file || "Flight")}</b><span class="q s cut">${esc([by(f), when(f)].filter(Boolean).join(", "))}</span></span>${big(f.best_s ? f.best_s.toFixed(2) : f.passed ? "Landed" : "Ended")}</a>`).join("");

const EVENTS = {good: "green", bad: "red", live: "lime"};
export const log = (model, commands) => panel("log", "Log", "lilac", commands ? `<button class="copies" data-copy="report" title="Copy report" aria-label="Copy report">${icon("copy", "small")}</button>` : "",
  `<div class="in scroll" data-keep="log">${(model.state.events || []).map(e => `<div class="event"><time class="q">${esc(e.at)}</time>${chip(EVENTS[e.kind] || "grey")}<span>${esc(plain(e.what))}</span></div>`).join("") || `<p class="q">Nothing yet</p>`}</div>`);
