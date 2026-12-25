// Everything there is to see on Fly, as text: the drone that is flown, or that is made ready for it,
// from what the ground station answered. What somebody new sees of it is in fly-simple.js.
// `model` holds:
//   here      whether the page is open on the computer that flies, where alone a real drone obeys
//   station   what the dashboard knows of the station's program: up, starting, trouble
//   state     the station's answer to /state, or null
//   scene     its answer to /scene: the track, the choices, the drone
//   gone      true once its answers stay away
//   held      how far the button or the key for a start was held, from 0 to 1
//   wish      what was just chosen for the next flight, until the station has it
//   past      null, or the flights that are over: {list, open}
//   set       whether the settings are open
//   view      what the large picture was chosen to show: "camera", "track" from above, or "" for neither
//   simple    whether it is shown to somebody new, as simple.js has it
//   deaf      true while the keyboard is another window's, so that Esc doesn't reach this page
//   says      a word to whoever pressed something that can't be done now
// Nothing here needs a browser, so a test can draw every state.

import {acts} from "./answer.js";
import {BLACK, BLU, BLU_TEXT, CROSS, FAINT, GREY, GRN, GRN_TEXT, GROUND, INK, LINE, MAG, OFF, PANEL, RED, RED_TEXT, SOFT, TICK, YEL, esc, fix, real} from "./draw.js";

// How each state of a flight is shown.
const LOOKS = {
  "getting ready": "n", "not ready": "w", "ready": "g", "taking off": "y", "hovering": "y", "looking round": "b",
  "slow lap": "b", "racing": "y", "flying back": "b", "landing": "y", "landed": "g", "motors stopped": "r", "link lost": "r", "not started": "r"};
const PLANS = [["hover", "Hover"], ["slow", "Slow lap"], ["race", "Race"]];
export const EMPTY_V = 2.8, FULL_V = 4.35;  // the ends of the battery's bar
const ROOM = [-5, 5, -3.5, 3.5];  // drawn until a track is known

// Whether this page may do anything: on the computer that flies always, elsewhere to practise.
export const commands = model => model.here || model.scene.real === false;
export const can = (model, what) => commands(model) && !model.gone && (model.state?.can || []).includes(what);
export const limits = model => model.scene.choice?.limits || {};
export const things = (model, n = 2) => (model.scene.pipes ? "joint" : "corner") + (n === 1 ? "" : "s");
const sum = values => values.reduce((a, b) => a + b, 0);
const button = (what, look, says, more = "") => `<button class="f-do ${look}" data-order="${what}"${look === "n" ? " disabled" : ""}>${more}<span>${says}</span></button>`;

// The row under the site's menu: what flies next, and how the drone and its links are.
function strip(model) {
  const {state: s, scene} = model, here = commands(model), choice = {...scene.choice, ...model.wish}, free = can(model, "choose");
  const title = name => name === "practice" ? `Practice gates ${choice.number}` : name === "gates" ? "Gates in the setup file" : name === scene.choice?.track && scene.title ? scene.title : `Pipes: ${name}`;
  const options = (rows, on) => rows.map(([id, name]) => `<option value="${esc(id)}"${id === on ? " selected" : ""}>${esc(name)}</option>`).join("");
  const pick = (id, name, rows, on) => here
    ? `<label class="meta"><span>${name}</span><select id="${id}" data-pick="${id}"${free ? "" : " disabled"}>${options(rows, on)}</select></label>`
    : `<div class="meta"><span>${name}</span><b>${esc(rows.find(([row]) => row === on)?.[1] ?? "–")}</b></div>`;
  const tracks = (scene.tracks || []).map(name => [name, title(name)]);
  const laps = choice.plan === "hover" || !choice.plan ? "" : here
    ? `<label class="meta"><span>Laps</span><input id="laps" data-pick="laps" type="number" min="1" max="50" value="${choice.laps}"${free ? "" : " disabled"}></label>`
    : `<div class="meta"><span>Laps</span><b>${choice.laps}</b></div>`;
  const pilot = !scene.pilot ? "–" : (scene.pilot === "careful" ? "Careful, no racing" : scene.pilot) + (scene.real ? "" : ", stand-in");
  return `<div class="readings"><div class="f-next">${pick("track", "Track", tracks, choice.track)}${pick("plan", "Next flight", PLANS, choice.plan)}${laps}<div class="meta"><span>Pilot</span><b>${esc(pilot)}</b></div><div class="meta"><span>Flight</span><b>${s.flight ? String(s.flight).padStart(4, "0") : "–"}</b></div></div><div class="f-chips">${chips(model)}</div>${acts({simple: false, help: !s.motors})}</div>`;
}

// How good a number is: green, yellow or red.
export const by = (value, good, fair) => value >= good ? "g" : value >= fair ? "y" : "r";
function chips(model) {
  const {state: s} = model, video = s.video || {}, least = limits(model).volts || 3, none = ["–", "n"];
  const rows = [
    ["Radio", ...(real(s.link) ? [`${fix(s.link, 0)} %`, by(s.link, 70, 40)] : none)],
    ["Video", ...(real(video.rate) ? [`${video.rate} a second`, by(video.rate, 41, 21)] : none)],
    [model.scene.pipes ? "Joint finder" : "Gate finder", ...(video.things ? [`${video.things.length} ${things(model, video.things.length)}`, by(video.things.length, 3, 1)] : none)],
    ["Position", ...(real(s.doubt_cm) ? [`± ${fix(s.doubt_cm, 0)} cm`, by(-s.doubt_cm, -15, -30)] : none)],
    ["Battery", ...(real(s.volts) ? [`${fix(s.volts, 2)} V`, by(s.volts, least + 0.4, least + 0.15)] : none)],
    ["Flight log", s.motors ? "Recording" : s.state === "ready" ? "Ready" : "–", s.motors ? "g" : "n"]];
  rows.push(["Motors", ...(model.gone ? ["Unknown", "r"] : s.motors ? ["On", "y"] : ["Off", "n"])]);
  return rows.map(([name, value, look]) => `<div class="chip ${look}"><span>${name}</span><b>${esc(value)}</b></div>`).join("");
}

// The left column.
function banner(model) {
  const {state: s, gone} = model, name = gone ? "no answer" : s.state || "getting ready";
  const why = gone ? "The ground station's program has stopped answering. If a flight was on, it ends by itself." : s.why || "";
  return `<div class="ban ${gone ? "r" : LOOKS[name] || "n"}"><div><div class="st${name.length > 9 ? " m" : ""}">${esc(name)}</div><div class="tag">${gone ? "Motors unknown" : s.motors ? "Motors on" : "Motors off"}</div></div><div class="d">${esc(why)}</div></div>`;
}

function controls(model) {
  if (!commands(model)) return `<div class="p f-keys"><div class="h">You are watching</div><div class="note">The real drone can only be started, landed or stopped on the computer that flies it.</div></div>`;
  const over = can(model, "clear"), start = can(model, "start");
  const near = (model.state.checks || []).some(row => row.name === "Room" && !row.ok) ? button("room", "w", "Nobody is near the track", `<kbd>R</kbd>`) : "";
  const go = over ? button("clear", "w", "Next flight", `<kbd>Enter</kbd>`) : button("start", start ? "g" : "n", "Start", `<i style="width:${start ? Math.round(100 * model.held) : 0}%"></i><kbd class="hold">Hold<span>&nbsp;Space</span></kbd>`);
  return `<div class="f-keys">${button("stop", "r f-stop", "Stop motors", `<kbd>Esc</kbd>`)}<div class="f-two">${button("land", can(model, "land") ? "b" : "n", "Land", `<kbd>L</kbd>`)}${go}</div>${near}`
    + `<div class="note">Esc works in Training too, but only while this window is in front. ${model.here ? "If the page closes or the radio link drops, the motors stop by themselves, and the drone drops." : "If this page closes, or loses its connection for six seconds, the practice flight ends."}</div></div>`;
}

export const kv = (name, value) => `<div class="kv"><span>${name}</span><b>${esc(value)}</b></div>`;

function power(model) {
  const s = model.state, least = limits(model).volts || 3, at = v => 100 * Math.max(0, Math.min(1, (v - EMPTY_V) / (FULL_V - EMPTY_V)));
  const colour = real(s.volts) && s.volts < least + 0.15 ? RED_TEXT : INK;
  return `<div class="p f-power"><div class="h">Battery and radio<span>from the drone</span></div><div class="much"><div class="big" style="color:${colour}">${fix(s.volts, 2)} <small>V</small></div><div class="mid">${real(s.charge) ? `${fix(100 * s.charge, 0)} % left` : ""}</div></div>`
    + `<div class="bar"><i style="width:${real(s.volts) ? at(s.volts) : 0}%;background:${colour}"></i><s style="left:${at(least)}%;background:${RED_TEXT}"></s></div><div class="k">Red mark: motors stop at ${fix(least, 2)} V</div>`
    + kv("Used, by the pilot's reckoning", real(s.used_mah) ? `${s.used_mah} mAh` : "–") + kv("Link quality", real(s.link) ? `${fix(s.link, 0)} %` : "–") + kv("Tilt, as the drone says it", real(s.said_tilt) ? `${fix(s.said_tilt, 0)}°` : "–") + `</div>`;
}

function horizon(roll, pitch) {
  const d = Math.max(-57, Math.min(57, pitch * 0.8)), q = Math.sqrt(58 * 58 - d * d);
  return `<svg width="112" height="112" viewBox="-59 -59 118 118"><circle r="58" fill="${BLU}"/><g transform="rotate(${-roll})"><path d="M${-q} ${d}L${q} ${d}A58 58 0 ${d < 0 ? 1 : 0} 1 ${-q} ${d}Z" fill="#8A6A45"/><path d="M${-q} ${d}H${q}" stroke="#fff" stroke-width="2"/></g><path d="M-34 0H-12M12 0H34M0 -4V4" stroke="${YEL}" stroke-width="5"/><circle r="58" fill="none" stroke="${INK}" stroke-width="2"/></svg>`;
}

function stick(x, y, says) {
  const held = v => 34 * Math.max(-1, Math.min(1, v));
  return `<div class="f-stick"><svg width="84" height="84" viewBox="0 0 84 84"><rect x="1" y="1" width="82" height="82" fill="${PANEL}" stroke="${INK}" stroke-width="2"/><path d="M42 2V82M2 42H82" stroke="${LINE}"/><circle cx="${42 + held(x)}" cy="${42 - held(y)}" r="8" fill="${MAG}"/></svg><div class="k">${says}</div></div>`;
}

function attitude(model) {
  const s = model.state, [roll, pitch, yaw, throttle] = s.sticks || [0, 0, 0, 0];
  const one = (name, value) => `<div><div class="k">${name}</div><div class="mid">${value}</div></div>`;
  return `<div class="p f-tilt"><div class="h">Tilt and sticks<span>${fix(s.roll || 0, 0)}° roll, ${fix(s.pitch || 0, 0)}° pitch</span></div><div class="f-dials">${horizon(s.roll || 0, s.pitch || 0)}${stick(yaw, 2 * throttle - 1, "Yaw, throttle")}${stick(roll, pitch, "Roll, pitch")}</div>`
    + `<div class="f-three">${one("Speed", `${fix(s.speed)} m/s`)}${one("Height", `${fix(s.height, 2)} m`)}${one("Position error", real(s.doubt_cm) ? `${fix(s.doubt_cm, 0)} cm` : "–")}</div></div>`;
}

// The middle: what the drone sees, or where it is, as large as there is room.
function video(model) {
  const {state: s, scene} = model, seen = s.video || {}, health = s.health || {}, found = seen.things || [], blind = !s.picture;
  const [w, h] = scene.camera || [320, 240], standIn = scene.real === false, row = (s.checks || []).find(check => check.name === "Video");
  const marks = found.map(([x, y]) => `<rect x="${(x - 3.5).toFixed(1)}" y="${(y - 3.5).toFixed(1)}" width="7" height="7" fill="none" stroke="${blind ? YEL : "#fff"}" stroke-width="1"/>`).join("");
  const why = standIn ? `A stand-in only says what it found. The squares are the ${things(model)}.` : row?.fix || "The camera's pictures appear here as soon as the setup file is read and the receiver gives some.";
  const late = [];
  if (real(health.worst_ms)) late.push(`Sticks ${fix(health.loop_ms, 0)} ms late, ${fix(health.worst_ms, 0)} at worst`);
  if (real(health.dropped)) late.push(`${health.dropped} pictures dropped`);
  if (health.too_late) late.push(`${health.too_late} came too late to use`);
  return `<div class="f-view f-video"><canvas id="picture" width="${w}" height="${h}"></canvas><svg viewBox="0 0 ${w} ${h}">${marks}</svg>`
    + (blind ? `<div class="f-blind"><b>${standIn ? "No pictures from a stand-in" : "No video yet"}</b>${esc(why)}</div>` : "")
    + `<div class="f-tag tl">${standIn ? "From the stand-in" : "Live from the drone"}${real(seen.late_ms) ? `, ${seen.late_ms} ms old when they arrive` : ""}</div>${late.length ? `<div class="f-tag bl">${late.join(". ")}</div>` : ""}<div class="f-tag br">${found.length} ${things(model, found.length)} found${s.motors ? `, ${seen.used || 0} match the map` : ""}</div></div>`;
}

const SPIN = `<div class="spin"></div>`;
export const find = (mark, says) => `<div class="find">${mark}<div>${says}</div></div>`;
export const BAD = `<b class="bad">!</b>`, PLAIN = `<b></b>`;

function checks(model) {
  const rows = model.state.checks, left = rows.filter(row => !row.ok).length;
  const mark = row => row.ok ? `<div class="box g">${TICK}</div>` : row.waits ? SPIN : `<div class="box r">${CROSS}</div>`;
  const line = row => `<div class="chk${row.ok || row.waits ? "" : " ill"}">${mark(row)}<b>${esc(row.name)}</b><div>${esc(row.ok || row.waits || !row.fix ? row.says : row.fix)}</div></div>`;
  return `<div class="h">Before take-off<span>${left ? `${left} still to do` : "all there"}</span></div>${rows.map(line).join("")}`;
}

// What the last hover told of how late the drone obeys.
export function delay(told, here) {
  if (!told) return "";
  const loop = fix(1000 * told.loop_s, 0), unsure = fix(told.unsure_ms, 0);
  if (told.state === "working") return find(SPIN, "Working out from this hover how late the drone obeys. That takes a few minutes.");
  if (told.state === "failed") return find(BAD, `How late it obeys couldn't be worked out: ${esc(told.why)}`);
  if (told.state === "vague") return find(BAD, `This hover says too little about how late the drone obeys: ${loop} ms, but only to about ${unsure} ms. Nothing is changed. Fly another hover.`);
  if (told.state === "saved") return find(PLAIN, `loop_s = ${esc(told.loop_s)} is in the setup file now. The file as it was is kept beside it, ending in .before.`);
  const was = real(told.was_s) ? `. The setup file says ${fix(1000 * told.was_s, 0)} ms` : "";
  return find(PLAIN, `It obeys <b>${loop} ms</b> after the sticks are sent, to about ${unsure} ms${was}. ${here ? `<button class="mk" data-order="save-delay">Write it to the setup file</button>` : ""}`);
}

const findings = rows => (rows || []).map(row => find(row.bad ? BAD : PLAIN, row.bad ? `<b>${esc(row.what)}</b>` : esc(row.what))).join("");

function ended(model) {
  const s = model.state, last = s.last || {}, laps = s.laps || [];
  const flown = laps.length ? find(PLAIN, `Laps: <b>${laps.map(t => t.toFixed(2)).join(", ")}</b> s${real(s.best_three) ? `. Best three in a row: <b>${s.best_three.toFixed(2)}</b> s` : ""}`) : "";
  return `<div class="h">Why it ended<span>${last.name ? `${fix(last.seconds)} s in the air` : "no log was written"}</span></div><div class="say">${esc(last.happened)}</div>${last.look_at ? `<div>${esc(last.look_at)}</div>` : ""}${flown}${findings(last.findings)}`
    + (last.film ? find(PLAIN, `Its video is kept as ${esc(last.film)}, beside the log.`) : "") + delay(s.delay, model.here) + (last.next ? find(`<b class="next">&gt;</b>`, `<b>${esc(last.next)}</b>`) : "");
}

function laps(model) {
  const {state: s, scene} = model, rows = s.laps || [], want = scene.choice?.laps || rows.length, shown = Math.max(want, rows.length);
  const flying = s.motors && real(s.this_lap), best = rows.length ? Math.min(...rows) : null, slowest = Math.max(...rows, 0.1), low = Math.min(...rows, slowest) * 0.8;
  const bars = Array.from({length: shown}, (_, i) => {
    const t = rows[i], high = real(t) ? (t - low) / (slowest - low || 1) * 64 + 10 : 3;
    const colour = !real(t) ? (i === rows.length && flying ? YEL : OFF) : t === best ? GRN : INK;
    return `<div><b>${real(t) && shown <= 14 ? t.toFixed(2) : ""}</b><i style="height:${high.toFixed(0)}px;background:${colour}"></i><span>${i + 1}</span></div>`;
  }).join("");
  const cell = (name, value, look = "") => `<div class="cell ${look}"><div class="k">${name}</div><div class="big">${value}</div></div>`;
  const own = s.own_map, says = own && !own.whole ? `Finding gates: ${own.gates.length} found, ${own.sure.filter(Boolean).length} of them sure` : `${want} to fly`;
  const records = Object.entries(scene.records || {}).map(([who, t]) => `${esc(who)} <b>${(+t).toFixed(2)}</b>`).join(" &nbsp; ");
  // The careful pilot comes down on its start spot before it is back at gate 1.
  const untimed = scene.choice?.plan === "slow" ? " A lap is timed from gate 1 to gate 1. The last slow lap ends with the landing instead, so it gets no time." : "";
  return `<div class="h">Laps<span>${says}</span></div><div class="cells">${cell(flying ? `This lap, lap ${rows.length + 1}` : "This lap", flying ? fix(s.this_lap, 2) : "–", flying ? "y" : "n")}${cell("Last lap", fix(rows.at(-1), 2))}${cell("Best lap", fix(best, 2))}${cell("Best three in a row", fix(s.best_three, 2), real(s.best_three) ? "b" : "n")}</div>`
    + `<div class="f-bars">${bars}</div><div class="note">${records ? `Three-lap times to beat: ${records}` : "No times to beat are known for this track."}${untimed}</div>`;
}

const under = model => `<div class="p f-under">${model.state.ended ? ended(model) : model.state.checks && !model.state.motors ? checks(model) : laps(model)}</div>`;

// The track from above and from the side. A room that is longer to the north
// than to the east is drawn lying down.
export function projection(scene, w, h, pad = 14) {
  const [n0, n1, e0, e1] = scene.view || ROOM, turned = n1 - n0 > e1 - e0;
  const across = turned ? n1 - n0 : e1 - e0, down = turned ? e1 - e0 : n1 - n0;
  const k = Math.min((w - 2 * pad) / across, (h - 2 * pad) / down), cx = w / 2, cy = h / 2, nm = (n0 + n1) / 2, em = (e0 + e1) / 2;
  const at = (n, e) => turned ? [cx + (n - nm) * k, cy + (e - em) * k] : [cx + (e - em) * k, cy - (n - nm) * k];
  const [w0, w1, w2, w3] = scene.walls || scene.view || ROOM, a = at(w0, turned ? w2 : w3), b = at(w1, turned ? w3 : w2);
  const room = `x="${Math.min(a[0], b[0])}" y="${Math.min(a[1], b[1])}" width="${Math.abs(b[0] - a[0])}" height="${Math.abs(b[1] - a[1])}"`;
  return {at, k, across, down, cx, cy, room, left: cx - across * k / 2, top: cy - down * k / 2};
}
const line = points => points.length < 2 ? "" : "M" + points.map(p => p.map(v => v.toFixed(1)).join(" ")).join("L");
export const seenFrom = (points, at) => line(points.map(p => at(p[0], p[1])));

export function gateMarks(scene, gates, pr, sure) {
  const half = (scene.board_m || 0.6) / 2;
  return gates.map(([n, e, , heading], i) => {
    const sn = -Math.sin(heading) * half, se = Math.cos(heading) * half, colour = !sure || sure[i] ? INK : GREY;
    const a = pr.at(n - sn, e - se), b = pr.at(n + sn, e + se), ahead = pr.at(n + Math.cos(heading) * 0.45, e + Math.sin(heading) * 0.45);
    return `<path d="${line([a, b])}" stroke="${colour}" stroke-width="5"/><path d="${line([pr.at(n, e), ahead])}" stroke="${colour}" stroke-width="2"/><circle cx="${a[0]}" cy="${a[1]}" r="5" fill="${MAG}"/><circle cx="${b[0]}" cy="${b[1]}" r="5" fill="${MAG}"/>`;
  }).join("");
}

// The gates' numbers, outside of the track. Gates of a circuit can share an opening.
function numbers(gates, pr, next) {
  const places = new Map();
  gates.forEach((gate, i) => {
    const key = `${gate[0].toFixed(1)} ${gate[1].toFixed(1)}`;
    places.set(key, {at: pr.at(gate[0], gate[1]), names: [...places.get(key)?.names || [], i + 1]});
  });
  const all = [...places.values()], mx = sum(all.map(p => p.at[0])) / all.length, my = sum(all.map(p => p.at[1])) / all.length;
  return all.map(({at: [gx, gy], names}) => {
    const text = names.join(", "), w = 9 * text.length + 8, away = Math.hypot(gx - mx, gy - my) || 1, on = names.includes(next);
    const x = gx + (gx - mx) / away * (w / 2 + 14), y = gy + (gy - my) / away * 24 + 20;
    return `<rect x="${x - w / 2}" y="${y - 30}" width="${w}" height="20" fill="${on ? YEL : PANEL}"/><text x="${x}" y="${y - 15}" text-anchor="middle" fill="${on ? BLACK : INK}">${text}</text>`;
  }).join("");
}

// The drone from above, as an arrow that points where it does. `drone` is where it is and its heading.
export function arrow(pr, drone, colour, size = 1) {
  const [x, y] = pr.at(drone[0], drone[1]), turn = drone[2] * Math.PI / 180, to = pr.at(drone[0] + Math.cos(turn), drone[1] + Math.sin(turn));
  return `<g transform="translate(${x} ${y}) rotate(${Math.atan2(to[0] - x, y - to[1]) * 180 / Math.PI}) scale(${size})"><circle r="19" fill="${YEL}" fill-opacity="0.45"/><path d="M0 -17L12 13L0 6L-12 13Z" fill="${colour}" stroke="${PANEL}" stroke-width="2"/></g>`;
}

function fromAbove(model, w, h, drone, gates, sure) {
  const {state: s, scene} = model, pr = projection(scene, w, h), {left, top, k, across, down} = pr, trail = s.trail || [];
  let grid = "";
  for (let m = Math.ceil(-across / 2); m <= across / 2; m++) grid += `M${pr.cx + m * k} ${top}V${top + down * k}`;
  for (let m = Math.ceil(-down / 2); m <= down / 2; m++) grid += `M${left} ${pr.cy + m * k}H${left + across * k}`;
  let o = `<svg viewBox="0 0 ${w} ${h}"><rect ${pr.room} fill="${GROUND}"/><path d="${grid}" stroke="${FAINT}"/><rect ${pr.room} fill="none" stroke="${INK}" stroke-width="2"/>`;
  if (scene.line) o += `<path d="${seenFrom(scene.line, pr.at)}Z" fill="none" stroke="${BLU_TEXT}" stroke-width="3" stroke-opacity=".55"/>`;
  for (const pipe of scene.pipes || []) o += `<path d="${seenFrom(pipe, pr.at)}" stroke="${INK}" stroke-width="5"/>`;
  for (const joint of scene.joints || []) { const [x, y] = pr.at(joint[0], joint[1]); o += `<circle cx="${x}" cy="${y}" r="6" fill="${MAG}"/>`; }
  if (!scene.pipes) o += gateMarks(scene, gates, pr, sure);
  o += `<path d="${seenFrom(trail, pr.at)}" fill="none" stroke="${scene.pipes ? YEL : BLU_TEXT}" stroke-width="3"/>` + numbers(gates, pr, s.motors && real(s.next_gate) ? s.next_gate + 1 : 0);
  if (drone) o += arrow(pr, drone, LOOKS[s.state] === "r" ? RED : INK);
  return o + "</svg>";
}

function fromSide(model, w, h, above, drone, gates) {
  const {state: s, scene} = model, pr = projection(scene, w, above), floor = h - 10, k = Math.min(pr.k, (h - 16) / (scene.ceiling_m || 2.5));
  const at = p => [pr.at(p[0], p[1])[0], floor + p[2] * k], ends = `H${pr.left + pr.across * pr.k}`;
  let o = `<svg viewBox="0 0 ${w} ${h}"><path d="M${pr.left} ${floor}${ends}" stroke="${INK}" stroke-width="2"/><path d="M${pr.left} ${floor - k}${ends}" stroke="${FAINT}"/><text class="m" x="${pr.left + 4}" y="${floor - k - 5}" fill="${SOFT}">1 m</text>`;
  for (const pipe of scene.pipes || []) o += `<path d="${line(pipe.map(at))}" stroke="${INK}" stroke-width="4"/>`;
  for (const joint of scene.joints || []) { const [x, y] = at(joint); o += `<circle cx="${x}" cy="${y}" r="5" fill="${MAG}"/>`; }
  if (!scene.pipes) for (const gate of gates) { const [x, y] = at(gate); o += `<rect x="${x - 4}" y="${y - 4}" width="8" height="8" fill="${MAG}"/>`; }
  o += `<path d="${line((s.trail || []).map(at))}" fill="none" stroke="${scene.pipes ? YEL : BLU_TEXT}" stroke-width="3"/>`;
  if (drone) o += `<circle cx="${pr.at(drone[0], drone[1])[0]}" cy="${floor - drone[3] * k}" r="8" fill="${INK}" stroke="${YEL}" stroke-width="4"/>`;
  return o + "</svg>";
}

function gateStrip(model) {
  const s = model.state, n = s.gates || (model.scene.gates || []).length;
  if (!n) return `<div class="note">No gates are known yet.</div>`;
  const now = s.splits || [], before = s.last_splits || [];
  return `<div class="f-gates">${Array.from({length: n}, (_, i) => {
    const next = s.motors && i === s.next_gate, flown = s.passed && (i === 0 || i <= now.length), t = i ? now[i - 1] ?? before[i - 1] : null;
    return `<div class="${next ? "y" : flown ? "g" : "n"}"><b>${i + 1}</b><span>${n > 14 ? "" : next ? "next" : fix(t, 2)}</span></div>`;
  }).join("")}</div>`;
}

function map(model) {
  const {state: s, scene} = model, own = s.own_map, gates = own ? own.gates : scene.gates || [];
  const drone = s.place ? [s.place[0], s.place[1], s.heading || 0, s.height || 0] : null;
  const says = own ? (own.whole ? "its own map, finished" : "its own map, so far") : `${gates.length} gates, map given`;
  return `<div class="f-view f-map">${fromAbove(model, 640, 400, drone, gates, own?.sure)}${fromSide(model, 640, 90, 400, drone, gates)}<div class="f-tag tl">Where it believes it is</div><div class="f-tag right">${says}</div></div>`;
}

// What the large picture can show, each on the key of its place.
export const VIEWS = [["camera", "Camera", video], ["track", "Track from above", map]];
function stage(model) {
  const [on, , shows] = VIEWS.find(([id]) => id === model.view) || VIEWS[0];
  const tabs = VIEWS.map(([id, name], i) => `<button class="${id === on ? "on" : ""}" data-view="${id}" aria-pressed="${id === on}"><i>${i + 1}</i>${name}</button>`).join("");
  return `<div class="f-stage"><div class="seg f-views" role="group" aria-label="What the large picture shows">${tabs}</div>${shows(model)}${gateStrip(model)}</div>`;
}

// Said over the page while a drone is in the air and its keys go to another window.
export const DEAF = "Esc and L don't reach this page now: another window is in front. Click anywhere here.";
export const deaf = model => !!model.deaf && commands(model) && !!model.state?.motors;

const EVENTS = {good: GRN, bad: RED, live: YEL, plain: GREY};
const log = model => `<div class="p f-log"><div class="h">What happened${commands(model) ? `<button class="mk" data-copy="report">${model.copied ? "Copied" : "Copy report"}</button>` : ""}</div><div class="scroll" data-keep="happened">${(model.state.events || []).map(e => `<div class="ev"><div class="t">${esc(e.at)}</div><div class="dot" style="background:${EVENTS[e.kind] || GREY}"></div><div>${esc(e.what)}</div></div>`).join("")}</div></div>`;

// The flights that are over, from the station's folder of logs.
const when = flight => new Date(flight.written).toLocaleString("en-GB", {day: "numeric", month: "short", hour: "2-digit", minute: "2-digit"});
const ending = flight => flight.good ? `${flight.laps.length} laps, ${flight.ended}` : flight.ended.charAt(0).toUpperCase() + flight.ended.slice(1);

function curve(name, says, values, colour, flight) {
  const w = 640, h = 64, ok = values.filter(real), lo = Math.min(...ok), span = Math.max(...ok) - lo || 1, total = flight.seconds || 1;
  const points = values.map((v, i) => real(v) ? [i / (values.length - 1) * w, h - 4 - (v - lo) / span * (h - 8)] : null).filter(Boolean);
  const starts = (flight.lap_starts || []).map(t => `M${t / total * w} 0V${h}`).join("");
  return `<div class="f-curve"><div><b>${name}</b><div class="k">${ok.length ? says : "not known"}</div></div><svg viewBox="0 0 ${w} ${h}" preserveAspectRatio="none"><rect width="${w}" height="${h}" fill="${GROUND}"/><path d="${starts}" stroke="${LINE}"/><path d="${line(points)}" fill="none" stroke="${colour}" stroke-width="2"/></svg></div>`;
}

function flown(model, flight) {
  if (!flight) return "";
  const best = flight.laps.length ? Math.min(...flight.laps) : null, pr = projection(model.scene, 640, 400), why = flight.diagnosis;
  const cell = (name, value, look = "") => `<div class="cell ${look}"><div class="k">${name}</div><div class="${look ? "mid" : "big"}">${value}</div></div>`;
  const most = (values, digits) => fix(Math.max(...values.filter(real)), digits), volts = flight.volts.filter(real);
  const rows = flight.rows.map((row, i) => `<div class="tr"><span>${i + 1}</span><b class="${row.s === best ? "good" : ""}">${row.s.toFixed(2)} s</b><span>${row.speed.toFixed(1)} m/s</span><span>${row.doubt_cm} cm</span></div>`).join("");
  return `<div class="col f-flown"><div class="p"><div class="h">${when(flight)}<span>${esc(flight.name)}</span></div><div class="cells">${cell("How it ended", esc(ending(flight)), "lead")}${cell("Best lap", fix(best, 2))}${cell("Best three in a row", fix(flight.best_three, 2))}${cell("In the air", `${fix(flight.seconds)} <small>s</small>`)}</div></div>`
    + `<div class="f-both"><div class="p f-whole"><div class="h">The whole flight<span>lines are the starts of laps</span></div>${curve("Speed", `up to ${most(flight.speed, 1)} m/s`, flight.speed, INK, flight)}${curve("Position error", `up to ${most(flight.doubt_cm, 0)} cm`, flight.doubt_cm, MAG, flight)}${curve("Battery", `down to ${fix(Math.min(...volts), 2)} V`, flight.volts, GRN_TEXT, flight)}<div class="h">Lap by lap<span>time, typical speed, typical position error</span></div><div class="f-laps">${rows || `<div class="note">It didn't finish a lap.</div>`}</div></div>`
    + `<div class="p f-where"><div class="h">Where it flew<span>by its own reckoning</span></div><svg viewBox="0 0 640 400"><rect ${pr.room} fill="${GROUND}" stroke="${INK}" stroke-width="2"/>${gateMarks(model.scene, flight.map, pr)}<path d="${seenFrom(flight.path, pr.at)}" fill="none" stroke="${BLU_TEXT}" stroke-width="2"/></svg><div class="h">Why it ended</div><div class="nm">${esc(why.happened)}</div><div>${esc(why.look_at)}</div>${findings(why.findings)}${why.events.map(e => `<div class="ev"><div class="t">${e.t.toFixed(2)} s</div><div>${esc(e.what)}</div></div>`).join("")}${flight.film ? find(PLAIN, `Video: ${esc(flight.film)}`) : ""}</div></div></div>`;
}

function past(model) {
  const {list, open} = model.past;
  const row = f => `<button class="pick${f.name === open?.name ? " on" : ""}" data-flight="${esc(f.name)}"><div class="dot" style="background:${f.good ? GRN : f.ended === "stopped by hand" ? YEL : RED}"></div><div class="who"><b>${when(f)}, ${f.source === "real" ? "real drone" : "stand-in"}${f.plan ? `, ${esc(f.plan)}` : ""}</b><div>${esc(ending(f))}</div></div><div class="mid">${f.laps.length ? Math.min(...f.laps).toFixed(2) : "–"}</div></button>`;
  return `<div class="f-past"><div class="p list"><div class="h">Past flights<span>${list.length} in the log folder</span></div><div class="scroll" data-keep="flights">${list.map(row).join("") || `<div class="note">No flights yet. Every flight is written here.</div>`}</div></div>${flown(model, open)}</div>`;
}

// All of it, once there is a station that answers.
export function fly(model) {
  if (model.past) return strip(model) + past(model);
  return `${strip(model)}<div class="f-deck"><div class="f-one">${banner(model)}${controls(model)}${power(model)}${attitude(model)}</div><div class="f-mid">${stage(model)}</div><div class="f-right">${under(model)}${log(model)}</div></div>`;
}

// What the block of Fly in the site's menu holds: while Fly is open its own screens, and in every
// other part of the page Land and Stop, for as long as the motors run.
// The settings would hide the stop, and nothing in them can be changed in the air: they wait.
export const screens = model => !model.state || !commands(model) ? "" : [["settings", "Flight settings", model.set, model.state.motors], ...(model.simple ? [] : [["past", "Past flights", model.past]])]
  .map(([id, name, on, off]) => `<button class="tab${on ? " on" : ""}" data-open="${id}" aria-expanded="${!!on}"${off ? " disabled" : ""}>${name}</button>`).join("");
export const keys = model => !model.state || !commands(model) ? "" : `${button("land", can(model, "land") ? "b" : "n", "Land", `<kbd>L</kbd>`)}${button("stop", "r f-stop", "Stop motors", `<kbd>Esc</kbd>`)}`;
