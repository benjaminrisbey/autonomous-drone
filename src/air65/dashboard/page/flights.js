// The page that plays flights: it draws one in the space it was flown in, live, and round that what
// was so at the moment that is shown. Beside it are all flights there are, which flight-list.js keeps.
// What is said of the flight is in flight-parts.js; nothing here knows what that looks like.

import {Flown} from "./blackbox.js";
import {resizable} from "./boxes.js";
import {detailed} from "./details.js";
import {toast} from "./dialogs.js";
import {gates, motors, sticks, turns} from "./dials.js";
import {esc} from "./draw.js";
import {drawings} from "./drawings.js";
import {by} from "./finding.js";
import {Run, quickly} from "./flight.js";
import {listing, when} from "./flight-list.js";
import {against, beside, doing, drawn, filed, laps, left, lines, moment, over, passed, plots, power, score, seen, sees, thinks, volts, went, whole, wholes, why} from "./flight-parts.js";
import {attendTo, state} from "./heading.js";
import {Hologram} from "./hologram.js";
import {icon} from "./icons.js";
import {logs} from "./logs.js";
import {VIEWS, Viewpoint, path, see} from "./look.js";
import {ASKED, DRONE, SIMULATED, compared, curves, most} from "./motion.js";
import {remember} from "./parts.js";
import {show} from "./patch.js";
import {button, end, head, plate, tabs} from "./plates.js";
import {reading} from "./reading.js";
import {NO_3D, Scene} from "./scene.js";
import {shell} from "./shell.js";
import {placed, timeline} from "./timeline.js";
import {length} from "./vectors.js";

const $ = id => document.getElementById(id);
const PACES = [.1, .25, .5, .75, 1, 1.5, 2, 4];  // times as fast as it was flown
const BEHIND_S = 1.6;  // of the way it came
const LATELY_S = .5, LATELY = 14;  // of the sticks' way, and in how many pieces
const [OWN_PAINT, OTHERS] = [[.071, .769, .910], [.725, .659, 1]];  // of a way that has no speed's colours
const HOLD_S = .35;  // a step that is held goes on after so long, and then ever quicker
const REST_S = 1;  // how long a flight stands still at its end before it begins again
const BATTERY = {least: 14, lap: 9};  // percent: when it has to land, and what a racing lap takes, an estimate
const ONE_COLUMN = matchMedia("(max-width: 1099px)"), PHONE = matchMedia("(max-width: 699px)");  // as in site.css
const TABS = [["laps", "Laps"], ["movement", "Movement"], ["whole", "Whole flight"], ["seen", "Seen"], ["text", "Text"]];
const OF_BOX = ["movement", "text"];  // a blackbox file has no track, and so no laps, and no camera
const say = (id, text) => { const node = $(id); if (node.textContent !== text) node.textContent = text; };
const ask = async (path, as = "json") => { const answer = await fetch(path); if (!answer.ok) throw new Error(`${answer.status}`); return answer[as](); };

let run = null, key = null, other = null, rival = "", time = 0, rate = 1, playing = false, last = 0, stale = true, rested = 0, stepping = null;
let scene = null, hologram = null, look = null, tab = "laps", held = "", human = null, curved = [], hand = null, room = null;
let point = new Viewpoint();
const keys = new Set();
const list = listing({
  playing: () => ({key, against: other && rival}),
  open: chosen => start(chosen),
  compare: (one, two) => start(one, 0, two),
});

// ---- The clock. A flight begins again when it is over.

function tick(now) {
  const passed = Math.min(.1, (now - last) / 1000);
  last = now;
  const down = (more, less) => keys.has(more) - keys.has(less);
  if (run && walks(down("KeyW", "KeyS"), down("KeyD", "KeyA"), down("KeyE", "KeyQ"), passed)) stale = true;
  if (run && playing && held !== "line" && $("one").offsetParent) {
    if (time < run.seconds) { time = Math.min(run.seconds, time + passed * rate); rested = 0; stale = true; }
    else if ((rested += passed) > REST_S) { [time, rested, stale] = [0, 0, true]; point.jumps = true; }
  }
  if (run && stepping && (stepping.held += passed) > HOLD_S) {
    stepping.due += passed * quickly(stepping.held - HOLD_S, stepping.fine);
    const steps = Math.floor(stepping.due);
    stepping.due -= steps;
    if (steps) go(run.step(time, stepping.way * steps, stepping.fine));
  }
  if (run && stale) { stale = false; paint(passed); }
  requestAnimationFrame(tick);
}

function play(on) {
  playing = on;
  stale = true;
  show($("go"), `<span class="cut">${icon(on ? "pause" : "play")}</span>${end("Space")}`);
  $("go").setAttribute("aria-label", on ? "Pause" : "Play");
  if (!on) address();
}

function go(to) {
  to = Math.max(0, Math.min(run.seconds, to));
  if (Math.abs(to - time) > .3) point.jumps = true;
  [time, stale] = [to, true];
}
function step(to) { play(false); go(to); address(); }

// One frame: to the picture of the drone's camera that came next, or before. Or, if it is to be
// `fine`, one millisecond. Held, it runs on, and ever quicker.
function hold(way, fine) { step(run.step(time, way, fine)); stepping = {way, fine, held: 0, due: 0}; }
function letGo() { if (stepping) { stepping = null; address(); } }

// A lap back goes to where this one began, or to the one before if that was only just now.
function lap(way) {
  const {crossings} = run, n = run.told.laps.length;
  if (way > 0) go(crossings.find((x, i) => i < n && x > time + .05) ?? run.finish);
  else go(crossings.findLast((x, i) => i < n && x < time - .6) ?? 0);
  address();
}

function pace(to) {
  rate = to;
  $("pace").value = String(to);
}
const quicker = by => pace(PACES[Math.max(0, Math.min(PACES.length - 1, PACES.indexOf(rate) + by))]);

// ---- What the browser keeps for the next visit, where it keeps anything: from where the flight is
// looked at, which holds for the next one too, and what is shown under it.

const keep = (what, value) => { try { localStorage.setItem(`flights ${what}`, value); } catch { /* it is as at first again then */ } };
function kept() {
  try {
    const [name] = JSON.parse(localStorage.getItem("flights view") || "[]"), had = localStorage.getItem("flights tab");
    if (VIEWS.includes(name)) point = new Viewpoint(name);
    if (TABS.some(([id]) => id === had)) tab = had;
  } catch { /* nothing was kept */ }
}

function choose(name) {
  if (run.box && name === "On board") return;  // a blackbox file has no camera
  if (name !== point.view) point.go(name);
  chosen();
}
function chosen() {
  point.jumps = true;
  keep("view", JSON.stringify([point.view]));
  views();
  stale = true;
}
function walks(ahead, right, up, passed) {
  if (!ahead && !right && !up) return false;
  if (point.view === "On board") choose("Free");
  const was = point.view;
  point.walk([ahead, right, up], passed, keys.has("ShiftLeft"));
  if (was !== point.view) chosen();
  return true;
}

// From on board, what the camera took is the large picture, and the room is beside it. Where its
// pictures weren't kept, the large one is that room through its lens.
const aboard = () => point.view === "On board" && !run?.box, filmed = () => Boolean(run?.told.sheets), swapped = () => aboard() && filmed();
function views() {
  const some = VIEWS.filter(name => !run?.box || name !== "On board");
  show($("views"), tabs(some.map(name => [name, name]), point.view, "view", "From where to look"));
  $("eye").classList.toggle("stage", aboard() || !run?.box && Boolean(scene?.room));
  const [large, little] = swapped() ? [$("lens"), $("world")] : [$("world"), $("lens")];
  if (large.parentNode !== $("eye")) $("eye").prepend(large);
  if (little.parentNode !== $("small")) $("small").append(little);
  if (run && !run.box) furnish();
}

const kinds = () => TABS.filter(([id]) => !run?.box || OF_BOX.includes(id));
const shown = () => kinds().some(([id]) => id === tab) ? tab : kinds()[0][0];
function turnTo(name) {
  tab = name;
  keep("tab", name);
  arrange();
}
function arrange() {
  const on = shown();
  show($("tabs"), `<h2 class="tag orange">Flight</h2><i class="hatch orange"></i>${tabs(kinds(), on, "tab", "More of the flight")}`);
  for (const part of $("under").children) part.hidden = part.dataset.of !== on;
  lines.on = -1;
  if (run) line();
  stale = true;
}

// Whether the list is seen where it has no room beside the flight: there it takes its place.
function showList(on) {
  $("scr").classList.toggle("listed", on);
  show($("picker"), `<span>${on ? "Back to the flight" : "All flights"}</span>${end(on ? "back" : "next")}`);
  $("picker").setAttribute("aria-expanded", String(on));
  if (on) { play(false); reread(); }
  stale = true;
}

// The flight and the moment stand in the address, so that one comes back to them.
const place = () => `#run=${encodeURIComponent(key)}&t=${time.toFixed(3)}${other ? `&with=${encodeURIComponent(rival)}` : ""}`;
function address() { if (key && !(ONE_COLUMN.matches && $("scr").classList.contains("listed"))) history.replaceState(null, "", place()); }
const asked = () => { const said = new URLSearchParams(location.hash.slice(1)); return {run: said.get("run"), t: Number(said.get("t")) || 0, pilot: said.get("pilot"), other: said.get("with")}; };

// ---- What stands still while a flight plays.

// Which flight it is, on the box that every page chooses with: a press on it, or c, opens the cards.
const picks = (of, at) => `<button class="choice first" data-open="cards" aria-haspopup="dialog" title="Pick another flight: c"><span class="cut">${esc(of)}</span><b class="big cut">${esc(at)}</b><kbd>C</kbd></button>`;
const told = r => ({name: r ? list.name(r.track) : "", when: r ? when(r) : ""});
function plated() {
  if (!run) return;
  const r = list.find(key), {name, when: at} = told(r || {track: run.told.track?.title || "", written: "", at: 0});
  const pilot = run.box ? "" : by(run.told) || run.told.pilot, how = run.logged ? run.told.source.toLowerCase() : run.box ? "" : "simulated";
  show($("state"), plate({...went(run, {name, when: "", by: ""}), says: ""}) + picks(["Flight", pilot, how].filter(Boolean).join(", "), (r && at) || "Not in the list"));
}

function still() {
  const {told} = run, box = Boolean(run.box);
  $("scr").classList.remove("blank", "waits", "unflown");
  $("scr").classList.toggle("box", box);
  $("blank").hidden = true;
  plated();
  say("total", `of ${run.seconds.toFixed(1)} s`);
  show($("t-lines"), lines(run));
  say("a-says", told.lens?.tilt_deg ? `camera ${Math.round(told.lens.tilt_deg)}°` : "");
  say("s-says", `${Math.round(1 / told.dt)} a second`);
  curved = whole(run);
  show($("whole"), wholes(curved));
  $("volts").hidden = !run.rows.volts || !box && !run.logged;
  if (box) {
    show($("score"), `${head("Against the simulator", "lilac")}<div class="in">${against(told)}</div>`);
    show($("camera"), `${head("File", "indigo")}<div class="in">${filed(run)}</div>`);
    return;
  }
  human = Math.min(...Object.entries(told.track.records).filter(([name]) => /human/i.test(name)).map(([, s]) => s));
  if (!Number.isFinite(human)) human = null;
  const scored = score(told.verdict);
  show($("score"), run.failed ? `${head("Why", "red", told.verdict.most ? `score ${told.verdict.points}` : "")}${why(run.causes)}` : `${head("Score", "green", scored.says)}${scored.body}`);
  $("seen").getContext("2d").clearRect(0, 0, 320, 240);
  $("unseen").hidden = filmed();
  say("unseen", run.logged && (!told.hall || /simulated/i.test(told.hall)) ? "Only the best and the newest flight of a track get pictures, a while after they were flown" : "Its pictures were not kept");
}
// The panel of the camera is another one for a file that has none, so it is put back for the next.
const CAMERA = [...$("camera").childNodes];
const restored = () => { if (!$("camera").contains(CAMERA[0])) { $("camera").replaceChildren(...CAMERA); $("camera").said = null; } };

// Which other flight it is held against.
function versus() {
  const like = run.box ? [] : list.like(key);
  if (!other) show($("against"), like.length ? `<select id="f-with" aria-label="Compare with"><option value="">Compare with</option>${like.map(r => `<option value="${esc(r.key)}">${esc([by(r), when(r), r.best_s ? `${r.best_s.toFixed(2)} s` : ""].filter(Boolean).join(", "))}</option>`).join("")}</select>` : "");
}
async function compare(chosen) {
  other = null;
  rival = chosen;
  try {
    if (chosen) other = new Run(await ask(`/flights/run?run=${encodeURIComponent(chosen)}`));
  } catch (error) { toast(`That flight could not be read (${error.message})`, "no"); }
  versus();
  list.draw();
  line();
  address();
  stale = true;
}
const otherName = () => { const r = list.find(rival); return [by(other.told) || other.told.pilot, other.logged ? other.told.source.toLowerCase() : "simulated", r && when(r)].filter(Boolean).join(", "); };

// The line of time is drawn once for a flight and a width.
function line() {
  const box = $("line"), wide = box.clientWidth;
  if (!wide || !run) return;
  box.innerHTML = timeline(run, wide, {other});
  box.setAttribute("aria-valuemax", run.seconds.toFixed(1));
  hand = {...placed(run, wide), flown: box.querySelector("clipPath rect"), hand: box.querySelector("#hand"), stages: [...box.querySelectorAll("[data-stage]")]};
  if (run.failed) {
    const {causes} = run, first = causes[0], end = causes.at(-1);
    box.insertAdjacentHTML("beforeend", `<div class="broke-at" style="left:${(hand.end + 16).toFixed(0)}px" title="${esc(run.told.verdict.reason)}"><b class="big">${esc(end.says)}</b>${first === end ? "" : `<span class="cut">${esc(first.says)}</span>`}</div>`);
    // On a phone there may be no room for it behind the end, and it stands before it.
    const says = box.lastElementChild, word = says.firstElementChild;
    if (word.scrollWidth > word.clientWidth) says.style.cssText = `right:${(wide - hand.end + 8).toFixed(0)}px`;
  }
}

// ---- What changes with every moment.

const under = name => !$("under").querySelector(`[data-of="${name}"]`).hidden;

function paint(passed = 0) {
  if (!$("one").offsetParent) return;
  const {rows} = run, i = run.frame(time), now = run.state(time), stand = run.laps(time), homing = !run.box && run.homing(time), next = run.box || homing || stand.over ? -1 : rows.gate[i];
  const picture = run.box ? null : run.picture(time);
  world(now, next, passed, picture);
  say("doing", doing(run, time, stand));
  show($("over"), over(run, time, {next, speed: length(now.velocity), height: Math.max(0, -now.position[2])}));
  if (other) show($("against"), beside(run, other, otherName(), time));
  clock();
  if (under("movement")) turning();
  if (under("text")) text(i);
  if ($("numbers").offsetParent) numbers(i, picture);
  if (run.box) { show($("gates"), `${head("Motors", "cyan", "drone, simulator")}<div class="in">${compared(rows, i)}</div>`); return; }
  show($("gates"), `${head("Gates", "lime", `${run.gates} in a lap`)}${gates(gatesNow(stand, next))}`);
  if (under("laps")) show($("laps"), laps(run, stand, {human, other, otherName: other ? otherName() : ""}));
  if (under("seen")) { show($("sees"), sees(run, i, picture)); show($("thinks"), thinks(run, i, rows.doubt?.[i] ?? 0)); }
}
const gatesNow = (stand, next) => passed(run, time, stand, next, other);

// What the column at the right tells of this moment.
function numbers(i, picture) {
  const {rows} = run, tilt = run.tilt(time), turned = run.box ? rows.rate : rows.turned;
  hologram?.draw(run.state(time).attitude);
  show($("n-power"), `${(100 * rows.sticks[i][3]).toFixed(0)}<small>%</small>`);
  say("n-tilt", `${Math.round(tilt.lean)}°`);
  show($("turns"), turns(tilt, turned && length(turned[i])));
  const from = run.frame(time - LATELY_S), each = Math.max(1, Math.floor((i - from) / LATELY));
  show($("both"), sticks([...rows.sticks.slice(from, i).filter((_, k) => k % each === 0), rows.sticks[i]]));
  if (run.box) show($("power"), drawn(run, i));
  else {
    show($("power"), power(run, i) + (rows.motors && !run.logged ? motors(rows.motors[i]) : ""));
    show($("c-head"), `<h2 class="tag ${run.failed && i >= run.frames - 1 ? "red" : "pink"}">${swapped() ? "Track" : "Camera"}</h2><i class="hatch ${run.failed && i >= run.frames - 1 ? "red" : "pink"}"></i><div class="right">${picture ? `<span class="${["", "warn", "bad"][run.late(i)]}">${run.late(i) === 2 ? `${run.age(i).toFixed(2)} s` : `${(1000 * run.age(i)).toFixed(0)} ms`} old</span>` : ""}</div>`);
    show($("found"), seen(run, i, picture));
    gets(picture);
  }
  if (!$("volts").hidden) show($("volts"), volts(run.box ? perCell : run, i, [244, 52]));
  const charge = left(run, i), more = run.logged ? Math.max(0, Math.floor((100 * rows.charge[i] - BATTERY.least) / BATTERY.lap)) : 0;
  say("b-says", run.logged ? `about ${more} lap${more === 1 ? "" : "s"} left` : charge);
}
let perCell = null;  // a blackbox file whose volts are those of one cell, as volts() wants them

// The large picture, with the next gate and the one after it in it.
function world(now, next, passed, picture) {
  const canvas = $("view"), wide = canvas.clientWidth, high = canvas.clientHeight;
  if (!wide || !scene) { $("gatename").hidden = true; return; }
  const sharp = Math.min(PHONE.matches ? 1.5 : 2, devicePixelRatio || 1) * (canvas.getBoundingClientRect().width / wide), size = [wide, high].map(x => Math.round(x * sharp));
  if (canvas.width !== size[0] || canvas.height !== size[1]) [canvas.width, canvas.height] = size;
  const small = swapped(), eye = small ? beyond : point;
  eye.inside = place => run.box ? place : scene.inside(place);
  look = eye.from(now, run.told.lens, run.back(time), wide / high, passed);
  const drones = [{...now, trail: run.trail(time, BEHIND_S), speeds: run.pace(time, BEHIND_S), paint: OWN_PAINT}];
  if (run.box) drones.push({...run.state(time, "sim_position"), paint: OTHERS, ghost: true, trail: run.trail(time, BEHIND_S, "sim_position")});
  if (other) { const at = other.beside(time, run); drones.push({...other.state(at), paint: OTHERS, ghost: true, trail: other.trail(at, BEHIND_S)}); }
  const own = aboard() && !small;
  scene.draw(look, {drones, size: eye.size, home: run.told.home, gate: next >= 0 && !own ? run.corners(next) : null, night: document.documentElement.classList.contains("black"), bare: Boolean(run.box)});
  $("ahead").setAttribute("viewBox", `0 0 ${wide} ${high}`);
  const edge = next < 0 ? [] : run.outline(next);
  show($("ahead"), next < 0 || !own ? "" : `<path d="${path(look, run.outline((next + 1) % run.gates), wide, high)}" fill="none" stroke="#fff" stroke-width="2" stroke-dasharray="7 7" opacity=".75"/><path d="${path(look, edge, wide, high)}" fill="none" stroke="var(--lime)" stroke-width="4"/>${picture ? corners(see(look, run.known(picture.number)).filter(p => p.ahead > 0).map(p => [p.x * wide, p.y * high]), 14, 3) : ""}`);
  const inside = small ? [] : see(look, edge).filter(p => p.ahead > 0 && p.x > 0 && p.x < 1 && p.y > 0 && p.y < 1), label = $("gatename");
  label.hidden = !inside.length || !["Around", "Above", "Trackside", "Free"].includes(point.view);
  if (label.hidden) return;
  const top = inside.reduce((a, b) => b.y < a.y ? b : a);
  say("gatename", `Gate ${next + 1}`);
  label.style.transform = `translate(${Math.max(8, Math.min(wide - 78, top.x * wide - 34)).toFixed(0)}px,${Math.max(46, Math.min(high - 34, top.y * high - 32)).toFixed(0)}px)`;
}
const beyond = new Viewpoint("Chase");  // from where the small picture of the space is looked at

// How fast it turns, against how fast the sticks asked it to.
function turning() {
  const node = $("turning"), {asked, turned, rate: real, sim_rate} = run.rows, size = [node.clientWidth, node.clientHeight];
  if (!size[0]) return;
  node.setAttribute("viewBox", `0 0 ${size.join(" ")}`);
  show(node, curves(run, time, [...run.box ? [[sim_rate, SIMULATED], [real, DRONE]] : [[turned, DRONE]], [asked, ASKED]], run.most, size, run.box ? real : turned));
}

function clock() {
  if (!hand) return;
  const x = hand.x(time), filled = run.filled(time), number = run.rows.picture?.[run.frame(time)] ?? -1;
  hand.flown.setAttribute("width", x.toFixed(1));
  hand.hand.setAttribute("transform", `translate(${x.toFixed(1)} 0)`);
  if (!run.box) for (const span of hand.stages) { const {from, to} = run.stages[span.dataset.stage]; span.className = time >= to ? "past" : time >= from ? "on" : ""; }
  $("line").setAttribute("aria-valuenow", time.toFixed(1));
  $("line").setAttribute("aria-valuetext", `${time.toFixed(1)} s`);
  const fine = !playing && filled > 0;
  say("now", time.toFixed(fine ? 3 : 2));
  $("now").classList.toggle("fine", fine);
  // Only every so often something was written down. Between that the drone is on a straight line.
  say("record", fine ? `+${filled} ms` : number < 0 ? "" : `frame ${number + 1}`);
}

// ---- What the camera took: its picture with what was found in it.

// The kept pictures come many on a sheet, and the next sheet is asked for ahead of time.
const sheets = new Map();
function sheet(number) {
  const {count, across, down} = run.told.sheets, most = Math.ceil(count / (across * down)), named = `/flights/sheet?run=${encodeURIComponent(key)}&n=${number % most}&made=${run.told.written}`;
  if (!sheets.has(named)) {
    const picture = new Image();
    picture.onload = () => { stale = true; };
    picture.src = named;
    sheets.set(named, picture);
    if (sheets.size > 12) sheets.delete(sheets.keys().next().value);
  }
  return sheets.get(named);
}

// Four corners round each of these places, on black so that they are seen on any picture.
function corners(places, r, thick, colour = "#fff", dashed = false) {
  const d = places.map(([x, y]) => [[-1, -1], [1, -1], [1, 1], [-1, 1]].map(([i, j]) => `M${(x + i * r).toFixed(1)} ${(y + j * r * .35).toFixed(1)}V${(y + j * r).toFixed(1)}H${(x + i * r * .35).toFixed(1)}`).join("")).join("");
  return d && `<path d="${d}" fill="none" stroke="#141414" stroke-width="${thick + 2.500}"/><path d="${d}" fill="none" stroke="${colour}" stroke-width="${thick}"${dashed ? ` stroke-dasharray="3 3"` : ""}/>`;
}
function marked({marks}) {
  const of = kind => marks.filter(mark => mark[2] === kind);
  return corners(of(1), 9, 2, "#fff", true) + corners(of(0), 9, 3) + of(2).map(([x, y]) => `<path d="M${(x - 6.5).toFixed(1)} ${(y - 6.5).toFixed(1)}l13 13m0 -13l-13 13" stroke="var(--red)" stroke-width="3"/>`).join("");
}

function gets(picture) {
  const kept = run.told.sheets, canvas = $("seen").getContext("2d");
  if (kept && picture) {
    const each = kept.across * kept.down, place = picture.number % each, from = sheet(Math.floor(picture.number / each));
    if (from.complete && from.naturalWidth) canvas.drawImage(from, place % kept.across * 320, Math.floor(place / kept.across) * 240, 320, 240, 0, 0, 320, 240);
    sheet(Math.floor(picture.number / each) + 1);
  }
  show($("marks"), picture ? marked(picture) : "");
}

// ---- The flight as text. The line of this moment stands in the middle.

function text(i) {
  show($("t-now"), moment(run, time));
  const at = run.text.findLastIndex(line => line.at <= time + 1e-6);
  if (at === lines.on) return;
  lines.on = at;
  const box = $("t-lines"), all = [...box.children];
  all.forEach((line, k) => { line.classList.toggle("on", k === at); line.classList.toggle("later", k > at); });
  if (all[at] && !box.matches(":hover")) box.scrollTop = all[at].offsetTop - box.offsetTop - box.clientHeight / 2;
}

// ---- Which flight.

let wanted = 0;  // counts what was asked for, so that a slow answer to an old wish changes nothing
async function open(chosen, at = 0, beside_ = null) {
  const mine = ++wanted, told = await ask(`/flights/run?run=${encodeURIComponent(chosen)}`);
  if (mine !== wanted) return;
  run = told.kind === "blackbox" ? new Flown(told) : new Run(told);
  run.most ??= most([told.rows.asked, told.rows.turned]);
  perCell = run.box && run.rows.volts ? {frames: run.frames, rows: {volts: run.rows.volts.map(v => v / told.cells)}} : run;
  key = chosen;
  other = null;
  time = Math.min(at, run.seconds);
  sheets.clear();
  restored();
  still();
  scene?.track(run.box ? null : told.track);
  if (run.box && point.view === "On board") point = new Viewpoint("Chase");
  for (const eye of [point, beyond]) {
    eye.watch([...run.rows.position.filter((_, i) => i % 5 === 0), ...(run.told.track?.joints || [])]);
    eye.jumps = true;
  }
  views();
  versus();
  list.draw();
  arrange();
  address();
  if (beside_ && list.find(beside_)) await compare(beside_);
}

// Opens one that was chosen, and plays it. Where the list is a page of its own that is a step, which
// the browser's own button leads back from.
async function start(chosen, at = 0, beside_ = null) {
  try {
    if (ONE_COLUMN.matches && $("scr").classList.contains("listed")) history.pushState(null, "", `#run=${encodeURIComponent(chosen)}`);
    showList(false);
    scrollTo(0, 0);
    await open(chosen, at, beside_);
    play(true);
  } catch (error) { trouble(error); }
}
const reread = () => ask("/flights/list").then(runs => list.take(runs)).catch(() => {});  // without an answer the list stays as it was
const bring = logs(async brought => { await reread(); await open(brought); showList(false); play(true); });

// There is no flight to show, and why. Where there is none at all, there is no list of them to go to.
function blank(name, colour, says, more = "", unflown = false) {
  run = null;
  $("scr").classList.remove("waits");
  $("scr").classList.add("blank");
  $("scr").classList.toggle("unflown", unflown);
  $("blank").hidden = false;
  show($("state"), plate({word: name, colour, name: "", value: "", says: "Flights"}));
  show($("blank"), `${says}${more && `<div class="acts">${more}</div>`}`);
}
const trouble = error => blank("No answer", "red", `<h1 class="big">It could not be read</h1><p>${esc(error.message)}</p>`, button("Try again", " data-again", {look: "main"}));
const none = () => blank("No flights", "grey", `<h1 class="big">Nothing was flown yet</h1>`, `${state()?.only_shows ? "" : `<a class="btn two main" href="/#tab=fly"><span>Fly</span>${end("next")}</a>${button("Open a file", ` id="open"`, {sign: "plus"})}`}`, true);

// ---- What the page is asked.

const DOES = {"lap-back": () => lap(-1), "lap-on": () => lap(1), go: () => play(!playing)};
document.addEventListener("click", event => {
  const at = name => event.target.closest(`[data-${name}]`)?.dataset[name];
  if (at("run")) return start(at("run"));
  if (at("open") === "cards") return list.cards();
  if (at("again") != null) return location.reload();
  if (event.target.closest("#open")) return bring();
  if (!run) return;
  if (at("against") != null) return compare("");
  if (at("tab")) return turnTo(at("tab"));
  if (at("view")) return choose(at("view"));
  if (at("at")) return step(Number(at("at")));
  if (at("line") && event.target.closest("#t-lines")) return step(run.text[at("line")].at);
  if (at("do")) DOES[at("do")]();
});
$("picker").addEventListener("click", () => {
  const on = !$("scr").classList.contains("listed");
  if (on) history.pushState(null, "", "#");
  showList(on);
  if (!on) address();
});
$("pace").addEventListener("change", event => { event.target.blur(); pace(Number(event.target.value)); });
$("against").addEventListener("change", event => { event.target.blur(); if (event.target.value) compare(event.target.value); });

const jump = event => { const box = $("line").getBoundingClientRect(), k = box.width / $("line").clientWidth; go(hand.at((event.clientX - box.left) / k)); };
$("line").addEventListener("pointerdown", event => { if (run && hand) { $("line").setPointerCapture(event.pointerId); held = "line"; jump(event); } });
$("line").addEventListener("pointermove", event => { if (held === "line") jump(event); });
for (const name of ["pointerup", "pointercancel"]) $("line").addEventListener(name, () => { held = ""; address(); });

// One finger or the mouse's button turns a picture, two fingers or the wheel go nearer.
function turned(node, {drag, nearer}) {
  const fingers = new Map();
  node.addEventListener("pointerdown", event => { node.setPointerCapture(event.pointerId); fingers.set(event.pointerId, [event.clientX, event.clientY]); });
  node.addEventListener("pointermove", event => {
    const old = fingers.get(event.pointerId);
    if (!old || !run) return;
    const now = [event.clientX, event.clientY], other = [...fingers].find(([id]) => id !== event.pointerId)?.[1];
    fingers.set(event.pointerId, now);
    if (other) nearer(Math.hypot(now[0] - other[0], now[1] - other[1]) / Math.max(1, Math.hypot(old[0] - other[0], old[1] - other[1])));
    else drag(now[0] - old[0], now[1] - old[1]);
    stale = true;
  });
  for (const name of ["pointerup", "pointercancel"]) node.addEventListener(name, event => fingers.delete(event.pointerId));
  node.addEventListener("wheel", event => { event.preventDefault(); if (run) { nearer(Math.exp(-.0015 * event.deltaY)); stale = true; } }, {passive: false});
  node.addEventListener("contextmenu", event => event.preventDefault());
}
turned($("view"), {
  drag: (across, down) => { const eye = swapped() ? beyond : point; if (!swapped() && ["On board", "Chase"].includes(point.view)) choose("Around"); eye.drag(across, down); },
  nearer: times => { if (swapped()) beyond.nearer(times); else if (point.view !== "On board") point.nearer(times); },
});

document.addEventListener("keydown", event => {
  if (document.querySelector("dialog[open]")) return;
  if (!run || event.metaKey || event.target.closest("select,input")) return;
  if (event.ctrlKey) {
    const by = {ArrowLeft: -1, ArrowRight: 1}[event.key];
    if (by) { event.preventDefault(); quicker(by); }
    return;
  }
  if (/^(Key[WASDQE]|ShiftLeft)$/.test(event.code)) keys.add(event.code);
  const one = way => event.repeat ? null : event.shiftKey ? lap(way) : hold(way, event.altKey);
  const does = {ArrowLeft: () => one(-1), ArrowRight: () => one(1), Home: () => go(0)};
  if (event.key === " " && !event.target.closest("button:not(#go),a")) { event.preventDefault(); play(!playing); }
  else if (does[event.key]) { event.preventDefault(); does[event.key](); }
});
document.addEventListener("keyup", event => { keys.delete(event.code); if (event.key.startsWith("Arrow")) letGo(); });

// And what those of keys.js do here. The list is brought into sight for them, where it isn't.
const hidden = () => ONE_COLUMN.matches && !$("scr").classList.contains("listed");
const flies = does => () => { if (!run) return false; does(); };
const following = (all, now) => all[(all.indexOf(now) + 1) % all.length];
const OWN = {
  v: flies(() => choose(following(VIEWS.filter(name => !run.box || name !== "On board"), point.view))),
  o: flies(() => { if (point.view === "On board") choose("Free"); point.all(); chosen(); }),
  t: flies(() => turnTo(following(kinds().map(([id]) => id), shown()))),
  c: () => list.cards(),
  f: () => { if (hidden()) showList(true); list.seek(); },
};
addEventListener("blur", () => { keys.clear(); letGo(); });
$("go").addEventListener("keyup", event => { if (event.key === " ") event.preventDefault(); });  // the page has done it
document.addEventListener("visibilitychange", () => { if (!document.hidden) reread(); });
addEventListener("pagehide", address);
addEventListener("popstate", () => {
  const to = asked();
  if (to.run && (to.run !== key || (to.other || "") !== (other ? rival : ""))) start(to.run, to.t, to.other);
  else if (to.run && run) { showList(false); go(to.t); }
  else if (ONE_COLUMN.matches) showList(true);
});
for (const width of [ONE_COLUMN, PHONE]) width.addEventListener("change", arrange);
addEventListener("themed", () => { stale = true; });
document.fonts.ready.then(() => { stale = true; });
new ResizeObserver(() => { line(); stale = true; }).observe($("line"));
for (const part of ["eye", "under", "small"]) new ResizeObserver(() => { stale = true; }).observe($(part));

// Without the large picture all the rest is still there to see, and why it isn't stands in its place.
function without(error) {
  scene = null;
  $("flat").hidden = false;
  say("flat", error.message === NO_3D
    ? "This browser can't draw in 3D. Allow WebGL for this site, or turn on WebGL or hardware acceleration in its settings and start it again. Or try another browser."
    : `There is no large picture (${error.message}). Reload the page to try again.`);
}

// The space and the drone in it, from this computer's own files.
async function build() {
  const drone = ask("/flights/drone", "arrayBuffer").then(bytes => new Float32Array(bytes));
  // The small one isn't needed to read the flight: where it can't be drawn, why stands in its place.
  drone.then(corners => { hologram = new Hologram($("drone"), corners); }).catch(error => { $("undrawn").hidden = false; say("undrawn", `The drone can't be drawn: ${error.message}`); });
  scene = new Scene($("view"), PHONE.matches);
  scene.model(await drone);
}
// And the scanned room with its light, which is large, so only once a flight is to be seen in it.
function furnish() {
  room ??= (async () => {
    const told = await ask("/flights/room"), [numbers, picture] = await Promise.all([ask("/flights/room.bin", "arrayBuffer"), told.name && ask("/flights/room.jpg", "blob").then(createImageBitmap)]);
    scene?.furnish(told, numbers, picture);
    views();
    stale = true;
  })().catch(error => { room = null; toast(`The room could not be drawn (${error.message})`, "no"); });
}

async function begin() {
  document.querySelector('[data-do="lap-back"]').innerHTML = icon("earlier");
  document.querySelector('[data-do="lap-on"]').innerHTML = icon("later");
  $("pace").innerHTML = PACES.map(x => `<option value="${x}">${x < 1 ? x : x.toFixed(1)}×</option>`).join("");
  attendTo("flights");
  remember();
  kept();
  pace(1);
  play(false);
  resizable(() => { stale = true; });
  detailed();
  const again = reading(() => run && under("whole") ? plots(curved) : {});
  new MutationObserver(again).observe($("whole"), {childList: true});
  shell({
    state, on: () => "flights", own: () => OWN,
    rows: () => { if (hidden()) showList(true); return list.rows(); },
    above: () => list.above(),
  });
  const to = asked();
  arrange();
  showList(ONE_COLUMN.matches && !to.run);
  list.draw();
  requestAnimationFrame(tick);
  const [runs, tracks] = await Promise.all([ask("/flights/list"), ask("/flights/tracks").catch(() => ({})), build().catch(without)]);
  $("drawings").innerHTML = drawings(tracks);
  list.take(runs, tracks);
  if (to.pilot) list.of(to.pilot);
  const first = list.find(to.run) || list.first;
  if (!first) return none();
  if (to.run && !list.find(to.run)) toast("That flight is gone", "warn");
  const same = first.key === to.run;
  await open(first.key, same ? to.t : 0, same ? to.other : null);
  play(!$("scr").classList.contains("listed"));
}
begin().catch(trouble);
