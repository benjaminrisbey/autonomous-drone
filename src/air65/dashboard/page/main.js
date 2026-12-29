// The page in the browser: it asks the dashboard's program what there is, draws it, and takes
// the clicks. All drawing is in screen.js; nothing here knows how a screen looks.

import {screen} from "./screen.js";
import {patch} from "./patch.js";
import {resizable} from "./boxes.js";
import {detailed} from "./details.js";
import {reading} from "./reading.js";
import {command, plots as plotsNow, settings, wrote} from "./now.js";
import {chosen as chosenPilot, leadsTo, picking, plots as plotsOfPilots} from "./pilots.js";
import {copy, dialog, head, toast} from "./dialogs.js";
import {esc} from "./draw.js";
import {drawings} from "./drawings.js";
import {heading, tell} from "./heading.js";
import {menus} from "./menus.js";
import {MOST_COMPARED} from "./narrowing.js";
import {TABS, numbers, remember} from "./parts.js";
import {shell} from "./shell.js";
import {picked as alone, spanned, toggled} from "./sieve.js";
import {choosing} from "./track-picker.js";
import {airborne, attend} from "./fly.js";

const app = document.getElementById("app");
const EVERY_MS = 2000;  // between two looks at the state
const PATIENCE_MS = 15000;  // for an answer: a phone that wakes up may ask before it has its line back
const CALM_MS = 10000;  // without a touch, before the page starts anew by itself
// How old an answer may be before it is asked for again.
const FRESH_MS = {running: 5000, over: 30000, pilots: 30000, compare: 10000, tracks: 3600000};
// What the address keeps, each with what it is where the address does not say.
const SAID = {tab: "now", watch: "", view: "", measure: "", beside: "", moment: "", than: "", track: "", pilot: "", across: "update", find: "", only: "", within: "", look: "", order: "", part: ""};
// What some of them may say: anything else is as if nothing were said.
const MAY = {look: ["all", "time"], order: ["fast", "new", "name"], part: ["differs", "learning"]};
const picks = {...SAID, compare: []};  // `compare` are the pilots that are ticked on Pilots, to be held against each other
// `sizes` is the room that each drawing has, `told` which part of the drawer is open, and `seeks` what
// is looked for among the settings there. `waits` is whether the screen has nothing to show yet.
// `pilot` is all there is of the training that is marked on Pilots, and `compare` what the dashboard
// says of those that are ticked there. `tracks` are all there are. `asked` is the track that a flight
// of the open run is being asked for on, until the dashboard has answered.
const model = {tab: "now", state: null, watch: "", run: null, pilots: null, pilot: null, compare: null, tracks: null, picks, waits: false, told: "", seeks: "", asked: "", end: "", sizes: {}};
const STACKED = matchMedia("(max-width:1099px)");  // where what is marked stands far from its row

const kept = new Map();  // answers by address, each with when it came
const places = new Map();  // how far down each screen was, for when it is come back to
let drawn = "", shown = "", busy = false, again = false;
let made = "", touched = 0;  // the mark of the files this page is made of, and when it was last touched

function readAddress() {
  const said = new URLSearchParams(location.hash.slice(1));
  for (const key in SAID) picks[key] = said.get(key) || SAID[key];
  picks.compare = [...new Set((said.get("compare") || "").split(",").filter(key => key && key !== "none"))].slice(0, MOST_COMPARED);
  if (said.get("run")) Object.assign(picks, {tab: "now", watch: said.get("run")});  // as links to a run once were
  // Runs and Compare were screens of their own once. What led there leads to Pilots, with what was
  // marked there, and "all tracks" is one of its looks.
  if (picks.tab === "runs" || picks.tab === "compare") Object.assign(picks, {tab: "pilots", pilot: said.get("row") || said.get("lift") || picks.pilot});
  if (picks.track === "all") Object.assign(picks, {track: "", look: "all"});
  for (const key in MAY) if (!MAY[key].includes(picks[key])) picks[key] = SAID[key];
  if ((said.get("tab") || SAID.tab) !== picks.tab || said.get("track") === "all") writeAddress();  // the address says it as it is said now
}

// With `step`, what was shown before is a step back in the browser: its button, or the gesture
// for it on a phone, leads there again.
function writeAddress(step) {
  const said = new URLSearchParams();
  for (const key in SAID) if (picks[key] !== SAID[key]) said.set(key, picks[key]);
  if (picks.compare.length) said.set("compare", picks.compare.join(","));
  const to = "#" + said;
  if (step && to !== location.hash) history.pushState(null, "", to);
  else history.replaceState(null, "", to);
}

// The answer to an address, asked for again only once it is older than `fresh` ms. null where
// there is no such thing, as for a run whose files are gone.
async function ask(address, fresh) {
  const had = kept.get(address);
  if (had && Date.now() - had.at < fresh) return had.answer;
  const reply = await fetch(address, {cache: "no-store", signal: AbortSignal.timeout(PATIENCE_MS)});
  if (reply.status === 404) return null;
  if (!reply.ok) throw new Error(`${address} answered ${reply.status}`);
  const answer = await reply.json();
  kept.set(address, {at: Date.now(), answer});
  return answer;
}

// Starts the page anew once the program would serve a newer one, as after an update: its address
// keeps what is shown. Never under somebody's hands or with a drone in the air: then a later look
// does it.
function renew(mark) {
  if (!mark) return;  // the files are being changed, or the program is from before it told this
  made ||= mark;
  if (mark !== made && !airborne() && Date.now() - touched > CALM_MS) location.reload();
}

// Whether a flight of this run is being made for the screens, or waits its turn.
const flying = run => Object.values(run.flights || {}).some(told => told.state === "making" || told.state === "waiting");

// The screen that is asked for.
const wanted = () => picks.tab === "fly" || TABS.some(([id]) => id === picks.tab) ? picks.tab : "now";
// What a screen can't be drawn without, by the name it has in `model`.
const NEEDS = {now: "run", pilots: "pilots"};

async function look() {
  // Fly asks for itself, so it is shown at once, and also when the dashboard's program is gone.
  // The way out of it is as quick: nobody is left on Fly because an answer is slow or fails.
  if (model.state && (model.tab === "fly") !== (picks.tab === "fly")) {
    model.tab = wanted();
    model.waits = !!NEEDS[model.tab] && !model[NEEDS[model.tab]];
    draw();
  }
  // The page is read anew whenever it is opened, its program only when that starts. A program from
  // before it could say where the page is open answers to its own computer alone.
  const state = {here: true, ...await ask("/state", 0), came: Date.now()};
  renew(state.page);
  const known = key => state.runs.some(r => r.key === key) ? key : "";
  const watch = known(picks.watch) || state.lead || "";
  // All there is of a run. It is asked for again at once when the state says something newer of
  // it, so that a screen never says two things, and while a flight of it is being made.
  const detail = key => {
    if (!key) return null;
    const address = "/run?name=" + encodeURIComponent(key), had = kept.get(address) || {};
    const line = state.runs.find(r => r.key === key), was = had.answer;
    const news = was && line && (was.update !== line.update || was.state !== line.state);
    if (was && (news || flying(was))) return ask(address, 0);
    return ask(address, line && line.alive ? FRESH_MS.running : FRESH_MS.over);
  };
  // The computer that only flies has no trainings, so there the site opens on Fly.
  if (!model.state && !state.runs.length && state.here && !location.hash.slice(1)) { picks.tab = "fly"; writeAddress(); }
  if (state.only_shows && picks.tab === "fly") { picks.tab = "now"; writeAddress(); }
  const tab = wanted();
  const answers = {};
  if (tab === "now") answers.run = await detail(watch);
  if (tab === "pilots") {
    // Those that are ticked are held against each other by the dashboard, in the order of their ticks.
    const ticks = picks.compare.filter(known);
    [answers.pilots, answers.tracks, answers.compare] = await Promise.all([ask("/pilots", FRESH_MS.pilots), ask("/flights/tracks", FRESH_MS.tracks), ticks.length ? ask("/compare?runs=" + encodeURIComponent(ticks.join(",")), FRESH_MS.compare) : null]);
    // Of the one that is marked there is more. The first look draws the pilots without it, so that
    // they are there at once, and has the next look follow at once: that one brings the rest.
    const key = chosenPilot({state, pilots: answers.pilots, picks})?.key;
    if (!model.pilots) again = true;
    else if (key) answers.pilot = await detail(key);
  }
  if (answers.tracks && !model.tracks) document.getElementById("drawings").innerHTML = drawings(answers.tracks);
  Object.assign(model, answers, {state, tab, watch, waits: false});
}

// Asks and draws. One at a time: a click during a look has it looked again right after.
async function refresh() {
  if (busy) { again = true; return; }
  busy = true;
  try {
    await look();
  } catch (error) {
    console.warn(error);
    if (model.state) model.state = {...model.state, lost: true};
  }
  busy = false;
  draw();
  if (again) { again = false; refresh(); }
}

function show(html) {
  if (html === drawn) return;
  drawn = html;
  const now = document.createElement("template");
  now.innerHTML = html;
  patch(app, now.content);
  readAgain();
}

// Notes the room that each drawing has in its box, and whether any has another than before. A box
// that changes its size, as with the window, has its screen drawn again.
let readAgain = () => {};  // reads the curves once more where the pointer is
const boxes = new WeakSet(), sees = new ResizeObserver(() => { if (measured()) show(screen(model)); });
function measured() {
  let other = false;
  for (const box of app.querySelectorAll("[data-fit]")) {
    const name = box.dataset.fit, w = box.clientWidth, h = box.clientHeight, had = model.sizes[name];
    if (!had || had.w !== w || had.h !== h) { model.sizes[name] = {w, h}; other = true; }
    if (!boxes.has(box)) { boxes.add(box); sees.observe(box); }
  }
  return other;
}

// Scrolls a list that is higher than its box until one of its rows is in sight, with others on both
// sides of it. Nothing else is scrolled.
function reveal(row) {
  const list = row?.offsetParent && row.closest(".scroll");
  if (!list) return;
  const at = row.getBoundingClientRect(), {top, bottom} = list.getBoundingClientRect();
  const below = top + 2 * at.height > innerHeight, end = below ? bottom : Math.min(bottom, innerHeight);  // on a phone the list may lie under what is seen
  if (at.top < top + at.height || at.bottom > end) list.scrollTop += (at.top + at.bottom - top - end) / 2;
}
// The same along a row that is wider than its box, as the steps of Over time are on a phone: the
// step that is marked is in sight once another one is. Whoever scrolls the row after that keeps it.
let reached = "";
function along(step) {
  if (step && step.dataset.pilot !== reached) {
    const row = step.parentElement, at = step.getBoundingClientRect(), {left, right} = row.getBoundingClientRect();
    row.scrollLeft += at.right > right ? at.right - right : at.left < left ? at.left - left : 0;
  }
  reached = step?.dataset.pilot || "";
}

// While the first answers are on their way, the shape of what is to come.
const BONES = `<div class="page bones"><div class="side"><i class="bone" style="height:170px"></i><i class="bone fills"></i></div><i class="bone wide"></i></div>`;
const SILENT = `<section class="p opens fills"><h1 class="big">No answer</h1><p>The dashboard's program is not running. It is started with</p><div class="code">air65 dashboard</div></section>`;

const now = () => model.tab === "now" ? `now ${model.watch}` : model.tab;  // what is shown, by a name for it
const lists = () => [...app.querySelectorAll("[data-keep]")];
function draw() {
  const fly = model.tab === "fly";
  // Now is the training that learns, or the newest. Another one that is open is one of Pilots.
  tell({on: model.tab === "now" && model.watch && model.watch !== model.state?.lead ? "pilots" : model.tab, state: model.state});
  if (!model.state) { show(SILENT); return; }
  attend(model.tab, model.state);
  if (model.waits) { show(model.state.lost ? SILENT : BONES); return; }
  const other = now() !== shown, was = other && {page: scrollY, lists: Object.fromEntries(lists().map(list => [list.dataset.keep, list.scrollTop]))};
  if (model.tab === "pilots") model.end = leadsTo(model)?.key || "";
  show(screen(model));
  if (measured()) show(screen(model));
  if (drawer.open) drawer.draw(told());
  along(app.querySelector(".leg.on"));
  if (!other) return;
  // What is come back to is as far down as it was left.
  places.set(shown, was);
  shown = now();
  const {page = 0, lists: kept = {}} = places.get(shown) || {};
  // The list of Now stays where it is while one training after the other is opened from it.
  for (const list of lists()) if (list.dataset.keep !== "runs") list.scrollTop = kept[list.dataset.keep] || 0;
  scrollTo(0, page);
  if (model.tab === "now") reveal(app.querySelector(".pick.on"));
}

// The settings of the open run.
const drawer = dialog("drawer", "What the run was told");
const told = () => head(`Settings, ${esc(model.run.name)}`) + settings(model.run, model.told, model.seeks);

// What J and K go along: the trainings of Now or the pilots, and from there up to what stands over
// them. On Fly they scroll.
const ROWS = ".pick[data-watch],.whole[data-pilot],.leg[data-pilot]", ABOVE = "select[data-pick]:enabled";
const seen = some => [...document.querySelectorAll(some)].filter(node => node.offsetParent);

// Draws at once what a choice changes, where nothing new has to be asked for.
function sift(changes) {
  Object.assign(picks, changes);
  writeAddress();
  draw();
}
// Shows something else: a step that the browser's own button leads back from.
function go(changes) {
  Object.assign(picks, changes);
  writeAddress(true);
  refresh();
}

// Has the open run's pilot flown again, to find where its drones crash. Until the dashboard has
// answered, the button says that it is being asked for, and one more press asks for nothing.
async function make(circuit) {
  if (!model.run || model.asked) return;
  model.asked = circuit;
  draw();
  let heard = false;
  try {
    heard = (await fetch("/make?" + new URLSearchParams({run: model.run.key, circuit}), {method: "POST"})).ok;
  } catch (error) {
    console.warn(error);
  }
  if (!heard) toast("The flight could not be asked for", "no");
  kept.clear();  // what the screens show of the run is no longer so
  await refresh();
  model.asked = "";
  draw();
}

const COPIES = {error: () => copy(wrote(model.run), "Copied"), command: () => copy(command(model.run), "Command copied")};

// The pilots of Pilots. What a press changes there is drawn at once, and what the dashboard says of
// it, as of those that are ticked, follows with its answer.
function both(changes) {
  sift(changes);
  refresh();
}
// With that one ticked, or no longer. Where there are as many as the page holds, the first makes room.
const ticked = key => picks.compare.includes(key) ? picks.compare.filter(one => one !== key) : [...picks.compare, key].slice(-MOST_COMPARED);
const marked = () => model.state && model.tab === "pilots" ? chosenPilot(model)?.key || "" : "";
// A press on a pilot marks it, and one on the marked pilot opens its training. Where the page is
// stacked, what is said of the marked one is out of sight, so there a pilot opens at once: but not
// from its way over time, which is drawn right where it was pressed. A test on the wall marks its
// pilot and has its track shown.
function pilot(key, el) {
  if (el.dataset.of) both({pilot: key, track: el.dataset.of});
  else if (key === marked() || STACKED.matches && !el.matches(".leg,.dot-of")) go({tab: "now", watch: key});
  else both({pilot: key});
}
// What a press on each kind of thing does, by what it is marked with.
const DOES = {
  make: circuit => make(circuit),
  settings: () => { Object.assign(model, {told: "", seeks: ""}); drawer.draw(told()); drawer.showModal(); },
  told: part => { model.told = part; draw(); },
  copy: what => COPIES[what](),
  drop: key => both({compare: picks.compare.filter(one => one !== key)}),
  clear: () => {  // unticked with one press, and so ticked again with one
    const before = [...picks.compare];
    both({compare: []});
    if (before.length) toast(`${before.length} unticked`, "ok", ["Undo", () => both({compare: before})]);
  },
  part: which => sift({part: which}),
  look: which => sift({look: which}),
  moment: which => sift({moment: which}),
  anew: () => sift({only: "", within: "", find: ""}),
  forget: () => sift({find: ""}),
  only: said => { const at = said.indexOf("="); sift({only: toggled(picks.only, said.slice(0, at), said.slice(at + 1))}); },
  free: id => sift({within: spanned(picks.within, id)}),
  view: which => sift({view: which}),
  page: id => go({tab: id}),
  tab: id => go({tab: id}),
  watch: key => go({tab: "now", watch: key}),
  pilot,
  line: (key, el) => pilot(key, el),  // a training in the picture of which went on from which
  // On the wall of all tracks a second press on a track takes its order away again.
  track: circuit => sift({track: picks.tab === "pilots" && circuit === picks.track ? "" : circuit}),
  measure: key => sift({measure: key}),
  open: what => { if (what === "tracks") tracking.open(); },
};
const PRESSED = Object.keys(DOES).map(name => `[data-${name}]`).join(",");
function press(event) {
  const el = event.target.closest(PRESSED), link = event.target.closest("a");
  if (!el || el.matches("input,select") || link && (link !== el || event.ctrlKey || event.metaKey || event.shiftKey)) return;  // a link opens by itself
  if (el.dataset.page && el.dataset.page !== "fly" && !TABS.some(([id]) => id === el.dataset.page)) return;  // another page of the browser
  event.preventDefault();
  const name = Object.keys(DOES).find(name => el.dataset[name] != null);
  el.closest("[data-menu]")?.removeAttribute("open");
  DOES[name](el.dataset[name], el);
}
for (const part of [app, heading, drawer]) part.addEventListener("click", press);
menus();
// The keyboard marks the pilot that it comes to.
app.addEventListener("focusin", event => { const {pilot: key} = event.target.dataset; if (key && event.target.matches(":is(.whole,.leg):focus-visible") && key !== marked()) both({pilot: key}); });

app.addEventListener("input", event => { if (event.target.id === "find") sift({find: event.target.value.trim()}); });
drawer.addEventListener("input", event => { if (event.target.id === "find-told") { model.seeks = event.target.value.trim(); draw(); } });

const DRAWN = ["measure", "across", "track", "beside", "than", "order"];  // what needs no other answer to be shown
app.addEventListener("change", event => {
  const el = event.target, {pick, tick, sift: narrows, within} = el.dataset;
  if (tick != null) { both({compare: ticked(tick)}); return; }
  if (el.type === "search") return;  // it was followed as it went
  el.blur();
  // The drop-downs over the pilots: one word of a filter, or the limits of a number as "95:".
  if (narrows) sift({only: alone(picks.only, narrows, el.value)});
  else if (within) sift({within: spanned(picks.within, within, ...el.value ? el.value.split(":").map(end => end === "" ? null : +end) : [null, null])});
  else if (DRAWN.includes(pick)) sift({[pick]: el.value});
});

for (const touch of ["pointerdown", "keydown", "scroll"]) addEventListener(touch, () => { touched = Date.now(); }, {capture: true, passive: true});
addEventListener("hashchange", () => { readAddress(); refresh(); });
document.addEventListener("visibilitychange", () => { if (!document.hidden) refresh(); });
setInterval(() => { if (!document.hidden) refresh(); }, EVERY_MS);  // a hidden page asks nothing
history.scrollRestoration = "manual";  // draw() knows where each screen was
readAddress();
remember();
resizable();
detailed();
readAgain = reading(() => model.waits || !model.state ? {} : ({now: plotsNow, pilots: plotsOfPilots}[model.tab] || (() => ({})))(model));
// The keys of the lists: F looks in the one that is open, and on Pilots X ticks the pilot that the
// keyboard is on, or else the one that is marked.
function find() {
  const [field] = seen("#find");
  if (!field) return false;
  field.focus();
}
function tick() {
  const key = model.tab === "pilots" && (document.activeElement.closest("[data-row]")?.dataset.row || marked());
  if (!key) return false;
  both({compare: ticked(key)});
}
// And T opens the tracks that pilots were tested on, in the dialog that Fly has for its tracks.
const tracks = () => model.state && model.tab === "pilots" ? picking(model) : {all: [], chosen: "", told: {}};
const tracking = choosing(dialog("f-tracks", "Track"), {known: () => tracks().all, chosen: () => tracks().chosen, told: () => tracks().told, picked: id => sift({track: id})});
shell({
  state: () => model.state, off: airborne, on: () => model.tab === "fly" ? "fly" : "training",
  rows: () => model.tab === "fly" ? [] : seen(ROWS), above: () => model.tab === "fly" ? [] : seen(ABOVE),
  own: () => ({...numbers(), ...model.tab === "fly" ? {} : {f: find, x: tick}, ...model.tab === "pilots" ? {t: tracking.open} : {}}),
});
refresh();
