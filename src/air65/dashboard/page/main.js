// The page in the browser: it asks the dashboard's program what there is, draws it, and takes
// the clicks. All drawing is in screen.js; nothing here knows how a screen looks.

import {reads, faces} from "./airtime.js";
import {screen} from "./screen.js";
import {patch} from "./patch.js";
import {TABS} from "./top.js";
import {chosen, choose, dark} from "./display.js";

const app = document.getElementById("app"), root = document.documentElement;
const EVERY_MS = 2000;  // between two looks at the state
const PATIENCE_MS = 15000;  // for an answer: a phone that wakes up may ask before it has its line back
const CALM_MS = 10000;  // without a touch, before the page starts anew by itself
const TICK_MS = 50;  // between two steps of the clock on Runs
// How old an answer may be before it is asked for again.
const FRESH_MS = {running: 5000, over: 30000, pilots: 30000, compare: 10000, guide: 60000};
// What the address keeps, each with what it is where the address does not say.
const SAID = {tab: "now", watch: "", run: "", measure: "", track: "", across: "update", show: "", at: "", find: "", sort: ""};
const picks = {...SAID, compare: []};
// `menu` is what is open under the top bar: "settings", one of the machine's numbers by its name,
// or "" for nothing. `display` is how the page was chosen to be
// shown on this device: "device", "light" or "dark". `sizes` is the room that each drawing has.
// `flown` is what the clock on Runs shows, in seconds.
const model = {tab: "now", state: null, flown: 0, watch: "", run: null, chosen: null, pilots: null, compare: null, guide: null, picks, still: false, menu: "", display: chosen(), sizes: {}};
const device = matchMedia("(prefers-color-scheme: dark)");  // whether the device is set to dark
const calm = matchMedia("(prefers-reduced-motion: reduce)");  // whether it is set to show little that moves

const kept = new Map();  // answers by address, each with when it came
const places = new Map();  // how far down each screen was, for when it is come back to
let drawn = "", shown = "", opened = "", busy = false, again = false;
let made = "", touched = 0;  // the mark of the files this page is made of, and when it was last touched

function readAddress() {
  const said = new URLSearchParams(location.hash.slice(1));
  for (const key in SAID) picks[key] = said.get(key) || SAID[key];
  picks.compare = (said.get("compare") || "").split(",").filter(Boolean);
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
// keeps what is shown. Never under somebody's hands: then a later look does it.
function renew(mark) {
  if (!mark) return;  // the files are being changed, or the program is from before it told this
  made ||= mark;
  if (mark !== made && Date.now() - touched > CALM_MS) location.reload();
}

// Whether a flight of this run is being made for the screens, or waits its turn.
const flying = run => Object.values(run.flights || {}).some(f => [f.replay, f.places].some(told => told.state === "making" || told.state === "waiting"));

async function look() {
  // The page is read anew whenever it is opened, its program only when that starts. A program from
  // before it could say where the page is open answers to its own computer alone.
  const state = {here: true, ...await ask("/state", 0), came: Date.now()};
  renew(state.page);
  const known = key => state.runs.some(r => r.key === key) ? key : "";
  const watch = known(picks.watch) || state.lead || "", chosen = known(picks.run);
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
  const tab = TABS.some(([id]) => id === picks.tab) ? picks.tab : "now";
  const answers = {};
  if (tab === "now") answers.run = await detail(watch);
  if (tab === "runs") answers.chosen = await detail(chosen);
  if (tab === "pilots") answers.pilots = await ask("/pilots", FRESH_MS.pilots);
  if (tab === "compare") answers.compare = await ask("/compare?runs=" + encodeURIComponent(picks.compare.join(",")), FRESH_MS.compare);
  if (tab === "guide") answers.guide = await ask("/guide?name=" + encodeURIComponent(watch), FRESH_MS.guide);
  Object.assign(model, answers, {state, tab, watch});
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
}

// Notes the room that each drawing has in its box, and whether any has another than before. A box
// that changes its size, as with the window, has its screen drawn again.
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

// Scrolls a list that is higher than its panel until one of its rows is in sight, with others on
// both sides of it. Nothing else is scrolled.
function reveal(row) {
  const list = row && row.closest(".scroll");
  if (!list) return;
  const at = row.getBoundingClientRect(), {top, bottom} = list.getBoundingClientRect(), end = Math.min(bottom, innerHeight);
  if (at.top < top + at.height || at.bottom > end) list.scrollTop += (at.top + at.bottom - top - end) / 2;
}

// Brings the clock on Runs up to now.
function tick() {
  const {flown, came} = model.state;
  if (flown) model.flown = reads(flown, Date.now() - came, model.flown);
}

// Has it go on while trainings run. Nothing else is drawn for that.
function goOn() {
  const going = model.tab === "runs" && model.state?.flown?.a_second && !document.hidden && !calm.matches;
  const shows = going ? app.querySelectorAll(".clock>div") : [];
  if (!shows.length) return;
  tick();
  faces(model.flown).forEach((says, i) => says.forEach((said, j) => {
    const text = shows[i].children[j].firstChild;
    if (text.data !== said) text.data = said;
  }));
}

function draw() {
  if (!model.state) {
    show(`<div class="main"><div class="p"><div class="h">The dashboard's program is not answering</div><div class="note">Start it with <b>air65 dashboard</b>. This page asks again by itself.</div></div></div>`);
    return;
  }
  tick();
  const open = model.tab === "runs" && picks.run !== "" && !!model.chosen, now = model.tab + (open ? " open" : ""), down = scrollY;
  show(screen(model));
  if (measured()) show(screen(model));
  if (now === shown) return;
  places.set(shown, down);
  shown = now;
  scrollTo(0, open ? 0 : places.get(now) || 0);  // a run that is opened from the list starts at its top
  // The list of runs is another one than it was: it shows the run that is chosen, or was.
  if (open) opened = model.chosen.key;
  if (model.tab === "runs" && opened) reveal(app.querySelector(`.list [data-run="${CSS.escape(opened)}"]`));
}

// Draws at once what the list of runs is to show: nothing new has to be asked for that.
function sift(changes) {
  Object.assign(picks, changes);
  writeAddress();
  draw();
}

function changed(step = false) {
  writeAddress(step);
  refresh();
}

// Shows the page light or dark, as model.display and the device have it, and gives the
// browser's own bar the colour of the page's bar.
function display() {
  if (dark(model.display, device.matches)) root.dataset.display = "dark";
  else delete root.dataset.display;
  const bar = document.querySelector('meta[name="theme-color"]');
  if (bar) bar.content = getComputedStyle(root).getPropertyValue("--panel").trim();
}

// In a window larger than the screens were drawn for, all of it is drawn larger, by as much as
// both sides of the window allow. What the browser itself is set to enlarge comes on top: by that
// much the window is wider from outside than the page finds it from within.
function enlarge() {
  const set = outerWidth > 0 ? outerWidth / innerWidth : 1;
  root.style.setProperty("--larger", Math.max(1, Math.min(innerWidth * set / 1920, innerHeight * set / 1080)).toFixed(3));
}

// Opens what has that name under the top bar, or with "" shuts what is open.
function menu(name) {
  model.menu = name;
  draw();
}

// Has a flight of the chosen run made: a replay, or where its drones crash.
async function make(kind, circuit) {
  if (!model.chosen) return;
  const asked = new URLSearchParams({kind, run: model.chosen.key, circuit});
  const reply = await fetch("/make?" + asked, {method: "POST"});
  if (!reply.ok) console.warn(`/make answered ${reply.status}`);
  kept.clear();  // what the screens show of the run is no longer so
  refresh();
}

// The settings, and what there is to say more of the machine's numbers. A click on what opens one
// of them opens it, or shuts it if it is open; a click anywhere else but in what is open shuts it,
// and then does what it does otherwise.
document.addEventListener("click", event => {
  const sets = event.target.closest("[data-menu],[data-choose]");
  if (!sets) {
    if (model.menu && !event.target.closest(".menu,.tip")) menu("");
  } else if (sets.dataset.choose) {
    model.display = sets.dataset.choose;
    choose(model.display);
    display();
    draw();
  } else menu(model.menu === sets.dataset.menu ? "" : sets.dataset.menu);
});

app.addEventListener("click", event => {
  if (event.target.closest("a")) return;  // a link opens by itself
  const asks = event.target.closest("[data-make]");
  if (asks) { make(asks.dataset.make, asks.dataset.circuit); return; }
  const el = event.target.closest("[data-tab],[data-watch],[data-run],[data-measure],[data-track],[data-across],[data-show],[data-at],[data-sort]");
  if (!el) return;
  const d = el.dataset;
  if (!d.tab && d.show != null) { sift({show: d.show}); return; }
  if (d.at != null) { sift({at: d.at}); return; }
  if (d.sort != null) { sift({sort: d.sort === picks.sort ? "" : d.sort}); return; }  // a second press, and it is as it was
  if (d.tab) {
    if (d.tab === "runs" && (picks.tab === "runs" || d.show != null)) picks.run = "";  // back to all of them
    if (d.show != null) Object.assign(picks, {show: d.show, at: "", find: ""});
    picks.tab = d.tab;
  } else if (d.watch) picks.watch = d.watch;
  else if (d.run != null) Object.assign(picks, {run: d.run, tab: "runs"});  // with no name, back to the list
  else if (d.measure) picks.measure = d.measure;
  else if (d.track) picks.track = d.track;
  else if (d.across) picks.across = d.across;
  changed(d.tab != null || d.run != null);
});

app.addEventListener("input", event => {
  if (event.target.id === "find") sift({find: event.target.value.trim()});
});

app.addEventListener("change", event => {
  const el = event.target;
  if (el.id === "find") return;  // it was followed letter by letter
  if (el.id === "watch") picks.watch = el.value;
  else if (el.dataset.slot != null) {
    const keys = model.compare ? model.compare.runs.map(r => r.key) : [];
    if (el.value) keys[+el.dataset.slot] = el.value; else keys.splice(+el.dataset.slot, 1);
    picks.compare = [...new Set(keys.filter(Boolean))];
  }
  el.blur();
  changed();
});

app.addEventListener("keydown", event => {
  if (event.key === "Enter" && event.target.matches("[role=link]")) event.target.click();
});
// Esc shuts what is open under the top bar, and the keyboard is back on what opened it.
document.addEventListener("keydown", event => {
  if (event.key !== "Escape" || !model.menu) return;
  const opened = `[data-menu="${model.menu}"]`;
  menu("");
  app.querySelector(opened)?.focus({preventScroll: true});
});
for (const touch of ["pointerdown", "keydown", "scroll"]) addEventListener(touch, () => { touched = Date.now(); }, {capture: true, passive: true});
device.addEventListener("change", display);
addEventListener("resize", enlarge);
addEventListener("hashchange", () => { readAddress(); refresh(); });
document.addEventListener("visibilitychange", () => { if (!document.hidden) refresh(); });
setInterval(() => { if (!document.hidden) refresh(); }, EVERY_MS);  // a hidden page asks nothing
setInterval(goOn, TICK_MS);
history.scrollRestoration = "manual";  // draw() knows where each screen was
readAddress();
display();
enlarge();
refresh();
