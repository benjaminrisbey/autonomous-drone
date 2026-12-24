// The page in the browser: it asks the dashboard's program what there is, draws it, and takes
// the clicks. All drawing is in screen.js; nothing here knows how a screen looks.

import {screen} from "./screen.js";
import {TABS} from "./top.js";
import {chosen, choose, dark} from "./display.js";

const app = document.getElementById("app");
const EVERY_MS = 2000;  // between two looks at the state
// How old an answer may be before it is asked for again.
const FRESH_MS = {running: 5000, over: 30000, pilots: 30000, compare: 10000, guide: 60000};
// What the address keeps, each with what it is where the address does not say.
const SAID = {tab: "now", watch: "", run: "", measure: "", track: "", across: "update"};
const picks = {...SAID, compare: []};
// `menu` is the menu that is open, "" while none is. `display` is how the page was chosen to be
// shown on this device: "device", "light" or "dark".
const model = {tab: "now", state: null, watch: "", run: null, chosen: null, pilots: null, compare: null, guide: null, picks, still: false, menu: "", display: chosen()};
const device = matchMedia("(prefers-color-scheme: dark)");  // whether the device is set to dark
const kept = new Map();  // answers by address, each with when it came
let drawn = "", busy = false, again = false;

function readAddress() {
  const said = new URLSearchParams(location.hash.slice(1));
  for (const key in SAID) picks[key] = said.get(key) || SAID[key];
  picks.compare = (said.get("compare") || "").split(",").filter(Boolean);
}

function writeAddress() {
  const said = new URLSearchParams();
  for (const key in SAID) if (picks[key] !== SAID[key]) said.set(key, picks[key]);
  if (picks.compare.length) said.set("compare", picks.compare.join(","));
  history.replaceState(null, "", "#" + said);
}

// The answer to an address, asked for again only once it is older than `fresh` ms. null where
// there is no such thing, as for a run whose files are gone.
async function ask(address, fresh) {
  const had = kept.get(address);
  if (had && Date.now() - had.at < fresh) return had.answer;
  const reply = await fetch(address, {cache: "no-store"});
  if (reply.status === 404) return null;
  if (!reply.ok) throw new Error(`${address} answered ${reply.status}`);
  const answer = await reply.json();
  kept.set(address, {at: Date.now(), answer});
  return answer;
}

// Whether a flight of this run is being made for the screens, or waits its turn.
const flying = run => Object.values(run.flights || {}).some(f => [f.replay, f.places].some(told => told.state === "making" || told.state === "waiting"));

async function look() {
  // The page is read anew whenever it is opened, its program only when that starts. A program from
  // before it could say where the page is open answers to its own computer alone.
  const state = {here: true, ...await ask("/state", 0)};
  const known = key => state.runs.some(r => r.key === key) ? key : "";
  const watch = known(picks.watch) || state.lead || "", chosen = known(picks.run) || watch;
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

// What has the keyboard, as something to find it by after the screen is drawn again.
function holding() {
  const el = document.activeElement;
  if (!el || !app.contains(el)) return "";
  const [name] = Object.keys(el.dataset);
  if (!name) return el.id ? "#" + el.id : "";
  return `[data-${name.replace(/[A-Z]/g, c => "-" + c.toLowerCase())}="${CSS.escape(el.dataset[name])}"]`;
}

function draw() {
  if (!model.state) {
    app.innerHTML = `<div class="main"><div class="p grow"><div class="h">The dashboard's program is not answering</div><div class="note" style="margin-top:12px">Start it with <b>air65 dashboard</b>. This page asks again by itself.</div></div></div>`;
    return;
  }
  const el = document.activeElement;
  if (el && el.tagName === "SELECT" && app.contains(el)) return;  // a list may be open
  const html = screen(model);
  if (html === drawn) return;
  const places = [...app.querySelectorAll("[data-keep]")].map(kept => [kept.dataset.keep, kept.scrollTop]);
  const held = holding();
  app.innerHTML = drawn = html;
  for (const [name, at] of places) {
    const there = app.querySelector(`[data-keep="${name}"]`);
    if (there) there.scrollTop = at;
  }
  const back = held && app.querySelector(held);
  if (back) back.focus({preventScroll: true});
}

function changed() {
  writeAddress();
  drawn = "";
  refresh();
}

// Shows the page light or dark, as model.display and the device have it, and gives the
// browser's own bar the colour of the page's bar.
function display() {
  const root = document.documentElement;
  if (dark(model.display, device.matches)) root.dataset.display = "dark";
  else delete root.dataset.display;
  const bar = document.querySelector('meta[name="theme-color"]');
  if (bar) bar.content = getComputedStyle(root).getPropertyValue("--panel").trim();
}

// Opens the menu by that name, or with "" shuts the one that is open.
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

// A list that was opened and shut again without a choice still has the keyboard, and while it
// has, nothing is drawn. A click anywhere else takes the keyboard from it, whichever browser.
document.addEventListener("click", event => {
  const el = document.activeElement;
  if (el && el.tagName === "SELECT" && !el.contains(event.target)) el.blur();
}, true);

// The settings. A click on what opens a menu opens it, or shuts it if it is open; a click
// anywhere else but in the open menu shuts it, and then does what it does otherwise.
document.addEventListener("click", event => {
  const sets = event.target.closest("[data-menu],[data-choose]");
  if (!sets) {
    if (model.menu && !event.target.closest(".menu")) menu("");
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
  const el = event.target.closest("[data-tab],[data-watch],[data-run],[data-measure],[data-track],[data-across]");
  if (!el) return;
  const d = el.dataset;
  if (d.tab) picks.tab = d.tab;
  else if (d.watch) picks.watch = d.watch;
  else if (d.run) Object.assign(picks, {run: d.run, tab: "runs"});
  else if (d.measure) picks.measure = d.measure;
  else if (d.track) picks.track = d.track;
  else if (d.across) picks.across = d.across;
  changed();
});

app.addEventListener("change", event => {
  const el = event.target;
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
// Esc shuts an open menu, and the keyboard is back on what opened it.
document.addEventListener("keydown", event => {
  if (event.key !== "Escape" || !model.menu) return;
  const opened = `[data-menu="${model.menu}"]`;
  menu("");
  app.querySelector(opened)?.focus({preventScroll: true});
});
device.addEventListener("change", display);

function fit() {
  const scale = Math.min(innerWidth / 1920, innerHeight / 1080);
  app.style.transform = `scale(${scale})`;
  app.style.left = (innerWidth - 1920 * scale) / 2 + "px";
  app.style.top = (innerHeight - 1080 * scale) / 2 + "px";
}

addEventListener("resize", fit);
addEventListener("hashchange", () => { readAddress(); drawn = ""; refresh(); });
document.addEventListener("visibilitychange", () => { if (!document.hidden) refresh(); });
setInterval(() => { if (!document.hidden) refresh(); }, EVERY_MS);  // a hidden page asks nothing
readAddress();
display();
fit();
refresh();
