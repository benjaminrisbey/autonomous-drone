// The page in the browser: it asks the dashboard's program what there is, draws it, and takes
// the clicks. All drawing is in screen.js; nothing here knows how a screen looks.

import {reads, faces} from "./airtime.js";
import {screen} from "./screen.js";
import {patch} from "./patch.js";
import {resizable} from "./boxes.js";
import {detailed} from "./details.js";
import {reading} from "./reading.js";
import {command, plots as plotsNow, settings} from "./now.js";
import {plots as plotsCompared} from "./compare.js";
import {copy, dialog, head, toast} from "./dialogs.js";
import {icon} from "./icons.js";
import {esc} from "./draw.js";
import {heading, tell} from "./heading.js";
import {TABS, remember} from "./parts.js";
import {MOST_COMPARED} from "./runs.js";
import {shell} from "./shell.js";
import {airborne, attend} from "./fly.js";

const app = document.getElementById("app");
const EVERY_MS = 2000;  // between two looks at the state
const PATIENCE_MS = 15000;  // for an answer: a phone that wakes up may ask before it has its line back
const CALM_MS = 10000;  // without a touch, before the page starts anew by itself
const TICK_MS = 50;  // between two steps of the clock on Runs
// How old an answer may be before it is asked for again.
const FRESH_MS = {running: 5000, over: 30000, pilots: 30000, compare: 10000};
// What the address keeps, each with what it is where the address does not say.
const SAID = {tab: "now", watch: "", view: "", measure: "", beside: "", track: "", across: "update", show: "", at: "", find: "", sort: ""};
const picks = {...SAID, compare: []};
// `sizes` is the room that each drawing has, and `told` which settings the drawer shows.
// `waits` is whether the screen has nothing to show yet.
// `flown` is what the clock on Runs shows, in seconds.
const model = {tab: "now", state: null, flown: 0, watch: "", run: null, pilots: null, compare: null, picks, waits: false, told: "", sizes: {}};
const calm = matchMedia("(prefers-reduced-motion: reduce)");  // whether it is set to show little that moves

const kept = new Map();  // answers by address, each with when it came
const places = new Map();  // how far down each screen was, for when it is come back to
let drawn = "", shown = "", busy = false, again = false;
let made = "", touched = 0;  // the mark of the files this page is made of, and when it was last touched

function readAddress() {
  const said = new URLSearchParams(location.hash.slice(1));
  for (const key in SAID) picks[key] = said.get(key) || SAID[key];
  picks.compare = (said.get("compare") || "").split(",").filter(Boolean);
  if (said.get("run")) Object.assign(picks, {tab: "now", watch: said.get("run")});  // as links to a run once were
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
const NEEDS = {now: "run", pilots: "pilots", compare: "compare"};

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
  if (tab === "pilots") answers.pilots = await ask("/pilots", FRESH_MS.pilots);
  if (tab === "compare") answers.compare = await ask("/compare?runs=" + encodeURIComponent(picks.compare.join(",")), FRESH_MS.compare);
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

// While the first answers are on their way, the shape of what is to come.
const BONES = `<div class="hh top-of"><i class="bone" style="width:180px;height:20px"></i></div><div class="bones">${[92, 70, 84, 58, 76, 64, 88].map(w => `<i class="bone" style="width:${w}%"></i>`).join("")}</div>`;
const SILENT = `<div class="empty">${icon("warn", "bad")}<b>The dashboard's program is not answering</b><span>It is started with</span><div class="code">air65 dashboard</div></div>`;

const now = () => model.tab === "now" ? `now ${model.watch}` : model.tab;  // what is shown, by a name for it
const lists = () => [...app.querySelectorAll("[data-keep]")];
function draw() {
  const fly = model.tab === "fly";
  tell(fly ? {on: "fly", tab: "", state: model.state} : {on: "training", tab: model.tab, state: model.state});
  if (!model.state) { show(SILENT); return; }
  attend(model.tab, model.state);
  if (model.waits) { show(model.state.lost ? SILENT : BONES); return; }
  tick();
  const other = now() !== shown, was = other && {page: scrollY, lists: Object.fromEntries(lists().map(list => [list.dataset.keep, list.scrollTop]))};
  show(screen(model));
  if (measured()) show(screen(model));
  if (drawer.open) drawer.draw(told());
  if (!other) return;
  // What is come back to is as far down as it was left.
  places.set(shown, was);
  shown = now();
  const {page = 0, lists: kept = {}} = places.get(shown) || {};
  for (const list of lists()) if (list.dataset.keep !== "runs" || model.tab === "runs") list.scrollTop = kept[list.dataset.keep] || 0;
  scrollTo(0, page);
  if (model.tab === "now") reveal(app.querySelector(".pick.on"));
}

// The settings of the open run.
const drawer = dialog("drawer", "What the run was told");
const told = () => head(`${esc(model.run.name)}, settings`) + settings(model.run, model.told);

// What J and K go along: the runs, the pilots, or what is compared, and from there up to what stands
// over them. On Fly they scroll.
const ROWS = ".pick[data-watch],.whole[data-watch],[data-slot]", ABOVE = "select[data-pick]:enabled";
const seen = some => [...document.querySelectorAll(some)].filter(node => node.offsetParent);
// And what its own keys do: a number opens the screen in that place of the menu.
const SCREENS = Object.fromEntries(TABS.map(([id], i) => [i + 1, () => go({tab: id})]));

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
function choose(changes) {
  Object.assign(picks, changes);
  writeAddress();
  refresh();
}

// Has the open run's pilot flown again, to find where its drones crash.
async function make(circuit) {
  if (!model.run) return;
  const asked = new URLSearchParams({run: model.run.key, circuit});
  const reply = await fetch("/make?" + asked, {method: "POST"});
  if (!reply.ok) toast("The flight could not be asked for", "no");
  kept.clear();  // what the screens show of the run is no longer so
  refresh();
}

// The runs that are compared, without the one at a place, or with another there.
const compared = (i, key) => {
  const keys = model.compare ? model.compare.runs.map(r => r.key) : [];
  if (key) keys[i] = key; else keys.splice(i, 1);
  return [...new Set(keys.filter(Boolean))];
};
const COPIES = {error: () => copy(model.run.error.join("\n"), "Error copied"), command: () => copy(command(model.run), "Command copied")};
function copyLink() {
  const said = new URLSearchParams({tab: "compare", compare: compared(-1, "none").filter(key => key !== "none").join(",")});
  copy(`${location.origin}/#${said}`, "Link copied");
}

// What a press on each kind of thing does, by what it is marked with.
const DOES = {
  make: circuit => make(circuit),
  settings: () => { model.told = ""; drawer.draw(told()); drawer.showModal(); },
  copy: what => what === "link" ? copyLink() : COPIES[what](),
  drop: i => choose({compare: compared(+i)}),
  clear: () => sift({compare: []}),
  anew: () => sift({show: "", at: "", find: ""}),
  sort: by => sift({sort: by === picks.sort ? "" : by}),  // a second press, and it is as it was
  beside: key => sift({beside: key}),
  view: which => sift({view: which}),
  across: which => sift({across: which}),
  tab: id => go({tab: id}),
  watch: key => go({tab: "now", watch: key}),
  measure: key => sift({measure: key}),
};
const PRESSED = Object.keys(DOES).map(name => `[data-${name}]`).join(",");
function press(event) {
  const el = event.target.closest(PRESSED), link = event.target.closest("a");
  if (!el || link && (link !== el || event.ctrlKey || event.metaKey || event.shiftKey)) return;  // a link opens by itself
  event.preventDefault();
  const name = Object.keys(DOES).find(name => el.dataset[name] != null);
  DOES[name](el.dataset[name]);
}
for (const part of [app, heading, drawer]) part.addEventListener("click", press);

app.addEventListener("input", event => {
  if (event.target.id === "find") sift({find: event.target.value.trim()});
});

const DRAWN = ["show", "at", "sort", "measure", "track"];  // what needs no other answer to be shown
for (const part of [app, drawer]) part.addEventListener("change", event => {
  const el = event.target, {pick, tick: run, slot} = el.dataset;
  if (run != null) { sift({compare: el.checked ? [...picks.compare, run].slice(-MOST_COMPARED) : picks.compare.filter(key => key !== run)}); return; }
  if (el.id === "find") return;  // it was followed letter by letter
  el.blur();
  if (pick === "told") { model.told = el.value; draw(); }
  else if (pick === "watch") go({watch: el.value});
  else if (DRAWN.includes(pick)) sift({[pick]: el.value});
  else if (slot != null) choose({compare: compared(+slot, el.value)});
});
for (const touch of ["pointerdown", "keydown", "scroll"]) addEventListener(touch, () => { touched = Date.now(); }, {capture: true, passive: true});
addEventListener("hashchange", () => { readAddress(); refresh(); });
document.addEventListener("visibilitychange", () => { if (!document.hidden) refresh(); });
setInterval(() => { if (!document.hidden) refresh(); }, EVERY_MS);  // a hidden page asks nothing
setInterval(goOn, TICK_MS);
history.scrollRestoration = "manual";  // draw() knows where each screen was
readAddress();
remember();
resizable();
detailed();
readAgain = reading(() => model.waits || !model.state ? {} : ({now: plotsNow, compare: plotsCompared}[model.tab] || (() => ({})))(model));
shell({
  state: () => model.state, off: airborne, on: () => model.tab === "fly" ? "fly" : "training",
  rows: () => model.tab === "fly" ? [] : seen(ROWS), above: () => model.tab === "fly" ? [] : seen(ABOVE),
  own: () => model.tab === "fly" ? {} : SCREENS,
});
refresh();
