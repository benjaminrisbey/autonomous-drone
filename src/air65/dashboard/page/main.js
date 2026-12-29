// The page in the browser: it asks the dashboard's program what there is, draws it, and takes
// the clicks. All drawing is in screen.js; nothing here knows how a screen looks.

import {screen} from "./screen.js";
import {patch} from "./patch.js";
import {resizable} from "./boxes.js";
import {detailed} from "./details.js";
import {reading} from "./reading.js";
import {command, plots as plotsNow, settings, wrote} from "./now.js";
import {chosen as chosenPilot, picking as pickingOfPilots} from "./pilots.js";
import {ALL, NONE, everyTrack, picking, plots as plotsCompared} from "./compare.js";
import {copy, dialog, head, toast} from "./dialogs.js";
import {boxed} from "./boxing.js";
import {esc} from "./draw.js";
import {drawings} from "./drawings.js";
import {heading, tell} from "./heading.js";
import {menus} from "./menus.js";
import {TABS, numbers, remember} from "./parts.js";
import {MOST_COMPARED, NUMBERS, mapped, sifted} from "./runs.js";
import {shell} from "./shell.js";
import {spanned, toggled} from "./sieve.js";
import {choosing} from "./track-picker.js";
import {airborne, attend} from "./fly.js";

const app = document.getElementById("app");
const EVERY_MS = 2000;  // between two looks at the state
const PATIENCE_MS = 15000;  // for an answer: a phone that wakes up may ask before it has its line back
const CALM_MS = 10000;  // without a touch, before the page starts anew by itself
// How old an answer may be before it is asked for again.
const FRESH_MS = {running: 5000, over: 30000, pilots: 30000, compare: 10000, tracks: 3600000};
// What the address keeps, each with what it is where the address does not say.
const SAID = {tab: "now", watch: "", view: "", measure: "", beside: "", moment: "", than: "", track: "", pilot: "", across: "update", find: "", only: "", within: "", wide: "", row: "", sort: "", columns: "", part: "results", lift: "", season: "", seek: "", kind: "", learned: "", order: ""};
const picks = {...SAID, compare: []};
// `sizes` is the room that each drawing has, `told` which part of the drawer is open, and `seeks` what
// is looked for among the settings there. `waits` is whether the screen has nothing to show yet, and
// `pilot` the training that made the pilot that is marked on Pilots. `tracks` are all there are, and
// `before` is the one that Compare showed before it showed all of them.
const model = {tab: "now", state: null, watch: "", run: null, pilots: null, pilot: null, compare: null, tracks: null, before: "", picks, waits: false, told: "", seeks: "", sizes: {}};
const STACKED = matchMedia("(max-width:1099px)");  // where what is marked stands far from its row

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
  if (tab === "pilots") {
    [answers.pilots, answers.tracks] = await Promise.all([ask("/pilots", FRESH_MS.pilots), ask("/flights/tracks", FRESH_MS.tracks)]);
    // Of the one that is marked there is more, which comes as soon as it is there.
    const {key} = chosenPilot(answers.pilots, picks) || {};
    if (model.pilots && known(key)) answers.pilot = await detail(key);
    else again = true;
  }
  if (tab === "compare") {
    const none = picks.compare[0] === NONE && {runs: [], differs: [], judged: [], rule: ""};
    [answers.compare, answers.tracks] = await Promise.all([none || ask("/compare?runs=" + encodeURIComponent(picks.compare.join(",")), FRESH_MS.compare), ask("/flights/tracks", FRESH_MS.tracks)]);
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

// While the first answers are on their way, the shape of what is to come.
const BONES = `<div class="page bones"><div class="side"><i class="bone" style="height:170px"></i><i class="bone fills"></i></div><i class="bone wide"></i></div>`;
const SILENT = `<section class="p opens fills"><h1 class="big">No answer</h1><p>The dashboard's program is not running. It is started with</p><div class="code">air65 dashboard</div></section>`;

const now = () => model.tab === "now" ? `now ${model.watch}` : model.tab;  // what is shown, by a name for it
const lists = () => [...app.querySelectorAll("[data-keep]")];
function draw() {
  const fly = model.tab === "fly";
  // Now is the run that learns, or the newest. Another one that is open is one of Runs.
  tell({on: model.tab === "now" && model.watch && model.watch !== model.state?.lead ? "runs" : model.tab, state: model.state, compared: named().length});
  if (!model.state) { show(SILENT); return; }
  attend(model.tab, model.state);
  if (model.waits) { show(model.state.lost ? SILENT : BONES); return; }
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
const told = () => head(`Settings, ${esc(model.run.name)}`) + settings(model.run, model.told, model.seeks);

// What J and K go along: the runs or the pilots, and from there up to what stands over them. On Fly
// they scroll.
const ROWS = ".pick[data-watch],[data-line].whole,.whole[data-pilot],.choosing .whole", ABOVE = "select[data-pick]:enabled";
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

// The runs that are compared: those that were named, or else those that the program chose.
const named = () => picks.compare.filter(key => key !== NONE);
const compared = () => picks.compare.length ? named() : model.compare?.runs.map(r => r.key) || [];
const held = keys => choose({compare: keys.length ? keys : [NONE], lift: keys.includes(picks.lift) ? picks.lift : ""});
const COPIES = {error: () => copy(wrote(model.run), "Copied"), command: () => copy(command(model.run), "Command copied")};
function copyLink() {
  const said = new URLSearchParams({tab: "compare", compare: compared().join(",")});
  for (const key of ["track", "part", "season", "measure"]) if (picks[key] !== SAID[key]) said.set(key, picks[key]);
  copy(`${location.origin}/#${said}`, "Link copied");
}

// Marks a run for Compare, or no longer. Where there are as many as it holds, the first makes room.
const ticked = key => named().includes(key) ? named().filter(one => one !== key) : [...named(), key].slice(-MOST_COMPARED);
// A press on a run in the table marks it, and one on the marked run opens it. Where the page is stacked,
// what is said of the marked one is out of sight, so there it opens at once.
const line = key => picks.row === key || STACKED.matches ? go({tab: "now", watch: key}) : sift({row: key});
// What a press on each kind of thing does, by what it is marked with.
const DOES = {
  make: circuit => make(circuit),
  settings: () => { Object.assign(model, {told: "", seeks: ""}); drawer.draw(told()); drawer.showModal(); },
  told: part => { model.told = part; draw(); },
  copy: what => what === "link" ? copyLink() : COPIES[what](),
  add: key => held([...new Set([...compared(), key])].slice(0, MOST_COMPARED)),
  drop: key => held(compared().filter(one => one !== key)),
  clear: () => {  // taken away with one press, and so brought back with one
    const before = {compare: [...picks.compare], lift: picks.lift}, n = picks.tab === "compare" ? compared().length : named().length;
    if (picks.tab === "compare") held([]); else choose({compare: []});
    if (n) toast(`${n} taken away`, "ok", ["Undo", () => choose(before)]);
  },
  lift: key => sift({lift: key === picks.lift ? "" : key}),  // a second press, and none stands out
  part: which => sift({part: which}),
  moment: which => sift({moment: which}),
  season: which => sift({season: which}),
  kind: which => sift({kind: which}),
  anew: () => sift({only: "", within: "", find: ""}),
  forget: () => sift({find: ""}),
  only: said => { const at = said.indexOf("="); sift({only: toggled(picks.only, said.slice(0, at), said.slice(at + 1))}); },
  free: id => sift({within: spanned(picks.within, id)}),
  wide: on => sift({wide: on}),
  sort: by => sift({sort: by === picks.sort ? "" : by}),  // a second press, and it is as it was
  view: which => sift({view: which}),
  across: which => sift({across: which}),
  page: id => go({tab: id}),
  tab: id => go({tab: id}),
  watch: key => go({tab: "now", watch: key}),
  line,
  pilot: (key, el) => choose({pilot: key, ...el.dataset.of ? {track: el.dataset.of} : {}}),
  // On the wall of Pilots a second press takes the order away again.
  track: circuit => {
    if (circuit === ALL && picks.track !== ALL) model.before = picks.track;
    sift({track: picks.tab === "pilots" && circuit === picks.track ? "" : circuit});
  },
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
// The keyboard marks the run that it comes to.
app.addEventListener("focusin", event => { const {line: key} = event.target.dataset; if (key && event.target.matches(".whole:focus-visible") && key !== picks.row) sift({row: key}); });

app.addEventListener("input", event => {
  if (event.target.id === "find") sift({find: event.target.value.trim()});
  else if (event.target.id === "find-pilot") sift({seek: event.target.value.trim()});
  else if (event.target.dataset.span) sift({within: slid(event.target, picks.within)});
});
drawer.addEventListener("input", event => { if (event.target.id === "find-told") { model.seeks = event.target.value.trim(); draw(); } });

const DRAWN = ["sort", "measure", "track", "beside", "than", "learned", "order"];  // what needs no other answer to be shown
app.addEventListener("change", event => {
  const el = event.target, {pick, tick, only, column, moreOf} = el.dataset;
  if (tick != null) { sift({compare: ticked(tick)}); return; }
  if (only != null) { DOES.only(only); return; }
  if (column) { const turned = picks.columns ? picks.columns.split(",") : []; sift({columns: (turned.includes(column) ? turned.filter(one => one !== column) : [...turned, column]).join(",")}); return; }
  if (el.type === "search" || el.dataset.span) return;  // it was followed as it went
  el.blur();
  if (moreOf && el.value) DOES.only(`${moreOf}=${el.value}`);
  else if (DRAWN.includes(pick)) sift({[pick]: el.value});
});

// A box that is drawn on the map of the runs sets the limits of both its numbers. A press on a dot
// marks its run.
boxed(app, "[data-box]", {
  drawn: name => { const {dots, ...axes} = mapped(model.state.runs, sifted(model.state, picks), picks.row, model.state); return {...axes, dots, size: model.sizes[name]}; },
  chose: ({x, y}, box) => {
    const [across, up] = box.dataset.box.split(":"), round = (id, v, way) => { const {step} = NUMBERS.find(n => n.id === id); return way(v / step) * step; };
    sift({within: spanned(spanned(picks.within, across, Math.max(0, round(across, x[0], Math.floor)), round(across, x[1], Math.ceil)), up, Math.max(0, round(up, y[0], Math.floor)), Math.min(100, round(up, y[1], Math.ceil)))});
  },
  pressed: key => sift({row: key}),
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
readAgain = reading(() => model.waits || !model.state ? {} : ({now: plotsNow, compare: plotsCompared}[model.tab] || (() => ({})))(model));
// The keys of the lists: F looks in the one that is open, and X marks what the keyboard is on.
function find() {
  const [field] = seen("#find,#find-pilot");
  if (!field) return false;
  field.focus();
}
function mark() {
  const one = model.tab === "compare" && document.activeElement.closest("[data-one]")?.dataset.one;
  if (one) { DOES[compared().includes(one) ? "drop" : "add"](one); return; }
  const key = model.tab === "runs" ? picks.row || document.querySelector(".tr.on")?.dataset.row : document.activeElement.closest(".tr")?.querySelector("[data-tick]")?.dataset.tick;
  if (!key) return false;
  sift({compare: ticked(key)});
}
// And those of Compare: T opens the tracks, as on Fly, and [ and ] go to the one beside.
const picked = () => model.tab === "pilots" ? pickingOfPilots(model, everyTrack(model)) : picking(model);
const tracking = choosing(dialog("f-tracks", "Track"), {known: () => picked().all, chosen: () => picked().chosen, told: () => picked().told, picked: id => DOES.track(id)});
const pressed = i => { const step = seen(".track-of .right>.btn")[i]; if (!step || step.disabled) return false; step.click(); };
const tracked = () => ({t: tracking.open, "[": () => pressed(0), "]": () => pressed(1)});
// Esc shuts the large filters of Runs, as it shuts whatever lies over a page. It is asked before the keys
// of the shell, so that one press shuts a list that is open there, and only the next one the filters.
addEventListener("keydown", event => {
  if (event.key !== "Escape" || model.tab !== "runs" || !picks.wide || event.target.matches?.("input,select") || document.querySelector("dialog[open],.choices:not([hidden]),details[open]")) return;
  sift({wide: ""});
});
shell({
  state: () => model.state, off: airborne, on: () => model.tab === "fly" ? "fly" : "training",
  rows: () => model.tab === "fly" ? [] : seen(ROWS), above: () => model.tab === "fly" ? [] : seen(ABOVE),
  own: () => ({...numbers(), ...model.tab === "fly" ? {} : {f: find, x: mark}, ...model.tab === "compare" ? tracked() : model.tab === "pilots" ? {t: tracking.open} : {}}),
});
refresh();
