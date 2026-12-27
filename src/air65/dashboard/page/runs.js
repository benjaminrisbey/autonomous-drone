// The Runs screen: every training there is a log of, in a table that is sifted and put in order. A
// press on one opens it on Now, and those that are ticked are held against each other on Compare.

import {apart, brief, count, esc, fix, part, percent, real, sure} from "./draw.js";
import {clock} from "./airtime.js";
import {icon, mark} from "./icons.js";
import {clean, stands} from "./order.js";

export const MOST_COMPARED = 3;

// Which runs the list can be of: by how far they are,
const SHOWS = [
  ["", "All states", () => true],
  ["running", "Running", r => r.alive],
  ["waiting", "Waiting", r => r.waits],
  ["finished", "Finished", r => !r.alive && r.state === "finished"],
  ["cut", "Cut short", r => !r.alive && !r.waits && r.state !== "finished"],
];
// and by the machine they are on, where trainings are fetched from others too.
const places = state => (state.machines || []).length ? [
  ["", "Everywhere", () => true],
  ["here", "This machine", r => !r.machine],
  ...state.machines.map(m => ["on " + m.name, m.name, r => r.machine === m.name]),
] : [];

// Two ways to put runs in order by a number of theirs. One without that number stands last.
const least = of => (a, b) => (real(of(a)) ? of(a) : Infinity) - (real(of(b)) ? of(b) : Infinity) || 0;
const most = of => least(r => real(of(r)) ? -of(r) : null);
const LOOKS = ["r", "y", "b", "n", "g", "w"];  // of the states: first what is wrong, then what runs
const SAYS = {r: "bad", y: "warn", b: "hot"};
const number = (key, digits) => r => real(r.now[key]) ? fix(r.now[key], digits) : "";
// The columns of the table: what each is called, the order in which a press on that puts the runs,
// and what it says of a run. Unasked, the runs stand as they come: the running ones, then the newest.
const COLUMNS = [
  {key: "name", name: "Run", order: (a, b) => a.key.localeCompare(b.key, "en", {numeric: true})},
  {key: "state", name: "State", order: (a, b) => LOOKS.indexOf(a.look) - LOOKS.indexOf(b.look), says: r => { const {kind, share} = stands(r); return `${mark(kind, "", share)}<span class="cut ${SAYS[r.look] || "q"}">${esc(r.banner)}</span>`; }},
  {key: "share", name: "How far", order: most(r => r.share), says: r => r.share == null ? "" : part(r.share, percent(r.share), r.alive ? "" : "n")},
  {key: "time", name: "Time", order: (a, b) => least(r => r.left_s)(a, b) || most(r => r.heard_at)(a, b), says: r => r.left ? `${esc(r.left)} left` : `<span class="q">${esc(brief(r.heard))}</span>`},
  {key: "flown", name: "Flown", order: most(r => r.flown_s), says: r => `<span class="q">${esc(r.flown)}</span>`},
  {key: "reward", name: "Reward", order: most(r => r.now.reward), says: number("reward", 2), figure: true},
  {key: "gates", name: "Gates/s", order: most(r => r.now.gates), says: number("gates", 2), figure: true},
  {key: "crashes", name: "Crashes/s", order: least(r => r.now.crashes), says: number("crashes", 3), figure: true},
  {key: "clean", name: "Flew clean", order: most(clean), says: r => r.tests.length ? part(clean(r), percent(clean(r)), sure(clean(r))) : ""},
  {key: "from", name: "Goes on from", order: (a, b) => (a.parent || "~").localeCompare(b.parent || "~", "en", {numeric: true}), says: r => `<span class="q long" title="${esc(apart(r))}">${esc([r.parent, r.machine && `on ${r.machine}`].filter(Boolean).join(", "))}</span>`},
];

// Whether all that was typed is found in what the list says of a run, in any order.
function like(r, typed) {
  const said = [r.key, r.banner, r.line, r.parent || "", apart(r)].join(" ").toLowerCase();
  return typed.toLowerCase().split(/\s+/).every(word => said.includes(word));
}

function line(r, picked) {
  const ticked = picked.includes(r.key), full = !ticked && picked.length >= MOST_COMPARED;
  const cells = COLUMNS.filter(c => c.says).map(c => `<div class="c c-${c.key}${c.figure ? " fig" : ""}">${c.says(r)}</div>`).join("");
  return `<div class="tr${ticked ? " on" : ""}" data-row="${esc(r.key)}"><input type="checkbox" class="tick" data-tick="${esc(r.key)}" aria-label="Compare ${esc(r.name)}"${ticked ? " checked" : ""}${full ? ` disabled title="Up to ${MOST_COMPARED} at once"` : ""}><button class="long whole" data-watch="${esc(r.key)}" title="${esc(r.line)}">${esc(r.key)}</button>${cells}</div>`;
}

export function runs(model) {
  const all = model.state.runs, {show, at, find, sort, compare: picked} = model.picks, spots = places(model.state);
  const one = (kinds, key) => kinds.find(([k]) => k === key) || ["", "", () => true];
  const [kind, , shows] = one(SHOWS, show), [spot, , there] = one(spots, at), column = COLUMNS.find(c => c.key === sort);
  const some = all.filter(r => shows(r) && there(r) && like(r, find || ""));
  if (column) some.sort(column.order);
  // Each choice says how many runs it would show, of those that the other drop-down leaves.
  const counted = (kinds, left) => kinds.map(([key, name, of]) => [key, name, all.filter(r => of(r) && left(r)).length]);
  const choice = (id, says, chosen, kinds) => `<select data-pick="${id}" aria-label="${says}">${kinds.map(([key, name, n]) => `<option value="${esc(key)}"${key === chosen ? " selected" : ""}>${esc(name)}${key ? ` (${count(n)})` : ""}</option>`).join("")}</select>`;
  const states = counted(SHOWS, there).filter(([key, , n]) => n || key === kind || !key);
  // On a phone, where no heading can be pressed, the order is a drop-down.
  const order = `<select class="order" data-pick="sort" aria-label="Order"><option value="">Newest first</option>${COLUMNS.map(c => `<option value="${c.key}"${c === column ? " selected" : ""}>${c.name}</option>`).join("")}</select>`;
  const ticked = picked.filter(key => all.some(r => r.key === key));
  const chosen = ticked.length ? `<div class="chosen"><span class="q">${ticked.length} chosen</span><button class="btn bare" data-clear>Clear</button><button class="btn main" data-tab="compare">${icon("compare", "small")}Compare</button></div>` : "";
  const found = some.length === all.length ? count(all.length) : `${count(some.length)} of ${count(all.length)}`;
  const heads = COLUMNS.map(c => `<button class="c c-${c.key}${c.figure ? " fig" : ""}" data-sort="${c.key}" aria-pressed="${c === column}">${c.name}${c === column ? icon("down", "small") : ""}</button>`).join("");
  const none = all.length ? `<div class="empty">${icon("search")}<b>No run is like that</b><button class="btn" data-anew>Show all ${count(all.length)}</button></div>` : `<div class="empty">${icon("training")}<b>No runs yet</b></div>`;
  return `<div class="page runs" id="runs"><div class="hh top-of"><h1 class="n3">Runs</h1><span class="q">${found}</span><span class="grow"></span>${model.state.flown ? clock(model.state.flown, model.flown) : ""}</div>
<div class="sift"><label class="field">${icon("search", "small")}<input id="find" type="search" placeholder="Find a run" aria-label="Find a run" autocomplete="off" spellcheck="false" value="${esc(find || "")}"></label>${choice("show", "Which runs", kind, states)}${spots.length ? choice("at", "On which machine", spot, counted(spots, shows)) : ""}${order}<span class="grow"></span>${chosen}</div>
<div class="scroll table" data-keep="runs"><div class="tr hd"><span></span>${heads}</div>${some.map(r => line(r, ticked)).join("") || none}</div></div>`;
}
