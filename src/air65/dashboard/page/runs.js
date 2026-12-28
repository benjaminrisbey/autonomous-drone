// The Runs screen: every training there is a log of. At the left is what sifts them, in the middle a
// picture of which went on from which and a table of all, at the right the one that is marked. Those
// that are ticked are held against each other on Compare. With the larger filters open, the picture
// gives way to what a training was told and to its numbers, along which limits are dragged.

import {HUES, brief, count, esc, fix, kv, percent, real, scatter, sized, sure} from "./draw.js";
import {family, tree} from "./family.js";
import {icon} from "./icons.js";
import {clean, how, like} from "./order.js";
import {standard, stood, whenever} from "./now.js";
import {bar, big, button, chip, field, link, panel, plate, stage} from "./plates.js";
import {chosen, counted, keeps, meets, spans} from "./sieve.js";

export const MOST_COMPARED = 3;
const HERE = "This computer";
const DAY_S = 86400;

// What runs are sifted by, each word of it with its name and its colour.
const STATES = {learning: ["Learning", "lime"], waiting: ["Waiting", "grey"], finished: ["Finished", "green"], cut: ["Cut short", "orange"], failed: ["Failed", "red"]};
export const GROUPS = {Racing: "indigo", Slow: "cyan", "Unseen tracks": "pink", "First flights": "lilac", Detector: "orange"};
const lineage = runs => { const up = tree(runs); return r => up(r).map(one => one.name); };
export const filters = runs => {
  const line = lineage(runs);
  return [{id: "state", name: "State", of: how}, {id: "group", name: "Kind", of: r => r.group || "Racing"}, {id: "on", name: "Machine", of: r => r.machine || HERE}, {id: "told", name: "Told", of: r => r.tries}, {id: "line", name: "Line of", of: r => r.descends ??= line(r)}];
};
// And their numbers. `least` is whether fewer is better.
export const NUMBERS = [
  {id: "clean", name: "Flew clean", of: r => real(clean(r)) ? 100 * clean(r) : null, says: v => `${fix(v, 0)} %`, colour: "green", step: 1},
  {id: "crashes", name: "Crashes a second", of: r => r.now.crashes, says: v => fix(v, 3), colour: "red", step: .001},
  {id: "hours", name: "Hours trained", of: r => r.hours, says: v => `${fix(v, 1)} h`, colour: "cyan", step: .1},
  {id: "days", name: "Days ago", of: (r, now = Date.now() / 1000) => Math.max(0, (now - r.heard_at) / DAY_S), says: v => `${fix(v, 0)} days`, colour: "orange", step: .5},
];

// Two ways to put runs in order by a number of theirs. One without that number stands last.
const least = of => (a, b) => (real(of(a)) ? of(a) : Infinity) - (real(of(b)) ? of(b) : Infinity) || 0;
const most = of => least(r => real(of(r)) ? -of(r) : null);
const number = (key, digits) => r => real(r.now[key]) ? fix(r.now[key], digits) : "–";
// The columns of the table: what each is called, the order in which a press on that puts the runs,
// and what it says of a run. Those that are `spare` are there once they are asked for.
const COLUMNS = [
  {key: "name", name: "Run", order: (a, b) => a.key.localeCompare(b.key, "en", {numeric: true})},
  {key: "state", name: "State", order: (a, b) => Object.keys(STATES).indexOf(how(a)) - Object.keys(STATES).indexOf(how(b)), says: r => { const at = r.share == null || how(r) === "finished" ? "" : how(r) === "learning" ? `, ${percent(r.share)}` : ` at ${percent(r.share)}`; return `${chip(HUES[r.look] || "grey")}<span class="cut${r.look === "r" ? " bad" : ""}">${esc(how(r) === "cut" || how(r) === "failed" ? STATES[how(r)][0] : r.banner)}${at}</span>`; }},
  {key: "clean", name: "Flew clean", order: most(clean), says: r => r.tests.length ? `${bar(clean(r), sure(clean(r)))}<b>${percent(clean(r))}</b>` : `<i></i><b>–</b>`},
  {key: "crashes", name: "Crashes/s", order: least(r => r.now.crashes), says: number("crashes", 3), figure: true},
  {key: "gates", name: "Gates/s", order: most(r => r.now.gates), says: number("gates", 2), figure: true},
  {key: "reward", name: "Reward", order: most(r => r.now.reward), says: number("reward", 2), figure: true},
  {key: "gave_up", name: "Gave up/s", order: least(r => r.now.gave_up), says: number("gave_up", 3), figure: true, spare: true},
  {key: "hours", name: "Hours", order: most(r => r.hours), says: r => fix(r.hours, 1), figure: true},
  {key: "flown", name: "Flown", order: most(r => r.flown_s), says: r => esc(r.flown || "–"), spare: true},
  {key: "time", name: "When", order: most(r => r.heard_at), says: r => esc(r.alive && r.left ? `${r.left} left` : r.waits ? "waits" : brief(r.heard))},
  {key: "from", name: "Goes on from", order: (a, b) => (a.parent || "~").localeCompare(b.parent || "~", "en", {numeric: true}), says: r => `<span class="cut">${esc(r.parent || "–")}</span>`},
  {key: "new", name: "New in it", order: (a, b) => fresh(b).length - fresh(a).length, says: r => `<span class="cut" title="${esc(fresh(r))}">${esc(fresh(r))}</span>${r.machine ? `<span class="q s">${esc(r.machine)}</span>` : ""}`},
];
const fresh = r => r.tries.filter(t => !t.startsWith("goes on from")).join(", ");
const ORDERS = [["", "Newest"], ["clean", "Best"], ["crashes", "Fewest crashes"], ["gates", "Fastest"], ["hours", "Longest"], ["name", "By name"], ["state", "By state"]];
const shows = hidden => { const turned = hidden ? hidden.split(",") : []; return COLUMNS.filter(c => !!c.spare === turned.includes(c.key)); };

function line(r, state, columns, picked, on) {
  const ticked = picked.includes(r.key), full = !ticked && picked.length >= MOST_COMPARED;
  const cells = columns.filter(c => c.says).map(c => `<div class="c c-${c.key}${c.figure ? " fig" : ""}">${c.says(r)}</div>`).join("");
  return `<div class="tr${ticked ? " ticked" : ""}${on ? " on" : ""}" data-row="${esc(r.key)}"><input type="checkbox" class="tick" data-tick="${esc(r.key)}" aria-label="Compare ${esc(r.name)}"${ticked ? " checked" : ""}${full ? ` disabled title="Up to ${MOST_COMPARED} at once"` : ""}><div class="c-name"><button class="whole cut" data-line="${esc(r.key)}" title="${esc(r.line)}"${on ? ` aria-current="true"` : ""}>${esc(r.key)}</button>${standard(r, state)}</div>${cells}</div>`;
}

// A filter as a list of ticks, each with a bar for how many runs it would leave.
function ticks(filter, all, sieves, only, names, most = Infinity) {
  const n = counted(all, sieves, only, filter), on = chosen(only).filter(([id]) => id === filter.id).map(([, word]) => word), top = Math.max(1, ...n.values());
  const some = Object.entries(names).filter(([word]) => n.get(word) || on.includes(word) || filter.id === "state").slice(0, most);
  return `<section class="sifts" aria-label="${filter.name}"><h3>${filter.name}</h3>${some.map(([word, [name, colour]]) => `<label class="${n.get(word) ? "" : "nothing"}"><input type="checkbox" class="tick" data-only="${esc(filter.id)}=${esc(word)}"${on.includes(word) ? " checked" : ""}><span class="part ${colour}"><i style="width:${(100 * (n.get(word) || 0) / top).toFixed(1)}%"></i><b class="cut">${esc(name)}</b></span><b>${count(n.get(word) || 0)}</b></label>`).join("")}</section>`;
}
const places = runs => Object.fromEntries([[HERE, [HERE, "orange"]], ...[...new Set(runs.map(r => r.machine).filter(Boolean))].map(name => [name, [name, "violet"]])]);
function lines(runs, state) {
  const tips = [state.race?.made_by, state.runs.find(r => r.alive)?.name, ...runs.filter(r => !runs.some(o => o.parent === r.name)).map(r => r.name)].filter(Boolean);
  return Object.fromEntries([...new Set(tips)].slice(0, 3).map((name, i) => [name, [name, ["green", "lilac", "cyan"][i]]]));
}

// What is ticked for Compare, at the foot of the left column.
function tray(runs, picked) {
  const some = picked.map(key => runs.find(r => r.key === key)).filter(Boolean);
  if (!some.length) return "";
  return `<section class="tray" aria-label="To compare"><div class="between"><b>To compare</b><b>${some.length} of ${MOST_COMPARED}</b></div><div class="three">${some.map(r => `<span><b class="big cut">${esc(r.name)}</b><span class="s">${stood(r).join(" ").replace(" % clean", " %")}</span></span>`).join("")}${some.length < MOST_COMPARED ? `<i>${icon("plus")}</i>` : ""}</div><div class="acts">${button("Compare", ` data-tab="compare"`, {look: "main"})}${button("Clear", " data-clear", {sign: "shut"})}</div></section>`;
}

// The run that is marked.
export function marked(r, state) {
  if (!r) return "";
  const [n, of] = stood(r), up = tree(state.runs)(r).slice(1, 4).map(one => one.name).join(", ");
  const rows = [["Comes from", up || r.parent], ["When", whenever(r)], ["Trained", real(r.hours) ? `${fix(r.hours, 1)} hours` : ""], ["Flown", r.flown], ["Tracks", r.tests.map(t => t.title).join(", ")], ["On", r.machine || HERE]].filter(([, value]) => value);
  return panel("one-run", "Run", HUES[r.look] || "grey", esc(r.banner), `<div class="in"><div class="name-of dark"><div class="between"><b class="big cut">${esc(r.name)}</b><span class="how"><span class="s">${of.replace("% ", "").replace("clean", "flew clean")}</span>${big(n, of ? "%" : "")}</span></div><span class="cut s" title="${esc(fresh(r))}">${esc(fresh(r) || r.group || "")}</span></div>${kv(rows.map(([name, value]) => ({name, value})))}<div class="acts">${button("Open", ` data-watch="${esc(r.key)}"`, {look: "main", sign: "enter"})}${r.tests.length ? link("Flights", `/flights#pilot=${encodeURIComponent(r.name)}`) : ""}</div></div>`);
}

// ---- The larger filters.

// How many of them have a number how large, in a few steps, with two handles for its limits.
const STEPS = 18;
function spread(n, all, left, within) {
  const known = all.map(r => n.of(r)).filter(real);
  if (known.length < 2) return "";
  const lo = Math.floor(Math.min(...known) / n.step) * n.step, hi = Math.ceil(Math.max(...known) / n.step) * n.step, step = (hi - lo) / STEPS || 1;
  const [from, to] = spans(within)[n.id] || [null, null], in_step = v => Math.min(STEPS - 1, Math.floor((v - lo) / step));
  const heap = some => some.reduce((sums, v) => { sums[in_step(v)]++; return sums; }, Array(STEPS).fill(0)), grey = heap(known), lit = heap(left.map(r => n.of(r)).filter(real)), top = Math.max(...grey);
  const says = from == null && to == null ? "any" : to == null ? `${n.says(from)} or more` : from == null ? `up to ${n.says(to)}` : `${n.says(from)} to ${n.says(to)}`;
  const slide = (end, value) => `<input type="range" data-span="${n.id}:${end}" min="${lo}" max="${hi}" step="${n.step}" value="${value}" aria-label="${n.name}, ${end === "from" ? "least" : "most"}" aria-valuetext="${esc(n.says(value))}">`;
  return `<section class="spread ${n.colour}"><div class="between"><b>${n.name}</b><b class="says-it">${esc(says)}</b></div><div class="heap-of">${grey.map((g, i) => `<i style="height:${(100 * g / top).toFixed(0)}%"><s style="height:${g ? (100 * lit[i] / g).toFixed(0) : 0}%"></s></i>`).join("")}</div><div class="slides">${slide("from", from ?? lo)}${slide("to", to ?? hi)}</div></section>`;
}
// What was ticked, each to be taken off again.
function chips(only, within, find, names) {
  const some = chosen(only).map(([id, word]) => [`<button class="chosen ${names[id]?.[word]?.[1] || "pink"}" data-only="${esc(id)}=${esc(word)}">`, (id === "line" ? "Line of " : "") + (names[id]?.[word]?.[0] || word)]);
  for (const [id, [from, to]] of Object.entries(spans(within))) {
    const n = NUMBERS.find(n => n.id === id);
    if (n) some.push([`<button class="chosen ${n.colour}" data-free="${id}">`, `${n.name} ${from == null ? `up to ${n.says(to)}` : to == null ? `${n.says(from)} or more` : `${n.says(from)} to ${n.says(to)}`}`]);
  }
  return some.map(([open, says]) => `${open}<span class="cut">${esc(says)}</span>${icon("shut", "small")}</button>`).join("");
}
const TOLD = 11;  // of what trainings were told, before the drop-down with all of it
function told(all, sieves, only) {
  const filter = sieves.find(f => f.id === "told"), n = counted(all, sieves, only, filter), on = chosen(only).filter(([id]) => id === "told").map(([, word]) => word);
  const every = [...new Set(all.flatMap(r => r.tries))].filter(t => !t.startsWith("goes on from")).sort((a, b) => (n.get(b) || 0) - (n.get(a) || 0)), some = [...new Set([...on, ...every])].slice(0, TOLD), top = Math.max(1, ...some.map(t => n.get(t) || 0));
  if (!every.length) return "";
  return panel("told-of", "Told", "pink", "", `<div class="in"><div class="telling">${some.map(t => `<button data-only="told=${esc(t)}" aria-pressed="${on.includes(t)}"${n.get(t) ? "" : ` class="nothing"`} title="${esc(t)}"><span class="cut">${esc(t[0].toUpperCase() + t.slice(1))}</span><b>${n.get(t) || 0}</b><i style="width:${(100 * (n.get(t) || 0) / top).toFixed(0)}%"></i></button>`).join("")}${every.length > some.length ? `<select data-more-of="told" aria-label="More that trainings were told"><option value="">More, ${every.length - some.length}</option>${every.filter(t => !some.includes(t)).map(t => `<option value="${esc(t)}">${esc(t)} (${n.get(t) || 0})</option>`).join("")}</select>` : ""}</div></div>`);
}

// The dots of the map: all runs, by two numbers. A box that is drawn there sets the limits of both.
const MAPPED = {x: NUMBERS[1], y: NUMBERS[0]};
export const mapped = (runs, left, on, state) => ({
  dots: runs.filter(r => real(MAPPED.x.of(r)) && real(MAPPED.y.of(r))).map(r => ({key: r.key, x: MAPPED.x.of(r), y: MAPPED.y.of(r), colour: !left.includes(r) ? "var(--grid)" : r.key === on ? "var(--lime)" : `var(--${GROUPS[r.group] || "indigo"})`, ring: r.key === on, name: left.includes(r) && (r.key === on || r.name === state.race?.made_by) ? r.name : ""})),
  xName: "Crashes a second", yName: "Flew clean, %",
});

// ----

export function sifted(state, {only, within, find}) {
  const sieves = filters(state.runs);
  return state.runs.filter(r => meets(r, sieves, only) && keeps(r, NUMBERS, within) && (!find || like(r, find)));
}
export function runs(model) {
  const {state, picks, sizes} = model, all = state.runs, {only, within, find, sort, row, wide, columns: hidden} = picks, sieves = filters(all);
  if (!all.length) return `<div class="page runs" id="runs"><div class="side">${plate({word: "0", colour: "violet", name: "runs", says: state.card_in_use ? "The card is busy" : "The card is free"})}</div><section class="p opens fills wide"><h1 class="big">No runs yet</h1><p>A training that is started on the computer shows here by itself.</p><div class="code">air65 train-circuit --out runs/first.pt</div></section></div>`;
  const some = sifted(state, picks), column = COLUMNS.find(c => c.key === sort), picked = picks.compare.filter(key => all.some(r => r.key === key)), columns = shows(hidden);
  if (column) some.sort(column.order);
  const mark = some.find(r => r.key === row) || some[0], sieving = !!(only || within || find);
  const names = {state: STATES, group: Object.fromEntries(Object.entries(GROUPS).map(([word, colour]) => [word, [word, colour]])), on: places(all), line: lines(all, state)};
  const alive = all.filter(r => r.alive).length, waits = all.filter(r => r.waits).length, hours = some.reduce((sum, r) => sum + (r.hours || 0), 0), of = name => sieves.find(f => f.id === name);
  const top = plate({word: String(some.length), colour: some.length ? "lime" : "orange", name: sieving ? "runs found" : "runs", value: sieving ? `of ${all.length}` : `${count(hours)} hours`, says: sieving ? chosen(only).map(([id, word]) => names[id]?.[word]?.[0] || word).join(", ") || find || `${count(hours)} hours trained` : [alive ? `${alive} learn${alive === 1 ? "s" : ""}` : "", waits ? `${waits} wait${waits === 1 ? "s" : ""}` : "", `${all.length - alive - waits} are over`].filter(Boolean).join(", ")});
  const sift = panel("list sifting", wide ? "Filters" : "Find", "indigo", sieving ? `<button class="link" data-anew>Show all</button>` : "", `${wide ? "" : `<div class="seeks">${field("find", "Find a run", find)}<button class="btn main only small" data-wide="1" aria-label="More filters" title="More filters">${icon("sieve", "small")}</button></div>`}<div class="scroll" data-keep="sift">${ticks(of("state"), all, sieves, only, names.state)}${ticks(of("group"), all, sieves, only, names.group)}${ticks(of("on"), all, sieves, only, names.on)}${wide || Object.keys(names.on).length < 3 ? ticks(of("line"), all, sieves, only, names.line) : ""}</div>${tray(all, picked)}`);
  const order = `<select data-pick="sort" aria-label="Order">${ORDERS.map(([key, name]) => `<option value="${key}"${key === (sort || "") ? " selected" : ""}>${name}</option>`).join("")}${sort && !ORDERS.some(([key]) => key === sort) ? `<option value="${sort}" selected>By ${column?.name.toLowerCase()}</option>` : ""}</select>`;
  const which = `<details class="menu" data-menu><summary>Columns</summary><div>${COLUMNS.filter(c => c.says).map(c => `<label><input type="checkbox" class="tick" data-column="${c.key}"${columns.includes(c) ? " checked" : ""}><span>${c.name}</span></label>`).join("")}</div></details>`;
  const heads = columns.map(c => `<button class="c c-${c.key}${c.figure ? " fig" : ""}" data-sort="${c.key}" aria-pressed="${c === column}">${c.name}${c === column || !column && c.key === "time" ? icon("down", "small") : ""}</button>`).join("");
  const table = panel("table-of fills", sieving ? "Found" : "Runs", "indigo", `${order}${which}`, `<div class="scroll table" data-keep="runs" style="--columns:${columns.map(c => `var(--c-${c.key})`).join(" ")}"><div class="tr hd"><span></span>${heads}</div>${some.map(r => line(r, state, columns, picked, r === mark)).join("")}</div><div class="foot s"><span>j k moves, Enter opens, x marks up to three</span><span>${count(some.length)} of ${count(all.length)}</span></div>`);
  if (!some.length) return `<div class="page runs none" id="runs"><div class="side">${top}${sift}</div><div class="mid" data-keep="mid">${wide ? typing(only, within, find, names) : ""}${nothing(all, sieves, picks, names)}</div></div>`;
  const middle = wide ? `${typing(only, within, find, names)}${told(all, sieves, only)}<div class="maps">${stage("map", "Map", "cyan", "drag a box", "", `<div class="fit" data-fit="map" data-box="crashes:clean">${scatter({...sized(sizes, "map", 380, 200), ...mapped(all, some, mark?.key, state)})}</div>`)}${panel("numbers-of", "Numbers", "green", "drag the handles", `<div class="in">${NUMBERS.map(n => spread(n, all, some, within)).join("")}</div>`)}${marked(mark, state)}</div>`
    : `<div class="top">${stage("family", "Family", "pink", "up: flew clean, in %", `<span class="key">${chip("lime")}This one's line</span>${Object.entries(GROUPS).filter(([word]) => all.some(r => r.group === word)).map(([word, colour]) => `<span class="key">${chip(colour)}${word.split(" ")[0]}</span>`).join("")}`, `<div class="fit" data-fit="family">${family({...sized(sizes, "family", 864, 270), runs: all, seen: some, on: mark, groups: GROUPS, race: state.race?.made_by})}</div>`)}${marked(mark, state)}</div>`;
  return `<div class="page runs${wide ? " wider" : ""}" id="runs"><div class="side">${top}${sift}</div><div class="mid" data-keep="mid">${middle}${table}</div></div>`;
}
const typing = (only, within, find, names) => `<div class="typing"><label class="field large">${icon("search")}${chips(only, within, find, names)}<input id="find" type="search" placeholder="Find a run" aria-label="Find a run" autocomplete="off" spellcheck="false" value="${esc(find || "")}"></label>${button("Close", ` data-wide=""`, {look: "main", sign: "up"})}</div>`;

// Nothing meets all that was asked for: what there would be without each of it.
function nothing(all, sieves, picks, names) {
  const {only, within, find} = picks, asked = [...chosen(only).map(([id, word]) => ({says: names[id]?.[word]?.[0] || word, colour: names[id]?.[word]?.[1] || "pink", marks: ` data-only="${esc(id)}=${esc(word)}"`, left: {...picks, only: only.split("~").filter(one => one !== `${id}=${word}`).join("~")}})),
    ...Object.keys(spans(within)).map(id => ({says: NUMBERS.find(n => n.id === id)?.name || id, colour: NUMBERS.find(n => n.id === id)?.colour || "cyan", marks: ` data-free="${id}"`, left: {...picks, within: within.split("~").filter(one => !one.startsWith(`${id}=`)).join("~")}})),
    ...find ? [{says: `“${find}”`, colour: "cyan", marks: ` data-forget`, left: {...picks, find: ""}}] : []];
  return `<section class="p opens fills"><h1 class="big">No run is like that</h1><div class="withouts">${asked.map(({says, colour, marks, left}) => { const n = sifted({runs: all}, left).length; return `<button class="without ${colour}"${marks}><span>Without</span><b class="big cut">${esc(says)}</b><span class="between"><b>${n ? `${n} left` : "still none"}</b>${icon("shut")}</span></button>`; }).join("")}</div><div class="acts">${button(`Show all ${count(all.length)}`, " data-anew", {look: "main large", sign: "enter"})}</div></section>`;
}
