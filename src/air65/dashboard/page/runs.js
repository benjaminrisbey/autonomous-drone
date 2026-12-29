// The Runs screen: every training there is a log of. At the left is the one that is marked, at the right
// a picture of which went on from which, and under it the table of all. What narrows the table stands
// in one row right over it: a few letters to look for and a drop-down for each thing a run can be told
// apart by. A press on a column's heading puts the runs in its order. Those that are ticked are held
// against each other on Compare.

import {HUES, brief, count, esc, fix, kv, percent, real, shorter, sized, sure} from "./draw.js";
import {family, tree} from "./family.js";
import {icon} from "./icons.js";
import {clean, how, like, saying} from "./order.js";
import {standard, stood, whenever} from "./now.js";
import {bar, big, button, chip, did, field, keys, link, panel, picker, plate, stage, title} from "./plates.js";
import {chosen, keeps, meets, spans} from "./sieve.js";
import {OWN} from "./tracks.js";

export const MOST_COMPARED = 8;
const HERE = "This computer";
const DAY_S = 86400;

// What runs are told apart by, each word of it with its name and its colour.
const STATES = {learning: ["Learning", "lime"], waiting: ["Waiting", "grey"], finished: ["Finished", "green"], cut: ["Cut short", "orange"], failed: ["Failed", "red"]};
const GROUPS = {Racing: "indigo", Slow: "cyan", "Unseen tracks": "pink", "First flights": "lilac", Detector: "orange"};
const LEARNED = {[OWN]: "Starters", "made-up": "Made-up tracks"};  // what is no season of the races
// What narrows them, in the order of the row over the table: `of` says what a run is there, as a word
// or as several, and `any` is what its drop-down says while it narrows nothing.
export const filters = () => [
  {id: "state", name: "State", any: "Any", of: how},
  {id: "group", name: "Kind", any: "Any", of: r => r.group || "Racing"},
  {id: "learned", name: "Learned on", any: "Any tracks", of: r => r.learned?.kinds || []},
  {id: "on", name: "Machine", any: "Any", of: r => r.machine || HERE},
];
// And the two numbers that do, in the few steps of each that one asks for: [its limits, what they are called].
// `unit` is what stands after a limit that is none of these steps, as an older address may have it.
export const NUMBERS = [
  {id: "clean", name: "Flew clean", any: "Any", colour: "green", unit: " %", of: r => real(clean(r)) ? 100 * clean(r) : null, steps: [["95:", "95 % and up"], ["80:", "80 % and up"], ["65:", "65 % and up"], [":64.999", "Under 65 %"]]},
  {id: "days", name: "When", any: "Any time", colour: "orange", unit: " days", of: (r, now = Date.now() / 1000) => Math.max(0, (now - r.heard_at) / DAY_S), steps: [[":1", "Last 24 hours"], [":7", "Last 7 days"], [":30", "Last 30 days"]]},
];
// The limits of a number as the address has them, "95:" for 95 and up, and what they are called.
const said = (within, id) => chosen(within).find(([one]) => one === id)?.[1] || "";
function step(n, limits) {
  const [from, to] = limits.split(":");
  return n.steps.find(([one]) => one === limits)?.[1] || (from && to ? `${from} to ${to}${n.unit}` : from ? `${from}${n.unit} and up` : `Up to ${to}${n.unit}`);
}

// How three laps stand against the best human: seconds, as a mean of the tracks that it was tested on
// and that a human has a time on. Less is better, and under nought it is the faster one.
const timed = r => r.tests.filter(t => real(t.run_s) && real(t.records?.[0]?.s));
const against = r => timed(r).length ? timed(r).reduce((sum, t) => sum + t.run_s - t.records[0].s, 0) / timed(r).length : null;

// The columns of the table: what each is called and what it says of a run. A press on its name puts
// the runs in its order: by its number `of`, the most first or with `least` the fewest, or as `order`
// has it. Those that are `spare` are there once they are asked for: the trainer's own figures, which
// hardly differ from one run to the next.
const number = (key, digits) => r => real(r.now[key]) ? fix(r.now[key], digits) : "–";
const worded = of => (a, b) => (of(a) || "~").localeCompare(of(b) || "~", "en", {numeric: true});
const COLUMNS = [
  {key: "name", name: "Run", order: worded(r => r.key)},
  {key: "state", name: "State", order: (a, b) => Object.keys(STATES).indexOf(how(a)) - Object.keys(STATES).indexOf(how(b)), says: r => { const at = r.share == null || how(r) === "finished" ? "" : how(r) === "learning" ? `, ${percent(r.share)}` : ` at ${percent(r.share)}`; return `${chip(HUES[r.look] || "grey")}<span class="cut${r.look === "r" ? " bad" : ""}">${esc(how(r) === "cut" || how(r) === "failed" ? STATES[how(r)][0] : r.banner)}${at}</span>`; }},
  {key: "clean", name: "Flew clean", of: clean, says: r => r.tests.length ? `${bar(clean(r), sure(clean(r)))}<b>${percent(clean(r))}</b>` : `<i></i><b>–</b>`},
  {key: "human", name: "Against human", of: against, least: true, figure: true, says: r => { const by = against(r), n = timed(r).length; return by == null ? "–" : `<span class="${by < 0 ? "good" : by > 0 ? "bad" : "q"}" title="Three laps against the best human, over ${n === 1 ? "its track" : `its ${n} tracks`}">${fix(Math.abs(by), 2)} s ${by < 0 ? "faster" : "slower"}</span>`; }},
  {key: "hours", name: "Hours", of: r => r.hours, says: r => fix(r.hours, 1), figure: true},
  {key: "time", name: "When", order: (a, b) => least(r => r.left_s)(a, b) || least(r => -r.heard_at)(a, b), says: r => esc(r.alive && r.left ? `${r.left} left` : r.waits ? "waits" : brief(r.heard))},
  {key: "from", name: "Goes on from", order: worded(r => r.parent), says: r => `<span class="cut">${esc(r.parent || "–")}</span>`},
  {key: "new", name: "New in it", order: (a, b) => fresh(b).length - fresh(a).length, says: r => `<span class="cut" title="${esc(fresh(r))}">${esc(fresh(r))}</span>${r.machine ? `<span class="q s">${esc(r.machine)}</span>` : ""}`},
  {key: "learned", name: "Learned on", order: worded(r => r.learned?.says), says: r => `<span class="cut">${esc(r.learned?.says || "–")}</span>`, spare: true},
  {key: "flown", name: "Flown", of: r => r.flown_s, says: r => esc(r.flown || "–"), spare: true},
  {key: "crashes", name: "Crashes/s", of: r => r.now.crashes, least: true, says: number("crashes", 3), figure: true, spare: true},
  {key: "gave_up", name: "Gave up/s", of: r => r.now.gave_up, least: true, says: number("gave_up", 3), figure: true, spare: true},
  {key: "gates", name: "Gates/s", of: r => r.now.gates, says: number("gates", 2), figure: true, spare: true},
  {key: "reward", name: "Reward", of: r => r.now.reward, says: number("reward", 2), figure: true, spare: true},
];
const fresh = r => r.tries.filter(t => !t.startsWith("goes on from")).join(", ");
// The order that a column puts the runs in, its best first or turned round. One without its number is
// last either way.
const least = of => (a, b) => (real(of(a)) ? of(a) : Infinity) - (real(of(b)) ? of(b) : Infinity) || 0;
function ordering({order, of, least: fewest}, turned) {
  if (order) return turned ? (a, b) => order(b, a) : order;
  const way = (fewest ? 1 : -1) * (turned ? -1 : 1);
  return (a, b) => real(of(a)) && real(of(b)) ? way * (of(a) - of(b)) : real(of(b)) - real(of(a));
}
// What a phone offers in a drop-down, for there the table has no headings to press.
const ORDERS = [["", "Newest first"], ["clean", "Cleanest first"], ["human", "Fastest first"], ["hours", "Longest trained"], ["name", "By name"]];
const shows = hidden => { const turned = hidden ? hidden.split(",") : []; return COLUMNS.filter(c => !!c.spare === turned.includes(c.key)); };

function line(r, state, columns, picked, on) {
  const ticked = picked.includes(r.key), full = !ticked && picked.length >= MOST_COMPARED;
  const cells = columns.filter(c => c.says).map(c => `<div class="c c-${c.key}${c.figure ? " fig" : ""}">${c.says(r)}</div>`).join("");
  return `<div class="tr${ticked ? " ticked" : ""}${on ? " on" : ""}" data-row="${esc(r.key)}"><input type="checkbox" class="tick" data-tick="${esc(r.key)}" aria-label="Compare ${esc(r.name)}"${ticked ? " checked" : ""}${full ? ` disabled title="Up to ${MOST_COMPARED} at once"` : ""}><div class="c-name"><button class="whole cut" data-line="${esc(r.key)}" title="${esc(r.line)}"${on ? ` aria-current="true"` : ""}>${esc(r.key)}</button>${standard(r, state)}</div>${cells}</div>`;
}

const machines = runs => Object.fromEntries([[HERE, [HERE, "orange"]], ...[...new Set(runs.map(r => r.machine).filter(Boolean))].map(name => [name, [name, "violet"]])]);
const words = (filter, r) => [filter.of(r)].flat();
// What the words of each filter are called, {word: [its name, its colour]}: of the states all, and of
// the others those that there are.
function named(all) {
  const kinds = [...new Set(all.flatMap(r => r.learned?.kinds || []))].sort((a, b) => (+b || 0) - (+a || 0));
  return {
    state: STATES,
    group: Object.fromEntries(Object.entries(GROUPS).filter(([word]) => all.some(r => (r.group || "Racing") === word)).map(([word, colour]) => [word, [word, colour]])),
    learned: Object.fromEntries(kinds.map(id => [id, [LEARNED[id] || `Season ${id}`, "pink"]])),
    on: machines(all),
  };
}

// What is ticked for Compare, at the foot of the left column.
function tray(runs, picked) {
  const some = picked.map(key => runs.find(r => r.key === key)).filter(Boolean);
  if (!some.length) return "";
  return `<section class="tray" aria-label="To compare"><div class="between"><b>To compare</b><b>${some.length} of ${MOST_COMPARED}</b></div><div class="ticked-of">${some.map(r => `<span><b class="big cut">${esc(r.name)}</b><b class="s">${stood(r).join(" ").replace(/ % .*/, " %")}</b></span>`).join("")}</div><div class="acts">${button("Compare", ` data-tab="compare"`, {look: "main"})}${button("Clear", " data-clear", {sign: "shut"})}</div></section>`;
}

// The run that is marked, with what the table has no room for.
export function marked(r, state) {
  if (!r) return panel("one-run", "Run", "lilac", "", `<div class="empty">${icon("training")}<b>No run is marked</b></div>`);
  const [n, of] = stood(r), up = tree(state.runs)(r).slice(1, 4).map(one => one.name).join(", ");
  const rows = [["Goes on from", up || r.parent], ["New in it", fresh(r)], ["When", whenever(r)], ["Trained", real(r.hours) ? `${fix(r.hours, 1)} hours` : ""], ["Flown", r.flown], ["Kind", r.group || "Racing"], ["Learned on", r.learned?.says], ["On", r.machine || HERE]].filter(([, value]) => value);
  return panel("one-run", "Run", "lilac", esc(r.banner), `<div class="in"><div class="name-of dark">${title(r.name)}<div class="between how"><span class="s">${of.replace("% ", "").replace("clean", "flew clean")}</span>${big(n, of ? "%" : "")}</div></div><div class="scroll" data-keep="one-run">${r.tests.map(t => did(shorter(r.tests)(t), t, t.records?.[0]?.s)).join("")}${kv(rows.map(([name, value]) => ({name, value})))}</div><div class="acts">${button("Open", ` data-watch="${esc(r.key)}"`, {look: "main", sign: "enter"})}${r.tests.length ? link("Flights", `/flights#pilot=${encodeURIComponent(r.name)}`) : ""}</div></div>`);
}

// ----

export function sifted(state, {only, within, find}) {
  const sieves = filters();
  return state.runs.filter(r => meets(r, sieves, only) && keeps(r, NUMBERS, within) && (!find || like(saying(r), find)));
}

// The row over the table: a few letters to look for, and a drop-down for each thing that narrows. Each
// choice says how many it would leave, with all else as it is. A filter that all runs are alike in has
// no drop-down. On a phone, where the table has no headings, the last one is the order, and the row is
// moved sideways: so "Show all" stands beside the search there, where it stays in sight.
function narrowing(all, picks, names, column) {
  const {only, within, find, sort} = picks, sieves = filters();
  const left = but => all.filter(r => meets(r, sieves, only, but) && keeps(r, NUMBERS, within, but) && (!find || like(saying(r), find)));
  const worded = f => {
    const some = left(f.id), on = chosen(only).find(([id]) => id === f.id)?.[1] || "", there = Object.keys(names[f.id]);
    if (there.length < 2 && !on) return "";
    return picker(`only-${f.id}`, f.name, [["", f.any, some.length], ...there.map(word => [word, names[f.id][word][0], some.filter(r => words(f, r).includes(word)).length])], on, {marks: ` data-sift="${f.id}"`});
  };
  const numbered = n => {
    const some = left(n.id), on = said(within, n.id), steps = [...n.steps, ...on && !n.steps.some(([limits]) => limits === on) ? [[on, step(n, on)]] : []];
    const inside = limits => { const [from, to] = spans(`${n.id}=${limits}`)[n.id]; return r => { const v = n.of(r); return real(v) && (from == null || v >= from) && (to == null || v <= to); }; };
    return picker(`within-${n.id}`, n.name, [["", n.any, some.length], ...steps.map(([limits, name]) => [limits, name, some.filter(inside(limits)).length])], on, {marks: ` data-within="${n.id}"`});
  };
  const [state, group, learned, on] = sieves, orders = [...ORDERS, ...sort && !ORDERS.some(([key]) => key === sort) ? [[sort, `By ${column.name.toLowerCase()}`]] : []];
  return `<div class="narrow" role="search" aria-label="Narrow the runs">${field("find", "Find a run", find)}<div class="by">${worded(state)}${worded(group)}${worded(learned)}${NUMBERS.map(numbered).join("")}${worded(on)}<div class="order-of">${picker("sort", "Order", orders, sort || "", {set: false})}</div></div>${only || within || find ? button("Show all", " data-anew", {look: "large", sign: "shut"}) : ""}</div>`;
}

export function runs(model) {
  const {state, picks, sizes} = model, all = state.runs, {only, within, find, sort, row, columns: hidden} = picks;
  if (!all.length) return `<div class="page runs" id="runs"><div class="side">${plate({word: "0", colour: "violet", name: "runs", says: state.card_in_use ? "The card is busy" : "The card is free"})}</div><section class="p opens fills wide"><h1 class="big">No runs yet</h1><p>A training that is started on the computer shows here by itself.</p><div class="code">air65 train-circuit --out runs/first.pt</div></section></div>`;
  const some = sifted(state, picks), [by, turned] = (sort || "").split(" "), column = COLUMNS.find(c => c.key === by), picked = picks.compare.filter(key => all.some(r => r.key === key)), columns = shows(hidden), names = named(all);
  if (column) some.sort(ordering(column, !!turned));
  const mark = some.find(r => r.key === row) || some[0], sieving = !!(only || within || find);
  const asked = [...chosen(only).map(([id, word]) => names[id]?.[word]?.[0] || word), ...NUMBERS.filter(n => said(within, n.id)).map(n => step(n, said(within, n.id))), ...find ? [`“${find}”`] : []];
  const alive = all.filter(r => r.alive).length, waits = all.filter(r => r.waits).length, hours = some.reduce((sum, r) => sum + (r.hours || 0), 0);
  const top = plate({word: String(some.length), colour: some.length ? "lime" : "orange", name: sieving ? `run${some.length === 1 ? "" : "s"} found` : "runs", value: sieving ? `of ${all.length}` : `${count(hours)} hour${count(hours) === "1" ? "" : "s"}`, says: sieving ? asked.join(", ") : [alive ? `${alive} learn${alive === 1 ? "s" : ""}` : "", waits ? `${waits} wait${waits === 1 ? "s" : ""}` : "", all.length - alive - waits === 1 ? "1 is over" : `${all.length - alive - waits} are over`].filter(Boolean).join(", ")});
  const which = `<details class="menu" data-menu><summary>Columns</summary><div popover="manual">${COLUMNS.filter(c => c.says).map(c => `<label><input type="checkbox" class="tick" data-column="${c.key}"${columns.includes(c) ? " checked" : ""}><span>${c.name}</span></label>`).join("")}</div></details>`;
  // A press on a heading puts the runs in its order, and one more turns that round. As they come, the newest is first.
  const first = column || COLUMNS.find(c => c.key === "time");
  const heads = columns.map(c => `<button class="c c-${c.key}${c.figure ? " fig" : ""}" data-sort="${c.key}" aria-pressed="${c === first}" title="${c === first ? "Press to turn the order round" : `In the order of this`}"><span>${c.name}</span>${icon(c !== first ? "sort" : turned ? "up" : "down", "small")}</button>`).join("");
  // Each column has a least width (--n-…) and what it grows to (--f-…) in style.css: a row is never narrower
  // than its least widths together, with eight pixels between two, the tick before them and the room at its ends.
  const rows = some.length ? `<div class="scroll table" data-keep="runs" style="--columns:${columns.map(c => `minmax(var(--n-${c.key}),var(--f-${c.key}))`).join(" ")};--least:calc(${columns.map(c => `var(--n-${c.key})`).join(" + ")} + ${36 + 8 * columns.length}px)"><div class="tr hd"><span></span>${heads}</div>${some.map(r => line(r, state, columns, picked, r === mark)).join("")}</div><div class="foot s">${keys([["j k", "move"], ["Enter", "open"], ["x", "mark for Compare"]], "left")}<span>${count(some.length)} of ${count(all.length)}</span></div>` : nothing(all, picks, names);
  const table = panel("table-of fills", "Runs", "indigo", which, `${narrowing(all, picks, names, column)}${rows}`);
  const picture = stage("family", "Family", "pink", "up: flew clean, in %", `<span class="key">${chip("lime")}This one's line</span>${Object.entries(GROUPS).filter(([word]) => all.some(r => r.group === word)).map(([word, colour]) => `<span class="key">${chip(colour)}${word.split(" ")[0]}</span>`).join("")}`, `<div class="fit" data-fit="family">${family({...sized(sizes, "family", 1070, 196), runs: all, seen: some, on: mark, groups: GROUPS, race: state.race?.made_by})}</div>`);
  return `<div class="page runs${some.length ? "" : " none"}" id="runs"><div class="side">${top}${marked(mark, state)}${tray(all, picked)}</div><div class="mid" data-keep="mid">${picture}${table}</div></div>`;
}

// Nothing meets all that was asked for: what there would be without each of it.
function nothing(all, picks, names) {
  const {only, within, find} = picks, without = (text, one) => text.split("~").filter(other => !one(other)).join("~");
  const asked = [...chosen(only).map(([id, word]) => ({says: names[id]?.[word]?.[0] || word, colour: names[id]?.[word]?.[1] || "pink", marks: ` data-only="${esc(id)}=${esc(word)}"`, left: {...picks, only: without(only, other => other === `${id}=${word}`)}})),
    ...NUMBERS.filter(n => said(within, n.id)).map(n => ({says: step(n, said(within, n.id)), colour: n.colour, marks: ` data-free="${n.id}"`, left: {...picks, within: without(within, other => other.startsWith(`${n.id}=`))}})),
    ...find ? [{says: `“${find}”`, colour: "cyan", marks: ` data-forget`, left: {...picks, find: ""}}] : []];
  return `<div class="opens none-like"><h1 class="big">No run is like that</h1><div class="withouts">${asked.map(({says, colour, marks, left}) => { const n = sifted({runs: all}, left).length; return `<button class="without ${colour}"${marks}><span>Without</span><b class="big cut">${esc(says)}</b><span class="between"><b>${n ? `${n} left` : "still none"}</b>${icon("shut")}</span></button>`; }).join("")}</div><div class="acts">${button(`Show all ${count(all.length)}`, " data-anew", {look: "main large", sign: "enter"})}</div></div>`;
}
