// What narrows the pilots and puts them in an order: one row over them, with a few letters to look
// for, a drop-down for each thing that a training can be told apart by, and the order. Each choice
// says how many it would leave, with all else as it is. Where nothing is like all that was asked for,
// each part of it can be taken back.

import {count, esc, real} from "./draw.js";
import {icon} from "./icons.js";
import {clean, how, like, saying} from "./order.js";
import {button, field, picker} from "./plates.js";
import {chosen, keeps, meets, spans} from "./sieve.js";
import {OWN} from "./tracks.js";

export const MOST_COMPARED = 8;
const HERE = "This computer";
const DAY_S = 86400;

// What trainings are told apart by, each word of it with its name and its colour.
const STATES = {learning: ["Learning", "lime"], waiting: ["Waiting", "grey"], finished: ["Finished", "green"], cut: ["Cut short", "orange"], failed: ["Failed", "red"]};
export const GROUPS = {Racing: "indigo", Slow: "cyan", "Unseen tracks": "pink", "First flights": "lilac", Detector: "orange"};
const LEARNED = {[OWN]: "Starters", "made-up": "Made-up tracks"};  // what is no season of the races
// What narrows them, in the order of the row: `of` says what a training is there, as a word or as
// several, and `any` is what its drop-down says while it narrows nothing.
const filters = () => [
  {id: "state", name: "State", any: "Any", of: how},
  {id: "group", name: "Kind", any: "Any", of: r => r.group || "Racing"},
  {id: "learned", name: "Learned on", any: "Any tracks", of: r => r.learned?.kinds || []},
  {id: "on", name: "Machine", any: "Any", of: r => r.machine || HERE},
];
// And the two numbers that do, in the few steps of each that one asks for: [its limits, what they are called].
// `unit` is what stands after a limit that is none of these steps, as an older address may have it.
// Where one track is shown, `test(r)` says what a training did there, and "flew clean" is of that track
// as its card is: else it is the mean of all its tracks.
const numbers = (test = null) => [
  {id: "clean", name: "Flew clean", any: "Any", colour: "green", unit: " %", of: r => { const share = test ? test(r)?.share : clean(r); return real(share) ? 100 * share : null; }, steps: [["95:", "95 % and up"], ["80:", "80 % and up"], ["65:", "65 % and up"], [":64.999", "Under 65 %"]]},
  {id: "days", name: "When", any: "Any time", colour: "orange", unit: " days", of: (r, now = Date.now() / 1000) => Math.max(0, (now - r.heard_at) / DAY_S), steps: [[":1", "Last 24 hours"], [":7", "Last 7 days"], [":30", "Last 30 days"]]},
];
const NUMBERS = numbers();
// The limits of a number as the address has them, "95:" for 95 and up, and what they are called.
const said = (within, id) => chosen(within).find(([one]) => one === id)?.[1] || "";
function step(n, limits) {
  const [from, to] = limits.split(":");
  return n.steps.find(([one]) => one === limits)?.[1] || (from && to ? `${from} to ${to}${n.unit}` : from ? `${from}${n.unit} and up` : `Up to ${to}${n.unit}`);
}

// What a training changed against the one it goes on from.
export const fresh = r => r.tries.filter(t => !t.startsWith("goes on from")).join(", ");

const machines = all => Object.fromEntries([[HERE, [HERE, "orange"]], ...[...new Set(all.map(r => r.machine).filter(Boolean))].map(name => [name, [name, "violet"]])]);
const words = (filter, r) => [filter.of(r)].flat();
// What the words of each filter are called, {word: [its name, its colour]}: of the states all, and of
// the others those that there are.
export function named(all) {
  const kinds = [...new Set(all.flatMap(r => r.learned?.kinds || []))].sort((a, b) => (+b || 0) - (+a || 0));
  return {
    state: STATES,
    group: Object.fromEntries(Object.entries(GROUPS).filter(([word]) => all.some(r => (r.group || "Racing") === word)).map(([word, colour]) => [word, [word, colour]])),
    learned: Object.fromEntries(kinds.map(id => [id, [LEARNED[id] || `Season ${id}`, "pink"]])),
    on: machines(all),
  };
}

// Those of `all` that are like what was asked for.
export function sifted(all, {only, within, find}, test = null) {
  const sieves = filters(), limits = numbers(test);
  return all.filter(r => meets(r, sieves, only) && keeps(r, limits, within) && (!find || like(saying(r), find)));
}
// What was asked for, each thing in a few words.
export const asked = ({only, within, find}, names) => [...chosen(only).map(([id, word]) => names[id]?.[word]?.[0] || word), ...NUMBERS.filter(n => said(within, n.id)).map(n => step(n, said(within, n.id))), ...find ? [`“${find}”`] : []];

// The orders that they can be put in. On one track, `test` says how a training did there: the cleanest
// or the fastest there comes first, and one that did not fly there last.
export const ORDERS = [["", "Cleanest"], ["fast", "Fastest"], ["new", "Newest"], ["name", "By name"]];
const WAYS = {
  "": test => (a, b) => (test(b)?.share ?? -1) - (test(a)?.share ?? -1),
  fast: test => (a, b) => (test(a)?.run_s ?? Infinity) - (test(b)?.run_s ?? Infinity) || 0,
  new: () => (a, b) => b.heard_at - a.heard_at,
  name: () => (a, b) => a.key.localeCompare(b.key, "en", {numeric: true}),
};
export const inOrder = (order, test) => { const way = (WAYS[order] || WAYS[""])(test); return (a, b) => way(a, b) || b.heard_at - a.heard_at; };

// The row. A filter that all trainings are alike in has no drop-down. On a phone the drop-downs are one
// line that is moved sideways, so "Show all" stands beside the search there, where it stays in sight.
// With `orders` false there is no order to choose, as where they stand by their days.
export function narrowing(all, picks, names, {orders = true, test = null} = {}) {
  const {only, within, find, order} = picks, sieves = filters(), limits = numbers(test);
  const left = but => all.filter(r => meets(r, sieves, only, but) && keeps(r, limits, within, but) && (!find || like(saying(r), find)));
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
  const [state, group, learned, on] = sieves;
  return `<div class="narrow" role="search" aria-label="Narrow the pilots">${field("find", "Find a pilot", find)}<div class="by">${worded(state)}${worded(group)}${worded(learned)}${limits.map(numbered).join("")}${worded(on)}${orders ? picker("order", "Order", ORDERS, ORDERS.some(([key]) => key === order) ? order : "", {set: false}) : ""}</div>${only || within || find ? button("Show all", " data-anew", {look: "large", sign: "shut"}) : ""}</div>`;
}

// Nothing meets all that was asked for: what there would be without each of it.
export function nothing(all, picks, names, test = null) {
  const {only, within, find} = picks, without = (text, one) => text.split("~").filter(other => !one(other)).join("~");
  const parts = [...chosen(only).map(([id, word]) => ({says: names[id]?.[word]?.[0] || word, colour: names[id]?.[word]?.[1] || "pink", marks: ` data-only="${esc(id)}=${esc(word)}"`, left: {...picks, only: without(only, other => other === `${id}=${word}`)}})),
    ...NUMBERS.filter(n => said(within, n.id)).map(n => ({says: step(n, said(within, n.id)), colour: n.colour, marks: ` data-free="${n.id}"`, left: {...picks, within: without(within, other => other.startsWith(`${n.id}=`))}})),
    ...find ? [{says: `“${find}”`, colour: "cyan", marks: ` data-forget`, left: {...picks, find: ""}}] : []];
  return `<div class="opens none-like"><h1 class="big">No pilot is like that</h1><div class="withouts">${parts.map(({says, colour, marks, left}) => { const n = sifted(all, left, test).length; return `<button class="without ${colour}"${marks}><span>Without</span><b class="big cut">${esc(says)}</b><span class="between"><b>${n ? `${n} left` : "still none"}</b>${icon("shut")}</span></button>`; }).join("")}</div><div class="acts">${button(`Show all ${count(all.length)}`, " data-anew", {look: "main large", sign: "enter"})}</div></div>`;
}
