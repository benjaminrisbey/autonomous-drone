// What Runs and Flights both show of the filters: lists of ticks, numbers with two handles for their
// limits, and what was chosen as small plates. What is chosen is kept as sieve.js has it.

import {count, esc, real} from "./draw.js";
import {icon} from "./icons.js";
import {chosen, counted, spanned, spans} from "./sieve.js";

const STEPS = 18;  // of a number, for how many have it how large

// A filter as a list of ticks, each with a bar for how many it would leave. `names` are {word: [its
// name, its colour]}. With `every` those that there are none of are there as well.
export function ticks(filter, all, sieves, only, names, every = false) {
  const n = counted(all, sieves, only, filter), on = chosen(only).filter(([id]) => id === filter.id).map(([, word]) => word), top = Math.max(1, ...n.values());
  const some = Object.entries(names).filter(([word]) => every || n.get(word) || on.includes(word));
  return `<section class="sifts" aria-label="${filter.name}"><h3>${filter.name}</h3>${some.map(([word, [name, colour]]) => `<label class="${n.get(word) ? "" : "nothing"}"><input type="checkbox" class="tick" data-only="${esc(filter.id)}=${esc(word)}"${on.includes(word) ? " checked" : ""}><span class="part ${colour}"><i style="width:${(100 * (n.get(word) || 0) / top).toFixed(1)}%"></i><b class="cut">${esc(name)}</b></span><b>${count(n.get(word) || 0)}</b></label>`).join("")}</section>`;
}

// What the limits of a number say.
export const spanning = (n, [from, to]) => from == null && to == null ? "any" : to == null ? `${n.says(from)} or more` : from == null ? `up to ${n.says(to)}` : `${n.says(from)} to ${n.says(to)}`;

// How many have a number how large, in a few steps, with two handles for its limits: all of them in
// grey, and those that are left in its colour.
export function spread(n, all, left, within) {
  const known = all.map(r => n.of(r)).filter(real);
  if (known.length < 2) return "";
  const lo = Math.floor(Math.min(...known) / n.step) * n.step, hi = Math.ceil(Math.max(...known) / n.step) * n.step, step = (hi - lo) / STEPS || 1;
  const [from, to] = spans(within)[n.id] || [null, null], in_step = v => Math.min(STEPS - 1, Math.floor((v - lo) / step));
  const heap = some => some.reduce((sums, v) => { sums[in_step(v)]++; return sums; }, Array(STEPS).fill(0)), grey = heap(known), lit = heap(left.map(r => n.of(r)).filter(real)), top = Math.max(...grey);
  const slide = (end, value) => `<input type="range" data-span="${n.id}:${end}" min="${lo}" max="${hi}" step="${n.step}" value="${value}" aria-label="${n.name}, ${end === "from" ? "least" : "most"}" aria-valuetext="${esc(n.says(value))}">`;
  return `<section class="spread ${n.colour}"><div class="between"><b>${n.name}</b><b class="says-it">${esc(spanning(n, [from, to]))}</b></div><div class="heap-of">${grey.map((g, i) => `<i style="height:${(100 * g / top).toFixed(0)}%"><s style="height:${g ? (100 * lit[i] / g).toFixed(0) : 0}%"></s></i>`).join("")}</div><div class="slides">${slide("from", from ?? lo)}${slide("to", to ?? hi)}</div></section>`;
}

// The limits once a handle was dragged: an end that stands at the end of its scale is no limit, and
// neither passes the other. The handle goes where it may stand.
export function slid(el, within) {
  const [id, end] = el.dataset.span.split(":"), [from, to] = spans(within)[id] || [null, null], value = +el.value;
  const kept = end === "from" ? Math.min(value, to ?? Infinity) : Math.max(value, from ?? -Infinity), free = kept === +(end === "from" ? el.min : el.max);
  el.value = kept;
  return end === "from" ? spanned(within, id, free ? null : kept, to) : spanned(within, id, from, free ? null : kept);
}

// What was chosen, each as {says, colour, marks}: `marks` make a press on it take it off again.
export function choices(only, within, names, numbers) {
  const words = chosen(only).map(([id, word]) => ({id, says: (id === "line" ? "Line of " : "") + (names[id]?.[word]?.[0] || word), colour: names[id]?.[word]?.[1] || "pink", marks: ` data-only="${esc(id)}=${esc(word)}"`}));
  const limits = Object.entries(spans(within)).map(([id, limit]) => [numbers.find(n => n.id === id), limit]).filter(([n]) => n);
  return [...words, ...limits.map(([n, limit]) => ({id: n.id, says: `${n.name} ${spanning(n, limit)}`, colour: n.colour, marks: ` data-free="${n.id}"`}))];
}
export const chips = (only, within, names, numbers) => choices(only, within, names, numbers).map(({says, colour, marks}) => `<button class="chosen ${colour}"${marks}><span class="cut">${esc(says)}</span>${icon("shut", "small")}</button>`).join("");
