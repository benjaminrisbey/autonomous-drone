// What the list of flights shows of what was asked for: each thing as a small plate in the field that is
// typed into, which a press takes off again. What is chosen is kept as sieve.js has it.

import {esc} from "./draw.js";
import {icon} from "./icons.js";
import {chosen, spans} from "./sieve.js";

// What the limits of a number say.
const spanning = (n, [from, to]) => from == null && to == null ? "any" : to == null ? `${n.says(from)} or more` : from == null ? `up to ${n.says(to)}` : `${n.says(from)} to ${n.says(to)}`;

// What was chosen, each as {says, colour, marks}: `marks` make a press on it take it off again.
export function choices(only, within, names, numbers) {
  const words = chosen(only).map(([id, word]) => ({id, says: names[id]?.[word]?.[0] || word, colour: names[id]?.[word]?.[1] || "pink", marks: ` data-only="${esc(id)}=${esc(word)}"`}));
  const limits = Object.entries(spans(within)).map(([id, limit]) => [numbers.find(n => n.id === id), limit]).filter(([n]) => n);
  return [...words, ...limits.map(([n, limit]) => ({id: n.id, says: `${n.name} ${spanning(n, limit)}`, colour: n.colour, marks: ` data-free="${n.id}"`}))];
}
export const chips = (only, within, names, numbers) => choices(only, within, names, numbers).map(({says, colour, marks}) => `<button class="chosen ${colour}"${marks}><span class="cut">${esc(says)}</span>${icon("shut", "small")}</button>`).join("");
