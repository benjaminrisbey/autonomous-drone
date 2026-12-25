// What stands under the menu in Training: which run is watched, the machine's numbers, and whether
// the graphics card is in use. The names of its screens are in the menu, in the block of Training.
// For somebody new there are fewer of them, and none of the machine's numbers.

import {acts} from "./answer.js";
import {dot, esc, kv, past} from "./draw.js";

export const TABS = [["now", "Now"], ["runs", "Runs"], ["pilots", "Pilots"], ["compare", "Compare"], ["guide", "Guide"]];
export const FEW_TABS = [["now", "Now"], ["results", "Results"], ["guide", "Guide"]];
const OF_RESULTS = ["results", "runs", "pilots", "compare"];

// The screen that the address asks for, as `picks` has it, in what the page shows now. Where one of
// the two ways has no such screen, it is the nearest there is, so that nobody gets lost who
// changes from one to the other.
export function stands({tab, run, compare}, simple) {
  if (["fly", "start", "now", "guide"].includes(tab)) return tab;
  if (!OF_RESULTS.includes(tab)) return "now";
  if (!simple) return tab === "results" ? "pilots" : tab;
  if (tab === "compare" && compare.length > 1) return "compare";
  return tab === "runs" && run ? "runs" : "results";
}

// Which run is watched. A list to choose from, or only its name where the screen is a picture.
function watching(model) {
  const runs = model.state.runs, run = runs.find(r => r.key === model.watch);
  if (model.still || !runs.length) return `<b>${esc(run ? run.name : "–")}</b>`;
  const goes = r => !r.alive ? "" : r.state === "out of touch" ? " · out of touch" : r.machine ? " · running on " + r.machine : " · running";
  const option = r => `<option value="${esc(r.key)}" ${r.key === model.watch ? "selected" : ""}>${esc(r.key + goes(r))}</option>`;
  return `<select id="watch" aria-label="The run that is watched">${runs.map(option).join("")}</select>`;
}

// The names of the screens, for the menu.
export function tabs(tab, simple = false) {
  const on = simple && OF_RESULTS.includes(tab) ? "results" : tab;
  return (simple ? FEW_TABS : TABS).map(([id, name]) => `<button class="tab${on === id ? " on" : ""}" data-tab="${id}"${on === id ? ` aria-current="page"` : ""}>${name}</button>`).join("");
}

// All there is to say of one of the machine's numbers: why its box is yellow or red, how it went
// through the last hour, its details, and what it means.
function tip({name, value, look, more: {rows, hour, means, why}}) {
  const reason = why ? `<div class="reason">${dot(look)}<div>${esc(why)}</div></div>` : "";
  const went = hour ? `<div class="went">${past(hour.shares, 52)}<div class="scale"><span>${esc(hour.high)}</span><span>${esc(hour.low)}</span></div><div class="ends"><span>${esc(hour.since)}</span><span>now</span></div></div>` : "";
  return `<div class="tip" role="group" aria-label="More about: ${esc(name)}"><div class="h">${esc(name)}<span>${esc(value)}</span></div>${reason}${went}${kv(rows)}<div class="note">${esc(means)}</div></div>`;
}

// One of the machine's numbers, in a box of the colour that says how it is. All there is to say of
// it is in a panel under the box, which shows while a mouse is on the box, and stays once the box
// is pressed, as on a phone. A program from before there was more to say has the box alone, and so
// has a screen that is a picture.
function gauge(chip, model) {
  const says = `<span>${esc(chip.name)}</span><b>${esc(chip.value)}</b>`;
  if (model.still || !chip.more) return `<div class="gauge"><div class="chip ${chip.look}">${says}</div></div>`;
  const open = model.menu === chip.name;
  return `<div class="gauge${open ? " on" : ""}"><button class="chip ${chip.look}" data-menu="${esc(chip.name)}" aria-expanded="${open}">${says}</button>${tip(chip)}</div>`;
}

export function top(model) {
  if (model.tab === "fly") return "";  // it has a row of its own
  const state = model.state, race = state.race;
  const chips = state.chips.map(chip => gauge(chip, model)).join("");
  // When no answer comes any more, it says since when: that of the last one.
  const lost = state.lost ? `<div class="meta time lost"><span>No answer since</span><b>${esc(state.time)}</b></div>` : "";
  return `<header class="readings"><label class="meta watch"><span>Watching</span>${watching(model)}</label><div class="chips">${chips}</div>`
    + `<div class="meta card"><span>Graphics card</span><b>${state.card_in_use ? "In use" : "Free"}</b></div><div class="meta race"><span>In the race window</span><b>${esc(race ? race.name : "–")}</b></div>${lost}${model.still ? "" : acts({simple: false})}</header>`;
}
