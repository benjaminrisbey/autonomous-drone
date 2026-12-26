// What stands under the menu in Training: which run is watched, the numbers of the machine it is on,
// and whether the graphics card is in use. The names of its screens are in the menu, in the block of Training.

import {dot, esc, fix, kv, past} from "./draw.js";

export const TABS = [["now", "Now"], ["runs", "Runs"], ["pilots", "Pilots"], ["compare", "Compare"]];

// Which run is watched. A list to choose from, or only its name where the screen is a picture.
function watching(model) {
  const runs = model.state.runs, run = runs.find(r => r.key === model.watch);
  if (model.still || !runs.length) return `<b>${esc(run ? run.name : "–")}</b>`;
  const goes = r => !r.alive ? "" : r.state === "out of touch" ? " · out of touch" : r.machine ? " · running on " + r.machine : " · running";
  const option = r => `<option value="${esc(r.key)}" ${r.key === model.watch ? "selected" : ""}>${esc(r.key + goes(r))}</option>`;
  return `<select id="watch" aria-label="The run that is watched">${runs.map(option).join("")}</select>`;
}

// The names of the screens, for the menu.
export const tabs = tab => TABS.map(([id, name]) => `<button class="tab${tab === id ? " on" : ""}" data-tab="${id}"${tab === id ? ` aria-current="page"` : ""}>${name}</button>`).join("");

// All there is to say of one of the machine's numbers: why its box is yellow or red, how it went
// through the last hour, and its details.
function tip({name, value, look, more: {rows, hour, why}}) {
  const reason = why ? `<div class="reason">${dot(look)}<div>${esc(why)}</div></div>` : "";
  const went = hour ? `<div class="went">${past(hour.shares, 52)}<div class="scale"><span>${esc(hour.high)}</span><span>${esc(hour.low)}</span></div><div class="ends"><span>${esc(hour.since)}</span><span>now</span></div></div>` : "";
  return `<div class="tip" role="group" aria-label="More about: ${esc(name)}"><div class="h">${esc(name)}<span>${esc(value)}</span></div>${reason}${went}${kv(rows)}</div>`;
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

const cell = (kind, name, value) => value == null || value === "" ? "" : `<div class="meta ${kind}"><span>${esc(name)}</span><b>${esc(value)}</b></div>`;

// What is said of a training on another machine: how long it still takes, the numbers of that
// machine, and how old all of this is. `there` is the machine.
function away(run, there, chips) {
  const crashes = run.now.crashes == null ? "" : fix(run.now.crashes, 3);
  return cell("news", "Time left", run.left && `about ${run.left}`)
    + (chips || cell("news", "Crashes, a second", crashes))
    + cell(there?.lost ? "news lost" : "news", "Last news", there?.heard ?? run.heard);
}

// And of one that is over, on a site that has no machine of its own: how its pilot did.
function over(run) {
  const clean = run.tests.map(test => Math.floor(100 * test.share)), laps = run.tests.map(test => test.best_lap_s).filter(Boolean);
  const least = Math.min(...clean), most = Math.max(...clean);
  return cell("news", run.banner, run.heard)
    + (run.state !== "finished" && run.share != null ? cell("news", "Progress", `${Math.floor(100 * run.share)} %`) : "")
    + (clean.length ? cell("news", "Flew clean", least === most ? `${most} %` : `${least} to ${most} %`) + cell("news", "Tracks tested", clean.length) : "")
    + (laps.length ? cell("news", "Best lap", `${fix(Math.min(...laps), 2)} s`) : "");
}

// The numbers are those of the machine that the run is on. Where it is over, a site at home shows its
// own machine, and one on the internet how the run ended.
export function top(model) {
  if (model.tab === "fly" || model.tab === "wiki") return "";  // one has a row of its own, the other needs none
  const state = model.state, race = state.race, run = state.runs.find(r => r.key === model.watch), far = run?.machine && run.alive;
  const chips = ((far ? run.chips : state.chips) || []).map(chip => gauge(chip, model)).join(""), boxes = chips && `<div class="chips">${chips}</div>`;
  const pilot = cell("race", state.only_shows ? "Standard pilot" : "In the race window", race ? race.name : "–");
  let says;
  if (far) says = away(run, (state.machines || []).find(m => m.name === run.machine), boxes) + pilot;
  else if (state.only_shows) says = (run ? over(run) : "") + pilot;
  else says = boxes + cell("card", "Graphics card", state.card_in_use ? "In use" : "Free") + pilot;
  // When no answer comes any more, it says since when: that of the last one.
  const lost = state.lost ? cell("time lost", "No answer since", state.time) : "";
  return `<header class="readings"><label class="meta watch"><span>Watching</span>${watching(model)}</label>${says}${lost}</header>`;
}
