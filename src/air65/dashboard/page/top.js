// What stands under the menu in Training: which run is watched, the machine's numbers, and whether
// the graphics card is in use. The names of its screens are in the menu, in the block of Training.

import {dot, esc, fix, kv, past} from "./draw.js";

export const TABS = [["now", "Now"], ["runs", "Runs"], ["pilots", "Pilots"], ["compare", "Compare"], ["guide", "Guide"]];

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

// What the site on the internet says there instead of a machine's numbers: how the run that is
// watched is getting on, or how its pilot did, and which pilot is the standard one.
function news(run, race) {
  const rows = [], add = (name, value) => { if (value != null) rows.push([name, value]); };
  if (run?.alive) {
    add("Time left", run.left && `about ${run.left}`);
    add("Crashes, a second", run.now.crashes == null ? null : fix(run.now.crashes, 3));
    add("Last news", run.heard);
  } else if (run) {
    const clean = run.tests.map(test => Math.floor(100 * test.share)), laps = run.tests.map(test => test.best_lap_s).filter(Boolean);
    add(run.banner, run.heard);
    if (run.state !== "finished" && run.share != null) add("Progress", `${Math.floor(100 * run.share)} %`);
    if (clean.length) {
      const least = Math.min(...clean), most = Math.max(...clean);
      add("Flew clean", least === most ? `${most} %` : `${least} to ${most} %`);
      add("Tracks tested", clean.length);
    }
    if (laps.length) add("Best lap", `${fix(Math.min(...laps), 2)} s`);
  }
  add("Standard pilot", race?.name);
  return rows.map(([name, value]) => `<div class="meta news"><span>${esc(name)}</span><b>${esc(value)}</b></div>`).join("");
}

export function top(model) {
  if (model.tab === "fly") return "";  // it has a row of its own
  const state = model.state, race = state.race;
  const chips = state.chips.map(chip => gauge(chip, model)).join("");
  // On the internet these would be the numbers of the server there, which trains nothing.
  const machine = state.only_shows ? news(state.runs.find(r => r.key === model.watch), race) : `<div class="chips">${chips}</div><div class="meta card"><span>Graphics card</span><b>${state.card_in_use ? "In use" : "Free"}</b></div><div class="meta race"><span>In the race window</span><b>${esc(race ? race.name : "–")}</b></div>`;
  // When no answer comes any more, it says since when: that of the last one.
  const lost = state.lost ? `<div class="meta time lost"><span>No answer since</span><b>${esc(state.time)}</b></div>` : "";
  return `<header class="readings"><label class="meta watch"><span>Watching</span>${watching(model)}</label>${machine}${lost}</header>`;
}
