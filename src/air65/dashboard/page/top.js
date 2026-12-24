// The bar along the top of every screen: the page's name, which also opens the settings, the
// screens to go to, which run is watched, the machine's numbers, and whether the graphics card
// is in use. It is two parts, and style.css lays them out by the room there is: side by side in
// a wide window, one under the other in a narrower one, and on a phone the screens' names go to
// a bar along the bottom.

import {esc} from "./draw.js";
import {DISPLAYS} from "./display.js";

export const TABS = [["now", "Now"], ["runs", "Runs"], ["pilots", "Pilots"], ["compare", "Compare"], ["guide", "Guide"]];

// Which run is watched. A list to choose from, or only its name where the screen is a picture.
function watching(model) {
  const runs = model.state.runs, run = runs.find(r => r.key === model.watch);
  if (model.still || !runs.length) return `<b>${esc(run ? run.name : "–")}</b>`;
  const option = r => `<option value="${esc(r.key)}" ${r.key === model.watch ? "selected" : ""}>${esc(r.key)}${r.alive ? " · running" : ""}</option>`;
  return `<select id="watch" aria-label="The run that is watched">${runs.map(option).join("")}</select>`;
}

// Whether the graphics card is in use: a band of warning stripes while it is.
const card = state => state.card_in_use ? `<div class="card hazard"><b>Card in use</b></div>` : `<div class="card n"><b>Card free</b></div>`;

// A wheel with eight teeth: the sign for settings. It is small, beside the page's name.
const WHEEL = '<svg width="14" height="14" viewBox="-11 -11 22 22" fill="none" stroke="currentColor"><circle r="8.2" stroke-width="3.4" stroke-dasharray="3.22 3.22" transform="rotate(-11.25)"/><circle r="5.4" stroke-width="2.6"/></svg>';

// The page's name, at the left end of the bar, and with it the settings: they have no place of
// their own on the bar, and show only once the name is pressed, under it. Where there is no room
// for the name, on a phone, its wheel alone is what is pressed. What can be set is how the page
// is displayed. A screen that is a picture has the name alone.
function brand(model) {
  if (model.still) return `<div class="brand"><span>Training</span></div>`;
  const open = model.menu === "settings";
  const pressed = `<button class="brand${open ? " on" : ""}" data-menu="settings" aria-haspopup="dialog" aria-expanded="${open}" title="Settings"><span>Training</span>${WHEEL}</button>`;
  if (!open) return pressed;
  const displays = DISPLAYS.map(([key, name]) => `<button class="${key === model.display ? "on" : ""}" data-choose="${key}" aria-pressed="${key === model.display}">${name}</button>`).join("");
  // Whoever looks from another device is told why nothing there can be started.
  const away = model.state.here ? "" : `<div class="note away">This is the dashboard seen from another device. It shows everything, and replays are asked for on the computer it runs on.</div>`;
  return `${pressed}<div class="menu" role="dialog" aria-label="Settings"><div class="h">Settings</div>
<div class="k">Display</div><div class="seg">${displays}</div>
<div class="note">As this device: dark when the computer or phone is set to dark, and light when it is not.</div>${away}</div>`;
}

export function top(model) {
  const state = model.state, race = state.race;
  const tabs = TABS.map(([id, name]) => `<button class="tab${model.tab === id ? " on" : ""}" data-tab="${id}"${model.tab === id ? ` aria-current="page"` : ""}>${name}</button>`).join("");
  const chips = state.chips.map(c => `<div class="chip ${c.look}"><span>${esc(c.name)}</span><b>${esc(c.value)}</b></div>`).join("");
  // Its time is that of the last answer. When no answer comes any more, it says so.
  const time = `<div class="meta time${state.lost ? " lost" : ""}"><span>Time</span><b>${state.lost ? "No answer since " : ""}${esc(state.time)}</b></div>`;
  return `<header class="top"><div class="t1">${brand(model)}<nav class="tabs">${tabs}</nav><label class="meta watch"><span>Watching</span>${watching(model)}</label>`
    + `<div class="meta race"><span>In the race window</span><b>${esc(race ? race.name : "–")}</b></div>${time}</div>`
    + `<div class="t2"><div class="chips">${chips}</div>${card(state)}</div></header>`;
}
