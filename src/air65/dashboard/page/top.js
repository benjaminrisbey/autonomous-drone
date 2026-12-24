// The bar along the top of every screen: the page's name, which also opens the settings, where
// one is, which run is watched, the machine's numbers, and whether the graphics card is in use.

import {RED_TEXT, BLACK, WHITE, FAINT, esc, hazard} from "./draw.js";
import {DISPLAYS} from "./display.js";

export const TABS = [["now", "Now"], ["runs", "Runs"], ["pilots", "Pilots"], ["compare", "Compare"], ["guide", "Guide"]];

// Which run is watched. A list to choose from, or only its name where the screen is a picture.
function watching(model) {
  const runs = model.state.runs, run = runs.find(r => r.key === model.watch);
  if (model.still || !runs.length) return `<b>${esc(run ? run.name : "–")}</b>`;
  const option = r => `<option value="${esc(r.key)}" ${r.key === model.watch ? "selected" : ""}>${esc(r.key)}${r.alive ? " · running" : ""}</option>`;
  return `<select id="watch" aria-label="The run that is watched">${runs.map(option).join("")}</select>`;
}

function card(state) {
  const says = (text, style) => `<div style="position:absolute;left:0;top:0;width:112px;height:62px;display:flex;align-items:center;justify-content:center"><div style="padding:3px 8px;font-weight:800;font-size:13px;line-height:16px;white-space:nowrap;${style}">${text}</div></div>`;
  return state.card_in_use
    ? `<div style="position:relative;width:112px;height:62px">${hazard(112, 62)}${says("Card in use", `background:${BLACK};color:${WHITE}`)}</div>`
    : `<div class="n" style="position:relative;width:112px;height:62px">${says("Card free", "")}</div>`;
}

// A wheel with eight teeth: the sign for settings. It is small, beside the page's name.
const WHEEL = '<svg width="14" height="14" viewBox="-11 -11 22 22" fill="none" stroke="currentColor"><circle r="8.2" stroke-width="3.4" stroke-dasharray="3.22 3.22" transform="rotate(-11.25)"/><circle r="5.4" stroke-width="2.6"/></svg>';

// The page's name, at the left end of the bar, and with it the settings: they have no place of
// their own on the bar, and show only once the name is pressed, under it. What can be set is how
// the page is displayed. A screen that is a picture has the name alone.
function brand(model) {
  if (model.still) return `<div class="brand">Training</div>`;
  const open = model.menu === "settings";
  const pressed = `<button class="brand${open ? " on" : ""}" data-menu="settings" aria-haspopup="dialog" aria-expanded="${open}" title="Settings">Training${WHEEL}</button>`;
  if (!open) return pressed;
  const displays = DISPLAYS.map(([key, name]) => `<button class="${key === model.display ? "on" : ""}" data-choose="${key}" aria-pressed="${key === model.display}">${name}</button>`).join("");
  // Whoever looks from another device is told why nothing there can be started.
  const away = model.state.here ? "" : `<div class="note" style="margin-top:12px;border-top:1px solid ${FAINT};padding-top:10px">This is the dashboard seen from another device. It shows everything, and replays are asked for on the computer it runs on.</div>`;
  return `${pressed}<div class="menu" role="dialog" aria-label="Settings"><div class="h">Settings</div>
<div class="k" style="margin-top:12px">Display</div><div class="seg" style="margin-top:6px">${displays}</div>
<div class="note" style="margin-top:8px">As this device: dark when the computer or phone is set to dark, and light when it is not.</div>${away}</div>`;
}

export function top(model) {
  const state = model.state, race = state.race;
  const time = state.lost ? `<b style="color:${RED_TEXT}">No answer since ${esc(state.time)}</b>` : `<b>${esc(state.time)}</b>`;
  return `<div class="top">${brand(model)}`
    + TABS.map(([id, name]) => `<button class="tab ${model.tab === id ? "on" : ""}" data-tab="${id}">${name}</button>`).join("")
    + `<div style="width:8px"></div><label class="meta"><span>Watching</span>${watching(model)}</label>`
    + `<div class="meta"><span>In the race window</span><b>${esc(race ? race.name : "–")}</b></div><div class="meta"><span>Time</span>${time}</div>`
    + `<div class="grow"></div><div class="chips">${state.chips.map(c => `<div class="chip ${c.look}"><span>${esc(c.name)}</span><b>${esc(c.value)}</b></div>`).join("")}</div>${card(state)}</div>`;
}
