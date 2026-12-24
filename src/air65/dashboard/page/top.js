// The bar along the top of every screen: where one is, which run is watched, the machine's
// numbers, and whether the graphics card is in use.

import {RED, esc, hazard} from "./draw.js";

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
    ? `<div style="position:relative;width:112px;height:62px">${hazard(112, 62)}${says("Card in use", "background:#15181C;color:#FFFFFF")}</div>`
    : `<div class="n" style="position:relative;width:112px;height:62px">${says("Card free", "")}</div>`;
}

export function top(model) {
  const state = model.state, race = state.race;
  const time = state.lost ? `<b style="color:${RED}">No answer since ${esc(state.time)}</b>` : `<b>${esc(state.time)}</b>`;
  return `<div class="top"><div class="brand">Training</div>`
    + TABS.map(([id, name]) => `<button class="tab ${model.tab === id ? "on" : ""}" data-tab="${id}">${name}</button>`).join("")
    + `<div style="width:20px"></div><label class="meta"><span>Watching</span>${watching(model)}</label>`
    + `<div class="meta"><span>In the race window</span><b>${esc(race ? race.name : "–")}</b></div><div class="meta"><span>Time</span>${time}</div>`
    + `<div class="grow"></div><div class="chips">${state.chips.map(c => `<div class="chip ${c.look}"><span>${esc(c.name)}</span><b>${esc(c.value)}</b></div>`).join("")}</div>${card(state)}</div>`;
}
