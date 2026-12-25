// The menu that every page of the site has along its top: a block for each part of the site, which
// says what goes on there now and leads to it in the same window. The block of the part that is
// open holds that part's own screens, and the one of Fly holds Land and Stop while the drone is in
// the air. Its look is in site.css, and heading.js puts it on the page.
//
// Training and Fly are one page, so going from one to the other loads nothing anew, and a drone
// in the air keeps its page. Flights is a page of its own.
//
// Each part is come back to as it was left, with the menu as with the browser's own button. For
// that a page keeps what it shows, such as the run that is open, in its address after the #.

import {esc} from "./draw.js";

export const PARTS = [["training", "Training", "/#tab=now"], ["flights", "Flights", "/flights"], ["fly", "Fly", "/#tab=fly"]];

const large = words => words ? words[0].toUpperCase() + words.slice(1) : "";

// What the block of Training says: the run to watch, or that none is running. `state` is the
// dashboard's answer to /state, or null before the first.
function training(state) {
  if (!state) return {};
  const run = state.runs.find(r => r.key === state.lead);
  if (!run) return {big: "None yet", small: "No trainings found"};
  if (!run.alive) return {big: "None running", small: `Last: ${run.name}`};
  if (run.state === "out of touch") return {big: "No contact", small: run.name};
  return {big: run.share == null ? "Running" : `${Math.floor(100 * run.share)} %`, small: run.left ? `${run.name}, ${run.left} left` : run.name, share: run.share};
}

// A flight in a few words: what flew it, and where. One without a racing pilot has "none, a" and what
// it was, such as "slow", for a pilot. Its time is that of its best three laps in a row.
export const flown = ({pilot, track, best_s}) => ({
  big: best_s ? `${best_s.toFixed(2)} s` : "No time",
  small: [pilot?.replace(/^none(, a (.+))?$/, (_, whole, what) => what === "slow" ? "slow lap" : what || ""), track].filter(Boolean).join(", ") || "blackbox",
});

// And what the block of Flights says: the flight that was written last.
function flights(state) {
  if (!state) return {};
  if (!state.latest) return {big: "None yet", small: "No flights found"};
  const last = flown(state.latest);
  return {...last, small: `Latest: ${last.small}`};
}

// And that of Fly. `station` is what the ground station itself says, or null.
function flying(state, station, gone) {
  if (gone) return {big: "No answer", small: station.motors ? "Its flight ends by itself" : "The ground station is silent", alarm: true};
  if (station) {
    const volts = station.volts == null ? "" : `${station.volts.toFixed(2)} V`;
    if (station.motors) return {big: large(station.state), small: [station.why?.replace(/\.$/, "").split(". ").at(-1), volts].filter(Boolean).join(", "), live: true};
    const left = (station.checks || []).filter(row => !row.ok && !row.waits).length;
    const says = {"getting ready": "Getting ready", "not ready": left > 2 ? "Not ready" : "Nearly ready", ready: "Ready"}[station.state] || large(station.state) || "Getting ready";
    return {big: says, small: ["Motors off", volts].filter(Boolean).join(", ")};
  }
  if (!state) return {};
  return state.station?.starting || state.station?.up ? {big: "Starting", small: "The ground station"} : {big: "Not connected", small: "Practise, or connect the drone"};
}

// What each block says, by the name of its part.
export const tells = ({state = null, station = null, gone = false}) => ({training: training(state), flights: flights(state), fly: flying(state, station, gone)});

// The menu, on the part of that name. `told` is what the blocks say, `inside` what the open one
// holds, `keys` what Fly's holds in the air, and `shut` whether Flights has to wait for a landing.
export function parts(on, {told = {}, inside = "", keys = "", shut = false} = {}) {
  const block = ([id, name, address]) => {
    const {big = "", small = "", share = null, live = false, alarm = false} = told[id] || {}, here = id === on, waits = shut && id === "flights";
    const looks = ["block", here && "on", live && "live", alarm && "alarm", waits && "waits", id === "fly" && keys && "held"].filter(Boolean).join(" ");
    const holds = here && inside, says = waits ? `<span class="fuller">Opens </span>after landing` : esc(small);
    return `<div class="${looks}" data-block="${id}"><div class="titled"><a class="part${here ? " on" : ""}" href="${address}" data-part="${id}"${here ? ` aria-current="page"` : ""}>${name}</a><b class="gist">${esc(big)}</b>${says && !holds ? `<span class="detail">${says}</span>` : ""}`
      + `${share == null ? "" : `<i class="done" style="width:${(100 * share).toFixed(1)}%"></i>`}</div>${holds ? `<div class="inside">${inside}</div>` : ""}${id === "fly" && keys ? `<div class="keys">${keys}</div>` : ""}</div>`;
  };
  return `<nav class="parts" aria-label="Parts of the site">${PARTS.map(block).join("")}</nav>`;
}

// Where a press on the menu leads: to the address that the part was left at. `kept` is where the
// browser keeps those, for as long as the window is open.
export function leads(from, to, here, kept) {
  try {
    kept.setItem(`part ${from}`, here);
    return kept.getItem(`part ${to}`);
  } catch {
    return null;  // a browser that is set to keep nothing: then to the part's own address
  }
}

// Has the menu of this page lead there. Called once, by the page's own code.
export function remember() {
  document.addEventListener("click", event => {
    const link = event.target.closest("[data-part]");
    if (!link || event.defaultPrevented || event.ctrlKey || event.metaKey || event.shiftKey) return;
    const from = link.closest(".parts").querySelector(".part.on")?.dataset.part;
    if (!from || from === link.dataset.part) return;
    const left = leads(from, link.dataset.part, location.pathname + (location.hash || "#"), sessionStorage);
    if (!left) return;
    event.preventDefault();
    location.assign(left);
  });
}
