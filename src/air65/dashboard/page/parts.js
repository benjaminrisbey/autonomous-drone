// The menu that every page of the site has at its left: the search, a line for each part of the
// site, which says what goes on there now and leads to it in the same window, with the screens of
// Training under its own, and at the foot the computer's numbers and the keys. While motors run it
// holds Stop and Land on every page but Fly. Its look is in site.css, and heading.js puts it on the
// page.
//
// Training and Fly are one page, so going from one to the other loads nothing anew, and a drone
// in the air keeps its page. Flights is a page of its own.
//
// Each part is come back to as it was left, with the menu as with the browser's own button. For
// that a page keeps what it shows, such as the run that is open, in its address after the #.

import {esc} from "./draw.js";
import {icon} from "./icons.js";

export const PARTS = [["training", "Training", "/#tab=now"], ["flights", "Flights", "/flights"], ["fly", "Fly", "/#tab=fly"]];
export const TABS = [["now", "Now"], ["runs", "Runs"], ["pilots", "Pilots"], ["compare", "Compare"]];

const large = words => words ? words[0].toUpperCase() + words.slice(1) : "";

// What the line of Training says: how far the run to watch is, or that none is running. `state` is
// the dashboard's answer to /state, or null before the first.
function training(state) {
  if (!state) return {};
  const run = state.runs.find(r => r.key === state.lead);
  if (!run) return {big: "None yet", small: "No trainings found"};
  if (!run.alive) return run.look === "r" ? {big: run.banner, small: run.name, look: "bad"} : {big: "Idle", small: `Last: ${run.name}`};
  if (run.state === "out of touch") return {big: "No contact", small: run.name, look: "warn"};
  return {big: run.share == null ? "Running" : `${Math.floor(100 * run.share)} %`, small: run.left ? `${run.name}, ${run.left} left` : run.name, look: run.look === "r" ? "bad" : "warn"};
}

// A flight in a few words: what flew it, and where. One without a racing pilot has "none, a" and what
// it was, such as "slow", for a pilot. Its time is that of its best three laps in a row.
export const flown = ({pilot, track, best_s}) => ({
  big: best_s ? `${best_s.toFixed(2)} s` : "No time",
  small: [pilot?.replace(/^none(, a (.+))?$/, (_, whole, what) => what === "slow" ? "slow lap" : what || ""), track].filter(Boolean).join(", ") || "blackbox",
});

// And what the line of Flights says: the flight that was written last.
function flights(state) {
  if (!state) return {};
  if (!state.latest) return {big: "None yet", small: "No flights found"};
  const last = flown(state.latest);
  return {big: state.latest.best_s ? last.big : "", small: `Latest: ${last.small}`};
}

// The last of what the station says of a state, which is the newest, without the full stop.
export const gist = why => (why || "").replace(/\.$/, "").split(". ").at(-1);

// And that of Fly. `station` is what the ground station itself says, or null.
function flying(state, station, gone) {
  if (gone) return {big: "No answer", small: station.motors ? "Its flight ends by itself" : "The ground station is silent", look: "bad", alarm: true};
  if (station) {
    const volts = station.volts == null ? "" : `${station.volts.toFixed(2)} V`;
    if (station.motors) return {big: large(station.state), small: [gist(station.why), volts].filter(Boolean).join(", "), look: "warn", live: true, volts, why: gist(station.why)};
    return {big: large(station.state) || "Getting ready", small: ["Motors off", volts].filter(Boolean).join(", "), look: station.state === "ready" ? "good" : ""};
  }
  if (!state) return {};
  return state.station?.starting || state.station?.up ? {big: "Starting", small: "The ground station"} : {big: "No drone", small: ""};
}

// What each line says, by the name of its part.
export const tells = ({state = null, station = null, gone = false}) => ({training: training(state), flights: flights(state), fly: flying(state, station, gone)});

// How many there are on a screen of Training.
const counts = state => ({runs: state?.runs.length || "", pilots: state?.runs.filter(r => r.tests.length).length || ""});

// The menu, on the part of that name. `told` is what its lines say, `tab` the screen of Training that
// is open, `keys` the buttons for Stop and Land where the menu has to hold them, `shut` whether
// Flights has to wait for a landing, `flies` whether there is a Fly: a site on the internet has none.
export function parts(on, {told = {}, tab = "", keys = "", shut = false, flies = true, state = null} = {}) {
  const said = ({big = "", look = ""}) => big ? `<em${look ? ` class="${look}"` : ""}>${esc(big)}</em>` : "";
  const screens = TABS.map(([id, name]) => {
    const here = on === "training" && tab === id;
    return `<a class="it tab${here ? " on" : ""}" href="/#tab=${id}" data-tab="${id}"${here ? ` aria-current="page"` : ""}>${name}${id === "now" ? said(told.training || {}) : `<em>${counts(state)[id] ?? ""}</em>`}</a>`;
  }).join("");
  const line = ([id, name, address]) => {
    const {small = "", live = false, alarm = false} = told[id] || {}, here = id === on, waits = shut && id === "flights";
    const looks = ["it part", here && "on", live && "live", alarm && "alarm", waits && "waits"].filter(Boolean).join(" ");
    return `<a class="${looks}" href="${address}" data-part="${id}"${here ? ` aria-current="page"` : ""}${waits ? ` aria-disabled="true"` : ""} title="${esc(waits ? "Opens after landing" : small)}">${icon(id)}${name}${waits ? `<em>after landing</em>` : id === "training" ? "" : said(told[id] || {})}</a>`
      + (id === "training" ? `<div class="inside">${screens}</div>` : "");
  };
  return `<nav class="parts" aria-label="Parts of the site">${PARTS.filter(([id]) => flies || id !== "fly").map(line).join("")}</nav>${keys ? held(told.fly || {}, keys) : ""}`;
}

// What stands in the menu while motors run and Fly isn't what is seen.
const held = ({big = "", why = "", volts = ""}, keys) => `<section class="air" aria-label="The drone is in the air"><div><b class="warn">${esc(big)}</b><span class="q">${esc(volts)}</span></div><div class="q s">${esc(why)}</div>${keys}</section>`;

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
