// The menu along the top of every page of the site: a plate for each page, with what goes on there
// now, and a number that is its key. While motors run, Land and Stop stand on every page where they
// are on Fly, and look as they do there. The looks are in site.css, and heading.js puts it on the page.
//
// The pages of Training and Fly are one page of the browser, so going from one to the other loads
// nothing anew, and a drone in the air keeps its page. Flights is a page of its own.
//
// Each page is come back to as it was left, with the menu as with the browser's own button. For
// that a page keeps what it shows, such as the run that is open, in its address after the #.

import {count, esc} from "./draw.js";

// Now is the training that learns, and Pilots all that was trained, with how the pilot of each flies.
export const TABS = [["now", "Now"], ["pilots", "Pilots"]];
export const PAGES = [...TABS.map(([id, name]) => [id, name, `/#tab=${id}`]), ["flights", "Flights", "/flights"], ["fly", "Fly", "/#tab=fly"]];

const large = words => words ? words[0].toUpperCase() + words.slice(1) : "";

// What goes on with a drone: one word for each thing the ground station can say of it, and its colour.
// Fly's own plate and its plate in the menu say the same word, which is short enough for the menu of
// a phone.
export const STATES = {
  "getting ready": ["Loading", "lilac"], "not ready": ["Not ready", "orange"], "ready": ["Ready", "lime"], "taking off": ["Taking off", "lime"], "hovering": ["Hovering", "lime"], "looking round": ["Looking", "lime"],
  "slow lap": ["Slow lap", "lime"], "racing": ["Racing", "lime"], "flying back": ["Flying back", "cyan"], "landing": ["Landing", "cyan"], "landed": ["Landed", "green"], "motors stopped": ["Stopped", "red"], "link lost": ["Link lost", "red"], "not started": ["Not flown", "red"]};
export const stated = state => STATES[state] || [large(state) || "Loading", "lilac"];

// What the plate of Now says: how far the run to watch is, or that none is running. `state` is the
// dashboard's answer to /state, or null before the first.
function training(state) {
  if (!state) return {};
  const run = state.runs.find(r => r.key === state.lead);
  if (!run) return {big: "None yet", small: "No trainings found"};
  if (!run.alive) return run.look === "r" ? {big: run.banner, small: run.name, look: "red"} : {big: "Idle", small: `Last: ${run.name}`};
  if (run.state === "out of touch") return {big: "No contact", small: run.name, look: "orange"};
  return {big: run.share == null ? "Running" : `${Math.floor(100 * run.share)} %`, small: run.left ? `${run.name}, ${run.left} left` : run.name, look: run.look === "r" ? "red" : ""};
}

// A flight in a few words: what flew it, and where. One without a racing pilot has "none, a" and what
// it was, such as "slow", for a pilot. Its time is that of its best three laps in a row.
export const flown = ({pilot, track, best_s}) => ({
  big: best_s ? `${best_s.toFixed(2)} s` : "No time",
  small: [pilot?.replace(/^none(, a (.+))?$/, (_, whole, what) => what === "slow" ? "slow lap" : what || ""), track].filter(Boolean).join(", ") || "blackbox",
});

// And what that of Flights says: the flight that was written last.
function flights(state) {
  if (!state) return {};
  if (!state.latest) return {big: "None yet", small: "No flights found"};
  const last = flown(state.latest);
  return {big: state.latest.best_s ? last.big : "", small: `Latest: ${last.small}`};
}

// The last of what the station says of a state, which is the newest, without the full stop.
export const gist = why => (why || "").replace(/\.$/, "").split(". ").at(-1);

// And that of Fly. `station` is what the ground station itself says, or null. `left` is whether it was
// let go from this page a moment ago: the dashboard takes a while to see that it has ended.
function flying(state, station, gone, left) {
  if (gone) return {big: "No answer", small: station.motors ? "Its flight ends by itself" : "The ground station is silent", look: "red", alarm: true};
  if (station) {
    const volts = station.volts == null ? "" : `${station.volts.toFixed(2)} V`;
    const [word] = stated(station.state);
    if (station.motors) return {big: word, small: [gist(station.why), volts].filter(Boolean).join(", "), look: "lime", live: true, volts, why: gist(station.why)};
    return {big: word, small: ["Motors off", volts].filter(Boolean).join(", "), look: ""};
  }
  if (!state) return {};
  return !left && (state.station?.starting || state.station?.up) ? {big: "Starting", small: "The ground station"} : {big: "No drone", small: ""};
}

// And that of Pilots: how many pilots there are that were tested, of how many trainings.
function pilots(state) {
  if (!state) return {};
  const all = state.runs.length, tested = state.runs.filter(r => r.tests.length).length;
  if (!all) return {big: "None yet", small: "Nothing trained yet"};
  return {big: count(tested), small: `${count(tested)} tested, ${count(all)} trained`};
}

// What each plate says, by the name of its page.
export const tells = ({state = null, station = null, gone = false, left = false}) => ({now: training(state), pilots: pilots(state), flights: flights(state), fly: flying(state, station, gone, left)});

// The menu, on the page of that name. `told` is what its plates say, `keys` the buttons for Stop and
// Land where they have to be in sight, `shut` whether Flights has to wait for a landing, `flies`
// whether there is a Fly: a site on the internet has none. What a waiting plate says is as short as
// a phone's plate is narrow: "after landing" had its end cut off there.
export function parts(on, {told = {}, keys = "", shut = false, flies = true} = {}) {
  const plate = ([id, name, address], i) => {
    const {big = "", small = "", look = "", live = false, alarm = false} = told[id] || {}, here = id === on, waits = shut && id === "flights";
    const looks = ["it", here && "on", look, live && "live", alarm && "alarm", waits && "waits"].filter(Boolean).join(" ");
    return `<a class="${looks}" href="${address}" data-page="${id}"${here ? ` aria-current="page"` : ""}${waits ? ` aria-disabled="true"` : ""} title="${esc(waits ? "Opens after landing" : small)}"><b><i>${i + 1}</i>${name}</b><span>${esc(waits ? "on landing" : big)}</span></a>`;
  };
  return `<nav class="parts" aria-label="Pages of the site">${PAGES.filter(([id]) => flies || id !== "fly").map(plate).join("")}</nav>${keys ? held(told.fly || {}, keys) : ""}`;
}

// What stands at the bottom left while motors run and Fly isn't what is seen: what the drone does, and
// under it the buttons that Fly has there.
const held = ({big = "", why = "", volts = ""}, keys) => `<section class="air" aria-label="The drone is in the air"><div class="aloft"><div class="between"><b>${esc(big)}</b><b>${esc(volts)}</b></div><p class="cut">${esc(why)}</p></div>${keys}</section>`;

// Where a press on the menu leads: to the address that the page was left at. `kept` is where the
// browser keeps those, for as long as the window is open.
export function leads(from, to, here, kept) {
  try {
    kept.setItem(`page ${from}`, here);
    return kept.getItem(`page ${to}`);
  } catch {
    return null;  // a browser that is set to keep nothing: then to the page's own address
  }
}

// Has the menu of this page lead there. Called once, by the page's own code.
export function remember() {
  document.addEventListener("click", event => {
    const link = event.target.closest("[data-page]");
    if (!link || event.defaultPrevented || event.ctrlKey || event.metaKey || event.shiftKey) return;
    const from = link.closest(".parts").querySelector(".on")?.dataset.page;
    if (!from || from === link.dataset.page) return;
    const left = leads(from, link.dataset.page, location.pathname + (location.hash || "#"), sessionStorage);
    if (!left) return;
    event.preventDefault();
    location.assign(left);
  });
}

// What the numbers do as keys: each presses the plate that wears it. false where there is none, or it
// waits for a landing.
export const numbers = () => Object.fromEntries(PAGES.map((_, i) => [i + 1, () => {
  const plate = document.querySelectorAll(".parts [data-page]")[i];
  if (!plate || plate.ariaDisabled === "true") return false;
  plate.click();
  return true;
}]));
