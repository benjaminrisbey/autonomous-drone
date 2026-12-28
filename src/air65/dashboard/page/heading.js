// Puts the menu on the page. What it says comes from more than one side: the dashboard's program
// and, ten times a second, the ground station. Each tells what it knows, and only what is another
// than before is changed on the page, so that a press on Land or Stop is never lost.

import {faces, reads} from "./airtime.js";
import {computer, opened} from "./computer.js";
import {esc} from "./draw.js";
import {icon} from "./icons.js";
import {parts, tells} from "./parts.js";
import {show} from "./patch.js";

export const heading = document.getElementById("heading");
const model = {on: "now", state: null, station: null, gone: false, compared: null, keys: "", shut: false, note: "", urgent: false, heads: null};
let seek = () => {}, list = () => {};  // what the search and the plate with "?" do
let came = 0, showed = 0;  // when the dashboard last said how long all drones have flown, and what the clock shows

const fact = (name, says, more = "") => `<div class="fact"${more}><span>${name}</span><b>${says}</b></div>`;
// How long the simulated drones have flown in training, all of them together, as airtime.js counts it.
function clock({flown}) {
  if (!flown) return "";
  showed = reads(flown, Date.now() - came, showed);
  const going = flown.adds ? `. ${flown.drones.toLocaleString("en-GB")} drones in the air add ${flown.adds} every second` : "";
  return fact("Flown in training", faces(showed).map(([n, unit]) => `<i>${n}</i> ${unit[0]}`).join(" "), ` id="flown" title="${esc(`All drones together, in ${flown.trained} of training${going}`)}"`);
}

// `on` is the page that is open, `state` the dashboard's answer to /state, `station` and `gone` the
// ground station's and whether its answers stay away, `compared` how many runs are held against each
// other. `note` is a word to whoever pressed what can't be done now, or, where it is `urgent`, a
// warning. The rest is as in parts.js.
export function tell(changes) {
  if (changes.state && changes.state !== model.state) came = changes.state.came || Date.now();
  Object.assign(model, changes);
  const {state, station} = model;
  document.documentElement.classList.toggle("only-shows", !!state?.only_shows);
  const own = model.on === "fly" ? model.heads : null;  // Fly has facts and numbers of its own
  show(heading, `<div class="along${own ? " flies" : ""}">${parts(model.on, {...model, told: tells(model), flies: !state?.only_shows})}
${own ? "" : `<button class="seek" data-seek aria-label="Search">${icon("search")}<span>Find anything</span><kbd>/</kbd></button>`}
${own ? own.facts.replace(/^(<button.*?<\/button>)?/, "$1<div class=\"facts\">") : `<div class="facts">`}${state ? (own ? "" : clock(state)) + fact("Time", esc(state.time.replace(/:\d\d$/, "")), ` id="time"`) : ""}</div>
${own ? `<div class="numbers">${own.chips}</div>` : computer(state, station)}<button class="plain" data-theme aria-label="Light or black" title="Light or black">${icon("shade")}</button><button class="plain" data-keys aria-label="All keys" title="All keys"><b>?</b></button></div>`
    + (model.note ? `<p class="warns${model.urgent ? " urgent" : ""}" role="${model.urgent ? "alert" : "status"}">${icon("warn")}${esc(model.note)}</p>` : ""));
  opened(state);
}

// Has the clock go on between two answers while trainings run. Nothing else is drawn for that.
const calm = matchMedia("(prefers-reduced-motion: reduce)");  // whether it is set to show little that moves
const TICK_MS = 100;
setInterval(() => {
  const {flown} = model.state || {}, shows = flown?.a_second && !document.hidden && !calm.matches ? document.querySelectorAll("#flown i") : [];
  if (!shows.length) return;
  showed = reads(flown, Date.now() - came, showed);
  faces(showed).forEach(([n], i) => { const text = shows[i]?.firstChild; if (text && text.data !== n) text.data = n; });
}, TICK_MS);

// The dashboard's last answer to /state.
export const state = () => model.state;

// Has the search and the keys open what the page opens for "/" and "?", wherever they stand.
export function opens(does) {
  ({seek, list} = does);
}
document.addEventListener("click", event => {
  if (event.target.closest("[data-seek]")) seek();
  else if (event.target.closest("[data-keys]")) list();
});

// For a page that asks nothing of the two programs itself: has the menu say what goes on. A page
// that is out of sight asks only once, and again as soon as it is looked at.
export async function attendTo(on, everyMs = 5000) {
  const ask = async path => { const reply = await fetch(path, {cache: "no-store"}); return reply.ok ? reply.json() : null; };
  tell({on});
  for (let first = true; ; first = false) {
    if (first || !document.hidden) {
      try {
        const state = await ask("/state");
        tell({state, station: state?.station?.up ? await ask("/station/state") : null});
      } catch { /* the menu goes on saying what it last knew */ }
    }
    await new Promise(next => {
      const go = () => { clearTimeout(wait); document.removeEventListener("visibilitychange", go); next(); };
      const wait = setTimeout(go, everyMs);
      document.addEventListener("visibilitychange", go);
    });
  }
}
