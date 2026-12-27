// Puts the menu on the page. What it says comes from more than one side: the dashboard's program
// and, ten times a second, the ground station. Each tells what it knows, and only what is another
// than before is changed on the page, so that a press on Land or Stop is never lost.

import {computer, opened} from "./computer.js";
import {esc} from "./draw.js";
import {icon} from "./icons.js";
import {parts, tells} from "./parts.js";
import {show} from "./patch.js";

export const heading = document.getElementById("heading");
const model = {on: "training", tab: "", state: null, station: null, gone: false, keys: "", shut: false, note: "", urgent: false};
let seek = () => {}, list = () => {};  // what the search and the keys at the foot do

// `on` is the part that is open and `tab` the screen of Training, `state` the dashboard's answer to
// /state, `station` and `gone` the ground station's and whether its answers stay away. `note` is a
// word to whoever pressed what can't be done now, or, where it is `urgent`, a warning. The rest is
// as in parts.js.
export function tell(changes) {
  Object.assign(model, changes);
  const {state} = model;
  document.documentElement.classList.toggle("only-shows", !!state?.only_shows);
  show(heading, `<div class="side"><button class="it seek" data-seek>${icon("search")}<span>Search</span><em>/</em></button>${parts(model.on, {...model, told: tells(model), flies: !state?.only_shows})}
<div class="foot">${computer(state)}<button class="it keys-it" data-keys>${icon("more")}<span>Keys</span><em>?</em></button></div></div>`
    + (model.note ? `<p class="warns${model.urgent ? " urgent" : ""}" role="${model.urgent ? "alert" : "status"}">${icon("warn")}${esc(model.note)}</p>` : ""));
  opened(state);
}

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
