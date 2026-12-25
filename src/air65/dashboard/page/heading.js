// Puts the menu on the page. What it says comes from more than one side: the dashboard's program
// and, ten times a second, the ground station. Each tells what it knows, and only what is another
// than before is changed on the page, so that a press on Land or Stop is never lost.

import {esc} from "./draw.js";
import {parts, tells} from "./parts.js";
import {patch} from "./patch.js";

export const heading = document.getElementById("heading");
const model = {on: "training", state: null, station: null, gone: false, own: {}, inside: "", keys: "", shut: false, note: "", urgent: false};
let drawn = "";

// `on` is the part that is open, `state` the dashboard's answer to /state, `station` and `gone` the
// ground station's and whether its answers stay away, and `own` what the page itself knows better
// of a part. `note` is a word to whoever pressed what can't be done now, or,
// where it is `urgent`, a warning. The rest is as in parts.js. The first page has no menu, because it
// is one, unless a drone is in the air and has to be stopped from here.
export function tell(changes) {
  Object.assign(model, changes);
  const told = tells(model);
  for (const id in model.own) told[id] = {...told[id], ...model.own[id]};
  const html = parts(model.on, {...model, told}) + (model.note ? `<p class="warns${model.urgent ? " urgent" : ""}" role="${model.urgent ? "alert" : "status"}">${esc(model.note)}</p>` : "");
  heading.hidden = model.on === "start" && !model.keys;
  if (html === drawn) return;
  drawn = html;
  const now = document.createElement("template");
  now.innerHTML = html;
  patch(heading, now.content);
}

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

// What stands still under the menu while the page scrolls has to know how high it is.
new ResizeObserver(() => document.documentElement.style.setProperty("--head", `${heading.offsetHeight}px`)).observe(heading);
