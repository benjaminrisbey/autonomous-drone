// The line under the menu that answers what somebody comes to a page for: what goes on, and what to
// do about it. It is as high whatever it says, so that nothing under it ever moves.
// Nothing here needs a browser, so a test can draw it.

import {esc} from "./draw.js";

// What every page has at its top right: how much it shows, and the way to its help. `beside` stands
// before the two, `simple` is as simple.js has it, and `help` whether there is any now.
export function acts({beside = "", simple = true, help = true}) {
  const choice = [["simple", "Simple", simple], ["everything", "Everything", !simple]].map(([id, name, on]) => `<button class="${on ? "on" : ""}" data-shows="${id}" aria-pressed="${on}">${name}</button>`).join("");
  return `<div class="acts">${beside}<div class="seg" role="group" aria-label="How much the page shows">${choice}</div>${help ? `<button class="helped" data-help="page">Help<kbd>?</kbd></button>` : ""}</div>`;
}

// `look` colours it: "" plain, "wanted" where something is missing, "go" to go on, and "y" or "r" as
// a block for a drone in the air and for a fault. `mode` is a block at its left, `says` the answer,
// and `more` what else is needed to act on it. The rest is as in acts().
export function answer({look = "", mode = null, says, more = "", ...rest}) {
  const block = mode ? `<div class="mode ${mode.look}">${esc(mode.name)}</div>` : "";
  return `<section class="answer ${look}">${block}<div class="tells"><b role="status">${esc(says)}</b>${more && `<span>${esc(more)}</span>`}</div>${acts(rest)}</section>`;
}

// A button that says what it does, and under that what comes of it. `marks` are its attributes.
export const does = (look, name, marks, {key = "", more = "", off = false, fill = null} = {}) =>
  `<button class="does ${look}" ${marks}${off ? " disabled" : ""}>${fill == null ? "" : `<i style="width:${fill}%"></i>`}<span><b>${name}</b>${more ? `<small>${more}</small>` : ""}</span>${key ? `<kbd>${key}</kbd>` : ""}</button>`;
