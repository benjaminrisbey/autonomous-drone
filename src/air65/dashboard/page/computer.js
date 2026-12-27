// The numbers of the computer that trains: two of them stand at the foot of the menu, and a press
// there opens all of them, each with what there is to say more of it and how the last hour went.

import {esc, kv, hour} from "./draw.js";
import {icon} from "./icons.js";

const LOOKS = {g: "", n: "", y: "warn", r: "bad"};  // what is as it should be has no colour
const chip = (chips, name) => (chips || []).find(c => c.name === name);
const alone = value => value.replace(/ (busy|full|free)$/, "");

// Its line in the menu. Nothing on a site on the internet, which stands on a computer of no interest.
export function computer(state) {
  const chips = state?.chips || [];
  if (!chips.length) return "";
  const card = chip(chips, "Card"), heat = chip(chips, "Card heat"), ill = chips.find(c => c.look === "r") || chips.find(c => c.look === "y");
  const says = [card && `<span class="${card.look === "r" ? "bad" : "hot"}">${esc(alone(card.value))}</span>`, heat && `<span class="${LOOKS[heat.look]}">${esc(heat.value)}</span>`].filter(Boolean).join(" ") || `<span>${esc(alone(chips[0].value))}</span>`;
  return `<button class="it computer-it" data-computer aria-haspopup="dialog"${ill ? ` title="${esc(ill.name)}: ${esc(ill.value)}"` : ""}>${icon(ill ? "warn" : "card", ill ? LOOKS[ill.look] : "")}<span>${card ? "Card" : "Computer"}</span><em class="s">${says}</em></button>`;
}

// How far up its scale a number is, for its bar: the last of its hour, or what it says in per cent.
function share({value, more}) {
  const last = more?.hour?.shares.findLast(s => s != null), said = /^(\d+) %/.exec(value);
  return last ?? (said ? said[1] / 100 : null);
}
function number(one) {
  const {name, value, look, more} = one, far = share(one), rows = more?.rows || [];
  return `<details class="gauge" data-gauge="${esc(name)}"><summary><span>${esc(name)}</span><b class="${LOOKS[look]}">${esc(value)}</b>${icon("down", "small")}${far == null ? "" : `<div class="bar ${LOOKS[look] ? look : ""}"><i style="width:${(100 * far).toFixed(0)}%"></i></div>`}</summary>${more?.why ? `<p class="${LOOKS[look]}">${esc(more.why)}</p>` : ""}${kv(rows)}</details>`;
}

// The last hour of the card: how busy it was, and how warm.
export function lastHour(chips) {
  const card = chip(chips, "Card")?.more?.hour, heat = chip(chips, "Card heat")?.more?.hour;
  if (!card) return "";
  return `<div class="hour" role="img" aria-label="How busy and how warm the graphics card was in the last hour">${hour(card.shares, heat?.shares)}</div><div class="between q s"><span>${esc(card.since)}</span><span>now</span></div>`;
}

export function numbers(state) {
  const chips = state?.chips || [], name = chip(chips, "Card")?.more?.rows.find(r => r.name === "Graphics card")?.value;
  const drawn = lastHour(chips);
  return `<div class="body">${name ? `<div class="h"><h2>Computer</h2><span class="s">${esc(name)}</span></div>` : ""}${chips.map(number).join("")}${drawn && `<div class="went"><div class="h"><h2>Last hour</h2><span class="s"><i class="hot">busy</i>, <i class="warn">warm</i></span></div>${drawn}</div>`}</div>`;
}

// ---- In the browser.

let box = null;
// Draws what is open once more, as it is now.
export function opened(state) {
  if (box?.open) box.draw(numbers(state));
}
// `dialog` makes a dialog as in dialogs.js. Called once by each page's own code.
export function computing(dialog, state) {
  box = dialog("computer", "The computer's numbers");
  document.addEventListener("click", event => {
    if (!event.target.closest("[data-computer]")) return;
    box.draw(numbers(state()));
    box.showModal();
  });
}
