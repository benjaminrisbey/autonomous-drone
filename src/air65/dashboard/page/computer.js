// The numbers of the computer that trains: a few of them stand at the right end of the menu, each on
// a plate of its own, and a press there opens all of them, with what there is to say more of each and
// how the last hour went.

import {esc, kv, hour} from "./draw.js";
import {icon} from "./icons.js";
import {head as top} from "./dialogs.js";
import {big, cells, chip as mark, head, split, stat} from "./plates.js";

const LOOKS = {g: "green", n: "green", y: "orange", r: "red"};
const chip = (chips, name) => (chips || []).find(c => c.name === name);
const alone = value => value.replace(/ (busy|full|free)$/, "");

// What stands in the menu, as [the number, what it is called there]. The heat has the colour of what
// is warm unless it is too much.
const SHOWN = [["Card", "Card"], ["Card heat", "Heat"], ["Card memory", "Memory"], ["Disk", "Disk"]];
// Its plates, with whether motors run at the end. On a site on the internet, which stands on a computer
// of no interest, there are none.
export function computer(state, station) {
  const chips = state?.chips || [];
  if (!chips.length) return "";
  const some = SHOWN.map(([name, says]) => [chip(chips, name), says]).filter(([c]) => c), ill = chips.find(c => c.look === "r") || chips.find(c => c.look === "y");
  const plates = some.map(([c, says]) => `<span class="number ${says === "Heat" && c.look !== "r" ? "orange" : LOOKS[c.look]}${c.look === "y" ? " near" : ""}"><span>${says}</span><b>${esc(alone(c.value))}</b></span>`).join("");
  const motors = station?.motors;
  return `<button class="numbers" data-computer aria-haspopup="dialog" aria-label="The computer's numbers"${ill ? ` title="${esc(ill.name)}: ${esc(ill.value)}"` : ""}>${plates}${state.only_shows ? "" : `<span class="number ${motors ? "red" : "grey"}"><span>Motors</span><b>${motors ? "On" : "Off"}</b></span>`}</button>`;
}

// How far up its scale a number is, for its bar: the last of its hour, or what it says in per cent.
function share({value, more}) {
  const last = more?.hour?.shares.findLast(s => s != null), said = /^(\d+) %/.exec(value);
  return last ?? (said ? said[1] / 100 : null);
}
function number(one) {
  const {name, value, look, more} = one, far = share(one), rows = more?.rows || [], [n, unit] = split(value);
  return `<details class="gauge" data-gauge="${esc(name)}"><summary><span>${esc(name)}</span>${far == null ? "<i></i>" : cells(far)}<b class="${look === "r" ? "bad" : look === "y" ? "warn" : ""}">${big(n, unit)}</b>${icon("down", "small")}</summary>${more?.why ? `<p class="${look === "r" ? "bad" : "warn"}">${esc(more.why)}</p>` : ""}${kv(rows)}</details>`;
}

// The last hour of the card: how busy it was, and how warm.
export function lastHour(chips) {
  const card = chip(chips, "Card")?.more?.hour, heat = chip(chips, "Card heat")?.more?.hour;
  if (!card) return "";
  return `<div class="hour" role="img" aria-label="How busy and how warm the graphics card was in the last hour">${hour(card.shares, heat?.shares)}</div>`;
}

// What the card says at this moment, as large numbers beside each other.
export const atWork = chips => {
  const of = name => chip(chips, name), watts = of("Card")?.more?.rows.find(r => r.name === "Draws")?.value.split(" ")[0];
  const some = [["Busy", of("Card")?.value], ["Heat", of("Card heat")?.value], ["Memory", of("Card memory")?.value], ["Power", watts && `${watts} W`]].filter(([, value]) => value);
  return `<div class="stats">${some.map(([name, value]) => stat(name, ...split(alone(value)))).join("")}</div>`;
};
// What the card is called, without its maker.
export const named = chips => (chip(chips, "Card")?.more?.rows.find(r => r.name === "Graphics card")?.value || "").replace(/^NVIDIA (GeForce )?/, "");
export const KEY = `<div class="under-hour"><span>${mark("green")}busy</span><span>${mark("orange")}heat</span></div>`;

export function numbers(state) {
  const chips = state?.chips || [], drawn = lastHour(chips);
  return `${top("Computer")}<div class="body">${head("Now", "green", esc(named(chips)))}${chips.map(number).join("")}${drawn && `<div class="went">${head("Last hour", "orange", `since ${esc(chip(chips, "Card").more.hour.since)}`)}${drawn}${KEY}</div>`}</div>`;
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
