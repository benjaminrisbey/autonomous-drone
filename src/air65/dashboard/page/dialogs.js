// What opens over the page: a dialog, a question, a short message. The browser's own <dialog> keeps
// the keyboard inside it, shuts it on Esc and gives the keyboard back to where it was.
//
// None of them stays open while a drone is in the air: nothing may stand between a person and Stop.

import {esc} from "./draw.js";
import {mark} from "./icons.js";
import {button, closes} from "./plates.js";
import {show} from "./patch.js";

const STAYS_MS = 4000;  // a short message, and one with something to press for longer
const STAYS_LONGER_MS = 12000;

// Whatever lies over the page has one frame. Its head: the name, what else belongs there and, at the
// right, what shuts it. Its foot: the keys at the left, what can be done at the right, the main one last.
export const head = (name, more = "", shuts = true) => `<div class="head dark"><h2 class="grow cut">${name}</h2>${more}${shuts ? closes() : ""}</div>`;
export const foot = (legend = "", acts = "") => `<div class="ends">${legend}${acts && `<div class="acts">${acts}</div>`}</div>`;

// A new dialog of the page, of that class. Its `draw(html)` changes what is in it in place.
export function dialog(look, label) {
  const box = document.body.appendChild(document.createElement("dialog"));
  box.className = look;
  box.setAttribute("aria-label", label);
  const beside = ({clientX: x, clientY: y}) => { const r = box.getBoundingClientRect(); return x < r.left || x > r.right || y < r.top || y > r.bottom; };
  let pressed = false;  // whether the press itself was beside it: a drag out of a field shuts nothing
  box.addEventListener("pointerdown", event => { pressed = event.target === box && beside(event); });
  box.addEventListener("click", event => { if (event.target.closest("[data-shut]") || pressed && event.target === box && beside(event)) box.close(); });
  box.draw = html => show(box, html);
  return box;
}

export const shutAll = () => { for (const box of document.querySelectorAll("dialog[open]")) box.close(); };

// Asks before something that can't be taken back. Whether it was agreed to.
export function agreed(asks, says, yes, {no = "Cancel", look = "danger"} = {}) {
  const box = dialog("asks", asks);
  box.setAttribute("role", "alertdialog");
  box.draw(`${head(esc(asks), "", false)}<div class="body"><p>${esc(says)}</p></div>${foot("", button(esc(no), " data-shut", {sign: "Esc"}) + button(esc(yes), " data-yes", {look, sign: look === "danger" ? "shut" : "Enter"}))}`);
  return new Promise(done => {
    let agrees = false;
    box.addEventListener("click", event => { if (event.target.closest("[data-yes]")) { agrees = true; box.close(); } });
    box.addEventListener("close", () => { box.remove(); done(agrees); });
    box.showModal();
  });
}

// Says for a moment that something was done, or wasn't. `act` is what there is to press beside it, as
// [its name, what it does]. Gives what takes it away again.
export function toast(says, look = "ok", act = null) {
  let all = document.querySelector(".toasts");
  if (!all) {
    all = document.createElement("div");
    all.className = "toasts";
    all.setAttribute("role", "status");
  }
  (document.querySelector("dialog[open]") || document.body).append(all);
  [...all.children].find(one => one.querySelector("span").textContent === says)?.remove();  // said again, it stands there once
  const one = all.appendChild(document.createElement("div"));
  one.className = `toast ${look}`;
  one.innerHTML = `${mark(look)}<span class="grow">${esc(says)}</span>${act ? `<button class="btn quiet">${esc(act[0])}</button>` : ""}`;
  const go = () => one.remove();
  one.querySelector("button")?.addEventListener("click", () => { go(); act[1](); });
  if (look !== "busy") setTimeout(go, act ? STAYS_LONGER_MS : STAYS_MS);
  return go;
}

// Puts text where it can be pasted from, and says so.
export async function copy(text, says) {
  try {
    await navigator.clipboard.writeText(text);
    toast(says);
  } catch {
    toast("The browser doesn't let the page copy", "no");
  }
}
