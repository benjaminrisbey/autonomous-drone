// The keys that move about the site as in Vim: J and K along what can be chosen, G twice and a large
// G to the first and the last, "/" to search, and "?" for a list of every key of the site. The mouse
// does all it did before.
//
// None of them ever flies the drone. While motors run they are all off, here as in Training, so
// that L is only ever "land" and Esc only ever "stop", and what is open shuts when motors start.
// Esc is always passed on. While a dialog is open the page under it has no keys, and J and K go
// along what can be pressed in the dialog.

import {choices} from "./choices.js";
import {dialog, head, shutAll} from "./dialogs.js";
import {known} from "./patch.js";
import {colours, tips} from "./tips.js";

const TYPED = "input:not([type=range]):not([type=checkbox]),textarea";
const HELD = ":is(button,select,input,a[href]):not(:disabled,[data-shut])";  // what they go along in a dialog
const G_MS = 1500;  // for so long a G waits for the second
const GUARD_MS = 100;  // how often it is looked whether what is open may stay so

// Where one gets to in a list of `n`, from place `at`, or -1 for none yet, which is `first` when going
// down and the last when going up. It ends at its ends.
export const stepped = (at, by, n, first = 0) => at < 0 ? by > 0 ? Math.min(first, n - 1) : n - 1 : Math.max(0, Math.min(n - 1, at + by));

// What scrolls: the page, or where that is all in sight, the largest list that has more than it shows.
function scroller() {
  const page = document.scrollingElement;
  if (page.scrollHeight > innerHeight + 4) return page;
  const area = node => node.clientWidth * node.clientHeight;
  const lists = [...document.querySelectorAll(".scroll,.mid,.rail")].filter(node => node.scrollHeight > node.clientHeight + 4 && area(node));
  return lists.sort((a, b) => area(b) - area(a))[0] || page;
}

// Called once by each page's own code, which tells it what is particular there:
//   off()    whether no key may do anything now
//   on()     the part that is open, by its name in parts.js
//   rows()   what J and K go along, or nothing where they scroll
//   above()  what K comes to from the first of them, such as the drop-downs over a list
//   seek()   opens the search
//   own()    the keys that only this page has: {key: does}. All keys are told of in tips.js
// Gives what opens the list of all keys.
export function moving({off = () => false, on, rows = () => [], above = () => [], seek = () => {}, own = () => ({})}) {
  const help = dialog("all-keys", "Keys"), list = choices(off);
  let after = -Infinity, last = null;  // when a G was pressed, and what was gone to, as patch.js knows it

  const shut = () => { if (list.on) list.shut(); };
  setInterval(() => { if (off()) { shut(); shutAll(); } }, GUARD_MS);
  const drawn = () => help.draw(`${head("Keys", colours(document.documentElement.dataset.colours))}<div class="body">${tips(on())}</div>`);
  const tell = () => { drawn(); if (!help.open) help.showModal(); help.querySelector("[data-shut]").focus(); };
  addEventListener("themed", () => { if (help.open) drawn(); });

  function reach(node) {
    last = known(node);
    node.focus({preventScroll: true});
    node.scrollIntoView({block: "nearest"});
  }
  const opened = () => [...document.querySelectorAll("dialog[open]")].at(-1);
  function along(by) {
    const some = [...opened().querySelectorAll(HELD)].filter(node => node.offsetParent), at = some.indexOf(document.activeElement);
    if (some.length) reach(some[stepped(at, by, some.length)]);
  }
  function go(by) {
    if (opened()) { along(by); return; }
    const some = rows(), over = above(), all = [...over, ...some];
    if (!all.length) { scroller().scrollBy({top: by * 90}); return; }
    const now = all.indexOf(document.activeElement), kept = all.findIndex(node => known(node) === last);
    const at = now >= 0 ? now : kept >= 0 ? kept : all.findIndex(node => some.includes(node) && node.matches(".on"));
    reach(all[stepped(at, by, all.length, over.length)]);
  }
  function end(by) {
    const some = rows(), box = scroller();
    if (some.length) reach(some.at(by < 0 ? 0 : -1));
    else box.scrollBy({top: by * box.scrollHeight});
  }
  // Opens what is marked. false where the key is the browser's or the page's.
  function enter() {
    const node = document.activeElement;
    if (!rows().includes(node)) return false;
    node.click();
    node.blur();  // so that Space is the page's again
  }
  const does = {
    j: () => go(1), k: () => go(-1), gg: () => end(-1), G: () => end(1), Enter: enter,
    "/": seek, "?": tell,
  };

  addEventListener("keydown", event => {
    const {target, key} = event;
    if (key === "Escape") {
      if (list.on) event.preventDefault();  // it shuts the list alone, and not the dialog around it
      shut();
      if (target.matches?.(`${TYPED},select`)) {
        // In a dialog it only leaves the field, in every browser, and the keyboard stays in there: with
        // what is marked, or else with the dialog itself. One more shuts the dialog.
        const box = target.matches(TYPED) && target.closest("dialog[open]");
        // A search field of the page is emptied as well, and says so as if that were typed. Left to
        // itself a browser empties it or not, and Chromium and Safari tell the page of it by no
        // "input": what the field had narrowed stayed narrowed under an empty field.
        const empties = !box && target.type === "search";
        if (empties) event.preventDefault();
        target.blur();
        if (empties && target.value) { target.value = ""; target.dispatchEvent(new Event("input", {bubbles: true})); }
        if (box) { event.preventDefault(); (box.querySelector("[data-marked]") || box).focus({preventScroll: true}); }
      }
      return;
    }
    if (["Shift", "Control", "Alt", "Meta"].includes(key)) return;
    const again = performance.now() - after < G_MS;
    after = -Infinity;
    if (off()) { shut(); shutAll(); return; }
    const taken = () => { event.preventDefault(); event.stopPropagation(); };
    if (event.altKey || event.metaKey || event.ctrlKey || key === "Tab") { shut(); return; }
    if (opened()?.hasAttribute("data-moves") && !list.on && !target.matches?.("select")) return;  // which has keys of its own
    if (target.matches?.(TYPED)) {
      if (key === "Enter" && target.type === "search") { taken(); target.blur(); last = null; end(-1); }
      return;
    }
    if (key === "g" && !again) { taken(); after = performance.now(); return; }
    const so = key === "g" ? "gg" : key;
    if (list.on) { taken(); list.press(so); return; }
    if (target.matches?.("select") && (key === "Enter" || key === " ")) { taken(); list.open(target); return; }
    if (opened()) {
      if (key === "?" && help.open) { taken(); help.close(); }
      else if (key === "j" || key === "k") { taken(); does[key](); }
      return;
    }
    // The page's own keys come before those that are alike everywhere.
    const its = own(), act = Object.hasOwn(its, so) ? its[so] : Object.hasOwn(does, so) ? does[so] : null;
    if (act && act(event) !== false) taken();
  }, true);
  return tell;
}
