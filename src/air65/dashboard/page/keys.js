// The keys that move about the site as in Vim: down and up a list, from part to part, a search, a
// label on all that can be pressed, and the help, which has every key. The mouse does all of it too.
//
// None of them ever flies the drone. While motors run they are all off, here as in Training, so
// that L is only ever "land" and Esc only ever "stop". On the ground, a label is never put on
// what starts, lands or stops a drone, and no label has a letter that means something on Fly.
// Esc is always passed on.

import {heading} from "./heading.js";
import {drawer} from "./help.js";

const LETTERS = "asdfgjkeiowcmnvu";  // of the labels: without H, L and R, which Fly or a list may take
const PRESSED = "a[href],button,select,input,summary,[role=link],[role=slider]";
const FLIES = "[data-order],[data-start],[data-end]";  // no label is put on these
const TYPED = "input:not([type=range]):not([type=checkbox]),select,textarea";
const TO = {t: "training", f: "flights", y: "fly"};  // after a G
const G_MS = 1500;  // for so long a G waits for what comes after it

const MOVES = [["j  k", "Down and up a list, or the page"], ["g g  G", "To the first, and to the last"], ["Ctrl d  Ctrl u", "Half a page down and up"]];
const PARTED = [["g t", "To Training"], ["g f", "To Flights"], ["g y", "To Fly"]];
const LAST = [["f", "A label on everything that can be pressed: type it"], ["?", "This help"], ["Esc", "Shuts what is open"]];

// A label for each of `n` things, all as long as each other, so that none is the start of another.
export function labels(n) {
  let some = [""];
  while (some.length < n) some = some.flatMap(so => [...LETTERS].map(letter => so + letter));
  return n ? some.slice(0, n) : [];
}

// Where one gets to in a list of `n`, from place `at`, or -1 for none yet: it ends at its ends.
export const along = (at, by, n) => at < 0 ? by > 0 ? 0 : n - 1 : Math.max(0, Math.min(n - 1, at + by));

const inSight = node => {
  const r = node.getBoundingClientRect(), x = Math.min(r.left + 12, (r.left + r.right) / 2), y = (r.top + r.bottom) / 2;
  if (!r.width || !r.height || x < 0 || y < 0 || x > innerWidth || y > innerHeight) return null;
  const there = document.elementFromPoint(x, y);
  return there && (node.contains(there) || there.contains(node) && there.matches("label")) ? r : null;
};

// What scrolls: the page, or where that is all in sight, the largest list that has more than it shows.
function scroller() {
  const page = document.scrollingElement;
  if (page.scrollHeight > innerHeight + 4) return page;
  const area = node => node.clientWidth * node.clientHeight;
  const lists = [...document.querySelectorAll(".scroll,.f-under")].filter(node => node.scrollHeight > node.clientHeight + 4 && area(node));
  return lists.sort((a, b) => area(b) - area(a))[0] || page;
}

const help = globalThis.document?.createElement("aside");
// Whether the help is open.
export const helping = () => !!help && !help.hidden;

// Called once by each page's own code, which tells it what is particular there:
//   off()    whether no key may do anything now
//   on()     the part that is open, by its name in parts.js
//   page()   the page whose help it is, by its name in help.js, where that isn't the part's
//   rows()   what J and K go along, or nothing where they scroll
//   find()   brings the field to search in into sight, and gives it, or null where it takes a moment
//   opened() is called after a row was opened with a key
//   more()   the keys that only this page has: [[keys as they are shown, what they do, {key: does}]]
export function moving({off = () => false, on, page = on, rows = () => [], find = () => null, opened = () => {}, more = () => []}) {
  const marks = document.createElement("div");
  marks.className = "marks";
  help.className = "helps";
  help.setAttribute("role", "dialog");
  help.setAttribute("aria-label", "Help for this page");
  marks.hidden = help.hidden = true;
  document.body.append(marks, help);
  let named = null, typed = "", after = -Infinity, last = null;  // `last` is the row that was gone to, by its mark

  const mark = row => row.dataset.run || row.dataset.drive;
  const shut = () => { named = null; typed = ""; marks.hidden = help.hidden = true; marks.replaceChildren(); };

  function label() {
    const seen = [...document.querySelectorAll(PRESSED)].filter(node => !node.disabled && !node.closest(FLIES)).map(node => [node, inSight(node)]).filter(([, r]) => r);
    const names = labels(seen.length);
    named = new Map(seen.map(([node], i) => [names[i], node]));
    marks.replaceChildren(...seen.map(([, r], i) => {
      const b = document.createElement("b");
      b.textContent = names[i];
      b.style.cssText = `left:${Math.max(0, r.left)}px;top:${Math.max(0, r.top)}px`;
      return b;
    }));
    typed = "";
    marks.hidden = !seen.length;
    if (!seen.length) named = null;
  }

  function pressed(node) {
    if (!node.isConnected) return;
    if (node.matches(TYPED) || node.matches("[type=range],[role=slider]")) {
      node.focus();
      try { node.showPicker?.(); } catch { /* it has the keyboard, and opens with Space */ }
    } else node.click();
  }

  // One more letter of a label. One that no label goes on with shuts them.
  function spell(key) {
    typed += key.toLowerCase();
    const node = named.get(typed);
    if (node) { shut(); pressed(node); return; }
    if (![...named.keys()].some(name => name.startsWith(typed))) { shut(); return; }
    for (const b of marks.children) b.hidden = !b.textContent.startsWith(typed);
  }

  function list() {
    const searches = on() === "fly" ? [] : [["/", "Search a list"], ["n  N", "To the next one found, and the one before"], ["Enter", "Open the one that is marked"]];
    help.innerHTML = drawer(page(), more(), [...MOVES, ...searches, ...PARTED, ...LAST]);
    help.hidden = false;
    help.scrollTop = 0;
  }

  function go(by, whole) {
    const all = rows();
    if (!all.length) {
      const box = scroller();
      box.scrollBy({top: whole ? by * box.scrollHeight : by * 90});
      return;
    }
    const now = all.indexOf(document.activeElement), kept = all.findIndex(row => last && mark(row) === last), at = now >= 0 ? now : kept >= 0 ? kept : all.findIndex(row => row.matches(".on"));
    const row = all[whole ? by < 0 ? 0 : all.length - 1 : along(at, by, all.length)];
    last = mark(row);
    row.focus({preventScroll: true});
    row.scrollIntoView({block: "nearest"});
  }

  function enter() {
    const row = rows().find(one => one === document.activeElement);
    if (!row) return false;
    row.click();
    row.blur();  // so that Space is the page's again
    opened();
    return true;
  }

  const seek = () => { const field = find(); field?.focus(); field?.select(); };
  // What each key does. false where there is nothing to do, and the key is the browser's or the page's.
  const does = {
    j: () => go(1), k: () => go(-1), G: () => go(1, true), n: () => go(1), N: () => go(-1),
    Enter: enter, f: label, "?": list, "/": seek,
    g: () => { after = performance.now(); },
  };

  addEventListener("keydown", event => {
    if (event.key === "Escape") {
      shut();
      if (event.target.matches?.(TYPED)) event.target.blur();
      return;
    }
    if (["Shift", "Control", "Alt", "Meta"].includes(event.key)) return;
    if (off()) { shut(); after = -Infinity; return; }
    const taken = () => { event.preventDefault(); event.stopPropagation(); };
    if (event.target.matches?.(TYPED)) {
      if (event.key === "Enter" && event.target.type === "search") { taken(); event.target.blur(); last = null; go(-1, true); }
      return;
    }
    if (event.altKey || event.metaKey) return;
    if (event.ctrlKey) {
      if (event.key !== "d" && event.key !== "u") return;
      taken();
      const box = scroller();
      box.scrollBy({top: (event.key === "d" ? .5 : -.5) * Math.min(innerHeight, box.clientHeight)});
      return;
    }
    if (named) {
      if (LETTERS.includes(event.key.toLowerCase())) { taken(); if (!event.repeat) spell(event.key); return; }
      shut();
    }
    if (!help.hidden) {
      shut();
      if (event.key === "?") { taken(); return; }
    }
    const chord = performance.now() - after < G_MS;
    after = -Infinity;
    if (chord) {
      if (event.key === "g") { taken(); go(-1, true); return; }
      if (TO[event.key]) { taken(); heading.querySelector(`[data-part="${TO[event.key]}"]`)?.click(); return; }
    }
    // The page's own keys come before those that are alike everywhere.
    const own = more().find(([, , keys]) => keys?.[event.key])?.[2], act = own || does;
    if (!Object.hasOwn(act, event.key) || on() === "fly" && ["Enter", "n", "N", "/"].includes(event.key)) return;
    if (act[event.key](event) !== false) taken();
  }, true);
  for (const name of ["pointerdown", "wheel", "resize"]) addEventListener(name, event => { if (event.target === window || !help.contains(event.target) && !event.target.closest?.("[data-help]")) shut(); }, {capture: true, passive: true});
  document.addEventListener("click", event => {
    const asked = event.target.closest?.("[data-help]");
    if (asked) { if (off() || helping()) shut(); else list(); } else if (event.target.closest?.(".helps a")) shut();
  });
}
