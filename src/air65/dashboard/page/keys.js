// The keys that move about the site as in Vim: down and up a list, with a number before the key for
// how often, from part to part, a search, a label on all that can be pressed, a pointer (pointer.js),
// commands (commands.js), and a list of every key. The mouse does all it did before.
//
// None of them ever flies the drone. While motors run they are all off, here as in Training, so
// that L is only ever "land" and Esc only ever "stop", and what is open shuts when motors start.
// On the ground, neither a label nor the pointer presses what starts, lands or stops a drone, and
// no label has a letter that means something on Fly. Fly has no pointer and no numbers: there L,
// Space, 1 and 2 have a meaning of their own. Esc is always passed on.

import {commands} from "./commands.js";
import {heading} from "./heading.js";
import {PARTS} from "./parts.js";
import {pointer, WAYS} from "./pointer.js";

const LETTERS = "asdfgjkeiowcmnvu";  // of the labels: without H, L and R, which Fly or a list may take
const PRESSED = "a[href],button,select,input,summary,[role=link],[role=slider]";
const FLIES = "[data-order],[data-start],[data-end]";  // no label is put on these
const TYPED = "input:not([type=range]):not([type=checkbox]),select,textarea";
const TO = {t: "training", f: "flights", y: "fly"};  // after a G
const G_MS = 1500;  // for so long a G, or a number, waits for what comes after it
const OWN_MS = 400;  // and a digit that does something by itself, before it does that
const LONGEST = 4;  // digits of a number
const GUARD_MS = 100;  // how often what is open is looked at, whether it may stay so
const COUNTED = ["j", "k", "n", "N", "G", "g"];  // that take a number before them. So do some of a page's own

const MOVES = [["j  k", "Down and up a list, or the page"], ["g g  G", "To the first, and to the last"], ["Ctrl d  Ctrl u", "Half a page down and up"]];
const TIMES = [["5 j  5 G", "Five down, and to the fifth"]];
const PARTED = [["g t  g f  g y", "To Training, Flights, Fly"]];
const LABEL = [["f", "A label on all that can be pressed"]];
const POINT = [["m", "A pointer: h j k l, Enter presses, v drags"]];
const LAST = [[":", "A command, such as :fly. Tab fills it in"], ["?", "This list"], ["Esc", "Shuts what is open"]];

// A label for each of `n` things, all as long as each other, so that none is the start of another.
export function labels(n) {
  let some = [""];
  while (some.length < n) some = some.flatMap(so => [...LETTERS].map(letter => so + letter));
  return n ? some.slice(0, n) : [];
}

// Where one gets to in a list of `n`, from place `at`, or -1 for none yet: it ends at its ends.
export const along = (at, by, n) => Math.max(0, Math.min(n - 1, at < 0 ? by > 0 ? by - 1 : n + by : at + by));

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

// Called once by each page's own code, which tells it what is particular there:
//   off()    whether no key may do anything now
//   on()     the part that is open, by its name in parts.js
//   rows()   what J and K go along, or nothing where they scroll
//   find()   brings the field to search in into sight, and gives it, or null where it takes a moment
//   opened() is called after a row was opened with a key
//   more()   the keys that only this page has: [[keys as they are shown, what they do, {key: does}, whether
//            they take a number]]. What a key does is given the event and that number
//   named()  the commands that only this page has: {name: does}
export function moving({off = () => false, on, rows = () => [], find = () => null, opened = () => {}, more = () => [], named: own = () => ({})}) {
  const marks = document.createElement("div"), help = document.createElement("div"), number = document.createElement("div");
  marks.className = "marks";
  help.className = "all-keys";
  help.setAttribute("role", "dialog");
  help.setAttribute("aria-label", "Keys");
  number.className = "number";
  marks.hidden = help.hidden = number.hidden = true;
  document.body.append(marks, help, number);
  let named = null, typed = "", after = -Infinity, last = null;  // `last` is the row that was gone to, by its mark
  let count = "", waits = 0;  // the number typed so far, and what ends the wait for its key

  const mark = row => row.dataset.run || row.dataset.drive;
  const parts = Object.fromEntries(PARTS.map(([id]) => [id, () => heading.querySelector(`[data-part="${id}"]`)?.click()]));
  const line = commands({named: () => ({...parts, ...own(), help: list}), row: n => to(n)});
  const arrow = pointer({never: FLIES, past: down => scroller().scrollBy({top: down})});
  const shut = () => { named = null; typed = ""; marks.hidden = help.hidden = true; marks.replaceChildren(); line.shut(); };
  const forget = () => { clearTimeout(waits); count = ""; number.hidden = true; };
  const leave = () => { shut(); forget(); arrow.shut(); after = -Infinity; };
  // Whether a key may do anything now. What may not be open any more shuts, without waiting for a key.
  function may() {
    if (off()) { leave(); return false; }
    if (on() === "fly") { forget(); arrow.shut(); }
    return true;
  }
  setInterval(may, GUARD_MS);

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
    const one = ([keys, says]) => `<div><kbd>${keys}</kbd><span>${says}</span></div>`;
    const some = (name, lines) => lines.length ? `<section><h2>${name}</h2>${lines.map(one).join("")}</section>` : "";
    const searches = [["/", "Search a list"], ["n  N", "The next one found, the one before"], ["Enter", "Open the one that is marked"]];
    const all = on() === "fly" ? [MOVES, PARTED, LABEL, LAST] : [MOVES, TIMES, searches, PARTED, LABEL, POINT, LAST];
    help.innerHTML = some("Moving about", all.flat()) + some(`On ${PARTS.find(([id]) => id === on())[1]}`, more());
    help.hidden = false;
  }

  function reach(row) {
    last = mark(row);
    row.focus({preventScroll: true});
    row.scrollIntoView({block: "nearest"});
  }

  function go(by, whole) {
    const all = rows();
    if (!all.length) {
      const box = scroller();
      box.scrollBy({top: whole ? by * box.scrollHeight : by * 90});
      return;
    }
    const now = all.indexOf(document.activeElement), kept = all.findIndex(row => last && mark(row) === last), at = now >= 0 ? now : kept >= 0 ? kept : all.findIndex(row => row.matches(".on"));
    reach(all[whole ? by < 0 ? 0 : all.length - 1 : along(at, by, all.length)]);
  }

  // To the row of that number, counted from 1.
  function to(n) {
    const all = rows();
    if (all.length) reach(all[along(-1, Math.max(1, n), all.length)]);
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
  // What each key does, with a number before it or 0 for none. false where there is nothing to do,
  // and the key is the browser's or the page's.
  let first = 0;  // the number before a G, for the one that comes after it
  const down = way => (_, n) => go(way * (n || 1));
  const does = {
    j: down(1), k: down(-1), n: down(1), N: down(-1), G: (_, n) => n ? to(n) : go(1, true),
    Enter: enter, f: label, "?": list, "/": seek, ":": line.open, m: arrow.show,
    g: (_, n) => { after = performance.now(); first = n; },
  };
  // And while the pointer is there.
  const points = {
    ...Object.fromEntries(Object.keys(WAYS).map(key => [key, (event, n) => arrow.go(key, n || 1, event.repeat)])),
    Enter: event => { const field = event.repeat ? null : arrow.press()?.closest(TYPED); if (field) pressed(field); },
    v: event => { if (!event.repeat) arrow.hold(); },
    m: arrow.shut,
  };
  // What `key` does now, and whether it takes a number. The page's own keys come before those that
  // are alike everywhere.
  function meaning(key) {
    if (arrow.open && Object.hasOwn(points, key)) return [points[key], key in WAYS];
    const its = more().find(([, , keys]) => keys && Object.hasOwn(keys, key));
    if (its) return [its[2][key], !!its[3]];
    if (!Object.hasOwn(does, key) || on() === "fly" && ["Enter", "n", "N", "/", "m"].includes(key)) return [];
    return [does[key], COUNTED.includes(key)];
  }

  // A digit is part of a number, if a key that takes one follows. If none does, it is what it is by itself.
  function digit(event) {
    clearTimeout(waits);
    count = (count + event.key).slice(0, LONGEST);
    number.textContent = count;
    number.hidden = false;
    waits = setTimeout(alone, count.length === 1 && meaning(count)[0] ? OWN_MS : G_MS);
  }
  function alone() {
    const [act] = count.length === 1 && may() ? meaning(count) : [];
    forget();
    act?.();
  }

  addEventListener("keydown", event => {
    if (event.key === "Escape") {
      leave();
      if (event.target.matches?.(TYPED)) event.target.blur();
      return;
    }
    if (["Shift", "Control", "Alt", "Meta"].includes(event.key)) return;
    if (!may()) return;
    const taken = () => { event.preventDefault(); event.stopPropagation(); };
    if (line.has(event.target)) {
      if (!event.isComposing && line.press(event.key, event.shiftKey)) taken();
      return;
    }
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
      if (event.key === "g") { taken(); if (first) to(first); else go(-1, true); return; }
      if (TO[event.key]) { taken(); parts[TO[event.key]](); return; }
    }
    if (/^[0-9]$/.test(event.key) && (count || event.key !== "0") && on() !== "fly") {
      taken();
      if (!event.repeat) digit(event);
      return;
    }
    const [, counts] = meaning(event.key), n = counts ? +count : 0;
    if (counts) forget(); else if (count) alone();
    const [act] = meaning(event.key);
    if (act && act(event, n) !== false) taken();
  }, true);
  for (const name of ["pointerdown", "wheel", "resize"]) {
    addEventListener(name, event => {
      if (!event.isTrusted || event.target !== window && (help.contains(event.target) || line.has(event.target))) return;
      shut();
      arrow.shut();
    }, {capture: true, passive: true});
  }
}
