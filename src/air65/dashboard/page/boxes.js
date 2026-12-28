// Lets whoever looks at the site make its parts larger or smaller, by dragging the line between two of
// them. Between two columns, one gets the width that the other gives. Between two parts of a column,
// the line sets how high one of them is: the one over it or, where that takes whatever room is left,
// the one under it. What a part has no room for then scrolls in it. Where two lines meet, both are
// dragged.
//
// What can be pressed is never taken hold of: so no press on a button, Land and Stop above all, is
// ever taken for a drag. The column that holds those two on Fly has no line across it, so that they
// stay where they are.
//
// The screens are drawn anew all the time, so nothing is written on a part itself. The sizes are
// rules in a style sheet of their own, and the browser keeps them. Each width of window that
// has a layout of its own has its own sizes. Under 1100 across the page scrolls as a whole, and its
// parts are as large as what they hold.

import {toast} from "./dialogs.js";

const ACROSS = ".page,.low", DOWN = ".mid,.rail";  // what holds columns, and what holds parts
const FIXED = ".far,.clock";  // parts whose height stays
const PLAIN = ["p", "page", "mid", "rail"];  // classes that tell no part from another
// How small a part can be made, in the page's own pixels, where that is not LEAST.
const LEAST = {wide: 180, high: 80};
const LEASTS = {"side": 240, "list": 240, "mid": 380, "rail": 230};
const MOST_HIGH = 4000;
const GAP = 8;  // between two parts, in the same pixels, in which the line runs
const NEAR = {before: GAP + 1, after: 1};  // of where the second one begins, it is taken hold of
const PRESSED = "button,a,select,input,summary,label,.acts-of";
const STARTS = 3;  // the window's pixels that a drag has to go before it is one
const KEPT = "sizes";  // not "part sizes", which are of the pages as they were before
const WINDOWS = ["(min-width:1700px)", "(min-width:1301px) and (max-width:1699px)", "(min-width:1100px) and (max-width:1300px)"];

// `shares` once `by` went from the one at `b` to the one at `a`, or back where it is less than
// nothing. Neither gets smaller than its least, unless it was already.
export function moved(shares, a, b, by, [leastA, leastB]) {
  const down = Math.min(0, leastA - shares[a]), up = Math.max(0, shares[b] - leastB), goes = Math.max(down, Math.min(up, by));
  return shares.map((share, i) => i === a ? share + goes : i === b ? share - goes : share);
}

const px = size => `${Math.round(size)}px`;
// The rule for one size: `where` leads to what holds columns, or to a part that has a height.
const rules = (where, {columns, high}) => columns ? `${where}{grid-template-columns:${columns.map(c => `minmax(0,${Math.round(c)}fr)`).join(" ")}}`
  : `${where}{flex:none;height:${px(high)};min-height:0;max-height:none;overflow:hidden auto}${where}>*{max-height:none}`;

// The style sheet for all sizes: `kept` has those of each kind of window, by where they are.
export const sheet = kept => Object.entries(kept).map(([window, sizes]) => `@media ${window}{${Object.entries(sizes).map(([where, size]) => rules(where, size)).join("")}}`).join("\n");

// The same without those of one screen, which all begin alike.
export const without = (sizes, screen) => Object.fromEntries(Object.entries(sizes).filter(([where]) => where !== screen && !where.startsWith(`${screen} `)));

// ---- In the browser.

const name = part => part.id ? `#${part.id}` : [...part.classList].filter(c => !PLAIN.includes(c)).map(c => `.${c}`)[0];
const seen = holder => [...holder.children].filter(part => part.offsetWidth && part.offsetHeight);
const least = part => Object.entries(LEASTS).find(([c]) => part.classList.contains(c))?.[1] ?? LEAST.wide;
// How many of the window's pixels one of the page's is: the page is drawn larger in a large window.
const scale = part => part.getBoundingClientRect().width / part.offsetWidth;

// The screen that a part is on, and where its size is kept.
function screenOf(part) {
  const page = part.closest(".page"), own = name(page);
  return `#${page.closest(".scr").id}${own ? ` ${own}` : ""}`;
}
const whereIs = part => part.matches(".page") ? screenOf(part) === `#${part.closest(".scr").id}` ? `${screenOf(part)} .page` : screenOf(part) : `${screenOf(part)} ${name(part)}`;

// The two neighbours among these that have a line at that place between them, and where it is.
function between(parts, at, start, k) {
  const all = parts.map(part => ({part, from: part.getBoundingClientRect()[start]})).sort((a, b) => a.from - b.from);
  const i = all.findIndex(({from}, i) => i && at >= from - NEAR.before * k && at <= from + NEAR.after * k);
  return i < 0 ? null : {i, line: all[i].from - GAP / 2 * k, all: all.map(({part}) => part)};
}
const holds = (holder, target, x, y) => {
  const r = holder.getBoundingClientRect();
  return holder.contains(target) && x >= r.left && x <= r.right && y >= r.top && y <= r.bottom;
};

function columnAt(target, x, y) {
  for (const holder of document.querySelectorAll(ACROSS)) {
    if (!holds(holder, target, x, y)) continue;
    const found = between(seen(holder), x, "left", scale(holder));
    if (!found) continue;
    const {i, line, all} = found;
    return {side: "wide", holder, line, k: scale(holder), where: whereIs(holder), at: i - 1, leasts: [least(all[i - 1]), least(all[i])]};
  }
  return null;
}

const takesRoom = part => parseFloat(getComputedStyle(part).flexGrow) > 0;
function partAt(target, x, y) {
  for (const holder of document.querySelectorAll(DOWN)) {
    if (!holds(holder, target, x, y)) continue;
    const found = between(seen(holder), y, "top", scale(holder));
    if (!found) continue;
    const {i, line, all} = found, over = all.slice(0, i).findLast(part => !part.matches(FIXED)), under = all.slice(i).find(part => !part.matches(FIXED));
    if (!over) return null;
    const turned = takesRoom(over), part = turned ? under : over, other = turned ? over : under;
    if (!part || !name(part)) return null;
    // Where the other one takes what room is left, it gives no more than it can.
    const gives = other && takesRoom(other) ? Math.max(0, other.offsetHeight - (parseFloat(getComputedStyle(other).minHeight) || LEAST.high)) : MOST_HIGH;
    return {side: "high", holder, line, k: scale(holder), where: whereIs(part), part, turned, gives};
  }
  return null;
}

// What is dragged at this place: the line beside it, the one over or under it, both, or none.
function grabAt(target, x, y) {
  if (!target.closest || target.closest(PRESSED) || !WINDOWS.some(window => matchMedia(window).matches)) return null;
  const lines = [columnAt(target, x, y), partAt(target, x, y)].filter(Boolean);
  return lines.length ? lines : null;
}

// Where the mark of what is dragged lies on the window, as [left, top, width, height].
const WIDE = 9;
function mark(lines) {
  if (lines.length > 1) return [lines[0].line - WIDE, lines[1].line - WIDE, 2 * WIDE, 2 * WIDE];
  const [{side, holder, line}] = lines, r = holder.getBoundingClientRect();
  return side === "wide" ? [line - WIDE / 2, r.top, WIDE, r.height] : [r.left, line - WIDE / 2, r.width, WIDE];
}

// How large all is as a drag begins, from which it is then moved.
const measure = ({side, holder, part}) => side === "wide" ? getComputedStyle(holder).gridTemplateColumns.split(" ").map(parseFloat) : part.offsetHeight;
function sized(line, from, by) {
  if (line.side === "wide") return {columns: moved(from, line.at, line.at + 1, by, line.leasts)};
  return {high: Math.max(Math.min(LEAST.high, from), Math.min(MOST_HIGH, from + Math.min(line.gives, line.turned ? -by : by)))};
}

function load() {
  try {
    const kept = JSON.parse(localStorage.getItem(KEPT));
    return kept && typeof kept === "object" ? kept : {};
  } catch { return {}; }
}

// Called once by each page's own code. `changed` is called after parts have other sizes, for a page
// that has to draw what is in them anew.
export function resizable(changed = () => {}) {
  const style = document.head.appendChild(document.createElement("style")), grip = document.body.appendChild(document.createElement("div"));
  let kept = load(), found = null, drag = null, due = 0;
  grip.className = "grip";
  grip.hidden = true;

  const windowNow = () => WINDOWS.find(window => matchMedia(window).matches);
  const apply = () => { due = 0; style.textContent = sheet(kept); changed(); };
  const save = () => { try { localStorage.setItem(KEPT, JSON.stringify(kept)); } catch { /* they last until the page is shut */ } };
  const set = (where, size) => { const window = windowNow(), {[where]: _, ...others} = kept[window] || {}; kept = {...kept, [window]: size ? {...others, [where]: size} : others}; };
  const putBack = screen => { kept = {...kept, [windowNow()]: without(kept[windowNow()] || {}, screen)}; apply(); save(); };
  const show = lines => {
    found = lines;
    grip.hidden = !lines;
    if (!lines) return;
    const [x, y, wide, high] = mark(lines);
    grip.className = `grip ${lines.length > 1 ? "both" : lines[0].side}`;
    grip.style.cssText = `left:${x}px;top:${y}px;width:${wide}px;height:${high}px`;
  };
  // The mark is out of the way while the page is asked what is under the pointer.
  const seek = event => { grip.hidden = true; show(grabAt(event.target, event.clientX, event.clientY)); };

  document.addEventListener("pointermove", event => {
    if (!drag) {
      if (event.target === grip) return;
      if (event.buttons || event.pointerType === "touch") show(null); else seek(event);
      return;
    }
    if (event.pointerId !== drag.pointer) return;
    const by = {wide: event.clientX - drag.x, high: event.clientY - drag.y};
    if (!drag.goes && Math.max(...drag.held.map(({line}) => Math.abs(by[line.side]))) < STARTS) return;
    drag.goes = true;
    for (const {line, from} of drag.held) set(line.where, sized(line, from, by[line.side] / line.k));
    const goes = side => drag.held.some(({line}) => line.side === side) ? by[side] : 0;
    grip.style.transform = `translate(${goes("wide")}px,${goes("high")}px)`;
    due ||= requestAnimationFrame(apply);
  });
  const begin = event => {
    if (event.button || drag) return;
    if (event.target !== grip) seek(event);
    if (!found) return;
    event.preventDefault();
    drag = {held: found.map(line => ({line, from: measure(line)})), pointer: event.pointerId, x: event.clientX, y: event.clientY, goes: false};
    grip.setPointerCapture(event.pointerId);
    grip.classList.add("dragged");
  };
  const end = event => {
    if (!drag || event.pointerId !== drag.pointer) return;
    const {goes, held: [{line}]} = drag, screen = screenOf(line.holder);
    drag = null;
    grip.classList.remove("dragged");
    if (!goes) return;
    show(null);  // the line may have stopped before the pointer did
    save();
    toast("Double-click a line to put it back", "ok", ["Put all back", () => putBack(screen)]);
  };
  document.addEventListener("pointerdown", begin);
  for (const name of ["pointerup", "pointercancel"]) document.addEventListener(name, end);
  // A finger on a line drags it, and does not scroll the page.
  document.addEventListener("touchstart", event => {
    const [finger] = event.touches;
    if (event.target === grip || grabAt(event.target, finger.clientX, finger.clientY)) event.preventDefault();
  }, {passive: false});
  document.addEventListener("scroll", () => { if (!drag) show(null); }, {capture: true, passive: true});
  document.documentElement.addEventListener("pointerleave", () => { if (!drag) show(null); });

  grip.addEventListener("dblclick", () => {
    if (!found) return;
    for (const {where} of found) set(where, null);
    show(null);
    apply();
    save();
  });
  apply();
}
