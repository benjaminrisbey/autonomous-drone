// The list of a drop-down as the site draws it: in the colours of the box that it opens from, as wide
// as that and right under it, and so that J and K go along it: in the browser's own they are letters
// to look for. The drop-down itself stays the browser's, with its value and what
// it tells the page. On a phone, and while motors run, so does its list. An option that says with
// data-n how many there are of it has that at its end, and one with data-over stands over those below it.

import {esc} from "./draw.js";

const FINE = matchMedia("(hover:hover) and (pointer:fine)");
const EDGE_PX = 4;  // from the window's edge
const BOX = ".value,.picker";  // what has a drop-down as a part of it, and opens it wherever it is pressed

// The next option after `at` that begins with that letter, round to the first again, or `at`.
export function lettered(names, at, letter) {
  const found = names.map((_, i) => (at + 1 + i) % names.length).find(i => names[i].trim().toLowerCase().startsWith(letter.toLowerCase()));
  return found ?? at;
}

// The drop-down that a press there is for. The box around one, with its name, is a part of it.
export function meant(node) {
  const near = node.closest?.(`select,label,button,input,a,${BOX}`), field = near?.nodeName === "LABEL" ? near.control : near?.matches(BOX) ? near.querySelector("select") : near;
  return field?.nodeName === "SELECT" ? field : null;
}

// The colours of a box as they are seen: [behind, before, of its edge].
function worn(box) {
  const seen = colour => !/^(transparent|rgba\(.*, 0\))$/.test(colour);
  let behind = box;
  while (behind.parentElement && !seen(getComputedStyle(behind).backgroundColor)) behind = behind.parentElement;
  const {color, borderTopWidth: edge, borderTopColor} = getComputedStyle(box), back = getComputedStyle(behind).backgroundColor;
  return [back, color, parseFloat(edge) ? borderTopColor : back];
}

// Puts what has opened right under the box at `r`, or above it where it has no room below and more above,
// and never past the window's edge, or past `foot`, where what it lies in ends. `k` is how much larger
// than its own pixels it is seen.
export function beside(open, r, k = 1, right = false, foot = innerHeight) {
  open.style.maxHeight = "";
  const under = foot - r.bottom, up = under < open.offsetHeight * k + EDGE_PX && r.top > under, wide = open.offsetWidth * k;
  open.style.maxHeight = `${((up ? r.top : under) - EDGE_PX) / k}px`;
  open.style.left = `${Math.max(0, Math.min(right ? r.right - wide : r.left, innerWidth - wide - EDGE_PX)) / k}px`;
  open.style.top = `${(up ? r.top - open.offsetHeight * k : r.bottom) / k}px`;
}

// `off()` says when no list of the site's own may open.
export function choices(off) {
  const box = document.createElement("div");
  box.className = "choices";
  box.setAttribute("role", "listbox");
  box.hidden = true;
  document.body.append(box);
  const items = () => box.querySelectorAll("[data-i]");
  let field = null, on = -1;  // the drop-down whose list is open, and the option that is marked

  function mark(i) {
    const all = items();
    all[on]?.classList.remove("at");
    on = Math.max(0, Math.min(all.length - 1, i));
    all[on]?.classList.add("at");
    // The first option brings the name of its group with it.
    (on ? all[on] : box.firstChild)?.scrollIntoView({block: "nearest"});
  }
  function shut() {
    const was = field;
    field = null;
    box.hidden = true;
    was?.blur();  // so that the keys are the page's again
  }
  function choose(i) {
    const select = field, other = select.selectedIndex !== i;
    if (other) select.selectedIndex = i;
    if (other) for (const type of ["input", "change"]) select.dispatchEvent(new Event(type, {bubbles: true}));
    shut();
  }
  function open(select) {
    field = select;
    field.focus({preventScroll: true});
    // Under the whole box, where the drop-down is a part of one. In a dialog it is a part of that, for
    // nothing beside an open dialog can be pressed; there it is as much larger already as that is.
    const around = field.closest(BOX) || field, within = field.closest("dialog"), r = around.getBoundingClientRect(), larger = r.width / around.offsetWidth || 1, k = within ? larger : 1;
    (within || document.body).append(box);
    const [back, fore, edge] = worn(around), own = getComputedStyle(field);
    box.style.cssText = `--back:${back};--fore:${fore};--edge-of:${edge};font-size:${parseFloat(own.fontSize) * larger / k}px;font-weight:${own.fontWeight};min-width:${r.width / k}px`;
    const group = option => option.parentNode.nodeName === "OPTGROUP" && !option.previousElementSibling ? `<div class="group" role="presentation">${esc(option.parentNode.label)}</div>` : "";
    box.innerHTML = [...field.options].map((option, i) => `${group(option)}<div role="option" data-i="${i}" aria-selected="${option.selected}" class="${[option.dataset.n === "0" && "none", "over" in option.dataset && "over"].filter(Boolean).join(" ")}">${esc(option.label)}${option.dataset.n ? `<b>${option.dataset.n}</b>` : ""}</div>`).join("");
    box.hidden = false;
    beside(box, r, k, false, within?.getBoundingClientRect().bottom);
    mark(field.selectedIndex);
  }

  const at = event => event.target.closest?.(".choices [data-i]");
  const ours = select => !!select && !select.disabled && FINE.matches && !off();
  addEventListener("mousedown", event => {
    if (box.contains(event.target)) { event.preventDefault(); return; }  // the keyboard stays where it is
    const select = meant(event.target), same = select && select === field;
    if (field) shut();
    if (event.button || !ours(select)) return;
    event.preventDefault();
    if (!same) open(select);
  }, true);
  box.addEventListener("pointermove", event => { if (at(event)) mark(+at(event).dataset.i); });
  // Before the page hears of it, to which that is a press beside what is open.
  addEventListener("click", event => {
    // A press on the box beside the drop-down: the browser would only pass it on, and then open
    // its own list or, on a phone, none. Where the list is to be the browser's, it is asked for.
    const select = event.target.nodeName !== "SELECT" && meant(event.target);
    if (ours(select)) event.preventDefault();
    else if (select && !select.disabled && select.showPicker) { event.preventDefault(); select.focus(); select.showPicker(); }
    if (!box.contains(event.target)) return;
    event.stopPropagation();
    if (field && at(event)) choose(+at(event).dataset.i);
  }, true);
  addEventListener("focusout", event => { if (event.target === field) shut(); });
  addEventListener("resize", () => { if (field) shut(); });
  addEventListener("scroll", event => { if (field && event.target !== box) shut(); }, {capture: true, passive: true});

  return {
    open, shut,
    get on() { return !!field?.isConnected; },
    // What a key does in the open list. G twice is "gg".
    press(key) {
      const ways = {j: on + 1, ArrowDown: on + 1, k: on - 1, ArrowUp: on - 1, gg: 0, Home: 0, G: Infinity, End: Infinity};
      if (Object.hasOwn(ways, key)) mark(ways[key]);
      else if (key === "Enter" || key === " ") choose(on);
      else if (key.length === 1) mark(lettered([...field.options].map(option => option.label), on, key));
    },
  };
}
