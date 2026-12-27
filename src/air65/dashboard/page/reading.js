// Reads the numbers off the curves where the pointer is: a line down at that place, a dot on each
// curve, and beside it what they were there. On a phone a finger does the same.

import {esc, count, nearest, scales, small, shown} from "./draw.js";

// The curves of the screens, by what their boxes are marked with as data-read. Each has
//   group   what is read together: the small curves of a box all show the same moment
//   lines   {xs, ys, name, colour}, as they are drawn
//   place   where a value is drawn, for the size {w, h} of its box: {x(at), y(value), at(x)}
//   says    what is said of a place along the bottom
const update = at => `Update ${count(at)}`;
function big(lines, xMax, m, says = update, whole = m.whole) {
  const place = size => { const s = scales({...size, lines, xMax, whole}); return {x: s.px, y: s.py, at: s.back, top: s.top, high: s.ph}; };
  return {lines: lines.map(l => ({...l, digits: m.digits})), place, says};
}
function little(run, m, colour, group) {
  const xs = run.series.update || [], ys = run.series[m.key] || [], share = run.share ?? 1;
  const place = ({w, h}) => { const s = small(ys, w, h, share, m.whole); return {x: at => s.px(xs.indexOf(at)), y: s.py, at: x => xs[Math.round(s.back(x))], top: 0, high: h}; };
  return {group, lines: [{xs, ys, colour, name: m.name, digits: m.digits}], place, says: update};
}
export {big, little};

// What the curves say at a place along the bottom: each that has a number there.
export const there = (plot, at) => plot.lines.flatMap(l => {
  const i = nearest(l.xs, l.ys, at);
  return i < 0 ? [] : [{name: l.name, at: l.xs[i], value: l.ys[i], says: shown(l.ys[i], l.digits), colour: l.colour}];
});

// ---- In the browser.

const GAP_PX = 14;  // between the line and what is said beside it

// `plots()` are the curves on the screen now, by name.
export function reading(plots) {
  const marks = document.createElement("div"), says = document.createElement("div");
  marks.className = "read-marks";
  says.className = "details pops";
  marks.hidden = says.hidden = true;
  document.body.append(marks, says);
  let pointer = null;  // where it is, while it reads

  function shut() {
    pointer = null;
    marks.hidden = says.hidden = true;
  }
  function read() {
    const box = pointer && document.elementFromPoint(pointer.x, pointer.y)?.closest("[data-read]"), all = plots(), plot = box && all[box.dataset.read];
    if (!plot) { shut(); return; }
    const own = box.getBoundingClientRect(), wide = box.clientWidth, k = own.width / wide;
    const at = plot.place({w: wide, h: box.clientHeight}).at((pointer.x - own.left) / k), first = at == null ? null : there(plot, at)[0];
    if (!first) { marks.hidden = says.hidden = true; return; }
    let drawn = "", rows = [];
    for (const [name, one] of Object.entries(all)) {
      const its = name === box.dataset.read ? box : one.group && one.group === plot.group && document.querySelector(`[data-read="${CSS.escape(name)}"]`);
      if (!its) continue;
      const r = its.getBoundingClientRect(), place = one.place({w: its.clientWidth, h: its.clientHeight}), x = r.left + k * place.x(first.at), read = there(one, first.at);
      drawn += `<i style="left:${x}px;top:${r.top + k * place.top}px;height:${k * place.high}px"></i>`;
      drawn += read.map(p => `<b style="left:${r.left + k * place.x(p.at)}px;top:${r.top + k * place.y(p.value)}px;background:${p.colour}"></b>`).reverse().join("");
      rows = rows.concat(read);
    }
    marks.innerHTML = drawn;
    says.innerHTML = `<div><strong>${esc(plot.says(first.at))}</strong>${rows.map(p => `<div class="kv"><span><i class="dot" style="background:${p.colour}"></i>${esc(p.name)}</span><b>${p.says}</b></div>`).join("")}</div>`;
    marks.hidden = says.hidden = false;
    const line = own.left + k * plot.place({w: wide, h: box.clientHeight}).x(first.at), room = document.documentElement.clientWidth;
    const right = line + GAP_PX + says.offsetWidth <= room;
    says.style.left = `${Math.max(0, right ? line + GAP_PX : line - GAP_PX - says.offsetWidth)}px`;
    says.style.top = `${Math.max(0, Math.min(pointer.y - says.offsetHeight / 2, innerHeight - says.offsetHeight))}px`;
  }
  const follow = event => {
    if (event.target.closest?.("[data-read]") && (event.pointerType !== "mouse" || !event.buttons)) { pointer = {x: event.clientX, y: event.clientY}; read(); }
    else if (pointer) shut();
  };
  addEventListener("pointermove", follow);
  addEventListener("pointerdown", follow);
  document.documentElement.addEventListener("pointerleave", event => { if (event.pointerType === "mouse") shut(); });
  addEventListener("scroll", shut, {capture: true, passive: true});
  addEventListener("keydown", shut, true);
  addEventListener("resize", shut);
  // After the screen was drawn anew, for the curves have grown.
  return () => { if (pointer) read(); };
}
