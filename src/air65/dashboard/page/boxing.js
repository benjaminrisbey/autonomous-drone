// Draws a box over a map of dots with the pointer, to choose what lies in it. A press that doesn't go
// anywhere is one on the dot that is nearest.

import {spreads} from "./draw.js";

const STARTS_PX = 6, NEAR_PX = 14;

// `where` has the maps in it, `some` finds them. `drawn(name)` is what a map shows, as scatter() in
// draw.js is given it, with its `size`. `chose({x, y}, map)` is told of the two pairs of limits, and
// `pressed(key)` of a dot.
export function boxed(where, some, {drawn, chose, pressed}) {
  let from = null, box = null;
  const at = event => { const r = from.map.getBoundingClientRect(), k = r.width / from.map.offsetWidth; return [(event.clientX - r.left) / k, (event.clientY - r.top) / k]; };
  const drop = () => { box?.remove(); from = box = null; };
  where.addEventListener("pointerdown", event => {
    const map = event.target.closest(some);
    if (!map || event.button || event.target.closest("button")) return;
    from = {map, pointer: event.pointerId};
    from.at = at(event);
    if (event.pointerType === "mouse") event.preventDefault();
  });
  addEventListener("pointermove", event => {
    if (!from || event.pointerId !== from.pointer) return;
    const [x0, y0] = from.at, [x, y] = at(event);
    if (!box && Math.hypot(x - x0, y - y0) < STARTS_PX) return;
    box ||= document.body.appendChild(Object.assign(document.createElement("div"), {className: "drawing-box"}));
    const r = from.map.getBoundingClientRect(), k = r.width / from.map.offsetWidth;
    box.style.cssText = `left:${r.left + k * Math.min(x0, x)}px;top:${r.top + k * Math.min(y0, y)}px;width:${k * Math.abs(x - x0)}px;height:${k * Math.abs(y - y0)}px`;
  });
  addEventListener("pointerup", event => {
    if (!from || event.pointerId !== from.pointer) return;
    const {map, at: [x0, y0]} = from, [x, y] = at(event), told = drawn(map.dataset.fit), places = told.size && spreads({...told, w: told.size.w, h: told.size.h}), was = !!box;
    drop();
    if (!places) return;
    if (was) {
      const [a, c] = places.back(Math.min(x0, x), Math.max(y0, y)), [b, d] = places.back(Math.max(x0, x), Math.min(y0, y));
      chose({x: [a, b], y: [c, d]}, map);
      return;
    }
    const near = told.dots.map(dot => [Math.hypot(places.px(dot.x) - x, places.py(dot.y) - y), dot.key]).sort((a, b) => a[0] - b[0])[0];
    if (near && near[0] < NEAR_PX) pressed(near[1]);
  });
  addEventListener("pointercancel", drop);
  addEventListener("keydown", event => { if (event.key === "Escape") drop(); });
}
