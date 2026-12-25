// Lets whoever looks at the site make its boxes larger or smaller, by dragging a corner of a box or
// the gap between two of them. Between two that stand side by side, one gets the width that the
// other gives. Under a box, the gap sets how high that box is, and what it then has no room for
// scrolls in it. On Flights, which always fills the window, height too goes from one to the other.
// A corner is where two gaps meet, and drags both.
//
// What can be pressed is never taken hold of: so no press on a button, Land and Stop above all, is
// ever taken for a drag. The boxes that hold those two on Fly keep their height, so that they stay
// where they are.
//
// The screens are drawn anew all the time, so nothing is written on a box itself. The sizes are
// rules in a style sheet of their own, and the browser keeps them. Each width of window that
// has a layout of its own has its own sizes. Under 900 across the boxes stand in one column, and
// are as large as what they hold.

const HOLDERS = ".main,.col,.f-deck,.f-one,.f-mid,.f-right,.f-past,.f-both,.deck,.steer,.beside,.before,.easy,.replay,.upper,.lower,.lefts,.rights";
const FULL = ".replay,.lefts,.rights";  // the columns that are as high as the window, whatever they hold
const FIXED = ".f-deck .ban,.f-keys,.f-stage,.halt,.looks-at,.tabs,.scr>.replay .ban,.play";  // boxes whose height stays
// How small a box can be made, in the page's own pixels, where that is not LEAST.
const LEAST = {wide: 200, high: 80};
const LEASTS = {"f-one": {wide: 300}, steer: {wide: 300}, beside: {wide: 240}, "looks-at": {wide: 360}, connect: {wide: 320}, practise: {wide: 480}, "gets-better": {wide: 420, high: 260}, scores: {wide: 560}, sure: {wide: 300, high: 260}, lefts: {wide: 300}, rights: {wide: 310}, eye: {wide: 640}, laps: {wide: 240}, gets: {wide: 420}, upper: {high: 440}, lower: {high: 200}, tilt: {high: 200}, power: {high: 160}};
const MOST_HIGH = 4000;
const GAP = 20;  // no gap is wider, in the same pixels: further off, nothing is taken hold of
const CORNER = 14;  // so far from a corner, in the same pixels and either way, it is taken hold of
const PRESSED = "button,a,select,input,summary,label,.f-keys,.halt";
const STARTS = 3;  // the window's pixels that a drag has to go before it is one
const SAYS_MS = 7000;
const KEPT = "box sizes";
const WINDOWS = ["(min-width:1600px)", "(min-width:1200px) and (max-width:1599px)", "(min-width:900px) and (max-width:1199px)"];
const FLIGHTS = "(min-width:1000px)";  // it has one layout, which is made as large as the window

// `shares` once `by` went from the one at `b` to the one at `a`, or back where it is less than
// nothing. Neither gets smaller than its least, unless it was already.
export function moved(shares, a, b, by, [leastA, leastB]) {
  const down = Math.min(0, leastA - shares[a]), up = Math.max(0, shares[b] - leastB), goes = Math.max(down, Math.min(up, by));
  return {...shares, [a]: shares[a] + goes, [b]: shares[b] - goes};
}

const px = size => `${Math.round(size)}px`;
// The rules for one size. `where` leads to a box that has a height, or to what holds those that
// share a width or a height: as the columns of a grid, or each by its place among the children.
function rules(where, {columns, shares, high, stacked}) {
  if (columns) return `${where}{grid-template-columns:${columns.map(c => `minmax(0,${Math.round(c)}fr)`).join(" ")}}`;
  if (shares) return Object.entries(shares).map(([i, s]) => `${where}>:nth-child(${i}){flex:${Math.round(s)} 1 ${px(s)};min-width:0;max-width:none;min-height:0}`).join("") + `${where} .p{overflow:auto}`;
  return `${where}{${stacked ? "flex:none" : "align-self:flex-start"};height:${px(high)};min-height:0;max-height:none;overflow:auto}`
    + `${where}>*{flex:none}${where}>.scroll:not(.legend){flex:1 1 0px;min-height:64px;max-height:none;overflow:hidden auto}${where}>.fit{flex:1 1 0px;height:auto;min-height:120px}${where}>svg{flex:1 1 auto;min-height:0}${where} .heads{top:0}`;
}

// The style sheet for all sizes: `kept` has those of each kind of window, by where they are.
export const sheet = kept => Object.entries(kept).map(([window, sizes]) => `@media ${window}{${Object.entries(sizes).map(([where, size]) => rules(where, size)).join("")}}`).join("\n");

// The same without those of one screen, which is known by its id.
export const without = (sizes, id) => Object.fromEntries(Object.entries(sizes).filter(([where]) => where.match(/^#[\w-]+/)[0] !== id));

// ---- In the browser.

const name = box => [...box.classList].find(c => c !== "p" && c !== "col");
const screenOf = box => "#" + box.closest("[id]").id;
const windowOf = id => (id === "#replay" ? [FLIGHTS] : WINDOWS).find(window => matchMedia(window).matches);
const seen = holder => [...holder.children].filter(box => box.offsetWidth && box.offsetHeight);
const least = (box, side) => LEASTS[name(box)]?.[side] ?? LEAST[side];
// How many of the window's pixels one of the page's is: the page is drawn larger in a large window.
const scale = box => box.getBoundingClientRect().width / parseFloat(getComputedStyle(box).width);
const place = box => [...box.parentElement.children].indexOf(box) + 1;

// Where the sizes of what this holds are kept. The list of runs has other neighbours while one of
// them is open.
function whereIs(holder) {
  const id = screenOf(holder);
  return holder.id ? id + (holder.matches(".open") ? ".open" : "") : `${id} .${name(holder)}`;
}

// The two of these boxes that have this place between them, along one side and the other: "left"
// and "right", or "top" and "bottom".
function around(boxes, at, across, [start, end], [from, to]) {
  const all = boxes.map(box => ({box, r: box.getBoundingClientRect()}));
  const a = all.filter(({r}) => r[end] <= at + 1).sort((x, y) => y.r[end] - x.r[end])[0];
  const b = all.filter(({r}) => r[start] >= at - 1).sort((x, y) => x.r[start] - y.r[start])[0];
  if (!a || !b || across < Math.min(a.r[from], b.r[from]) || across > Math.max(a.r[to], b.r[to])) return null;
  return {a, b, from: Math.min(a.r[from], b.r[from]), to: Math.max(a.r[to], b.r[to]), start: a.r[end], end: b.r[start]};
}

// The box whose lower edge is right above this place. Where a whole column is, its last box is.
function over(holder, x, y) {
  const box = seen(holder).filter(box => { const r = box.getBoundingClientRect(); return r.bottom <= y + 1 && r.left <= x && r.right >= x; })
    .sort((a, b) => b.getBoundingClientRect().bottom - a.getBoundingClientRect().bottom)[0];
  return box?.matches(HOLDERS) ? over(box, x, y) : box;
}

// What can be dragged at this place: null, or which size, and where the gap is.
function edgeAt(holder, x, y) {
  if (!holder?.matches?.(HOLDERS)) return null;
  const id = screenOf(holder), window = windowOf(id);
  if (!window) return null;
  const k = scale(holder), style = getComputedStyle(holder), grid = style.display === "grid", full = holder.matches(FULL);
  const near = found => found && found.end - found.start <= GAP * k ? found : null;
  const base = {id, window, k, holder};
  if (grid || style.flexDirection === "row") {
    const gap = near(around(seen(holder), x, y, ["left", "right"], ["top", "bottom"]));
    if (gap) return {...base, ...gap, side: "wide", grid, where: whereIs(holder)};
  } else if (full) {
    const gap = near(around(seen(holder), y, x, ["top", "bottom"], ["left", "right"]));
    return gap && ![gap.a, gap.b].some(({box}) => box.matches(FIXED)) ? {...base, ...gap, side: "high", where: whereIs(holder)} : null;
  }
  const box = !full && over(holder, x, y);
  if (!box || !name(box) || box.matches(FIXED)) return null;
  const r = box.getBoundingClientRect(), down = getComputedStyle(box.parentElement);
  if (y - r.bottom > GAP * k) return null;
  return {...base, side: "high", box, where: `${id} .${name(box)}`, stacked: down.display === "flex" && down.flexDirection === "column", from: r.left, to: r.right, start: r.bottom, end: r.bottom + 12 * k};
}

// The corner of a box that this place is at, with what is dragged there: the gap beside it, the one
// over or under it, or both. null away from the corners, and where neither gap can be dragged.
function cornerAt(target, x, y) {
  if (!target.closest || target.closest(PRESSED)) return null;
  const holders = [...document.querySelectorAll(HOLDERS)];
  for (const box of holders.flatMap(seen)) {
    if (box.matches(HOLDERS) || !box.contains(target) && !target.matches(HOLDERS)) continue;
    const r = box.getBoundingClientRect(), k = scale(box), near = CORNER * k;
    const [cx, right] = Math.abs(x - r.right) <= near ? [r.right, 1] : [r.left, -1], [cy, down] = Math.abs(y - r.bottom) <= near ? [r.bottom, 1] : [r.top, -1];
    if (Math.abs(x - cx) > near || Math.abs(y - cy) > near) continue;
    // A little beyond each of its two sides, and not quite at the corner itself.
    const beside = [cx + 6 * k * right, cy - near * down], beyond = [cx - near * right, cy + 6 * k * down];
    const edges = [[beside, "wide"], [beyond, "high"]].map(([at, side]) => { const edge = edgeAt(document.elementFromPoint(...at), ...at); return edge?.side === side ? edge : null; }).filter(Boolean);
    if (edges.length) return {edges, corner: {cx, cy, right, down, size: near}};
  }
  return null;
}

function grabAt(target, x, y) {
  const corner = cornerAt(target, x, y), edge = corner ? null : edgeAt(target, x, y);
  return corner || edge && {edges: [edge]};
}

// Where the mark of what is dragged lies on the window, as [left, top, width, height], and its look.
function mark({edges: [edge], corner}) {
  if (corner) return [`corner ${corner.down > 0 ? "low" : "top"} ${corner.right > 0 ? "right" : "left"}`, [corner.cx - corner.size, corner.cy - corner.size, 2 * corner.size, 2 * corner.size]];
  const {side, from, to, start, end} = edge;
  return [side, side === "wide" ? [start, from, end - start, to - from] : [from, start, to - from, end - start]];
}

// How large all is as a drag begins, from which it is then moved.
function measure(edge) {
  const {holder, side, k, a, b} = edge;
  if (edge.box) return {high: edge.box.getBoundingClientRect().height / k};
  if (edge.grid) {
    const columns = getComputedStyle(holder).gridTemplateColumns.split(" ").map(parseFloat), gap = parseFloat(getComputedStyle(holder).columnGap) || 0;
    const middle = (edge.start - holder.getBoundingClientRect().left) / k - parseFloat(getComputedStyle(holder).paddingLeft);
    let end = -gap;
    const at = columns.findIndex(c => (end += c + gap) > middle - 2);
    return {columns, at};
  }
  const size = box => box.getBoundingClientRect()[side === "wide" ? "width" : "height"] / k;
  const shares = Object.fromEntries(seen(holder).filter(box => side === "wide" || !box.matches(FIXED)).map(box => [place(box), size(box)]));
  return {shares, at: place(a.box), next: place(b.box)};
}

function sized(edge, from, by) {
  if (edge.box) return {high: Math.max(Math.min(LEAST.high, from.high), Math.min(MOST_HIGH, from.high + by)), stacked: edge.stacked};
  const leasts = [least(edge.a.box, edge.side), least(edge.b.box, edge.side)];
  if (from.columns) return {columns: Object.values(moved(from.columns, from.at, from.at + 1, by, leasts))};
  return {shares: moved(from.shares, from.at, from.next, by, leasts)};
}

function load() {
  try {
    const kept = JSON.parse(localStorage.getItem(KEPT));
    return kept && typeof kept === "object" ? kept : {};
  } catch { return {}; }
}

// Called once by each page's own code. `changed` is called after boxes have other sizes, for a page
// that has to draw what is in them anew.
export function resizable(changed = () => {}) {
  const style = document.head.appendChild(document.createElement("style")), grip = document.createElement("div"), says = document.createElement("div");
  let kept = load(), found = null, drag = null, due = 0, quiet = 0;
  grip.className = "grip";
  says.className = "put-back";
  says.innerHTML = `<span>Double-click a corner to put it back.</span><button>Put this screen back</button>`;
  grip.hidden = says.hidden = true;
  document.body.append(grip, says);

  const apply = () => { due = 0; style.textContent = sheet(kept); changed(); };
  const save = () => { try { localStorage.setItem(KEPT, JSON.stringify(kept)); } catch { /* they last until the page is shut */ } };
  const show = grab => {
    found = grab;
    grip.hidden = !grab;
    if (!grab) return;
    const [look, [x, y, wide, high]] = mark(grab), ways = grab.edges.map(edge => edge.side);
    grip.className = `grip ${look} ${ways.length > 1 ? "both" : ways[0]}`;
    grip.style.cssText = `left:${x}px;top:${y}px;width:${wide}px;height:${high}px`;
  };
  // The mark is out of the way while the page is asked what is under the pointer.
  const seek = event => { grip.hidden = true; show(grabAt(event.target, event.clientX, event.clientY)); };
  const set = (edge, size) => { kept = {...kept, [edge.window]: {...kept[edge.window], [edge.where]: size}}; };
  const tell = id => {
    says.hidden = !id;
    says.dataset.screen = id || "";
    clearTimeout(quiet);
    if (id) quiet = setTimeout(tell, SAYS_MS);
  };

  document.addEventListener("pointermove", event => {
    if (!drag) {
      if (event.target === grip) return;
      if (event.buttons || event.pointerType === "touch") show(null); else seek(event);
      return;
    }
    if (event.pointerId !== drag.pointer) return;
    const by = {wide: event.clientX - drag.x, high: event.clientY - drag.y};
    if (!drag.goes && Math.max(...drag.held.map(({edge}) => Math.abs(by[edge.side]))) < STARTS) return;
    drag.goes = true;
    for (const {edge, from} of drag.held) set(edge, sized(edge, from, by[edge.side] / edge.k));
    const goes = side => drag.held.some(({edge}) => edge.side === side) ? by[side] : 0;
    grip.style.transform = `translate(${goes("wide")}px,${goes("high")}px)`;
    due ||= requestAnimationFrame(apply);
  });
  const begin = event => {
    if (event.button || drag) return;
    if (event.target !== grip) seek(event);
    if (!found) return;
    event.preventDefault();
    drag = {held: found.edges.map(edge => ({edge, from: measure(edge)})), pointer: event.pointerId, x: event.clientX, y: event.clientY, goes: false};
    grip.setPointerCapture(event.pointerId);
    grip.classList.add("dragged");
  };
  const end = event => {
    if (!drag || event.pointerId !== drag.pointer) return;
    const {goes, held: [{edge: {id}}]} = drag;
    drag = null;
    grip.classList.remove("dragged");
    if (!goes) return;
    show(null);  // the gap may have stopped before the pointer did
    save();
    tell(id);
  };
  document.addEventListener("pointerdown", begin);
  for (const name of ["pointerup", "pointercancel"]) document.addEventListener(name, end);
  // A finger on a gap or a corner drags it, and does not scroll the page.
  document.addEventListener("touchstart", event => {
    const [finger] = event.touches;
    if (event.target === grip || grabAt(event.target, finger.clientX, finger.clientY)) event.preventDefault();
  }, {passive: false});
  document.addEventListener("scroll", () => { if (!drag) show(null); }, {capture: true, passive: true});
  document.documentElement.addEventListener("pointerleave", () => { if (!drag) show(null); });

  grip.addEventListener("dblclick", () => {
    if (!found) return;
    for (const edge of found.edges) {
      const {[edge.where]: _, ...others} = kept[edge.window] || {};
      kept = {...kept, [edge.window]: others};
    }
    show(null);
    apply();
    save();
  });
  says.querySelector("button").addEventListener("click", () => {
    const id = says.dataset.screen, window = windowOf(id);
    if (window) kept = {...kept, [window]: without(kept[window] || {}, id)};
    tell();
    apply();
    save();
  });
  apply();
}
