// The colours and the small pieces that every screen uses, as in the ground station.
// Everything here makes text: no part of it needs a browser, so a test can run it.
// How a screen is laid out is in style.css, by the classes of what is made here. Only what a
// number decides is written on an element itself: how far a bar is filled, where a mark stands.

// Each colour is named here by its name in site.css, which has its value.
export const INK = "var(--ink)", QUIET = "var(--quiet)", FAINT = "var(--faint)", LINE = "var(--line)", PANEL = "var(--panel)";
export const YEL = "var(--yellow)", RED = "var(--red)", GRN = "var(--green)", ACCENT = "var(--accent)", SECOND = "var(--second)", THIRD = "var(--third)";
// A state's colour where it is a small mark.
const MARK = {g: GRN, y: YEL, r: RED, b: ACCENT, n: FAINT, w: INK};

export const esc = s => String(s ?? "").replace(/[&<>"]/g, c => ({"&": "&amp;", "<": "&lt;", ">": "&gt;", '"': "&quot;"}[c]));
export const real = v => v != null && Number.isFinite(v);
export const fix = (v, d = 1) => real(v) ? v.toFixed(d) : "–";
export const count = v => real(v) ? Math.round(v).toLocaleString("en-GB") : "–";
export const percent = share => real(share) ? Math.floor(100 * share + 1e-9) + " %" : "–";
// When something was: of today, the time alone.
export const brief = when => String(when ?? "").replace(/^today /, "");
// A number as its training prints it: with its digits, or like 1e-05 where it has none.
export const shown = (v, digits) => !real(v) ? "–" : digits == null ? v.toExponential(0) : v.toFixed(digits);

export const dot = look => `<i class="dot" style="background:${MARK[look] || FAINT}"></i>`;
// A small block that names a state, in the colour of its look. `more` is what else the element
// is to carry, as text that starts with a space.
export const flag = (look, says, more = "") => `<span class="flag ${look}"${more}>${esc(says)}</span>`;
// Rows of a name and its value. A row that is `tried` is marked: its run was told otherwise
// there than its sister runs.
export const kv = rows => rows.map(r => `<div class="kv${r.tried ? " tried" : ""}"><span>${esc(r.name)}</span><b>${esc(r.value)}</b></div>`).join("");
// A flight that is not made yet: a button that asks for it, or how far it is. `told` is what the
// server says of it. `here` is whether the page is open on the dashboard's own computer: only there
// is a flight asked for, so another device is shown no button.
export function asking(circuit, told, here) {
  if (told.state === "making") return `<div class="asked">${flag("y", "Being flown")}<span class="q">${real(told.share) ? Math.floor(100 * told.share) + " % of its laps, " : ""}for ${esc(told.for || "a moment")}</span></div>`;
  if (told.state === "waiting") return `<div class="asked">${flag("n", "Waiting its turn")}</div>`;
  const failed = told.state === "failed" ? flag("r", "Failed", ` title="${esc(told.error)}"`) : "";
  if (!here) return `<div class="asked">${failed || `<span class="q">Not made yet</span>`}</div>`;
  return `<div class="asked">${failed}<button class="btn" data-make="${esc(circuit)}">${failed ? "Try again" : "Find where they crash"}</button></div>`;
}
// What tells a run from the others in a list: the machine it is on, if that is not this one, and
// what it tries that its sister runs do not.
export const apart = run => [run.machine ? "on " + run.machine : "", ...run.tries].filter(Boolean).join(", ");
// A share of a whole as a small bar, with what it is beside it. `look` is its colour.
export const part = (share, says, look = "") => `<div class="part-of"><div class="bar ${look}"><i style="width:${(100 * (share || 0)).toFixed(0)}%"></i></div><span>${says}</span></div>`;
// How good it is that so large a share of a test's drones flew clean.
export const sure = share => share >= .9 ? "g" : share >= .85 ? "y" : "r";

// The names of a few things to choose from, as buttons in one box. `what` is what a press on one chooses.
export const seg = (kinds, chosen, what, says) => `<div class="seg" role="group" aria-label="${says}">${kinds.map(([key, name]) => `<button data-${what}="${esc(key)}" aria-pressed="${key === chosen}">${esc(name)}</button>`).join("")}</div>`;

// The size of the drawing that stands in the box marked data-fit by this name: the room that
// main.js measured there. Where nothing has measured it, as in a test, and where the box has
// too little room to draw in, it is the size the drawing was designed at.
export function sized(sizes, name, w, h) {
  const room = sizes && sizes[name];
  return room && room.w >= 120 && room.h >= 60 ? room : {w, h};
}

// Round numbers for the lines of a chart that shows lo to hi: about `about` of them.
export function ticks(lo, hi, about = 5) {
  const raw = (hi - lo || Math.abs(hi) || 1) / about, size = 10 ** Math.floor(Math.log10(raw));
  const step = [1, 2, 2.5, 5, 10].map(m => m * size).find(s => s >= raw * (1 - 1e-9));
  const out = [];
  for (let i = Math.floor(lo / step + 1e-9); i * step <= hi + step * (1 - 1e-9); i++) out.push(+(i * step).toPrecision(12));
  return out;
}
// A tick as short as it can be written: 0.05, 2.5, 3,000, 2e-4.
export function tick(v) {
  if (v !== 0 && Math.abs(v) < 0.001) return v.toExponential(0).replace("e-", "e−");
  return (Math.abs(v) >= 1000 ? v.toLocaleString("en-GB") : String(+v.toPrecision(6))).replace("-", "−");
}

function line(xs, ys, px, py) {
  let d = "", pen = false;
  for (let i = 0; i < xs.length; i++) {
    if (!real(ys[i])) { pen = false; continue; }
    d += (pen ? "L" : "M") + px(xs[i]).toFixed(1) + " " + py(ys[i]).toFixed(1);
    pen = true;
  }
  return d;
}
const last = (xs, ys) => { for (let i = ys.length - 1; i >= 0; i--) if (real(ys[i])) return [xs[i], ys[i]]; return null; };
// Where curves run between two places across, `from` and `to`: how high and how low each piece of
// them comes there. A curve is a list of {x, y}, with null for a gap.
const passing = (curves, from, to) => curves.flatMap(curve => curve.flatMap((b, i) => {
  const a = curve[i - 1];
  if (!a || !b || b.x < from || a.x > to) return [];
  const at = x => a.y + (b.y - a.y) * (x - a.x) / (b.x - a.x || 1);
  const ys = [a.x < from ? at(from) : a.y, b.x > to ? at(to) : b.y];
  return [[Math.min(...ys), Math.max(...ys)]];
}));
// About how wide words are as a label, in px: a little more than they are.
const breadth = says => [...says].reduce((sum, c) => sum + (/[ fijlrtI.,:;'()|\/-]/.test(c) ? 4.4 : /[mwGMOQW%]/.test(c) ? 12 : 7.8), 0);

// How much is left free around the curves, for the numbers at the left and along the bottom.
const ROW = 17;  // how high a line of words is
const SPARE = .06;  // of what the curves span, over and under them
const LEFT = 48, RIGHT = 14, TOP = 12, BOTTOM = 30;
const all = lines => lines.flatMap(l => l.ys.filter(real));
// Where a chart of that size draws what: px and py lead from its numbers to its places, and back
// from a place across to the number there. reading.js reads the curves by it.
export function scales({w, h, lines, xMax, whole = false}) {
  const pw = w - LEFT - RIGHT, ph = h - TOP - BOTTOM, values = all(lines), least = Math.min(...values), most = Math.max(...values);
  const spare = (most - least || Math.abs(most) || 1) * SPARE, lo = whole ? Math.min(least, 0) : least - spare, hi = most + spare;
  const ys = ticks(lo, hi, ph < 150 ? 3 : 5).filter(y => y >= lo && y <= hi);
  const back = x => x < LEFT || x > LEFT + pw ? null : (x - LEFT) / pw * xMax;
  return {left: LEFT, top: TOP, pw, ph, ys, px: x => LEFT + x / xMax * pw, py: y => TOP + ph - (y - lo) / (hi - lo) * ph, back};
}
// Which of a curve's points is nearest to a place along the bottom, or -1 if it isn't there yet or
// has ended.
export function nearest(xs, ys, at) {
  let best = -1;
  for (let i = 0; i < xs.length; i++) if (real(ys[i]) && (best < 0 || Math.abs(xs[i] - at) < Math.abs(xs[best] - at))) best = i;
  const apart = xs.length > 1 ? (xs[xs.length - 1] - xs[0]) / (xs.length - 1) : 0;
  return best >= 0 && Math.abs(xs[best] - at) <= 3 * apart ? best : -1;
}
// A chart of curves over one horizontal measure, `w` by `h`. `lines` are {xs, ys, colour, width,
// name}: the first is drawn on top. It is the one being watched, with the ground under it filled and
// a dot at its end, unless `equals` says that the curves are of equal standing. Whose each is stands
// over the chart. `marks` are {x, says}: places along the bottom where something changes. With `whole`
// the chart reaches down to nothing, so that a small change looks as small as it is. The words are laid
// over the drawing, so that they are text of the page's own kind. One with little room across leaves
// out what the marks say.
const NARROW = 460;
export function chart({w, h, lines, xMax, marks = [], xName = "updates", equals = false, whole = false}) {
  if (!all(lines).length) return `<div class="chart none" style="width:${w}px;height:${h}px">No numbers yet</div>`;
  const {left, top, pw, ph, ys, px, py} = scales({w, h, lines, xMax, whole}), narrow = w < NARROW, foot = top + ph;
  const xs = ticks(0, xMax, narrow ? 3 : 5).filter(v => v <= xMax * 1.0001);
  let svg = `<svg width="${w}" height="${h}" viewBox="0 0 ${w} ${h}">`, words = "";
  for (const y of ys) {
    svg += `<path d="M${left} ${py(y).toFixed(1)}H${left + pw}" stroke="${LINE}" fill="none"/>`;
    words += `<div class="lab" style="left:0;top:${(py(y) - 8).toFixed(0)}px">${tick(y)}</div>`;
  }
  svg += `<path d="M${left} ${foot}H${left + pw}" stroke="${LINE}" fill="none"/>`;
  // What is counted along the bottom is named with the last of its numbers. One that it would cover is
  // left out.
  const named = `${tick(xs.at(-1))} ${xName}`, room = Math.min(px(xs.at(-1)) - breadth(named) / 2, w - breadth(named));
  for (const x of xs) {
    const ends = x === xs.at(-1), says = ends ? esc(named) : tick(x), over = ends && px(x) + breadth(named) / 2 > w;
    if (!ends && px(x) + breadth(says) / 2 > room) continue;
    words += `<div class="lab${over ? "" : " c"}" style="${over ? "right:0" : `left:${px(x).toFixed(0)}px`};top:${foot + 9}px">${says}</div>`;
  }
  for (const m of marks) svg += `<path d="M${px(m.x).toFixed(1)} ${top}V${foot}" stroke="${FAINT}" stroke-dasharray="3 4" fill="none"/>`;
  for (const [i, l] of [...lines.entries()].reverse()) {
    const d = line(l.xs, l.ys, px, py), end = last(l.xs, l.ys);
    if (!i && !equals && end) svg += `<path d="${filled(d, foot)}" fill="${l.colour}" fill-opacity=".1"/>`;
    svg += `<path d="${d}" stroke="${l.colour}" stroke-width="${l.width || 2}" stroke-linejoin="round" fill="none"/>`;
    if (!i && !equals && end) svg += `<circle cx="${px(end[0]).toFixed(1)}" cy="${py(end[1]).toFixed(1)}" r="5" fill="${l.colour}" stroke="${PANEL}" stroke-width="2"/>`;
  }
  const curves = lines.map(l => l.xs.map((x, i) => real(l.ys[i]) ? {x: px(x), y: py(l.ys[i])} : null));
  if (!narrow) words += beside(marks, curves, {px, left, top, ph, w});
  return `<div class="chart" style="width:${w}px;height:${h}px">${svg}</svg>${words}</div>`;
}
// What each mark says stands beside its line, right of it or else left, and as near the top as it
// can without covering what another mark says or a curve. If a curve is in its way everywhere, it
// stands where the least of them is, and if neither side has the room, on the one with more.
function beside(marks, curves, {px, left, top, ph, w}) {
  const said = [], rows = Array.from({length: Math.max(1, Math.floor((ph - 4) / ROW))}, (_, i) => top + 4 + ROW * i);
  // How many pieces of the curves run through words that reach from `from` to `to`, with their top at `y`.
  const crossing = (from, to) => { const there = passing(curves, from - 4, to + 4); return y => there.filter(([high, low]) => low >= y - 4 && high <= y + 20).length; };
  return marks.map(m => {
    const x = px(m.x), wide = breadth(m.says), free = ({from, y}) => !said.some(s => s.y === y && s.from < from + wide + 8 && from < s.from + s.wide + 8);
    const both = [x + 6, x - 6 - wide], roomy = both.filter(from => from > left && from + wide < w), more = w - x > x - left ? 0 : 1;
    const sides = (roomy.length ? roomy : [both[more]]).map(from => [from, crossing(from, from + wide)]);
    const places = rows.flatMap(y => sides.map(([from, crossed]) => ({from, wide, y, crossed: crossed(y)}))).filter(free);
    const at = places.reduce((best, p) => p.crossed < best.crossed ? p : best, places[0]) || {from: x + 6, wide, y: rows[0]};
    said.push(at);
    return `<div class="lab over" style="${at.from < x ? `right:${(w - x + 6).toFixed(0)}px` : `left:${(x + 6).toFixed(0)}px`};top:${at.y}px">${esc(m.says)}</div>`;
  }).join("");
}
// The ground under a curve, piece by piece where it has gaps, down to `foot`.
const filled = (d, foot) => d.split("M").filter(Boolean).map(piece => {
  const [from, to] = [piece.split("L")[0], piece.split("L").at(-1)].map(at => at.split(" ")[0]);
  return `M${piece}L${to} ${foot}L${from} ${foot}Z`;
}).join("");

// The start of a small drawing, `h` high and as wide as the room it is given: `w` is the width it
// is drawn at, which the page stretches.
const ground = (w, h) => `<svg class="spark" viewBox="0 0 ${w} ${h}" preserveAspectRatio="none" style="height:${h}px">`;
const THIN = `vector-effect="non-scaling-stroke"`;  // a line stays as thick as it is, however far it is stretched

// Where a small curve draws the one at `i` of its values and how high a value is, and back from a
// place across to the `i` there.
export function small(values, w, h, share = 1, whole = false) {
  const ok = values.filter(real), lo = whole ? Math.min(0, ...ok) : Math.min(...ok), span = Math.max(...ok) - lo || 1, across = w * share / (values.length - 1);
  return {px: i => i * across, py: v => h - 4 - (v - lo) / span * (h - 8), back: x => x / across};
}
// A small curve of the whole of something, `h` high and as wide as the room it is given: `w` is
// the width it is drawn at, which the page stretches. With `share`, the values reach only that
// far across: the rest is still to come. `marks` are shares of the width where something
// changes. With `whole` it reaches down to nothing, as a chart does.
export function spark(values, w, h, colour, marks = [], share = 1, whole = false) {
  const ok = values.filter(real), lines = marks.map(m => `<path d="M${(m * w).toFixed(1)} 0V${h}" stroke="${FAINT}" stroke-dasharray="3 3" fill="none" ${THIN}/>`).join("");
  const open = `${ground(w, h)}${lines}`;
  if (ok.length < 2) return `${open}</svg>`;
  const {px, py} = small(values, w, h, share, whole), d = line(values.map((_, i) => i), values, px, py);
  return `${open}<path d="${filled(d, h)}" fill="${colour}" fill-opacity=".1"/><path d="${d}" fill="none" stroke="${colour}" stroke-width="2" stroke-linejoin="round" ${THIN}/></svg>`;
}

// How the last hour of the graphics card went, as high and wide as the room it is given: a bar for
// each minute that says how busy it was, and over them a line for how warm. Both are shares of their
// scales, which stay as they are, so that a small change looks as small as it is. Where nothing is
// known there is no bar, and the line has a gap.
export function hour(busy, warm = []) {
  const w = 300, h = 100, step = w / busy.length;
  const bars = busy.map((v, i) => real(v) ? `<path d="M${(step * (i + .5)).toFixed(1)} ${h}V${(h - 1 - v * (h - 1)).toFixed(1)}"/>` : "").join("");
  const d = line(warm.map((_, i) => i), warm, i => step * (i + .5), v => h - 1 - v * (h - 2));
  return `<svg class="spark" viewBox="0 0 ${w} ${h}" preserveAspectRatio="none"><g stroke="${ACCENT}" stroke-opacity=".36" stroke-width="${(step * .72).toFixed(2)}" fill="none">${bars}</g><path d="${d}" fill="none" stroke="${YEL}" stroke-width="2" stroke-linejoin="round" ${THIN}/></svg>`;
}

// How many of something there were at each gate of a track: a bar for each gate, numbered from
// 1, with its count above it, and the most of them in red. It is as large as the room it is given.
export function strip(counts) {
  const most = Math.max(...counts, 1);
  return `<div class="strip">${counts.map((n, i) => `<div class="gate${n === most ? " most" : ""}"><b>${n || ""}</b><i style="flex-grow:${(n / most).toFixed(3)}"></i><span>${i + 1}</span></div>`).join("")}</div>`;
}

// Dots on two measures, `w` by `h`: `dots` are {x, y, colour, ring, name}. `lines` are {x,
// says}: times to beat, drawn upright. What the two measures are stands under it.
export function scatter({w, h, dots, lines = [], xName, yName}) {
  const left = 40, right = 14, top = 12, bottom = 52, pw = w - left - right, ph = h - top - bottom;
  const xsAll = [...dots.map(d => d.x), ...lines.map(l => l.x)].filter(real), ysAll = dots.map(d => d.y).filter(real);
  if (!xsAll.length || !ysAll.length) return `<div class="chart none" style="width:${w}px;height:${h}px"></div>`;
  const xs = ticks(Math.min(...xsAll), Math.max(...xsAll), pw < 300 ? 3 : 5), ys = ticks(Math.min(...ysAll), Math.max(...ysAll), ph < 150 ? 3 : 5);
  const x0 = xs[0], x1 = xs[xs.length - 1], y0 = ys[0], y1 = ys[ys.length - 1];
  const px = x => left + (x - x0) / (x1 - x0 || 1) * pw, py = y => top + ph - (y - y0) / (y1 - y0 || 1) * ph;
  let svg = `<svg width="${w}" height="${h}" viewBox="0 0 ${w} ${h}">`, words = "";
  for (const y of ys) {
    svg += `<path d="M${left} ${py(y).toFixed(1)}H${left + pw}" stroke="${LINE}" fill="none"/>`;
    words += `<div class="lab" style="left:0;top:${(py(y) - 8).toFixed(0)}px">${tick(y)}</div>`;
  }
  for (const x of xs) {
    words += `<div class="lab c" style="left:${px(x).toFixed(0)}px;top:${top + ph + 6}px">${tick(x)}</div>`;
  }
  const marks = dots.filter(d => real(d.x) && real(d.y)).map(d => ({...d, cx: px(d.x), cy: py(d.y)}));
  // How many words a line of words would cover, how far it is from a dot, and how many dots it is
  // too close to. `taken` is where words already are, each a line of 16 high.
  const taken = [], written = b => taken.filter(o => b.x < o.x + o.w && o.x < b.x + b.w && b.y < o.y + 16 && o.y < b.y + 16).length;
  const away = (m, b) => Math.hypot(Math.max(b.x - m.cx, m.cx - b.x - b.w, 0), Math.max(b.y - m.cy, m.cy - b.y - 16, 0));
  const dotted = b => marks.filter(m => away(m, b) < (m.ring ? 12 : 8)).length;
  // The words of an upright line stand at its foot: to its right, or to its left where they have
  // no room there and more here, and higher where a dot or other words are.
  const rows = Array.from({length: Math.max(1, Math.floor((ph - 3) / ROW))}, (_, i) => top + ph - 20 - ROW * i);
  for (const l of lines) {
    const x = px(l.x), wide = breadth(l.says), toLeft = x + 6 + wide > left + pw && x > left + pw / 2;
    const boxes = rows.map(y => ({x: toLeft ? x - 6 - wide : x + 6, y, w: wide})), bare = boxes.filter(b => !written(b));
    const box = bare.find(b => !dotted(b)) || bare[0] || boxes[0];
    svg += `<path d="M${x.toFixed(1)} ${top}V${top + ph}" stroke="${GRN}" stroke-width="1.5" stroke-dasharray="3 4" fill="none"/>`;
    taken.push(box);
    words += `<div class="lab good over" style="${toLeft ? `right:${(w - x + 6).toFixed(0)}px` : `left:${(x + 6).toFixed(0)}px`};top:${box.y}px">${esc(l.says)}</div>`;
  }
  for (const m of [...marks].sort((a, b) => !!a.ring - !!b.ring)) svg += `<circle cx="${m.cx.toFixed(1)}" cy="${m.cy.toFixed(1)}" r="${m.ring ? 7 : 5}" fill="${m.colour}" stroke="${m.ring ? INK : PANEL}" stroke-width="2"/>`;
  // A name goes where it covers no dot, no other words and no line to beat, and where no dot beside
  // it is nearer than its own, as if it were the name of that: right of its dot, left of it, above
  // it, below it, or off one of its corners, whichever is free first. If none is, where least is
  // wrong. A ringed dot's name has its place first. A name is left out where it would cover words
  // or, unless its dot is ringed, a dot.
  const inside = b => b.x >= left + 2 && b.x + b.w <= left + pw - 2;
  const crossed = b => lines.some(l => px(l.x) > b.x - 4 && px(l.x) < b.x + b.w + 4);
  const beside = (b, own) => marks.some(m => m.cy > b.y && m.cy < b.y + 16 && away(m, b) < away(own, b));
  const wrong = (b, own) => 10 * written(b) + dotted(b) + 0.5 * crossed(b) + 0.5 * beside(b, own);
  for (const m of marks.filter(m => m.name).sort((a, b) => !!b.ring - !!a.ring)) {
    const wide = breadth(m.name);
    const places = [
      {x: m.cx + 13, y: m.cy - 8}, {x: m.cx - 13 - wide, y: m.cy - 8},
      {x: m.cx - wide / 2, y: m.cy - 30}, {x: m.cx - wide / 2, y: m.cy + 14},
      {x: m.cx + 8, y: m.cy - 28}, {x: m.cx + 8, y: m.cy + 12},
      {x: m.cx - 8 - wide, y: m.cy - 28}, {x: m.cx - 8 - wide, y: m.cy + 12},
    ].map(p => ({x: p.x, y: Math.min(Math.max(p.y, top + 2), top + ph - 18), w: wide}));
    const within = places.filter(inside);
    const box = within.reduce((best, b) => wrong(b, m) < wrong(best, m) ? b : best, within[0] || places[0]);
    if (written(box) || !m.ring && dotted(box)) continue;
    taken.push(box);
    words += `<div class="lab${m.ring ? " own" : ""}" style="left:${box.x.toFixed(0)}px;top:${box.y.toFixed(0)}px">${esc(m.name)}</div>`;
  }
  words += `<div class="lab" style="left:0;bottom:4px">${esc(yName)}</div><div class="lab" style="right:0;bottom:4px">${esc(xName)}</div>`;
  return `<div class="chart" style="width:${w}px;height:${h}px">${svg}</svg>${words}</div>`;
}
