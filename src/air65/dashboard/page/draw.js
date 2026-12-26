// The colours and the small pieces that every screen uses, as in the ground station.
// Everything here makes text: no part of it needs a browser, so a test can run it.
// How a screen is laid out is in style.css, by the classes of what is made here. Only what a
// number decides is written on an element itself: how far a bar is filled, where a mark stands.

// Each colour is named here by its name in site.css, which has its value. A block of ink has text
// of PANEL on it; a block of red, green or blue has WHITE, and yellow has BLACK.
export const INK = "var(--ink)", PANEL = "var(--panel)", YEL = "var(--yellow)", RED = "var(--red)", GRN = "var(--green)", BLU = "var(--blue)", MAG = "var(--magenta)";
export const LINE = "var(--line)", SOFT = "var(--quiet)", FAINT = "var(--line-faint)", GREY = "var(--grey)", GROUND = "var(--ground)", OFF = "var(--off)";
export const WHITE = "var(--white)", BLACK = "var(--black)";
// A state's colour where it is text or a thin line on a panel: it is lighter than the
// block of that state, which would not stand out there.
export const RED_TEXT = "var(--red-text)", GRN_TEXT = "var(--green-text)", BLU_TEXT = "var(--blue-text)";
// A state's colour where it is a small mark and not a block. White and grey would not show.
export const MARK = {g: GRN, y: YEL, r: RED, b: BLU, n: GREY, w: INK};

export const esc = s => String(s ?? "").replace(/[&<>"]/g, c => ({"&": "&amp;", "<": "&lt;", ">": "&gt;", '"': "&quot;"}[c]));
export const real = v => v != null && Number.isFinite(v);
export const fix = (v, d = 1) => real(v) ? v.toFixed(d) : "–";
export const count = v => real(v) ? Math.round(v).toLocaleString("en-GB") : "–";
// A number as its training prints it: with its digits, or like 1e-05 where it has none.
export const shown = (v, digits) => !real(v) ? "–" : digits == null ? v.toExponential(0) : v.toFixed(digits);

export const TICK = `<svg width="14" height="14" viewBox="0 0 14 14"><path d="M2 7.5L5.5 11L12 3.5" stroke="${WHITE}" stroke-width="2.6" fill="none"/></svg>`;
export const CROSS = `<svg width="14" height="14" viewBox="0 0 14 14"><path d="M3 3L11 11M11 3L3 11" stroke="${WHITE}" stroke-width="2.6" fill="none"/></svg>`;
export const PLAY = `<svg width="12" height="12" viewBox="0 0 12 12"><path d="M2.5 1L11 6L2.5 11Z" fill="${PANEL}"/></svg>`;
export const box = ok => `<div class="box ${ok ? "g" : "r"}">${ok ? TICK : CROSS}</div>`;
export const dot = look => `<div class="dot" style="background:${MARK[look] || GREY}"></div>`;
// A small block that names a state, in the colour of its look. `more` is what else the element
// is to carry, as text that starts with a space.
export const flag = (look, says, more = "") => `<div class="flag ${look}"${more}>${esc(says)}</div>`;
// Rows of a name and its value. A row that is `tried` is marked: its run was told otherwise
// there than its sister runs.
export const kv = rows => rows.map(r => `<div class="kv"><span>${r.tried ? `<i class="tried"></i>` : ""}${esc(r.name)}</span><b>${esc(r.value)}</b></div>`).join("");
// A link that opens a replay in a tab of its own: a black square, with `says` beside it if given.
export function play(replay, says = "") {
  const to = `href="/replay?page=${encodeURIComponent(replay.page)}" target="_blank" rel="noopener" title="Replay on ${esc(replay.track)}"`;
  return says ? `<a class="pl" ${to}><span class="play">${PLAY}</span>${esc(says)}</a>` : `<a class="play" ${to}>${PLAY}</a>`;
}
// A flight that is not made yet: a button that asks for it, or how far it is. `kind` is "replay"
// or "places", `told` what the server says of it, and `says` what the button is to say. `here`
// is whether the page is open on the dashboard's own computer: only there is a flight asked for,
// so another device is shown no button.
export function asking(kind, circuit, told, says, here) {
  if (told.state === "making") return `<div class="asked">${flag("y", "Being flown")}<span>${real(told.share) && kind === "places" ? Math.floor(100 * told.share) + " % of its laps, " : ""}for ${esc(told.for || "a moment")}</span></div>`;
  if (told.state === "waiting") return flag("n", "Waiting its turn");
  const failed = told.state === "failed" ? flag("r", "Failed", ` title="${esc(told.error)}"`) : "";
  if (!here) return failed || `<span class="k">Not made yet</span>`;
  return `<div class="asked">${failed}<button class="mk" data-make="${kind}" data-circuit="${esc(circuit)}">${esc(failed ? "Try again" : says)}</button></div>`;
}
// What tells a run from the others in a list: the machine it is on, if that is not this one, and
// what it tries that its sister runs do not.
export const apart = run => [run.machine ? "on " + run.machine : "", ...run.tries].filter(Boolean).join(", ");
// A line of a list of runs, to choose that run by: the mark of its state, `name` with what tells
// it apart, what it last said, and at the right what it comes to, with `under` below that.
// `what` is what a click on it chooses: the run that is watched, or the run that is looked into.
// `cells` are what else there is to show of it where its list has the room, or has none to spare.
export function pick(run, on, what, name, comes, under = "", cells = "") {
  const says = apart(run);
  return `<button class="pick${on ? " on" : ""}" data-${what}="${esc(run.key)}">${dot(run.look)}<div class="who"><div class="cut"><b class="nm">${esc(name)}</b>${says ? " &nbsp;" + esc(says) : ""}</div><div class="cut last">${esc(run.line)}</div></div>${cells}`
    + `<div class="comes"><div class="mid">${comes}</div>${under ? `<div class="k">${under}</div>` : ""}</div></button>`;
}
// A share of a whole as a small bar, with what it is beside it.
export const part = (share, says) => `<div class="clean"><s><u style="width:${(100 * (share || 0)).toFixed(0)}%"></u></s><span>${says}</span></div>`;
// Under a verdict stands what each track says of it. Where two pilots cannot be judged against
// each other, it is why not, and that may take more than a line.
export const reasons = judged => (judged.why || judged.tracks).map(t => `<div class="${judged.why ? "why" : "cut"}"><span class="q">${esc(t.title)}:</span> ${esc(t.says)}</div>`).join("");

// Which way a number is going: a triangle up or down, or a bar for level. Green where that is
// good, red where it is bad, grey where neither.
export function trend(way, good) {
  const colour = good == null ? GREY : good ? GRN_TEXT : RED_TEXT;
  const shape = way === "up" ? "M7 2L13 12H1Z" : way === "down" ? "M7 12L13 2H1Z" : "M1 5H13V9H1Z";
  return `<svg width="14" height="14" viewBox="0 0 14 14"><path d="${shape}" fill="${colour}"/></svg>`;
}

// The size of the drawing that stands in the box marked data-fit by this name: the room that
// main.js measured there. Where nothing has measured it, as in a test, and where the box has
// too little room to draw in, it is the size the drawing was designed at.
export function sized(sizes, name, w, h) {
  const room = sizes && sizes[name];
  return room && room.w >= 120 && room.h >= 80 ? room : {w, h};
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

// A chart of curves over one horizontal measure, `w` by `h`. `lines` are {xs, ys, colour, width,
// name}: the first is drawn on top. It is the one being watched and has a dot at its end, unless
// `equals` says that the curves are of equal standing: then each ends in a dot of its own colour.
// Each has its name at its end, but where there are more than NAMED only the watched one has: all
// of them stand under the chart.
// `marks` are {x, says}: places along the bottom where something changes. With `whole` the chart
// reaches down to nothing, so that a small change looks as small as it is. The words are laid
// over the drawing, so that they are text of the page's own kind, clear of its curves if they can.
// A chart with little room across keeps it for its curves: it leaves out the names at their ends,
// what the marks say and the name of what runs along the bottom, all of which its screen says
// beside it.
const NAMED = 8, ROW = 17;  // how high a line of words is
const NEAR = Array.from({length: 6 * ROW + 1}, (_, i) => Math.ceil(i / 2) * (i % 2 ? -1 : 1));  // 0, -1, 1, -2, 2 and on to three lines away
const all = lines => lines.flatMap(l => l.ys.filter(real));
// How much is left free at the right of a chart, of `wide`: as much as the names at the ends of its
// curves need, which is nothing while they end far from its edge, and always enough for what is
// counted along the bottom.
const LEAST_RIGHT = 90, MOST_RIGHT = 150;
function beside(lines, xMax, wide) {
  const needs = lines.slice(0, NAMED).map(l => {
    const end = last(l.xs, l.ys), room = wide - 16 - breadth(l.name || "");
    return end && end[0] ? wide - room * xMax / end[0] : 0;
  });
  return Math.min(MOST_RIGHT, Math.max(LEAST_RIGHT, ...needs));
}
// Where a chart of that size draws what: px and py lead from its numbers to its places, and back
// from a place across to the number there. reading.js reads the curves by it.
export function scales({w, h, lines, xMax, whole = false}) {
  const narrow = w < 560, left = narrow ? 50 : 56, right = narrow ? 20 : beside(lines, xMax, w - left), top = 12, bottom = 28;
  const pw = w - left - right, ph = h - top - bottom, values = all(lines), least = Math.min(...values);
  const ys = ticks(whole ? Math.min(least, 0) : least, Math.max(...values), ph < 150 ? 3 : 5);
  const lo = ys[0], hi = ys[ys.length - 1] === lo ? lo + 1 : ys[ys.length - 1];
  const back = x => x < left || x > left + pw ? null : (x - left) / pw * xMax;
  return {narrow, left, right, top, bottom, pw, ph, ys, px: x => left + x / xMax * pw, py: y => top + ph - (y - lo) / (hi - lo) * ph, back};
}
// Which of a curve's points is nearest to a place along the bottom, or -1 if it isn't there yet or
// has ended.
export function nearest(xs, ys, at) {
  let best = -1;
  for (let i = 0; i < xs.length; i++) if (real(ys[i]) && (best < 0 || Math.abs(xs[i] - at) < Math.abs(xs[best] - at))) best = i;
  const apart = xs.length > 1 ? (xs[xs.length - 1] - xs[0]) / (xs.length - 1) : 0;
  return best >= 0 && Math.abs(xs[best] - at) <= 3 * apart ? best : -1;
}
export function chart({w, h, lines, xMax, marks = [], xName = "updates", equals = false, whole = false}) {
  if (!all(lines).length) return `<div class="chart none" style="width:${w}px;height:${h}px">No numbers yet</div>`;
  const {narrow, left, top, pw, ph, ys, px, py} = scales({w, h, lines, xMax, whole});
  const xs = ticks(0, xMax, narrow ? 3 : 4).filter(v => v <= xMax * 1.0001);
  let svg = `<svg width="${w}" height="${h}" viewBox="0 0 ${w} ${h}"><rect x="${left}" y="${top}" width="${pw}" height="${ph}" fill="${GROUND}"/>`;
  let words = "";
  for (const y of ys) {
    svg += `<path d="M${left} ${py(y).toFixed(1)}H${left + pw}" stroke="${y === 0 ? GREY : FAINT}" fill="none"/>`;
    words += `<div class="lab" style="right:${w - left + 8}px;top:${(py(y) - 8).toFixed(0)}px">${tick(y)}</div>`;
  }
  for (const x of xs) {
    svg += `<path d="M${px(x).toFixed(1)} ${top + ph}v5" stroke="${GREY}" fill="none"/>`;
    words += `<div class="lab c" style="left:${px(x).toFixed(0)}px;top:${top + ph + 8}px">${tick(x)}</div>`;
  }
  if (!narrow) words += `<div class="lab" style="left:${left + pw + 38}px;top:${top + ph + 8}px">${esc(xName)}</div>`;
  for (const m of marks) svg += `<path d="M${px(m.x).toFixed(1)} ${top}V${top + ph}" stroke="${SOFT}" stroke-dasharray="4 4" fill="none"/>`;
  const ends = [];
  for (const [i, l] of [...lines.entries()].reverse()) {
    svg += `<path d="${line(l.xs, l.ys, px, py)}" stroke="${l.colour}" stroke-width="${l.width || 2}" stroke-linejoin="round" fill="none"/>`;
    const end = last(l.xs, l.ys);
    if (end && (i === 0 || lines.length <= NAMED)) ends.push({x: px(end[0]), y: py(end[1]), name: l.name, first: i === 0, colour: l.colour, value: end[1]});
  }
  const dots = ends.filter(e => equals || e.first);
  for (const e of dots) svg += `<circle cx="${e.x.toFixed(1)}" cy="${e.y.toFixed(1)}" r="6" fill="${equals ? e.colour : YEL}" stroke="${equals ? PANEL : INK}" stroke-width="2"/>`;
  if (narrow) return `<div class="chart" style="width:${w}px;height:${h}px">${svg}</svg>${words}</div>`;
  // How many pieces of the curves run through words that reach from `from` to `to`, with their top
  // at `y`. A dot is taken for a line from one of its corners to the other.
  const curves = lines.map(l => l.xs.map((x, i) => real(l.ys[i]) ? {x: px(x), y: py(l.ys[i])} : null));
  curves.push(...dots.map(e => [{x: e.x - 7, y: e.y - 7}, {x: e.x + 7, y: e.y + 7}]));
  const crossing = (from, to) => {
    const there = passing(curves, from - 4, to + 4);
    return y => there.filter(([high, low]) => low >= y - 4 && high <= y + 20).length;
  };
  // The names at the ends of the curves, the watched one's first: each as near its end as it can
  // stand without covering another or a curve. One that begins among the curves stays between the
  // chart's top and bottom. One that would stand far from its end is left out, but for the watched
  // one's.
  const named = [], edge = left + pw;
  for (const e of ends.reverse()) {
    const from = e.x + 12, wide = breadth(e.name), crossed = crossing(from, from + wide), off = from < edge + 3 ? 9 : 0;
    const beside = named.filter(n => n.x < e.x + wide && e.x < n.x + n.wide);
    const free = y => y >= top + off && y <= top + ph - off && beside.every(n => Math.abs(n.y - y) > ROW - 1);
    const at = Math.min(Math.max(e.y, top + off), top + ph - off);
    const y = NEAR.map(d => at + d).find(y => free(y) && !crossed(y - 8)) ?? (e.first ? at : null);
    if (y != null) named.push({...e, y, wide});
  }
  for (const e of named) words += `<div class="lab e${e.first || equals ? " s" : ""}" style="left:${(e.x + 12).toFixed(0)}px;top:${(e.y - 8).toFixed(0)}px;--room:${(edge - e.x - 9).toFixed(0)}px;color:${e.colour === GREY ? SOFT : e.colour}">${esc(e.name)}</div>`;
  // What a mark says stands beside its line, right of it or else left, and as near the top as it
  // can without covering a name, what another mark says or a curve. If a curve is in its way
  // everywhere, it stands where the least of them is.
  const said = [], rows = Array.from({length: Math.max(1, Math.floor((ph - 4) / ROW))}, (_, i) => top + 4 + ROW * i);
  for (const m of marks) {
    const x = px(m.x), wide = breadth(m.says);
    const free = ({from, y}) => !named.some(e => e.y - 8 < y + 18 && e.y + 9 > y && e.x + 12 < from + wide && e.x + 12 + e.wide > from)
      && !said.some(s => s.y === y && s.from < from + wide + 8 && from < s.from + s.wide + 8);
    const sides = [x + 6, x - 6 - wide].filter(from => from > left && from + wide < w).map(from => [from, crossing(from, from + wide)]);
    const places = rows.flatMap(y => sides.map(([from, crossed]) => ({from, wide, y, crossed: crossed(y)}))).filter(free);
    const at = places.reduce((best, p) => p.crossed < best.crossed ? p : best, places[0]) || {from: x + 6, wide, y: rows[0]};
    said.push(at);
    const side = at.from < x ? `right:${(w - x + 6).toFixed(0)}px` : `left:${(x + 6).toFixed(0)}px;--room:${(edge - x - 3).toFixed(0)}px`;
    words += `<div class="lab over" style="${side};top:${at.y}px">${esc(m.says)}</div>`;
  }
  return `<div class="chart" style="width:${w}px;height:${h}px">${svg}</svg>${words}</div>`;
}

// The start of a small drawing, `h` high and as wide as the room it is given: `w` is the width it
// is drawn at, which the page stretches.
const ground = (w, h) => `<svg class="spark" viewBox="0 0 ${w} ${h}" preserveAspectRatio="none" style="height:${h}px"><rect width="${w}" height="${h}" fill="${GROUND}"/>`;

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
  const ok = values.filter(real), thin = `vector-effect="non-scaling-stroke"`;  // a line stays as thick as it is, however far it is stretched
  const lines = marks.map(m => `<path d="M${(m * w).toFixed(1)} 0V${h}" stroke="${GREY}" stroke-dasharray="3 3" fill="none" ${thin}/>`).join("");
  const open = `${ground(w, h)}${lines}`;
  if (ok.length < 2) return `${open}</svg>`;
  const {px, py} = small(values, w, h, share, whole), d = line(values.map((_, i) => i), values, px, py);
  return `${open}<path d="${d}" fill="none" stroke="${colour}" stroke-width="2" ${thin}/></svg>`;
}

// How a number went, `h` high and as wide as the room it is given. `shares` say how far up its
// scale it was at each time, one after the other. The scale stays as it is, so that a small change
// looks as small as it is. Where nothing is known the curve has a gap.
export function past(shares, h) {
  const w = 300, d = line(shares.map((_, i) => i), shares, i => i * w / (shares.length - 1), v => h - 2 - v * (h - 4));
  return `${ground(w, h)}<path d="${d}" fill="none" stroke="${INK}" stroke-width="2" vector-effect="non-scaling-stroke"/></svg>`;
}

// How many of something there were at each gate of a track: a bar for each gate, numbered from
// 1, with its count above it. It is `h` high and as wide as the room it is given.
export function strip(counts, h) {
  const most = Math.max(...counts, 1), tall = h - 36;
  const gates = counts.map((n, i) => `<div class="gate">${n ? `<b>${n}</b>` : "0"}<i style="height:${(n / most * tall).toFixed(1)}px"></i><span>${i + 1}</span></div>`).join("");
  return `<div class="strip" style="height:${h}px">${gates}</div>`;
}

// Dots on two measures, `w` by `h`: `dots` are {x, y, colour, ring, name}. `lines` are {x,
// says}: times to beat, drawn upright.
export function scatter({w, h, dots, lines = [], xName, yName}) {
  const left = 56, right = 20, top = 28, bottom = 44, pw = w - left - right, ph = h - top - bottom;
  const xsAll = [...dots.map(d => d.x), ...lines.map(l => l.x)].filter(real), ysAll = dots.map(d => d.y).filter(real);
  if (!xsAll.length || !ysAll.length) return `<div class="chart none" style="width:${w}px;height:${h}px"></div>`;
  const xs = ticks(Math.min(...xsAll), Math.max(...xsAll), pw < 300 ? 3 : 5), ys = ticks(Math.min(...ysAll), Math.max(...ysAll), ph < 150 ? 3 : 5);
  const x0 = xs[0], x1 = xs[xs.length - 1], y0 = ys[0], y1 = ys[ys.length - 1];
  const px = x => left + (x - x0) / (x1 - x0 || 1) * pw, py = y => top + ph - (y - y0) / (y1 - y0 || 1) * ph;
  let svg = `<svg width="${w}" height="${h}" viewBox="0 0 ${w} ${h}"><rect x="${left}" y="${top}" width="${pw}" height="${ph}" fill="${GROUND}"/>`, words = "";
  for (const y of ys) {
    svg += `<path d="M${left} ${py(y).toFixed(1)}H${left + pw}" stroke="${FAINT}" fill="none"/>`;
    words += `<div class="lab" style="right:${w - left + 8}px;top:${(py(y) - 8).toFixed(0)}px">${tick(y)}</div>`;
  }
  for (const x of xs) {
    svg += `<path d="M${px(x).toFixed(1)} ${top}V${top + ph}" stroke="${FAINT}" fill="none"/>`;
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
    svg += `<path d="M${x.toFixed(1)} ${top}V${top + ph}" stroke="${INK}" stroke-width="2" stroke-dasharray="6 4" fill="none"/>`;
    taken.push(box);
    words += `<div class="lab s over" style="${toLeft ? `right:${(w - x + 6).toFixed(0)}px` : `left:${(x + 6).toFixed(0)}px`};top:${box.y}px">${esc(l.says)}</div>`;
  }
  for (const m of marks) svg += `<circle cx="${m.cx.toFixed(1)}" cy="${m.cy.toFixed(1)}" r="${m.ring ? 8 : 6}" fill="${m.colour}" stroke="${m.ring ? MAG : PANEL}" stroke-width="${m.ring ? 4 : 1.5}"/>`;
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
    words += `<div class="lab ${dotted(box) ? "" : "e "}s" style="left:${box.x.toFixed(0)}px;top:${box.y.toFixed(0)}px">${esc(m.name)}</div>`;
  }
  words += `<div class="lab c" style="left:${(left + pw / 2).toFixed(0)}px;top:${top + ph + 24}px">${esc(xName)}</div>`;
  words += `<div class="lab" style="left:${left}px;top:6px">${esc(yName)}</div>`;
  return `<div class="chart" style="width:${w}px;height:${h}px">${svg}</svg>${words}</div>`;
}
