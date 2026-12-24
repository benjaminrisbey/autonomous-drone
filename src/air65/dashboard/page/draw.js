// The colours and the small drawings that every screen uses, as in the ground station.
// Everything here makes text: no part of it needs a browser, so a test can run it.

// Each colour is named here by its name in style.css, which has its value in the light and in the
// dark. A block of ink has text of PANEL on it; a block of red, green or blue has WHITE, and
// yellow has BLACK, in the dark as in the light.
export const INK = "var(--ink)", PANEL = "var(--panel)", YEL = "var(--yellow)", RED = "var(--red)", GRN = "var(--green)", BLU = "var(--blue)", MAG = "var(--magenta)";
export const LINE = "var(--line)", SOFT = "var(--quiet)", FAINT = "var(--line-faint)", GREY = "var(--grey)", GROUND = "var(--ground)", OFF = "var(--off)";
export const WHITE = "var(--white)", BLACK = "var(--black)";
// A state's colour where it is text or a thin line on a panel: in the dark it is lighter than
// the block of that state, which would not stand out there.
export const RED_TEXT = "var(--red-text)", GRN_TEXT = "var(--green-text)", BLU_TEXT = "var(--blue-text)";
// A state's colour where it is a small mark and not a block. White and grey would not show.
export const MARK = {g: GRN, y: YEL, r: RED, b: BLU, n: GREY, w: INK};
// The width of the bar of a list that scrolls, as style.css has it. What is laid out by widths
// in such a list leaves this much free, so that the bar covers none of it.
export const BAR = 8;

export const esc = s => String(s ?? "").replace(/[&<>"]/g, c => ({"&": "&amp;", "<": "&lt;", ">": "&gt;", '"': "&quot;"}[c]));
export const real = v => v != null && Number.isFinite(v);
export const fix = (v, d = 1) => real(v) ? v.toFixed(d) : "–";
export const count = v => real(v) ? Math.round(v).toLocaleString("en-GB") : "–";
// A number as its training prints it: with its digits, or like 1e-05 where it has none.
export const shown = (v, digits) => !real(v) ? "–" : digits == null ? v.toExponential(0) : v.toFixed(digits);

export const TICK = `<svg width="14" height="14" viewBox="0 0 14 14"><path d="M2 7.5L5.5 11L12 3.5" stroke="${WHITE}" stroke-width="2.6" fill="none"/></svg>`;
export const CROSS = `<svg width="14" height="14" viewBox="0 0 14 14"><path d="M3 3L11 11M11 3L3 11" stroke="${WHITE}" stroke-width="2.6" fill="none"/></svg>`;
export const PLAY = `<svg width="12" height="12" viewBox="0 0 12 12"><path d="M2.5 1L11 6L2.5 11Z" fill="${PANEL}"/></svg>`;
export const box = ok => `<div class="box" style="background:${ok ? GRN : RED}">${ok ? TICK : CROSS}</div>`;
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
  if (told.state === "making") return `<div class="row" style="gap:8px;align-items:center;white-space:nowrap"><div class="tag s y" style="border-width:0">Being flown</div><span>${real(told.share) && kind === "places" ? Math.floor(100 * told.share) + " % of its laps, " : ""}for ${esc(told.for || "a moment")}</span></div>`;
  if (told.state === "waiting") return `<div class="tag s n" style="border-width:0">Waiting its turn</div>`;
  const failed = told.state === "failed" ? `<div class="tag s r" style="border-width:0" title="${esc(told.error)}">Failed</div>` : "";
  if (!here) return failed || `<span class="k">Not made yet</span>`;
  return `<div class="row" style="gap:8px;align-items:center">${failed}<button class="mk" data-make="${kind}" data-circuit="${esc(circuit)}">${esc(failed ? "Try again" : says)}</button></div>`;
}
export const dot = look => `<div class="dot" style="background:${MARK[look] || GREY}"></div>`;

export function hazard(w, h) {
  let s = "";
  for (let x = -h; x < w; x += 28) s += `<path d="M${x} ${h}L${x + h} 0L${x + h + 14} 0L${x + 14} ${h}Z" fill="${BLACK}"/>`;
  return `<svg width="${w}" height="${h}" viewBox="0 0 ${w} ${h}"><rect width="${w}" height="${h}" fill="${YEL}"/>${s}</svg>`;
}

// Which way a number is going: a triangle up or down, or a bar for level. Green where that is
// good, red where it is bad, grey where neither.
export function trend(way, good) {
  const colour = good == null ? GREY : good ? GRN_TEXT : RED_TEXT;
  const shape = way === "up" ? "M7 2L13 12H1Z" : way === "down" ? "M7 12L13 2H1Z" : "M1 5H13V9H1Z";
  return `<svg width="14" height="14" viewBox="0 0 14 14"><path d="${shape}" fill="${colour}"/></svg>`;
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

// A chart of curves over one horizontal measure. `lines` are {xs, ys, colour, width, name}: the
// first is drawn on top. It is the one being watched and has a dot at its end, unless `equals`
// says that the curves are of equal standing: then each ends in a dot of its own colour.
// `marks` are {x, says}: places along the bottom where something changes. With `whole` the chart
// reaches down to nothing, so that a small change looks as small as it is. The words are laid
// over the drawing, so that they are text of the page's own kind.
export function chart({w, h, lines, xMax, marks = [], xName = "updates", equals = false, whole = false}) {
  const left = 56, right = 150, top = 12, bottom = 28, pw = w - left - right, ph = h - top - bottom;
  const all = lines.flatMap(l => l.ys.filter(real));
  if (!all.length) return `<div style="width:${w}px;height:${h}px;background:${GROUND};display:flex;align-items:center;justify-content:center;color:${SOFT}">No numbers yet</div>`;
  const least = Math.min(...all), ys = ticks(whole ? Math.min(least, 0) : least, Math.max(...all));
  const lo = ys[0], hi = ys[ys.length - 1] === lo ? lo + 1 : ys[ys.length - 1];
  const xs = ticks(0, xMax, 4).filter(v => v <= xMax * 1.0001);
  const px = x => left + x / xMax * pw, py = y => top + ph - (y - lo) / (hi - lo) * ph;
  let svg = `<svg width="${w}" height="${h}" viewBox="0 0 ${w} ${h}" style="position:absolute;left:0;top:0"><rect x="${left}" y="${top}" width="${pw}" height="${ph}" fill="${GROUND}"/>`;
  let words = "";
  for (const y of ys) {
    svg += `<path d="M${left} ${py(y).toFixed(1)}H${left + pw}" stroke="${y === 0 ? GREY : FAINT}" fill="none"/>`;
    words += `<div class="lab" style="right:${w - left + 8}px;top:${(py(y) - 8).toFixed(0)}px">${tick(y)}</div>`;
  }
  for (const x of xs) {
    svg += `<path d="M${px(x).toFixed(1)} ${top + ph}v5" stroke="${GREY}" fill="none"/>`;
    words += `<div class="lab" style="left:${(px(x) - 30).toFixed(0)}px;width:60px;text-align:center;top:${top + ph + 8}px">${tick(x)}</div>`;
  }
  words += `<div class="lab" style="left:${left + pw + 38}px;top:${top + ph + 8}px">${esc(xName)}</div>`;
  for (const m of marks) svg += `<path d="M${px(m.x).toFixed(1)} ${top}V${top + ph}" stroke="${SOFT}" stroke-dasharray="4 4" fill="none"/>`;
  const ends = [];
  for (const [i, l] of [...lines.entries()].reverse()) {
    svg += `<path d="${line(l.xs, l.ys, px, py)}" stroke="${l.colour}" stroke-width="${l.width || 2}" stroke-linejoin="round" fill="none"/>`;
    const end = last(l.xs, l.ys);
    if (end) ends.push({x: px(end[0]), y: py(end[1]), name: l.name, first: i === 0, colour: l.colour, value: end[1]});
  }
  for (const e of ends) if (equals || e.first) svg += `<circle cx="${e.x.toFixed(1)}" cy="${e.y.toFixed(1)}" r="6" fill="${equals ? e.colour : YEL}" stroke="${equals ? PANEL : INK}" stroke-width="2"/>`;
  // The names at the ends of the curves, moved apart where they would cover each other.
  ends.sort((a, b) => a.y - b.y);
  for (let i = 1; i < ends.length; i++) if (ends[i].y - ends[i - 1].y < 17) ends[i].y = ends[i - 1].y + 17;
  for (const e of ends) words += `<div class="lab${e.first || equals ? " s" : ""}" style="left:${(e.x + 12).toFixed(0)}px;top:${Math.min(Math.max(e.y - 8, 0), h - 18).toFixed(0)}px;color:${e.colour === GREY ? SOFT : e.colour}">${esc(e.name)}</div>`;
  // What a mark says stands at the top, right of its line: left of it where the name at the end
  // of a curve is in the way, and a line lower where what another mark says is.
  const said = [];
  for (const m of marks) {
    const x = px(m.x), wide = 6.8 * m.says.length;
    const free = (from, y) => from > left
      && !ends.some(e => e.y - 8 < y + 18 && e.y + 9 > y && e.x + 12 < from + wide && e.x + 12 + 8 * e.name.length > from)
      && !said.some(s => s.y === y && s.from < from + wide + 8 && from < s.from + s.wide + 8);
    const places = [0, 1, 2].flatMap(line => [x + 6, x - 6 - wide].map(from => ({from, wide, y: top + 4 + 17 * line})));
    const at = places.find(p => free(p.from, p.y)) || places[0];
    said.push(at);
    const side = at.from < x ? `right:${(w - x + 6).toFixed(0)}px` : `left:${(x + 6).toFixed(0)}px`;
    words += `<div class="lab" style="${side};top:${at.y}px">${esc(m.says)}</div>`;
  }
  return `<div style="position:relative;width:${w}px;height:${h}px;flex-shrink:0">${svg}</svg>${words}</div>`;
}

// A small curve of the whole of something. With `share`, the values reach only that far across:
// the rest is still to come. `marks` are shares of the width where something changes. With
// `whole` it reaches down to nothing, as a chart does.
export function spark(values, w, h, colour, marks = [], share = 1, whole = false) {
  const ok = values.filter(real), ground = `<rect width="${w}" height="${h}" fill="${GROUND}"/>`;
  const lines = marks.map(m => `<path d="M${(m * w).toFixed(1)} 0V${h}" stroke="${GREY}" stroke-dasharray="3 3" fill="none"/>`).join("");
  if (ok.length < 2) return `<svg width="${w}" height="${h}" viewBox="0 0 ${w} ${h}">${ground}${lines}</svg>`;
  const lo = whole ? Math.min(0, ...ok) : Math.min(...ok), span = Math.max(...ok) - lo || 1, across = w * share / (values.length - 1);
  const d = line(values.map((_, i) => i), values, i => i * across, v => h - 4 - (v - lo) / span * (h - 8));
  return `<svg width="${w}" height="${h}" viewBox="0 0 ${w} ${h}">${ground}${lines}<path d="${d}" fill="none" stroke="${colour}" stroke-width="2"/></svg>`;
}

// How many of something there were at each gate of a track: a bar for each gate, numbered from
// 1, with its count above it.
export function strip(counts, w, h) {
  const most = Math.max(...counts, 1), each = w / counts.length, bar = Math.min(each - 8, 40), tall = h - 36;
  let svg = `<svg width="${w}" height="${h}" viewBox="0 0 ${w} ${h}" style="position:absolute;left:0;top:0"><path d="M0 ${h - 18.5}H${w}" stroke="${GREY}" fill="none"/>`, words = "";
  counts.forEach((n, i) => {
    const x = i * each + (each - bar) / 2, high = n / most * tall;
    if (n) svg += `<rect x="${x.toFixed(1)}" y="${(h - 19 - high).toFixed(1)}" width="${bar.toFixed(1)}" height="${high.toFixed(1)}" fill="${MAG}"/>`;
    const across = `left:${(i * each).toFixed(0)}px;width:${each.toFixed(0)}px;text-align:center`;
    words += `<div class="lab" style="${across};top:${h - 16}px">${i + 1}</div>`;
    words += `<div class="lab${n ? " s" : ""}" style="${across};top:${(h - 19 - high - 17).toFixed(0)}px">${n}</div>`;
  });
  return `<div style="position:relative;width:${w}px;height:${h}px;flex-shrink:0">${svg}</svg>${words}</div>`;
}

// Dots on two measures: `dots` are {x, y, colour, ring, name}. `lines` are {x, says}: times to
// beat, drawn upright.
export function scatter({w, h, dots, lines = [], xName, yName}) {
  const left = 56, right = 20, top = 28, bottom = 44, pw = w - left - right, ph = h - top - bottom;
  const xsAll = [...dots.map(d => d.x), ...lines.map(l => l.x)].filter(real), ysAll = dots.map(d => d.y).filter(real);
  if (!xsAll.length || !ysAll.length) return `<div style="width:${w}px;height:${h}px;background:${GROUND}"></div>`;
  const xs = ticks(Math.min(...xsAll), Math.max(...xsAll)), ys = ticks(Math.min(...ysAll), Math.max(...ysAll));
  const x0 = xs[0], x1 = xs[xs.length - 1], y0 = ys[0], y1 = ys[ys.length - 1];
  const px = x => left + (x - x0) / (x1 - x0 || 1) * pw, py = y => top + ph - (y - y0) / (y1 - y0 || 1) * ph;
  let svg = `<svg width="${w}" height="${h}" viewBox="0 0 ${w} ${h}" style="position:absolute;left:0;top:0"><rect x="${left}" y="${top}" width="${pw}" height="${ph}" fill="${GROUND}"/>`, words = "";
  for (const y of ys) {
    svg += `<path d="M${left} ${py(y).toFixed(1)}H${left + pw}" stroke="${FAINT}" fill="none"/>`;
    words += `<div class="lab" style="right:${w - left + 8}px;top:${(py(y) - 8).toFixed(0)}px">${tick(y)}</div>`;
  }
  for (const x of xs) {
    svg += `<path d="M${px(x).toFixed(1)} ${top}V${top + ph}" stroke="${FAINT}" fill="none"/>`;
    words += `<div class="lab" style="left:${(px(x) - 30).toFixed(0)}px;width:60px;text-align:center;top:${top + ph + 6}px">${tick(x)}</div>`;
  }
  // The words of an upright line stand at its foot: to its right, or to its left where the right
  // edge is near. `taken` is where words already are, each a line of 16 high.
  const taken = [];
  for (const l of lines) {
    const x = px(l.x), wide = 7.4 * l.says.length, toLeft = x > left + pw - 110;
    svg += `<path d="M${x.toFixed(1)} ${top}V${top + ph}" stroke="${INK}" stroke-width="2" stroke-dasharray="6 4" fill="none"/>`;
    taken.push({x: toLeft ? x - 6 - wide : x + 6, y: top + ph - 20, w: wide});
    words += `<div class="lab s" style="${toLeft ? `right:${(w - x + 6).toFixed(0)}px` : `left:${(x + 6).toFixed(0)}px`};top:${top + ph - 20}px">${esc(l.says)}</div>`;
  }
  const marks = dots.filter(d => real(d.x) && real(d.y)).map(d => ({...d, cx: px(d.x), cy: py(d.y)}));
  for (const m of marks) svg += `<circle cx="${m.cx.toFixed(1)}" cy="${m.cy.toFixed(1)}" r="${m.ring ? 8 : 6}" fill="${m.colour}" stroke="${m.ring ? MAG : PANEL}" stroke-width="${m.ring ? 4 : 1.5}"/>`;
  // A name goes where it covers no dot and no other words: right of its dot, left of it, above
  // it, below it, or off one of its corners, whichever is free first. If none is, where it
  // covers least.
  const inside = b => b.x >= left + 2 && b.x + b.w <= left + pw - 2 && b.y >= top + 2 && b.y + 16 <= top + ph - 2;
  const covers = b => marks.filter(m => m.cx > b.x - 8 && m.cx < b.x + b.w + 8 && m.cy > b.y - 8 && m.cy < b.y + 24).length
    + taken.filter(o => b.x < o.x + o.w && o.x < b.x + b.w && b.y < o.y + 16 && o.y < b.y + 16).length;
  for (const m of marks.filter(m => m.name)) {
    const wide = 7.8 * m.name.length + 4;
    const places = [
      {x: m.cx + 13, y: m.cy - 8}, {x: m.cx - 13 - wide, y: m.cy - 8},
      {x: m.cx - wide / 2, y: m.cy - 30}, {x: m.cx - wide / 2, y: m.cy + 14},
      {x: m.cx + 8, y: m.cy - 28}, {x: m.cx + 8, y: m.cy + 12},
      {x: m.cx - 8 - wide, y: m.cy - 28}, {x: m.cx - 8 - wide, y: m.cy + 12},
    ].map(p => ({...p, w: wide}));
    const within = places.filter(inside);
    const box = within.reduce((best, b) => covers(b) < covers(best) ? b : best, within[0] || places[0]);
    taken.push(box);
    words += `<div class="lab s" style="left:${box.x.toFixed(0)}px;top:${box.y.toFixed(0)}px">${esc(m.name)}</div>`;
  }
  words += `<div class="lab" style="left:${left}px;width:${pw}px;text-align:center;top:${top + ph + 24}px">${esc(xName)}</div>`;
  words += `<div class="lab" style="left:${left}px;top:6px">${esc(yName)}</div>`;
  return `<div style="position:relative;width:${w}px;height:${h}px;flex-shrink:0">${svg}</svg>${words}</div>`;
}
