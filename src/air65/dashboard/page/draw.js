// The colours and the small pieces that every screen uses, as in the ground station.
// Everything here makes text: no part of it needs a browser, so a test can run it.
// How a screen is laid out is in style.css, by the classes of what is made here. Only what a
// number decides is written on an element itself: how far a bar is filled, where a mark stands.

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

// A chart of curves over one horizontal measure, `w` by `h`. `lines` are {xs, ys, colour, width,
// name}: the first is drawn on top. It is the one being watched and has a dot at its end, unless
// `equals` says that the curves are of equal standing: then each ends in a dot of its own colour.
// Each has its name at its end, but where there are more than NAMED only the watched one has: all
// of them stand under the chart.
// `marks` are {x, says}: places along the bottom where something changes. With `whole` the chart
// reaches down to nothing, so that a small change looks as small as it is. The words are laid
// over the drawing, so that they are text of the page's own kind.
// A chart with little room across keeps it for its curves: it leaves out the names at their ends,
// what the marks say and the name of what runs along the bottom, all of which its screen says
// beside it.
const NAMED = 8, ROW = 17;  // how high a line of words is
export function chart({w, h, lines, xMax, marks = [], xName = "updates", equals = false, whole = false}) {
  const narrow = w < 560, left = narrow ? 50 : 56, right = narrow ? 20 : 150, top = 12, bottom = 28;
  const pw = w - left - right, ph = h - top - bottom;
  const all = lines.flatMap(l => l.ys.filter(real));
  if (!all.length) return `<div class="chart none" style="width:${w}px;height:${h}px">No numbers yet</div>`;
  const least = Math.min(...all), ys = ticks(whole ? Math.min(least, 0) : least, Math.max(...all), ph < 150 ? 3 : 5);
  const lo = ys[0], hi = ys[ys.length - 1] === lo ? lo + 1 : ys[ys.length - 1];
  const xs = ticks(0, xMax, narrow ? 3 : 4).filter(v => v <= xMax * 1.0001);
  const px = x => left + x / xMax * pw, py = y => top + ph - (y - lo) / (hi - lo) * ph;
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
  for (const e of ends) if (equals || e.first) svg += `<circle cx="${e.x.toFixed(1)}" cy="${e.y.toFixed(1)}" r="6" fill="${equals ? e.colour : YEL}" stroke="${equals ? PANEL : INK}" stroke-width="2"/>`;
  if (narrow) return `<div class="chart" style="width:${w}px;height:${h}px">${svg}</svg>${words}</div>`;
  // The names at the ends of the curves, the watched one's first: each as near its end as it can
  // stand without covering another. One that would stand far from its curve is left out.
  const named = [];
  for (const e of ends.reverse()) {
    const wide = 8 * e.name.length, beside = named.filter(n => n.x < e.x + wide && e.x < n.x + n.wide);
    const free = y => y > top - 1 && y < top + ph + 1 && beside.every(n => Math.abs(n.y - y) > ROW - 1);
    const places = [e.y, ...beside.flatMap(n => [n.y - ROW, n.y + ROW])].filter(free);
    const y = places.sort((a, b) => Math.abs(a - e.y) - Math.abs(b - e.y))[0];
    if (Math.abs(y - e.y) <= 3 * ROW) named.push({...e, y, wide});
  }
  for (const e of named) words += `<div class="lab e${e.first || equals ? " s" : ""}" style="left:${(e.x + 12).toFixed(0)}px;top:${Math.min(Math.max(e.y - 8, 0), h - 18).toFixed(0)}px;color:${e.colour === GREY ? SOFT : e.colour}">${esc(e.name)}</div>`;
  // What a mark says stands at the top, right of its line: left of it where the name at the end
  // of a curve is in the way, and a line lower where what another mark says is.
  const said = [];
  for (const m of marks) {
    const x = px(m.x), wide = 6.8 * m.says.length;
    const free = (from, y) => from > left
      && !named.some(e => e.y - 8 < y + 18 && e.y + 9 > y && e.x + 12 < from + wide && e.x + 12 + e.wide > from)
      && !said.some(s => s.y === y && s.from < from + wide + 8 && from < s.from + s.wide + 8);
    const places = [0, 1, 2].flatMap(line => [x + 6, x - 6 - wide].map(from => ({from, wide, y: top + 4 + ROW * line})));
    const at = places.find(p => free(p.from, p.y)) || places[0];
    said.push(at);
    const side = at.from < x ? `right:${(w - x + 6).toFixed(0)}px` : `left:${(x + 6).toFixed(0)}px`;
    words += `<div class="lab over" style="${side};top:${at.y}px">${esc(m.says)}</div>`;
  }
  return `<div class="chart" style="width:${w}px;height:${h}px">${svg}</svg>${words}</div>`;
}

// The start of a small drawing, `h` high and as wide as the room it is given: `w` is the width it
// is drawn at, which the page stretches.
const ground = (w, h) => `<svg class="spark" viewBox="0 0 ${w} ${h}" preserveAspectRatio="none" style="height:${h}px"><rect width="${w}" height="${h}" fill="${GROUND}"/>`;

// A small curve of the whole of something, `h` high and as wide as the room it is given: `w` is
// the width it is drawn at, which the page stretches. With `share`, the values reach only that
// far across: the rest is still to come. `marks` are shares of the width where something
// changes. With `whole` it reaches down to nothing, as a chart does.
export function spark(values, w, h, colour, marks = [], share = 1, whole = false) {
  const ok = values.filter(real), thin = `vector-effect="non-scaling-stroke"`;  // a line stays as thick as it is, however far it is stretched
  const lines = marks.map(m => `<path d="M${(m * w).toFixed(1)} 0V${h}" stroke="${GREY}" stroke-dasharray="3 3" fill="none" ${thin}/>`).join("");
  const open = `${ground(w, h)}${lines}`;
  if (ok.length < 2) return `${open}</svg>`;
  const lo = whole ? Math.min(0, ...ok) : Math.min(...ok), span = Math.max(...ok) - lo || 1, across = w * share / (values.length - 1);
  const d = line(values.map((_, i) => i), values, i => i * across, v => h - 4 - (v - lo) / span * (h - 8));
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
  // The words of an upright line stand at its foot: to its right, or to its left where they have
  // no room there and more here, and higher where other words are. `taken` is where words already
  // are, each a line of 16 high.
  const taken = [], written = b => taken.filter(o => b.x < o.x + o.w && o.x < b.x + b.w && b.y < o.y + 16 && o.y < b.y + 16).length;
  for (const l of lines) {
    const x = px(l.x), wide = 7.4 * l.says.length, toLeft = x + 6 + wide > left + pw && x > left + pw / 2;
    const box = {x: toLeft ? x - 6 - wide : x + 6, y: top + ph - 20, w: wide};
    while (written(box) && box.y > top + 17) box.y -= 17;
    svg += `<path d="M${x.toFixed(1)} ${top}V${top + ph}" stroke="${INK}" stroke-width="2" stroke-dasharray="6 4" fill="none"/>`;
    taken.push(box);
    words += `<div class="lab s over" style="${toLeft ? `right:${(w - x + 6).toFixed(0)}px` : `left:${(x + 6).toFixed(0)}px`};top:${box.y}px">${esc(l.says)}</div>`;
  }
  const marks = dots.filter(d => real(d.x) && real(d.y)).map(d => ({...d, cx: px(d.x), cy: py(d.y)}));
  for (const m of marks) svg += `<circle cx="${m.cx.toFixed(1)}" cy="${m.cy.toFixed(1)}" r="${m.ring ? 8 : 6}" fill="${m.colour}" stroke="${m.ring ? MAG : PANEL}" stroke-width="${m.ring ? 4 : 1.5}"/>`;
  // A name goes where it covers no dot and no other words: right of its dot, left of it, above
  // it, below it, or off one of its corners, whichever is free first. If none is, where it
  // covers least. A ringed dot's name has its place first. A name is left out where it would cover
  // words or, unless its dot is ringed, more than two dots.
  const inside = b => b.x >= left + 2 && b.x + b.w <= left + pw - 2 && b.y >= top + 2 && b.y + 16 <= top + ph - 2;
  const covers = b => marks.filter(m => m.cx > b.x - 8 && m.cx < b.x + b.w + 8 && m.cy > b.y - 8 && m.cy < b.y + 24).length + 10 * written(b);
  for (const m of marks.filter(m => m.name).sort((a, b) => !!b.ring - !!a.ring)) {
    const wide = 7.8 * m.name.length + 4;
    const places = [
      {x: m.cx + 13, y: m.cy - 8}, {x: m.cx - 13 - wide, y: m.cy - 8},
      {x: m.cx - wide / 2, y: m.cy - 30}, {x: m.cx - wide / 2, y: m.cy + 14},
      {x: m.cx + 8, y: m.cy - 28}, {x: m.cx + 8, y: m.cy + 12},
      {x: m.cx - 8 - wide, y: m.cy - 28}, {x: m.cx - 8 - wide, y: m.cy + 12},
    ].map(p => ({...p, w: wide}));
    const within = places.filter(inside);
    const box = within.reduce((best, b) => covers(b) < covers(best) ? b : best, within[0] || places[0]);
    if (written(box) || !m.ring && covers(box) > 2) continue;
    taken.push(box);
    words += `<div class="lab e s" style="left:${box.x.toFixed(0)}px;top:${box.y.toFixed(0)}px">${esc(m.name)}</div>`;
  }
  words += `<div class="lab c" style="left:${(left + pw / 2).toFixed(0)}px;top:${top + ph + 24}px">${esc(xName)}</div>`;
  words += `<div class="lab" style="left:${left}px;top:6px">${esc(yName)}</div>`;
  return `<div class="chart" style="width:${w}px;height:${h}px">${svg}</svg>${words}</div>`;
}
