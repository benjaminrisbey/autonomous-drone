// A picture of which run went on from which: each stands at the day it ended and as high as its
// drones flew clean, and a line leads to it from the run it goes on from. The line of the one that is
// marked stands out, or the line to `end`, where the marked one is a step on the way to that one. One
// that was never tested stands at the foot, and one that still learns as high as the run it came from.

import {behind} from "./details.js";
import {FAINT, GROUND, LIME, LINE, brief, count, esc, leaning, percent, real, ticks} from "./draw.js";
import {clean, how} from "./order.js";

const DAY_S = 86400;
const LEFT = 42, RIGHT = 34, TOP = 20, BOTTOM = 34;

// Gives of a run itself and all the runs that it comes from, the nearest first. Of two runs with one
// name the one on the same machine counts.
export function tree(runs) {
  const named = Map.groupBy(runs, r => r.name), before = r => { const some = (named.get(r.parent) || []).filter(o => o !== r); return some.find(o => o.machine === r.machine) || some[0]; };
  return run => { const line = []; for (let r = run; r && !line.includes(r); r = before(r)) line.push(r); return line; };
}

export function family({w, h, runs, seen, on, end = on, groups, race}) {
  const up = tree(runs), known = runs.filter(r => real(r.heard_at) && !r.waits);
  if (!known.length) return "";
  const share = r => clean(r) ?? (r.alive ? up(r).slice(1).map(clean).find(real) ?? null : null), shares = known.map(share).filter(real);
  const from = Math.min(...known.map(r => r.heard_at)), to = Math.max(...known.map(r => r.heard_at), from + DAY_S), floor = Math.floor(Math.min(.9, ...shares) * 10 - .5) / 10;
  const pw = w - LEFT - RIGHT, ph = h - TOP - BOTTOM, px = at => LEFT + (at - from) / (to - from) * pw, py = s => TOP + (1 - s) / (1 - floor) * (ph - 16);
  const place = new Map(known.map(r => { const s = share(r); return [r, [px(r.heard_at), s == null ? TOP + ph - 4 : py(s)]]; })), own = end ? up(end) : [];
  let svg = `<svg width="${w}" height="${h}" viewBox="0 0 ${w} ${h}">`, words = "";
  for (const y of ticks(100 * floor, 100, h < 220 ? 3 : 4).filter(y => y <= 100 && y > 100 * floor)) {
    svg += `<path d="M${LEFT} ${py(y / 100).toFixed(1)}H${w - RIGHT / 2}" stroke="${LINE}" fill="none"/>`;
    words += `<div class="lab r" style="right:${w - LEFT + 8}px;top:${(py(y / 100) - 8).toFixed(0)}px">${y}</div>`;
  }
  // The days, as many as there is room for.
  const day = new Date(1000 * from), days = [];
  day.setHours(24, 0, 0, 0);
  for (; day / 1000 < to; day.setDate(day.getDate() + 1)) days.push(+day / 1000);
  const every = Math.ceil(days.length / Math.max(1, pw / 58));
  days.forEach((at, i) => {
    svg += `<path d="M${px(at).toFixed(1)} ${TOP}V${TOP + ph}" stroke="${LINE}" fill="none"/>`;
    if (i % every === 0) words += `<div class="lab c" style="left:${px(at).toFixed(0)}px;top:${h - 22}px">${new Date(1000 * at).toLocaleDateString("en-GB", {day: "numeric", month: days.length > 25 ? "short" : undefined})}</div>`;
  });
  // A line leaves one level and comes in level. `along` gives places all along it, about 4 px apart.
  const bent = (a, b) => { const [x0, y0] = place.get(a), [x1, y1] = place.get(b), mid = (x1 - x0) / 2; return [[x0, y0], [x0 + mid, y0], [x1 - mid, y1], [x1, y1]]; };
  const way = (a, b) => { const [p, q, r, s] = bent(a, b).map(([x, y]) => `${x.toFixed(1)} ${y.toFixed(1)}`); return `M${p}C${q} ${r} ${s}`; };
  const along = (a, b) => {
    const [p, q, r, s] = bent(a, b), n = Math.ceil((Math.abs(s[0] - p[0]) + Math.abs(s[1] - p[1])) / 4) + 1;
    return Array.from({length: n + 1}, (_, i) => { const t = i / n, u = 1 - t; return [0, 1].map(k => u * u * u * p[k] + 3 * u * u * t * q[k] + 3 * u * t * t * r[k] + t * t * t * s[k]); });
  };
  // Those that were never tested stand all along the foot. Lines down to each would hide the others.
  const pairs = known.map(r => [up(r)[1], r]).filter(([a, b]) => a && place.has(a) && (share(b) != null || own.includes(b)));
  for (const [a, b] of pairs.filter(([, b]) => !own.includes(b))) svg += `<path d="${way(a, b)}" stroke="${FAINT}" stroke-opacity="${seen.includes(b) ? .75 : .25}" stroke-width="1.300" fill="none"/>`;
  const lit = pairs.filter(([a, b]) => own.includes(b) && own.includes(a));
  for (const [a, b] of lit) svg += `<path d="${way(a, b)}" stroke="${LIME}" stroke-width="3" fill="none"/>`;
  if (on?.alive && place.has(on)) { const [x, y] = place.get(on); svg += `<path d="M${x.toFixed(1)} ${y.toFixed(1)}V${TOP + ph}" stroke="${LIME}" stroke-width="2" stroke-dasharray="3 4" fill="none"/>`; }
  const dots = known.map(r => {
    const [x, y] = place.get(r), colour = own.includes(r) ? LIME : `var(--${groups[r.group] || "indigo"})`, r_px = r === on ? 9 : 6, faded = seen.includes(r) ? "" : ` opacity=".25"`;
    if (share(r) == null) svg += `<path d="M${x - 5} ${y - 5}l10 10M${x + 5} ${y - 5}l-10 10" stroke="var(--${how(r) === "failed" ? "red" : "orange"})" stroke-width="2.500" fill="none"${faded}/>`;
    else if (r.alive) svg += `<path d="${leaning(x, y, r_px)}" fill="${GROUND}" stroke="${colour}" stroke-width="3"${faded}/>`;
    else svg += `<path d="${leaning(x, y, r_px)}" fill="${colour}" stroke="${GROUND}" stroke-width="1.500"${faded}/>`;
    const told = behind(`family-${r.key}`, [{name: "Flew clean", value: real(clean(r)) ? percent(clean(r)) : "not tested"}, {name: "Ended", value: r.alive ? "still learns" : brief(r.heard)}, ...r.parent ? [{name: "Goes on from", value: r.parent}] : []], r.key + (r.tries.length ? `: ${r.tries.filter(t => !t.startsWith("goes on")).join(", ")}` : ""));
    return `<button class="dot-of" data-line="${esc(r.key)}" aria-label="${esc(r.key)}" style="left:${x.toFixed(1)}px;top:${y.toFixed(1)}px"${told.marks.replace(` tabindex="0"`, ` tabindex="-1"`)}>${told.more}</button>`;
  }).join("");
  // The names of the marked one and of its line, each where it covers no other name, no run and no part
  // of that line: over the run or under it, or else beside it. One that has no such place has no name.
  // The marked one always has its name: among many runs it stands where it covers the fewest of them,
  // further off if it must, and never on its own line.
  const taken = [], line = lit.flatMap(([a, b]) => along(a, b));
  for (const r of [on, runs.find(r => r.name === race), ...own, ...known.filter(r => !up(r)[1])].filter((r, i, all) => r && place.has(r) && all.indexOf(r) === i)) {
    const [x, y] = place.get(r), wide = 8 * r.name.length + (r === on ? 30 : 4), high = r === on ? 26 : 16, within = left => Math.max(LEFT, Math.min(w - wide - 4, left)), mid = within(x - wide / 2);
    const inside = ([, top]) => top > 0 && top + high < h - BOTTOM + 16;
    const free = ([left, top]) => !taken.some(b => left < b.x + b.w + 6 && b.x < left + wide + 6 && top < b.y + b.h - 1 && b.y < top + high - 1);
    const covers = ([left, top]) => known.filter(o => { const [ox, oy] = place.get(o); return o !== r && ox > left - 6 && ox < left + wide + 6 && oy > top - 4 && oy < top + high + 4; }).length;
    const off = ([left, top]) => !line.some(([lx, ly]) => lx > left - 4 && lx < left + wide + 4 && ly > top - 3 && ly < top + high + 3);
    const after = within(x + 13), before = within(x - wide - 13);
    const near = [[mid, y - 30], [mid, y + 14], [mid, y - 46], [mid, y + 30], [after, y - 8], [before, y - 8], [after, y + 6], [after, y - 22], [before, y + 6], [before, y - 22]];
    const further = [[mid, y - 62], [mid, y + 46], [after, y - 38], [after, y + 22], [before, y - 38], [before, y + 22], [mid, y - 78], [mid, y + 62]];
    // Of two places that cover as many runs the nearer one is taken: it stands off rather than cover one.
    const least = () => [...near, ...further].map((at, i) => [covers(at) + (i < near.length ? 0 : .5), i, at]).filter(([, , at]) => inside(at) && off(at)).sort((a, b) => a[0] - b[0] || a[1] - b[1])[0]?.[2];
    const at = near.find(at => inside(at) && free(at) && off(at) && !covers(at)) ?? (r === on ? least() ?? [mid, y - 34] : null);
    if (!at) continue;
    const [from, top] = at;
    taken.push({x: from, y: top, w: wide, h: high});
    // Where the marked one's name had to stand off, a thin line leads from it to its run. The names
    // that follow keep off that line as they keep off the marked one's own.
    if (r === on && further.includes(at)) {
      const to = [Math.max(from + 8, Math.min(from + wide - 8, x)), top > y ? top : top + high], far = Math.hypot(to[0] - x, to[1] - y);
      svg += `<path d="M${(x + (to[0] - x) * 11 / far).toFixed(1)} ${(y + (to[1] - y) * 11 / far).toFixed(1)}L${to[0].toFixed(1)} ${to[1].toFixed(1)}" stroke="${LIME}" stroke-width="1.500" fill="none"/>`;
      for (let gone = 0; gone <= far; gone += 4) line.push([x + (to[0] - x) * gone / far, y + (to[1] - y) * gone / far]);
    }
    words += r === on ? `<b class="tagged" style="--of:${LIME};left:${from.toFixed(0)}px;top:${top.toFixed(0)}px">${esc(r.name)}</b>` : `<div class="lab${own.includes(r) ? " own" : ""}" style="left:${from.toFixed(0)}px;top:${top.toFixed(0)}px">${esc(r.name)}</div>`;
  }
  return `<div class="chart" style="width:${w}px;height:${h}px" role="group" aria-label="${count(known.length)} runs by when they ended and how many drones flew clean">${svg}</svg>${words}${dots}</div>`;
}
