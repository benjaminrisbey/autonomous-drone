// A small drawing of each track for lists: its pipes with the joints between them, and in a colour the
// way that is flown, which alone tells apart tracks that stand on the same pipes.

const SIZE = 40, EDGE = 3;  // of a drawing, and what stays free round it
const NEARER = .55;  // the way is drawn so much nearer to the pipes than it is, or they would be tiny

const named = title => `track-${title.replace(/\W+/g, "-")}`;  // the id of its drawing

// Seen from above one corner, with z up, and nothing gets smaller further off.
const flat = ([x, y, z]) => [(x + y) * .87, (x - y) * .42 - z * .95];

// The lines of a track as they fit in its drawing.
export function lines({pipes, guide}) {
  const across = [0, 1].map(i => { const at = pipes.flat().map(p => p[i]); return (Math.min(...at) + Math.max(...at)) / 2; });
  const near = ([x, y, z]) => [across[0] + (x - across[0]) * NEARER, across[1] + (y - across[1]) * NEARER, z];
  const way = [...guide, guide[0]].map(near).map(flat), stand = pipes.map(pipe => pipe.map(flat)), all = [...stand.flat(), ...way];
  const [left, top] = [0, 1].map(i => Math.min(...all.map(p => p[i]))), [right, bottom] = [0, 1].map(i => Math.max(...all.map(p => p[i])));
  const scale = (SIZE - 2 * EDGE) / Math.max(right - left, bottom - top);
  const put = ([x, y]) => `${((x - (left + right) / 2) * scale + SIZE / 2).toFixed(1)} ${((y - (top + bottom) / 2) * scale + SIZE / 2).toFixed(1)}`;
  const path = some => `M${some.map(put).join("L")}`;
  const joints = [...new Set(stand.flat().map(put))];
  return {pipes: stand.map(path).join(""), way: path(way), joints: joints.map(at => `M${at}h.01`).join("")};
}

// All drawings, to be put on the page once. `drawing` then shows one of them.
export function drawings(tracks) {
  return Object.entries(tracks).map(([title, track]) => {
    const drawn = lines(track);
    return `<symbol id="${named(title)}" viewBox="0 0 ${SIZE} ${SIZE}"><g fill="none" stroke-linejoin="round"><path d="${drawn.pipes}" stroke="var(--pipes,var(--edge))" stroke-width="1.700"/><path d="${drawn.way}" stroke="var(--way,var(--blue))" stroke-width="1.500"/><path d="${drawn.joints}" stroke="var(--joints,#E0409A)" stroke-width="3" stroke-linecap="square"/></g></symbol>`;
  }).join("");
}

export const drawing = title => `<svg class="pic" viewBox="0 0 ${SIZE} ${SIZE}" aria-hidden="true"><use href="#${named(title)}"/></svg>`;

// ---- A large one, for a poster: seen a little from above, with the way as one smooth line and at every
// joint the short pieces that hold the pipes.

const WIDE = 220, HIGH = 160, ROOM = 6;  // of it, and what stays free round it
const [TURN, LIFT] = [.52, .36];  // how far round the track and how far above it one stands
const HOLDS = .15, STEPS = 6;  // of a joint along each pipe, in gates, and pieces of the way between two of its points

const [cosT, sinT, cosL, sinL] = [Math.cos(TURN), Math.sin(TURN), Math.cos(LIFT), Math.sin(LIFT)];
const seen = ([x, y, z]) => { const deep = x * sinT - y * cosT; return [x * cosT + y * sinT, deep * sinL - z * cosL]; };
// A round of points as a curve through all of them.
function smooth(points) {
  const n = points.length, at = i => points[(i + n) % n], some = [];
  for (let i = 0; i < n; i++) {
    const [p, a, b, q] = [at(i - 1), at(i), at(i + 1), at(i + 2)];
    for (let k = 0; k < STEPS; k++) {
      const t = k / STEPS;
      some.push(a.map((v, j) => .5 * (2 * v + (b[j] - p[j]) * t + (2 * p[j] - 5 * v + 4 * b[j] - q[j]) * t * t + (3 * v - p[j] - 3 * b[j] + q[j]) * t ** 3)));
    }
  }
  return [...some, some[0]];
}
const PIPE_M = .6096;  // as long as a pipe is with its joints, which is what a track is told in
const CROSS = 6;  // of the cross where a flight came to its end, to each side

const line = (d, colour, width, more = "") => `<path d="${d}" stroke="${colour}" stroke-width="${width}"${more}/>`;
// The pipes of a track, their joints and a way between them. `nearer` draws the way together towards the
// middle, as it leads further out than the pipes and they would be small.
function framed(pipes, points, nearer) {
  const middle = [0, 1].map(i => { const at = pipes.flat().map(p => p[i]); return (Math.min(...at) + Math.max(...at)) / 2; });
  const way = points.map(([x, y, z]) => seen([middle[0] + (x - middle[0]) * nearer, middle[1] + (y - middle[1]) * nearer, z])), stand = pipes.map(pipe => pipe.map(seen)), all = [...stand.flat(), ...way];
  const [low, high] = [Math.min, Math.max].map(end => [0, 1].map(i => end(...all.map(p => p[i]))));
  const scale = Math.min((WIDE - 2 * ROOM) / (high[0] - low[0]), (HIGH - 2 * ROOM) / (high[1] - low[1]));
  const size = [0, 1].map(i => Math.round((high[i] - low[i]) * scale + 2 * ROOM));
  const put = p => p.map((v, i) => +((v - low[i]) * scale + ROOM).toFixed(1)), path = some => `M${some.map(p => put(p).join(" ")).join("L")}`;
  const holds = pipes.flatMap(([a, b]) => { const long = Math.hypot(...a.map((v, i) => b[i] - v)), to = (from, end) => from.map((v, i) => v + (end[i] - v) * Math.min(.5, HOLDS / long)); return [[a, to(a, b)], [b, to(b, a)]]; });
  return {
    way: way.length ? path(way) : "", end: way.length ? put(way.at(-1)) : null,
    stand: line(stand.map(path).join(""), "var(--pipes,var(--edge))", 3.600), holds: line(holds.map(some => path(some.map(seen))).join(""), "var(--joints,var(--pink))", 6, ` stroke-linecap="round"`),
    picture: lines => `<svg class="pic" viewBox="0 0 ${size.join(" ")}" aria-hidden="true"><g fill="none" stroke-linejoin="round">${lines}</g></svg>`,
  };
}
export function poster({pipes, guide}) {
  const {way, stand, holds, picture} = framed(pipes, smooth(guide), .8);
  return picture(line(way, "var(--way,var(--blue))", 2.400) + stand + holds);
}
// The same with the way that was really flown, which is told in m, with north, east and down. Where it
// `broke` off stands a cross.
export function flownOn({pipes}, flown, broke = false) {
  const {way, end, stand, holds, picture} = framed(pipes, flown.map(([x, y, z]) => [x / PIPE_M, -y / PIPE_M, -z / PIPE_M]), .86);
  const cross = broke && end ? line(`M${end[0] - CROSS} ${end[1] - CROSS}l${2 * CROSS} ${2 * CROSS}m0-${2 * CROSS}l-${2 * CROSS} ${2 * CROSS}`, "var(--red)", 4.500) : "";
  return picture(stand + holds + (way && line(way, "var(--way)", broke ? 2.800 : 1.600)) + cross);
}
