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
