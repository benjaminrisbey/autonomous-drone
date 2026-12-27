// How fast a drone turns, and what its motors do, at a moment of a flight and round it.

import {MOTORS} from "./dials.js";

const SIDE_S = 1.5;  // of the curves, before and after this moment
const AXES = ["Roll", "Pitch", "Yaw"];
const LEFT = 104;  // for the names, in pixels

const curve = colour => `stroke="var(--${colour})" stroke-width="1.8"`;
export const ASKED = curve("faint"), DRONE = curve("accent"), SIMULATED = curve("yellow");

// The fastest that any of these turn round each axis, which is as far as the curves go.
export const most = all => [0, 1, 2].map(axis => Math.max(100, ...all.map(rows => rows.reduce((m, r) => Math.max(m, Math.abs(r[axis])), 0))));

// The three turn rates round this moment. `lines` are [rows, look], the upmost last. `reading` are
// the rows whose rates stand there as numbers, and beside those, how far each curve goes.
export function curves(run, time, lines, reach, [wide, high], reading) {
  const {dt} = run.told, now = run.frame(time), side = Math.round(SIDE_S / dt), from = Math.max(0, now - side), to = Math.min(run.frames - 1, now + side);
  const row = high / 3, x = k => LEFT + ((k * dt - time) / SIDE_S + 1) / 2 * (wide - LEFT);
  const nowX = x(time / dt).toFixed(1);
  return AXES.map((name, axis) => {
    const middle = row * (axis + .5), y = v => middle - v / reach[axis] * (row / 2 - 4);
    const line = ([values, look]) => { let d = ""; for (let k = from; k <= to; k++) d += `${d ? "L" : "M"}${x(k).toFixed(1)} ${y(values[k][axis]).toFixed(1)}`; return `<path d="${d}" fill="none" stroke-linejoin="round" ${look}/>`; };
    const rate = `${Math.round(reading[now][axis])}\u00b0/s`.replace("-", "\u2212");
    return `<path d="M${LEFT} ${middle.toFixed(1)}H${wide}" stroke="var(--edge)"/><text x="0" y="${(middle - 3).toFixed(1)}" fill="var(--ink)">${name}</text><text x="0" y="${(middle + 15).toFixed(1)}" font-size="13" fill="var(--quiet)">${rate}</text><text x="${LEFT - 6}" y="${(middle - 3).toFixed(1)}" text-anchor="end" font-size="12" fill="var(--quiet)">\u00b1${Math.round(reach[axis] / 50) * 50}</text>`
      + lines.map(line).join("") + `<path d="M${nowX} ${(row * axis + 3).toFixed(1)}V${(row * (axis + 1) - 3).toFixed(1)}" stroke="var(--ink)"/>`;
  }).join("");
}

const bar = (share, look) => `<div class="bar ${look}"><i style="width:${(share * 100).toFixed(1)}%"></i></div>`;

// What each motor of a blackbox file is told, as they stand seen from above, over what the simulator
// tells its own, and how fast it runs.
export function compared({motors: real, sim_motors: sim, rpm}, i) {
  return MOTORS.map(([name, m]) => `<div class="motor"><div><span>${name}</span><span class="q">${rpm ? `${(rpm[i][m] / 1000).toFixed(1)} k rpm` : `${((real || sim)[i][m] * 100).toFixed(0)} %`}</span></div>${real ? bar(real[i][m], "") : ""}${bar(sim[i][m], "y")}</div>`).join("");
}
