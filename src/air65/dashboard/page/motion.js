// How fast a drone turns, and what its motors do, at a moment of a flight and round it.

import {MOTORS} from "./dials.js";
import {bar} from "./plates.js";

const SIDE_S = 1.5;  // of the curves, before and after this moment
const AXES = ["Roll", "Pitch", "Yaw"];
const LEFT = 92;  // for the names, in pixels

const COLOURS = ["cyan", "pink", "orange"];  // of the three axes, for the drone itself
export const ASKED = `stroke="var(--white)" stroke-width="1.500" stroke-dasharray="2 4"`, SIMULATED = `stroke="var(--lilac)" stroke-width="1.800"`, DRONE = "";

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
    const line = ([values, look]) => { let d = ""; for (let k = from; k <= to; k++) d += `${d ? "L" : "M"}${x(k).toFixed(1)} ${y(values[k][axis]).toFixed(1)}`; return `<path d="${d}" fill="none" stroke-linejoin="round" ${look || `stroke="var(--${COLOURS[axis]})" stroke-width="2.200"`}/>`; };
    const rate = `${Math.round(reading[now][axis])}\u00b0/s`.replace("-", "\u2212");
    return `<path d="M${LEFT} ${middle.toFixed(1)}H${wide}" stroke="var(--grid)"/><text x="8" y="${(middle - 2).toFixed(1)}" fill="var(--${COLOURS[axis]})">${name}</text><text x="8" y="${(middle + 13).toFixed(1)}" fill="var(--white)">${rate}</text><text x="${LEFT - 6}" y="${(middle - 2).toFixed(1)}" text-anchor="end" fill="#8A8A87">\u00b1${Math.round(reach[axis] / 50) * 50}</text>`
      + lines.map(line).join("") + `<path d="M${nowX} ${(row * axis + 3).toFixed(1)}V${(row * (axis + 1) - 3).toFixed(1)}" stroke="var(--lime)" stroke-width="2"/>`;
  }).join("");
}

// What each motor of a blackbox file is told, as they stand seen from above, over what the simulator
// tells its own, and how fast it runs.
export function compared({motors: real, sim_motors: sim, rpm}, i) {
  return `<div class="motors large">${MOTORS.map(([name, m]) => `<div><div class="between"><span class="q">${name}</span><b>${rpm ? `${(rpm[i][m] / 1000).toFixed(1)} k rpm` : `${((real || sim)[i][m] * 100).toFixed(0)} %`}</b></div>${real ? bar(real[i][m], "cyan") : ""}${bar(sim[i][m], "lilac")}</div>`).join("")}</div>`;
}
