// How fast a drone turns, and what its motors are told, at a moment of a flight and round it.

const SIDE_S = 1.5;  // of the curves, before and after this moment
const AXES = ["Roll", "Pitch", "Yaw"];
const MOTORS = [["Front left", 3], ["Front right", 1], ["Rear left", 2], ["Rear right", 0]];  // Betaflight counts from the rear right

export const ASKED = 'stroke="var(--grey)" stroke-width="1.5" stroke-dasharray="4 4"', DRONE = 'stroke="var(--ink)" stroke-width="2"', SIMULATED = 'stroke="var(--yellow)" stroke-width="4"';

// The fastest that any of these turn round each axis, which is as far as the curves go.
export const most = all => [0, 1, 2].map(axis => Math.max(100, ...all.map(rows => rows.reduce((m, r) => Math.max(m, Math.abs(r[axis])), 0))));

// The three turn rates round this moment. `lines` are [rows, look], the upmost last. `top` is left
// free over them. With `reading`, the rates of those rows stand there as numbers, else how far each
// curve goes.
export function curves(run, time, lines, reach, [wide, high], top, reading) {
  const {dt} = run.told, now = run.frame(time), side = Math.round(SIDE_S / dt), from = Math.max(0, now - side), to = Math.min(run.frames - 1, now + side);
  const low = reading && high - top < 134, foot = low ? 18 : 26, left = low ? 124 : 74;  // a low row has its name and number side by side
  const row = (high - top - foot) / 3, x = k => left + ((k * dt - time) / SIDE_S + 1) / 2 * (wide - left - 12);
  const parts = AXES.map((name, axis) => {
    const middle = top + row * (axis + .5), y = v => middle - v / reach[axis] * (row / 2 - 4);
    const line = ([values, look]) => { let d = ""; for (let k = from; k <= to; k++) d += `${d ? "L" : "M"}${x(k).toFixed(1)} ${y(values[k][axis]).toFixed(1)}`; return `<path d="${d}" fill="none" stroke-linejoin="round" ${look}/>`; };
    const below = reading ? `${Math.round(reading[now][axis])}\u00b0/s`.replace("-", "\u2212") : `\u00b1${Math.round(reach[axis] / 50) * 50}`;
    return `<path d="M${left} ${middle.toFixed(1)}H${wide - 12}" stroke="var(--line)"/><text x="${reading ? 0 : 14}" y="${(middle + (low ? 5 : -3)).toFixed(1)}" font-size="${low ? 14 : 16}" font-weight="800" fill="var(--ink)">${name}</text><text x="${low ? 48 : reading ? 0 : 14}" y="${(middle + (low ? 5 : 15)).toFixed(1)}" font-size="${low ? 14 : reading ? 15 : 13}" fill="var(${reading ? "--ink" : "--quiet"})">${below}</text>` + lines.map(line).join("");
  }).join("");
  const nowX = x(time / dt).toFixed(1);
  return `${parts}<path d="M${nowX} ${top}V${high - foot + 2}" stroke="var(--red)" stroke-width="2"/>`
    + [-1, 0, 1].map(s => `<text x="${x((time + s) / dt).toFixed(1)}" y="${high - (low ? 3 : 7)}" text-anchor="middle" font-size="13" fill="var(--quiet)">${s ? `${s > 0 ? "+" : "\u2212"}1 s` : "now"}</text>`).join("");
}

const bar = (share, colour) => `<div class="mbar"><i style="width:${(share * 100).toFixed(1)}%;background:${colour}"></i></div>`;
const percent = share => `${(share * 100).toFixed(0)} %`;

// What each motor is told, as they stand seen from above.
export const motors = told => MOTORS.map(([name, m]) => `<div class="motor"><div class="mhead"><b>${name}</b><b>${percent(told[m])}</b></div>${bar(told[m], "var(--yellow)")}</div>`).join("");

// The same of a blackbox file: the drone's over the simulator's, and how fast it runs.
export function compared({motors: real, sim_motors: sim, rpm}, i) {
  const line = (name, share, colour) => `<div class="mline"><span>${name}</span>${bar(share, colour)}<b>${percent(share)}</b></div>`;
  return MOTORS.map(([name, m]) => `<div class="motor"><div class="mhead"><b>${name}</b><span>${rpm ? `${(rpm[i][m] / 1000).toFixed(1)} thousand rpm` : ""}</span></div>${real ? line("Drone", real[i][m], "var(--ink)") : ""}${line("Simulator", sim[i][m], "var(--yellow)")}</div>`).join("");
}
