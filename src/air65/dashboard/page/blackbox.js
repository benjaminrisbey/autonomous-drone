// A flight from Betaflight's blackbox, beside the same sticks in the simulator: how fast each
// turned, what their motors were told, and the path that the simulator's drone works out from it.

import {Run, length, rotate} from "./best-run.js";

const SIDE_S = 1.5;  // of the curves, before and after this moment
const AXES = ["Roll", "Pitch", "Yaw"];
const MOTORS = [["Front left", 3], ["Front right", 1], ["Rear left", 2], ["Rear right", 0]];  // Betaflight counts from the rear right
const VIEW_M = 1.6, TRAIL_S = 4;

export class Flown extends Run {
  constructor(told) {
    const none = told.rows.position.map(() => 0);
    super({...told, laps: [], best_laps: null, crossings: [], pictures: [], track: {pipes: [], joints: [], middle: [], across: [], upright: []}, rows: {...told.rows, air: none, gate: none, picture: none.map(() => -1)}, logged: true, kind: "log"});
    this.box = true;
    this.turning = told.rows.rate.map(length);
    this.most = [0, 1, 2].map(axis => Math.max(100, ...["rate", "sim_rate", "asked"].map(name => told.rows[name].reduce((m, r) => Math.max(m, Math.abs(r[axis])), 0))));
  }

  // Whether it was in the air, as its throttle says.
  flying(t) { return t >= this.told.air[0] && t <= this.told.air[1]; }

  // What was written down up to now, the last of it.
  event(t) { return this.told.events.findLast(([at]) => at <= t + 1e-9) ?? null; }
}

// The three turn rates round this moment: what was asked for, what the drone did, what the simulator did.
export function curves(run, time, wide = 1152, high = 576) {
  const {rows, dt} = run.told, now = run.frame(time), side = Math.round(SIDE_S / dt), from = Math.max(0, now - side), to = Math.min(run.frames - 1, now + side);
  const left = 74, top = 38, row = (high - top - 26) / 3, x = k => left + ((k * dt - time) / SIDE_S + 1) / 2 * (wide - left - 12);
  const parts = AXES.map((name, axis) => {
    const middle = top + row * (axis + .5), y = v => middle - v / run.most[axis] * (row / 2 - 12), round = Math.round(run.most[axis] / 50) * 50;
    const line = (values, look) => { let d = ""; for (let k = from; k <= to; k++) d += `${d ? "L" : "M"}${x(k).toFixed(1)} ${y(values[k][axis]).toFixed(1)}`; return `<path d="${d}" fill="none" stroke-linejoin="round" ${look}/>`; };
    return `<path d="M${left} ${middle.toFixed(1)}H${wide - 12}" stroke="var(--line)"/><text x="14" y="${(middle - 3).toFixed(1)}" font-size="16" font-weight="800" fill="var(--ink)">${name}</text><text x="14" y="${(middle + 15).toFixed(1)}" font-size="13" fill="var(--quiet)">±${round}</text>`
      + line(rows.asked, 'stroke="var(--grey)" stroke-width="1.5" stroke-dasharray="4 4"') + line(rows.sim_rate, 'stroke="var(--yellow)" stroke-width="4"') + line(rows.rate, 'stroke="var(--ink)" stroke-width="2"');
  }).join("");
  const nowX = x(time / dt).toFixed(1);
  return `<rect width="${wide}" height="${high}" fill="var(--panel)"/>${parts}<path d="M${nowX} ${top}V${high - 24}" stroke="var(--red)" stroke-width="2"/>`
    + [-1, 0, 1].map(s => `<text x="${x((time + s) / dt).toFixed(1)}" y="${high - 7}" text-anchor="middle" font-size="13" fill="var(--quiet)">${s ? `${s > 0 ? "+" : "−"}1 s` : "now"}</text>`).join("");
}

// What each motor is told, the drone's over the simulator's, and how fast it runs.
export function motors(run, i) {
  const {motors: real, sim_motors: sim, rpm} = run.told.rows;
  const bar = (share, colour) => `<div class="mbar"><i style="width:${(share * 100).toFixed(1)}%;background:${colour}"></i></div>`;
  return MOTORS.map(([name, m]) => `<div class="motor"><div class="mhead"><b>${name}</b><span>${rpm ? `${(rpm[i][m] / 1000).toFixed(1)} thousand rpm` : ""}</span></div>${real ? `<div class="mline"><span>Drone</span>${bar(real[i][m], "var(--ink)")}<b>${(real[i][m] * 100).toFixed(0)} %</b></div>` : ""}<div class="mline"><span>Simulator</span>${bar(sim[i][m], "var(--yellow)")}<b>${(sim[i][m] * 100).toFixed(0)} %</b></div></div>`).join("");
}

// The flight from behind and above, with the drone always in the middle: the path drifts too far to
// be shown in a room.
export function follow(context, run, time, wide, high, sharp, colours) {
  const c = context, i = run.frame(time), state = run.state(time), here = state.position, scale = Math.min(wide / 3, high) / VIEW_M / 1.15;
  const [ca, sa, ce, se] = [Math.cos(.6), Math.sin(.6), Math.cos(.42), Math.sin(.42)];
  const at = p => { const [n, e, d] = p.map((v, k) => v - here[k]), side = e * ca - n * sa, deep = n * ca + e * sa; return [wide / 2 + side * scale, high * .52 + (d * ce - deep * se) * scale]; };
  const draw = (points, colour, thick, closed) => { c.beginPath(); points.map(at).forEach(([x, y], k) => k ? c.lineTo(x, y) : c.moveTo(x, y)); if (closed) c.closePath(); c.strokeStyle = colour; c.lineWidth = thick; c.stroke(); };
  c.setTransform(sharp, 0, 0, sharp, 0, 0);
  c.clearRect(0, 0, wide, high);
  c.lineCap = c.lineJoin = "round";
  // The floor when it is near, or else a grid under the drone that moves past.
  const floor = Math.min(0, here[2] + 1), reach = 6, n0 = Math.round(here[0]), e0 = Math.round(here[1]);
  for (let k = -reach; k <= reach; k++) {
    draw([[n0 + k, e0 - reach, floor], [n0 + k, e0 + reach, floor]], colours.faint, 1);
    draw([[n0 - reach, e0 + k, floor], [n0 + reach, e0 + k, floor]], colours.faint, 1);
  }
  const from = Math.max(0, i - Math.round(TRAIL_S / run.told.dt)), trail = [...run.rows.position.slice(from, i), here].filter((_, k, all) => k % 2 === 0 || k === all.length - 1);
  draw(trail, colours.yellow, 4);
  const part = p => rotate(state.attitude, p).map((v, k) => v + here[k]), arm = .2, hubs = [[arm, arm, 0], [arm, -arm, 0], [-arm, -arm, 0], [-arm, arm, 0]];
  for (const k of [0, 1]) draw([part(hubs[k]), part(hubs[k + 2])], colours.ink, 5);
  hubs.forEach(([a, b], k) => {
    c.beginPath();
    for (let j = 0; j < 24; j++) c.lineTo(...at(part([a + .12 * Math.cos(j / 12 * Math.PI), b + .12 * Math.sin(j / 12 * Math.PI), 0])));
    c.closePath();
    c.globalAlpha = .6;
    c.fillStyle = colours.panel;
    c.fill();
    c.globalAlpha = 1;
    c.strokeStyle = k < 2 ? colours.yellow : colours.ink;
    c.lineWidth = 3.5;
    c.stroke();
  });
}
