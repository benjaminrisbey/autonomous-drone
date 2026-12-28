// What Flights and Fly both show of a drone at one moment: how it is turned, its sticks, the gates of
// the lap and what its motors are told.

import {esc} from "./draw.js";
import {bar, big} from "./plates.js";

const held = v => Math.max(-1, Math.min(1, v || 0));
export const minus = says => says.replace("-", "−");
export const degrees = x => minus(`${Math.round(x) || 0}°`);

// A row of small numbers, each under its name.
export const facts = some => `<div class="stats">${some.map(([name, value, unit = "", look = ""]) => `<div class="stat${look && ` ${look}`}"><span>${name}</span>${big(value, unit)}</div>`).join("")}</div>`;

// How it is turned and how fast it turns, in words, under the drone itself.
// `last` is what stands at the end: how fast it turns in all, in degrees a second, or a name with what it says.
export const turns = ({roll, pitch, yaw}, last) => `<div class="turns">${[["Roll", degrees(roll)], ["Pitch", degrees(pitch)], ["Yaw", yaw == null ? "–" : degrees(yaw)], Array.isArray(last) ? last : ["Turning", last == null ? "–" : `${degrees(last)}/s`]].map(([name, says]) => `<span><span class="q">${name}</span><b>${says}</b></span>`).join("")}</div>`;

// ---- The sticks. They are roll, pitch, yaw, which go from -1 to 1, and the throttle, from 0.

const SIDE = 80, REACH = SIDE * .4;
const GRID = Array.from({length: 7}, (_, i) => `M${(i + 1) * SIDE / 8} 38v4M38 ${(i + 1) * SIDE / 8}h4`).join("");
// Where one is on its square, with the way that it came.
function stick(way, says, off) {
  const at = way.map(([x, y]) => [SIDE / 2 + held(x) * REACH, SIDE / 2 - held(y) * REACH].map(v => v.toFixed(1))), [x, y] = at.at(-1);
  const came = at.slice(1).map((to, i) => `<path d="M${at[i].join(" ")}L${to.join(" ")}" stroke-width="${(1 + 2.500 * i / at.length).toFixed(1)}" stroke-opacity="${(.25 + .7 * i / at.length).toFixed(2)}"/>`).join("");
  return `<svg class="square" viewBox="0 0 ${SIDE} ${SIDE}" role="img" aria-label="${says}"><path d="M40 5V75M5 40H75" stroke="#4A4A48"/><path d="${GRID}" stroke="var(--dim)"/><g stroke="var(--violet)" stroke-linecap="round" fill="none">${came}</g>${off ? "" : `<path d="M40 40L${x} ${y}" stroke="var(--white)" stroke-width="2"/>`}<circle cx="${x}" cy="${y}" r="8" fill="var(--${off ? "dim" : "lime"})" stroke="var(--plate)" stroke-width="2"/></svg>`;
}
const level = (name, v, middle) => `<div class="level${middle ? " middle" : ""}"><div class="between"><span class="q">${name}</span><b>${middle && v > .005 ? "+" : ""}${minus(String(Math.round(100 * v) || 0))}</b></div><div class="thin"><i style="${middle ? `left:${50 + Math.min(0, 50 * held(v))}%;width:${Math.abs(50 * held(v)).toFixed(1)}%` : `width:${(100 * held(v)).toFixed(1)}%`}"></i></div></div>`;
// Both, as they were lately, the last now, and what they say. `off` where none are sent.
export function sticks(lately, off = false) {
  const [roll, pitch, yaw, throttle] = lately.at(-1);
  return `<div class="sticks">${stick(lately.map(s => [s[2], 2 * s[3] - 1]), "Left stick: yaw, throttle", off)}${stick(lately.map(s => [s[0], s[1]]), "Right stick: roll, pitch", off)}<div>${level("Throttle", throttle)}${level("Yaw", yaw, true)}${level("Pitch", pitch, true)}${level("Roll", roll, true)}</div></div>`;
}

// ---- The gates of a lap as arrows, one after the other, in as many rows as they need. Each is
// {colour, says, more}: the second line is there only where there is room. One without a colour is
// still to come.
export function gates(all) {
  const rows = all.length <= 5 ? 1 : all.length <= 14 ? 2 : 3;
  return `<div class="arrows rows-${rows}" style="--across:${Math.ceil(all.length / rows)}">${all.map(({colour, says, more = "", next}, i) => `<div class="arrow${colour ? ` ${colour}` : " to-come"}"${next ? ` aria-current="step"` : ""}><i></i><b class="big">${i + 1}</b><b>${esc(says)}</b>${rows < 3 && more ? `<span>${esc(more)}</span>` : ""}</div>`).join("")}</div>`;
}

// Betaflight counts the motors from the rear right.
export const MOTORS = [["Front left", 3], ["Front right", 1], ["Back left", 2], ["Back right", 0]];
export const motors = told => `<div class="motors">${MOTORS.map(([name, m]) => `<div><div class="between"><span class="q">${name}</span><b>${(100 * told[m]).toFixed(0)} %</b></div>${bar(told[m], "cyan")}</div>`).join("")}</div>`;
