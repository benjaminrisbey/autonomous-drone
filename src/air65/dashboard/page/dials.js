// What Flights and Fly both show of a drone at one moment: its tilt, its sticks, the gates of the
// lap and what its motors are told.

const RADIUS = 31, REACH = 24, STICK = 64;  // of the horizon, and how far a stick's dot goes on its square
const held = v => Math.max(-1, Math.min(1, v || 0));

// How it is tilted, in degrees: roll to the right, and pitch up.
export function horizon(roll, pitch) {
  const low = Math.max(-RADIUS + 1, Math.min(RADIUS - 1, pitch * .55)), half = Math.sqrt(RADIUS ** 2 - low ** 2).toFixed(1);
  return `<svg class="dial" viewBox="-32 -32 64 64" role="img" aria-label="Tilt"><circle r="${RADIUS}" fill="#3C5C8C"/><path transform="rotate(${(-roll).toFixed(1)})" d="M-${half} ${low.toFixed(1)}H${half}A${RADIUS} ${RADIUS} 0 ${low < 0 ? 1 : 0} 1 -${half} ${low.toFixed(1)}Z" fill="#5A4A38"/><circle r="${RADIUS}" fill="none" stroke="var(--over-line)" stroke-width="2"/><path d="M-19 0H-7M7 0H19M0 -2V2" stroke="var(--yellow)" stroke-width="3" stroke-linecap="round"/></svg>`;
}

// Where a stick is, from -1 to 1 to the right and up.
export const stick = (x, y, says) => `<svg class="dial" viewBox="0 0 ${STICK} ${STICK}" role="img" aria-label="${says}"><rect x="1" y="1" width="62" height="62" rx="8" fill="var(--page)" stroke="var(--edge)" stroke-width="1.5"/><path d="M32 6V58M6 32H58" stroke="var(--line)"/><circle cx="${(32 + held(x) * REACH).toFixed(1)}" cy="${(32 - held(y) * REACH).toFixed(1)}" r="6" fill="var(--accent)"/></svg>`;

// All three. `sticks` are roll, pitch, yaw, which go from -1 to 1, and the throttle, from 0.
export const dials = (tilt, [roll, pitch, yaw, throttle]) => `${horizon(tilt.roll, tilt.pitch)}${stick(yaw, 2 * throttle - 1, "Left stick: yaw, throttle")}${stick(roll, pitch, "Right stick: roll, pitch")}`;

const signed = x => `${x < -.5 ? "\u2212" : ""}${Math.abs(x).toFixed(0)}\u00b0`;
export const tilted = ({roll, pitch}) => `${signed(roll)}, ${signed(pitch)}`;

// The gates of a lap, each as [how it stands, what it says]: "g" for one that is behind it, "y" for
// the one that is next, and "n" for those to come.
export const gates = all => all.map(([look, says], i) => `<div class="${look}"><b>${i + 1}</b><span>${says}</span></div>`).join("");

// A name, a bar, and what it is.
export const level = (name, share, says, look = "") => `<div class="level"><span>${name}</span><div class="bar ${look}"><i style="width:${(100 * held(share)).toFixed(1)}%"></i></div><b>${says}</b></div>`;

// Betaflight counts the motors from the rear right.
export const MOTORS = [["Front left", 3], ["Front right", 1], ["Rear left", 2], ["Rear right", 0]];
export const motors = told => MOTORS.map(([name, m]) => level(name, told[m], `${(told[m] * 100).toFixed(0)} %`)).join("");
