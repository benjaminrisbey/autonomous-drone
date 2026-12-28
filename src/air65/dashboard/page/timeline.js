// The whole flight as a line of time to jump in: what it did along the top, how fast it was as cells,
// how high it was as a line, and whether each picture and the radio link came in time.
//
// It is drawn once for each flight and size. What goes by with the time, the lit part and the line of
// this moment, is moved by the page.

import {esc} from "./draw.js";

const LEFT = 58, RIGHT = 12, TOP = 4, HIGH = 128;  // px
const CELL = 4.900, CELLS = 10;  // px that one is wide, and how many of them stand on each other
const BROKE = 236;  // px left free after the end of a flight that failed, for why
const NAMES = {look: "Looking", "slow lap": "Slow lap", race: "Race", "flying back": "Back", landing: "Landing", "motors off": "Off", "take-off": "Up", hover: "Hover"};
export const called = stage => stage.name.startsWith("Lap ") ? stage.name : NAMES[stage.name] || stage.name[0].toUpperCase() + stage.name.slice(1);

const LIT = [["green", "orange", "red"], ["violet", "orange", "red"]], DIM = [["#2E6B4B", "#7A5424", "#7A2A24"], ["#5C4A7C", "#7A5424", "#7A2A24"]];

// The rows of a flight: the two that are marks for each piece of time are graded 0, 1 or 2.
function rowsOf(run) {
  const {rows, told} = run;
  if (run.box) {
    const most = Math.max(1, ...(rows.amps ?? [1]));
    return {names: ["Turning", "Throttle", "Current", "Battery"], cells: run.turning, line: rows.sticks.map(s => s[3]), top: 1, marks: [rows.amps && (i => rows.amps[i] > .85 * most ? 2 : rows.amps[i] > .6 * most ? 1 : 0), rows.volts && (i => rows.volts[i] < 3 * told.cells ? 2 : rows.volts[i] < 3.3 * told.cells ? 1 : 0)]};
  }
  const high = rows.position.map(p => Math.max(0, -p[2])), flies = run.logged || told.pictures.length;
  return {names: ["Speed", "Height", "Video", "Radio"], cells: run.speeds, line: high, top: Math.max(.6, high.reduce((a, b) => Math.max(a, b), 0)), marks: [flies && (i => run.late(i)), rows.link && !told.simulated && (i => rows.link[i] < 50 ? 2 : rows.link[i] < 80 ? 1 : 0)]};
}

// Where a time of a flight is on it, and which time is at a place.
export function placed(run, wide) {
  const free = run.failed ? Math.min(BROKE, .35 * wide) : 0, across = wide - LEFT - RIGHT - free;
  return {x: t => LEFT + t / Math.max(.01, run.seconds) * across, at: x => (x - LEFT) / across * run.seconds, end: LEFT + across};
}

// `other` is a flight that it is compared with. Of `why` the first is said beside the end.
export function timeline(run, wide, {other = null} = {}) {
  const {names, cells, line, top, marks} = rowsOf(run), {x, end} = placed(run, wide), dt = run.told.dt, n = Math.max(1, Math.floor((end - LEFT) / CELL)), step = (end - LEFT) / n;
  const most = Math.max(.1, cells.reduce((a, b) => Math.max(a, b), 0)) * 1.04, frame = i => run.frame((i + .5) / n * run.seconds), y1 = 25, sh = 38;
  let speed = "";
  const graded = [[[], [], []], [[], [], []]];
  for (let i = 0; i < n; i++) {
    const f = cells[frame(i)] / most, left = (LEFT + i * step).toFixed(1);
    for (let j = 0; j < CELLS && (j + .4) / CELLS <= f; j++) speed += `M${left} ${(y1 + sh - (j + 1) * sh / CELLS).toFixed(1)}h3.900l-.8 3.100h-3.900z`;
    // The worst of what a cell stands for, so that none of it goes unseen.
    marks.forEach((grade, k) => { if (!grade) return; let worst = 0; for (let m = run.frame(i / n * run.seconds); m <= run.frame((i + 1) / n * run.seconds); m++) worst = Math.max(worst, grade(m)); graded[k][worst].push(`M${left} ${91 + 18 * k}h3.900l-2 9h-3.900z`); });
  }
  const every = Math.max(1, Math.floor(line.length / 400)), height = (some, scale) => some.map((v, i) => i % every ? "" : `${x(i * dt).toFixed(1)} ${(84 - v / scale * 17).toFixed(1)}`).filter(Boolean).join("L");
  const colours = (which, k) => graded[k].map((some, grade) => some.length ? `<path d="${some.join("")}" fill="${which === LIT ? `var(--${LIT[k][grade]})` : DIM[k][grade]}"/>` : "").join("");
  const drawn = height(line, top), against = other && other.speeds.map((v, i) => i % every ? "" : `${x(run.beside(i * other.told.dt, other)).toFixed(1)} ${(y1 + sh - Math.min(1, v / most) * sh).toFixed(1)}`).filter(Boolean).join("L");
  const stages = run.box ? [] : run.stages.map(({from, to}, i) => ({i, a: x(from), b: x(to) - 3})).filter(({a, b}) => b - a > 3);
  const words = stages.map(({i, a, b}) => { const says = called(run.stages[i]), short = says.replace("Lap ", ""), room = b - a; return `<span data-stage="${i}" style="left:${(a + 2).toFixed(1)}px;width:${(room + 2).toFixed(1)}px">${room > 7 * says.length + 10 ? esc(says) : room > 14 && short !== says ? short : ""}</span>`; }).join("");
  const none = [0, 1].map(k => marks[k] ? "" : `<path d="M${LEFT} ${95.500 + 18 * k}H${end.toFixed(1)}" stroke="#4A4A48" stroke-width="2" stroke-dasharray="3 5"/>`).join("");
  const broke = run.failed ? `<path d="M${(end + 6).toFixed(1)} 24H${wide - 12}V${HIGH - 10}H${(end + 6).toFixed(1)}z" fill="url(#broken)"/>` : "";
  return `<svg viewBox="0 0 ${wide} ${HIGH}" preserveAspectRatio="none" aria-hidden="true"><defs><linearGradient id="fast" gradientUnits="userSpaceOnUse" x1="0" x2="0" y1="${y1 + sh}" y2="${y1}"><stop offset="0" stop-color="var(--blue)"/><stop offset=".5" stop-color="var(--cyan)"/><stop offset="1" stop-color="var(--lime)"/></linearGradient><clipPath id="passed"><rect height="${HIGH}" width="0"/></clipPath><pattern id="broken" width="11.300" height="11.300" patternUnits="userSpaceOnUse" patternTransform="rotate(45)"><path d="M4 0V11.300" stroke="#5A1A14" stroke-width="8"/></pattern></defs>
<g><path d="${speed}" fill="#4A4A48"/><path d="M${drawn}" stroke="#7A7A77" stroke-width="2" fill="none"/>${colours(DIM, 0)}${colours(DIM, 1)}${none}${broke}</g>${against ? `<path d="M${against}" stroke="var(--lilac)" stroke-width="1.800" fill="none"/>` : ""}
<g clip-path="url(#passed)"><path d="${speed}" fill="url(#fast)"/><path d="M${drawn}" stroke="var(--orange)" stroke-width="2.500" fill="none"/>${colours(LIT, 0)}${colours(LIT, 1)}</g>
<g id="hand"><path d="M0 20V${HIGH}" stroke="var(--lime)" stroke-width="2.500"/><path d="M-7 20H7L0 30z" fill="var(--lime)"/></g></svg>${words}${names.map((name, i) => `<em style="top:${[29, 61, 79.500, 97.500][i] + 8}px">${name}</em>`).join("")}`;
}
