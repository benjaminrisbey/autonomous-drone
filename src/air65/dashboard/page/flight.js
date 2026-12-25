// What there is to work out from a flight: where the drone is between two of its rows, how the laps
// stand, and what its joint finder made of a picture. Nothing here draws or knows of the page.

import {PIXELS, aboard, see} from "./look.js";
import {add, dot, length} from "./vectors.js";

export const [FOUND, MISSED, MISTAKEN] = [0, 1, 2];
const NEAR_PX = 12;  // from where a joint should be in the picture: then it is that joint
const CLOSE_M = .05;  // to a pipe: worth a word
const HOMING = ["flying back", "landing", "motors off"];  // after the laps, as a log calls it
export const PAD_M = {long: .2, wide: .032};  // half a stroke of the X where it stood and is to land

// How many steps a second one that is held takes, so many seconds after it began to run: ever more.
const PACES = {frames: [40, 400], fine: [100, 3000]}, FULL_S = 1;
export function quickly(seconds, fine) {
  const [slow, fast] = fine ? PACES.fine : PACES.frames;
  return slow * (fast / slow) ** Math.min(1, seconds / FULL_S);
}

export class Run {
  constructor(told) {
    this.told = told;
    this.rows = told.rows;
    this.frames = told.rows.position.length;
    this.seconds = (this.frames - 1) * told.dt;
    this.speeds = told.rows.velocity.map(length);
    this.gates = told.track.gates;
    this.crossings = told.crossings;  // when each lap began, and the last one ended
    this.logged = told.kind === "log";
    // The laps end before the run does, but a logged flight is looked at from the ground to its end.
    this.finish = this.logged ? this.seconds : told.crossings[told.laps.length];
    const end = Math.min(this.frames, Math.ceil(this.finish / told.dt) + 1), off = this.logged ? 0 : Math.floor(told.crossings[0] / told.dt);
    // One by one: a long flight has more numbers than a call takes.
    this.fastest = this.speeds.slice(0, end).reduce((a, b) => Math.max(a, b), 0);
    this.least = Math.max(0, told.rows.air.slice(off, end).reduce((a, b) => Math.min(a, b), Infinity));
    this.closest = Math.max(off, told.rows.air.findIndex((air, i) => i >= off && air <= this.least)) * told.dt;  // when that was
    this.knows = Boolean(told.rows.was);  // whether where it really was is known
    this.passes = [];  // which gate was flown through, and when
    for (let i = 1; i < this.frames; i++) if (told.rows.gate[i] !== told.rows.gate[i - 1]) this.passes.push({gate: told.rows.gate[i - 1], at: i * told.dt});
    this.arrivals = [];  // when each picture that was kept came
    for (let i = 0; i < this.frames; i++) if (told.rows.picture[i] >= 0 && told.rows.picture[i] !== (told.rows.picture[i - 1] ?? -1)) this.arrivals.push(i * told.dt);
    this.judged = new Map();
  }

  frame(t) { return Math.max(0, Math.min(this.frames - 1, Math.floor(t / this.told.dt + 1e-6))); }

  // Where the drone is at time t: a straight line between two rows. For a blackbox flight
  // `place` may be that of the simulator's drone, "sim_position".
  state(t, place = "position") {
    const rows = this.rows, at = Math.max(0, Math.min(this.frames - 1, t / this.told.dt)), i = Math.min(Math.floor(at), this.frames - 2), share = at - i;
    const between = name => { const a = rows[name][i], b = rows[name][i + 1]; return a.map((x, k) => x + (b[k] - x) * share); };
    const turned = place === "position" ? "attitude" : "sim_attitude", a = rows[turned][i], b = rows[turned][i + 1], same = dot(a, b) < 0 ? -1 : 1;
    const q = a.map((x, k) => x + (same * b[k] - x) * share), size = length(q);
    return {position: between(place), attitude: q.map(x => x / size), velocity: between("velocity")};
  }

  // The lap it is in, from 1; 0 before the first, and one more than there are after the last.
  lap(t) { return this.crossings.filter(x => x <= t + 1e-9).length; }

  // Whether that is after the last lap. A flight that was logged may end within one, so its last
  // crossing is a finish only if so many were planned.
  over(lap) { return this.logged ? this.told.planned > 0 && lap > this.told.planned : lap > this.told.laps.length; }

  // Whether it is on its way back to where it stood, or down there again.
  homing(t) { return this.logged && Boolean(this.told.home) && HOMING.includes(this.rows.phase[this.frame(t)]); }

  // The corners of the two strokes of the X on that spot. Nothing if the log doesn't say.
  pad() {
    if (!this.told.home) return [];
    const {at: [north, east], facing: [n, e]} = this.told.home, {long, wide} = PAD_M;
    return [1, -1].map(way => {
      const turn = Math.atan2(e, n) + way * Math.PI / 4, [c, s] = [Math.cos(turn), Math.sin(turn)];
      return [[long, wide], [long, -wide], [-long, -wide], [-long, wide]].map(([a, b]) => [north + a * c - b * s, east + a * s + b * c, 0]);
    });
  }

  // The laps flown by time t, and the best of them.
  laps(t) {
    const all = this.told.laps, lap = this.lap(t), done = all.slice(0, Math.max(0, lap - 1)), threes = done.slice(2).map((_, i) => done[i] + done[i + 1] + done[i + 2]);
    const least = times => times.length ? Math.min(...times) : null;
    const over = this.over(lap), now = lap === 0 ? null : over ? done.at(-1) : Math.max(0, t - this.crossings[lap - 1]);
    return {lap, now, last: done.at(-1) ?? null, best: least(done), three: least(threes), over};
  }

  // What became of each gate in this lap: when it was passed, in seconds of the lap, or null.
  passed(t) {
    const lap = this.lap(t), over = this.over(lap), from = lap ? this.crossings[over ? this.told.laps.length - 1 : lap - 1] : 0, out = Array(this.gates).fill(null);
    const until = over ? Math.min(t, this.crossings[this.told.laps.length]) : t;  // it may fly on after its laps
    if (lap) for (const {gate, at} of this.passes) if (at > from + 2 * this.told.dt && at <= until && (gate || !over)) out[gate] = at - from;
    return out;
  }

  // The last picture that has arrived by time t, and how old it is now, s.
  picture(t) {
    const i = this.frame(t), number = this.rows.picture[i];
    if (number < 0) return null;
    const picture = {...this.told.pictures[number], marks: this.marks(number)}, count = kind => picture.marks.filter(mark => mark[2] === kind).length;
    return {...picture, number, age: (i - picture.at) * this.told.dt, late: (picture.came - picture.at) * this.told.dt, found: count(FOUND), missed: count(MISSED), mistaken: count(MISTAKEN)};
  }

  // Through its camera when it took a picture: from where it was, or believed it was.
  taken(number) {
    const at = Math.max(0, Math.min(this.frames - 1, this.told.pictures[number].at));
    return aboard({position: this.rows.was?.[at] ?? this.rows.position[at], attitude: this.rows.attitude[at]}, this.told.lens, PIXELS[0] / PIXELS[1], PIXELS[1]);
  }

  // The joints of the track that it found in a picture.
  known(number) {
    const {joints} = this.told.track, found = this.marks(number).filter(mark => mark[2] === FOUND), at = see(this.taken(number), joints);
    return joints.filter((_, i) => at[i].ahead > 0 && found.some(([x, y]) => Math.hypot(at[i].x * PIXELS[0] - x, at[i].y * PIXELS[1] - y) < NEAR_PX));
  }

  // What its joint finder made of a picture: each mark is [x, y, FOUND, MISSED or MISTAKEN]. A
  // simulated run was told that. In a log there is only what was found, so here it is held against
  // the joints that should be in the picture from where the drone was, or believed it was.
  marks(number) {
    const picture = this.told.pictures[number];
    if (!this.logged) return picture.marks;
    if (!this.judged.has(number)) {
      const due = see(this.taken(number), this.told.track.joints).filter(p => p.ahead > 0).map(p => [p.x * PIXELS[0], p.y * PIXELS[1]]).filter(([x, y]) => x > 3 && x < PIXELS[0] - 3 && y > 3 && y < PIXELS[1] - 3);
      const near = ([a, b], [x, y]) => Math.hypot(a - x, b - y) < NEAR_PX;
      this.judged.set(number, [...picture.marks.map(([x, y]) => [x, y, due.some(p => near(p, [x, y])) ? FOUND : MISTAKEN]), ...due.filter(p => !picture.marks.some(m => near(p, m))).map(p => [...p, MISSED])]);
    }
    return this.judged.get(number);
  }

  // When something was written down, or a picture came, next before or after time t. With `ways` of
  // more than one either way, so many further. `fine` steps are of a millisecond.
  step(t, ways, fine = false) {
    if (fine) return Math.max(0, Math.min(this.seconds, (Math.round(t * 1000) + ways) / 1000));
    const there = this.arrivals.length ? this.arrivals : [0], n = Math.abs(ways) - 1;
    if (ways > 0) { const from = there.findIndex(x => x > t + 1e-6); return from < 0 ? this.seconds : there[from + n] ?? this.seconds; }
    return there[there.findLastIndex(x => x < t - 1e-6) - n] ?? 0;
  }

  // How long after the last row this moment is, in whole milliseconds: 0 on a row itself.
  filled(t) { return Math.round((t - this.frame(t) * this.told.dt) * 1000); }

  // Where it is to be looked at from behind: the flat way that it came from.
  back(t) {
    const place = this.rows.position, i = this.frame(t), rows = Math.max(1, Math.round(.25 / this.told.dt));
    for (let began = Math.max(0, i - rows); ; began = Math.max(0, began - rows)) {
      const way = [place[began][0] - place[i][0], place[began][1] - place[i][1]], far = Math.hypot(...way);
      if (far > .08) return way.map(x => x / far);
      if (!began) return [-1, 0];
    }
  }

  // The way that it came, of the last so many seconds.
  trail(t, seconds, name = "position") {
    const i = this.frame(t), from = Math.max(0, i - Math.round(seconds / this.told.dt));
    return [...this.rows[name].slice(from, i + 1).filter((_, k) => k % 2 === 0), this.state(t, name).position];
  }

  // The flight in words: {at, says, main} for all that happened, one after the other.
  get text() {
    if (this.words) return this.words;
    const {told, rows} = this, out = [], say = (at, says, main = false) => out.push({at, says, main});
    this.crossings.forEach((at, i) => i < told.laps.length || this.logged ? say(at, i ? `Lap ${i} took ${told.laps[i - 1].toFixed(2)} s. Lap ${i + 1} begins` : "Lap 1 begins", true) : say(at, `Lap ${i} took ${told.laps[i - 1].toFixed(2)} s, the last one`, true));
    for (const {gate, at} of this.passes) if (gate) say(at, `Through gate ${gate + 1}`);
    (rows.phase ?? []).forEach((phase, i) => { if (phase !== rows.phase[i - 1]) say(i * told.dt, `${phase[0].toUpperCase()}${phase.slice(1)}`, true); });
    for (const [at, says] of told.events ?? []) say(at, `${says[0].toUpperCase()}${says.slice(1)}`, true);
    if (!this.box) for (let i = 1, least = null; i < this.frames; i++) {
      const air = rows.air[i];
      if (air < CLOSE_M && rows.position[i][2] < -.1) { if (!least || air < rows.air[least]) least = i; }
      else if (least) { say(least * told.dt, `${Math.max(0, rows.air[least] * 100).toFixed(1)} cm from a pipe`); least = null; }
    }
    say(this.seconds, told.ended ? `End: ${told.ended}` : "End", true);
    return this.words = out.sort((a, b) => a.at - b.at);
  }

  // How far what it believes is from the truth, m, north and east and down.
  error(i) { return !this.knows ? null : add(this.rows.believed[i], this.rows.was[i], -1); }

  // Its tilt in degrees: roll to the right, and pitch up.
  tilt(t) {
    const [w, x, y, z] = this.state(t).attitude, deg = 180 / Math.PI;
    return {roll: Math.atan2(2 * (w * x + y * z), 1 - 2 * (x * x + y * y)) * deg, pitch: Math.asin(Math.max(-1, Math.min(1, 2 * (w * y - z * x)))) * deg};
  }

  // The edge of a gate's opening, in points all along it.
  outline(gate, each = 24) {
    const {middle, across, upright} = this.told.track, m = middle[gate], a = across[gate], u = upright[gate];
    const corners = [[-1, -1], [1, -1], [1, 1], [-1, 1]].map(([i, j]) => add(add(m, a, i), u, j));
    const edge = corners.flatMap((corner, i) => Array.from({length: each}, (_, k) => add(corner, add(corners[(i + 1) % 4], corner, -1), k / each)));
    return [...edge, edge[0]];
  }
}
