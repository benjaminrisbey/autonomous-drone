// What there is to work out from a kept run: where the drone is between two of its frames, what its
// lens makes of the world, and how the laps stand. Nothing here draws or knows of the page.

export const [FOUND, MISSED, MISTAKEN] = [0, 1, 2];
const WIDTH = 320, HEIGHT = 240;  // of the camera's own picture

const add = (a, b, k = 1) => a.map((x, i) => x + k * b[i]);
const cross = (a, b) => [a[1] * b[2] - a[2] * b[1], a[2] * b[0] - a[0] * b[2], a[0] * b[1] - a[1] * b[0]];
export const dot = (a, b) => a.reduce((sum, x, i) => sum + x * b[i], 0);
export const length = a => Math.sqrt(dot(a, a));

// A vector of the drone's axes in the world's, by its attitude [w, x, y, z], and the other way.
export function rotate([w, ...v], p) {
  const t = cross(v, p).map(x => 2 * x);
  return add(add(p, t, w), cross(v, t));
}
export const unrotate = ([w, x, y, z], p) => rotate([w, -x, -y, -z], p);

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
    this.knows = Boolean(told.rows.was);  // whether where it really was is known
    this.passes = [];  // which gate was flown through, and when
    for (let i = 1; i < this.frames; i++) if (told.rows.gate[i] !== told.rows.gate[i - 1]) this.passes.push({gate: told.rows.gate[i - 1], at: i * told.dt});
  }

  frame(t) { return Math.max(0, Math.min(this.frames - 1, Math.floor(t / this.told.dt + 1e-6))); }

  // Where the drone is at time t: a straight line between two frames, as its film was drawn.
  state(t) {
    const rows = this.rows, at = Math.max(0, Math.min(this.frames - 1, t / this.told.dt)), i = Math.min(Math.floor(at), this.frames - 2), share = at - i;
    const between = name => { const a = rows[name][i], b = rows[name][i + 1]; return a.map((x, k) => x + (b[k] - x) * share); };
    const a = rows.attitude[i], b = rows.attitude[i + 1], same = dot(a, b) < 0 ? -1 : 1;
    const q = a.map((x, k) => x + (same * b[k] - x) * share), size = length(q);
    return {position: between("position"), attitude: q.map(x => x / size), velocity: between("velocity")};
  }

  // The lap it is in, from 1; 0 before the first, and one more than there are after the last.
  lap(t) { return this.crossings.filter(x => x <= t + 1e-9).length; }

  // The laps flown by time t, and the best of them.
  laps(t) {
    const all = this.told.laps, lap = this.lap(t), done = all.slice(0, Math.max(0, lap - 1)), threes = done.slice(2).map((_, i) => done[i] + done[i + 1] + done[i + 2]);
    const least = times => times.length ? Math.min(...times) : null;
    // A flight that was logged may end within a lap, so its last crossing is no finish.
    const over = !this.logged && lap > all.length, now = lap === 0 ? null : over ? done.at(-1) : t - this.crossings[lap - 1];
    return {lap, now, last: done.at(-1) ?? null, best: least(done), three: least(threes), over};
  }

  // What became of each gate in this lap: when it was passed, in seconds of the lap, or null.
  passed(t) {
    const lap = this.lap(t), over = !this.logged && lap > this.told.laps.length, from = lap ? this.crossings[over ? this.told.laps.length - 1 : lap - 1] : 0, out = Array(this.gates).fill(null);
    if (lap) for (const {gate, at} of this.passes) if (at > from + 2 * this.told.dt && at <= t && (gate || !over)) out[gate] = at - from;
    return out;
  }

  // The last picture that has arrived by time t, and how old it is now, s.
  picture(t) {
    const i = this.frame(t), number = this.rows.picture[i];
    if (number < 0) return null;
    const picture = this.told.pictures[number], count = kind => picture.marks.filter(mark => mark[2] === kind).length;
    return {...picture, number, age: (i - picture.at) * this.told.dt, late: (picture.came - picture.at) * this.told.dt, found: count(FOUND), missed: count(MISSED), mistaken: count(MISTAKEN)};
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
    return corners.flatMap((corner, i) => Array.from({length: each}, (_, k) => add(corner, add(corners[(i + 1) % 4], corner, -1), k / each)));
  }

  // Where points of the world are in the film's sharp picture, as shares of its width and height,
  // and how straight ahead: 1 is right ahead, 0 a right angle off and less than that behind.
  see(points, state) {
    const lens = this.told.lens, film = this.told.film || {wide: 2, high: 1, lines: 180}, tilt = lens.tilt_deg * Math.PI / 180, c = Math.cos(tilt), s = Math.sin(tilt);
    const scale = Math.hypot(WIDTH, HEIGHT) / (lens.diagonal_deg * Math.PI / 180), down = film.lines, across = down * film.wide / film.high;
    return points.map(point => {
      const [x, y, z] = unrotate(state.attitude, add(point, state.position, -1)), side = [y, s * x + c * z], ahead = c * x - s * z;
      const off = Math.max(1e-6, Math.hypot(...side)), angle = Math.atan2(off, ahead);
      let r = angle;
      for (let i = 0; i < 4; i++) r = Math.min(Math.PI, Math.max(0, r - (r * (1 + lens.bend * r * r) - angle) / Math.max(.1, 1 + 3 * lens.bend * r * r)));
      const px = lens.middle_x + scale * r * side[0] / off, py = lens.middle_y + scale * r * side[1] / off;
      return {x: (px - (WIDTH - across) / 2) / across, y: (py - (HEIGHT - down) / 2) / down, ahead: ahead / Math.hypot(off, ahead)};
    });
  }
}

// Lines through the points that are in front of the lens. Those behind it would cross the picture.
export function path(points, wide, high, closed = true) {
  let d = "", pen = false;
  for (const p of closed ? [...points, points[0]] : points) {
    if (p.ahead < -.25) { pen = false; continue; }
    d += `${pen ? "L" : "M"}${(p.x * wide).toFixed(1)} ${(p.y * high).toFixed(1)}`;
    pen = true;
  }
  return d;
}
