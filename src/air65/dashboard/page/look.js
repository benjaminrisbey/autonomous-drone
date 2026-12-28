// From where, which way and through what a flight is looked at: as a plain camera does, or through
// the drone's own wide lens, which bends straight lines. Nothing here draws.
//
// The simulator's axes are north, east, down. The picture's are x, y up, z: north, up, east.

import {add, between, cross, dot, length, rotate, unit} from "./vectors.js";

export const PIXELS = [320, 240];  // of the drone's own camera
const LINES = 180;  // of them that the large view shows, the middle ones
export const VIEWS = ["Chase", "On board", "Around", "Above", "Trackside", "Free"];
const WIDE_DEG = 50, WALK_MPS = 3;
const [HIGH_M, BESIDE_M, EYES_M] = [4, 3.2, 1.3];  // over the track, beside it, and above the floor there
const ROUND = 1.12, WIDEST = 2.9;  // left free round a track, and how wide a view of it may get

export const up = ([north, east, down]) => [north, -down, east];
const less = (a, b) => add(a, b, -1);

// A look is {eye, ahead, right, below, whole, lens}: `whole` is how wide and high the picture is, in
// pixels of the drone's camera or for each metre ahead. A plain camera has a lens of zeros.
export function plain(eye, middle, shape, degrees = WIDE_DEG) {
  const ahead = unit(less(middle, eye)), high = 2 * Math.tan(degrees * Math.PI / 360);
  return towards(eye, ahead, unit(cross(ahead, [0, 1, 0])), [high * shape, high]);
}
const towards = (eye, ahead, right, whole) => ({eye, ahead, right, below: cross(ahead, right), whole, lens: [0, 0, 0, 0]});

// Just wide enough for all these spots, which are in the picture's axes.
function around(eye, ahead, right, spots, shape) {
  const below = cross(ahead, right), high = spots.reduce((most, spot) => {
    const way = less(spot, eye), far = Math.max(dot(way, ahead), .1);
    return Math.max(most, Math.abs(dot(way, below)) / far, Math.abs(dot(way, right)) / far / shape);
  }, .1) * 2 * ROUND;
  return towards(eye, ahead, right, [between(high, .2, WIDEST) * shape, between(high, .2, WIDEST)]);
}

// Through the drone's lens. `state` is where it is, and `lines` how many of the picture's are shown.
export function aboard(state, lens, shape, lines = LINES) {
  const tilt = lens.tilt_deg * Math.PI / 180, c = Math.cos(tilt), s = Math.sin(tilt), way = v => up(rotate(state.attitude, v));
  const scale = Math.hypot(...PIXELS) / (lens.diagonal_deg * Math.PI / 180);
  return {eye: up(state.position), ahead: way([c, 0, -s]), right: way([0, 1, 0]), below: way([s, 0, c]), whole: [lines * shape, lines], lens: [scale, lens.bend, lens.middle_x, lens.middle_y]};
}

// Where places of the world are in the picture, as shares of its width and height, and how straight
// ahead: 1 is right ahead, 0 a right angle off, and less than that is behind.
export function see(look, places) {
  const [scale, bend, ...middle] = look.lens;
  return places.map(place => {
    const way = less(up(place), look.eye), side = [dot(way, look.right), dot(way, look.below)], ahead = dot(way, look.ahead);
    const off = Math.max(1e-6, Math.hypot(...side)), straight = ahead / Math.hypot(off, ahead);
    if (!scale) return {x: .5 + side[0] / Math.max(ahead, 1e-6) / look.whole[0], y: .5 + side[1] / Math.max(ahead, 1e-6) / look.whole[1], ahead: straight};
    const angle = Math.atan2(off, ahead);
    let r = angle;
    for (let i = 0; i < 4; i++) r = between(r - (r * (1 + bend * r * r) - angle) / Math.max(.1, 1 + 3 * bend * r * r), 0, Math.PI);
    const [x, y] = [0, 1].map(k => .5 + (middle[k] + scale * r * side[k] / off - PIXELS[k] / 2) / look.whole[k]);
    return {x, y, ahead: straight};
  });
}

// A line through these places as it is in the picture, as an SVG path: only what is in front.
export function path(look, places, wide, high) {
  const least = look.lens[0] ? -.25 : .05;
  let d = "", pen = false;
  for (const p of see(look, places)) {
    if (p.ahead < least) { pen = false; continue; }
    d += `${pen ? "L" : "M"}${(p.x * wide).toFixed(1)} ${(p.y * high).toFixed(1)}`;
    pen = true;
  }
  return d;
}

const LOWEST_M = .05;  // for the eye on board: the scanned floor is not quite flat, and a drone that stands would look from under it

// Where the one who watches stands: in the drone, behind it, beside it, over the track or next to
// it, where they stay, or anywhere.
export class Viewpoint {
  constructor(view = VIEWS[0]) {
    this.view = view;
    this.spots = [[-1, 0, -1], [1, 1, 1]];  // what the views that stay have to show
    this.circles = {turn: -2.6, lift: .55, times: 1.3};  // the same round the middle of the track, freely
    this.stays = {Above: {turn: 0, times: 1}, Trackside: {turn: -.6, times: 1}};  // rad, and how much larger, or under 1 how much further off
    [this.turn, this.lift] = [.6, .35];  // rad: round the drone, or where the free one looks
    this.inside = eye => eye;  // the same place, or one on this side of the wall
    this.away = {Chase: .42, Around: 1.6};  // m
    [this.eye, this.middle] = [[-2, 1.5, 0], [0, 0, 0]];
    this.jumps = true;  // to its place, instead of gliding there
    this.shown = false;  // whether it was ever told what to watch
  }

  go(view) {
    if (view === "Free") {  // goes on from where it is looked from now
      const way = unit(less(this.middle, this.eye));
      [this.turn, this.lift] = [Math.atan2(way[2], way[0]), Math.asin(between(way[1], -1, 1))];
    } else if (this.view === "Free") this.lift = .35;
    [this.view, this.jumps] = [view, true];
  }

  // The track and all of the flight. A free one that begins with it has no place of its own yet.
  watch(places) {
    this.spots = places.map(up);
    if (this.view === "Free" && !this.shown) this.all();
    this.shown = true;
  }

  ends() { return [Math.min, Math.max].map(f => [0, 1, 2].map(i => this.spots.reduce((a, p) => f(a, p[i]), this.spots[0][i]))); }

  // Freely, from where all of the flight is in the picture.
  all() {
    const [low, high] = this.ends();
    this.middle = low.map((x, i) => (x + high[i]) / 2);
    this.eye = add(this.middle, [-.75, .55, -.45], between(1.1 * Math.hypot(high[0] - low[0], high[2] - low[2]), 3, 40));
    this.go("Free");
  }

  drag(across, down) {
    if (this.view === "Round") {
      this.circles.turn += .006 * across;
      this.circles.lift = between(this.circles.lift + .006 * down, .04, 1.5);
      return;
    }
    if (this.stays[this.view]) { this.stays[this.view].turn += .006 * across; return; }
    this.turn += .004 * across;
    this.lift = between(this.lift + (this.view === "Around" ? .004 : -.004) * down, -1.5, 1.5);
  }

  nearer(times) {
    const stays = this.view === "Round" ? this.circles : this.stays[this.view];
    if (stays) stays.times = between(stays.times * times, .15, 6);
    else if (this.away[this.view]) this.away[this.view] = between(this.away[this.view] / times, .2, 30);
    else if (this.view === "Free") this.eye = add(this.eye, this.look(), 3 * Math.log(times));
  }

  walk([ahead, right, over], seconds, quick) {
    if (!ahead && !right && !over) return false;
    if (this.view !== "Free") this.go("Free");
    const metres = (quick ? 3 : 1) * WALK_MPS * seconds, aside = [-Math.sin(this.turn), 0, Math.cos(this.turn)];
    this.eye = add(add(add(this.eye, this.look(), metres * ahead), aside, metres * right), [0, 1, 0], metres * over);
    return true;
  }

  look() { const flat = Math.cos(this.lift); return [flat * Math.cos(this.turn), Math.sin(this.lift), flat * Math.sin(this.turn)]; }

  // `back` is the flat way (north, east) that the drone came from, and `seconds` since the last look.
  from(state, lens, back, shape, seconds) {
    const here = up(state.position);
    if (this.view === "On board") {
      const look = aboard(state, lens, shape);
      look.eye = [here[0], Math.max(here[1], LOWEST_M), here[2]];
      [this.eye, this.middle, this.jumps] = [look.eye, add(look.eye, look.ahead), false];
      return look;
    }
    if (this.stays[this.view]) return this.stay(shape);
    if (this.view === "Round") return this.circle(shape);
    if (this.view === "Free") this.middle = add(this.eye, this.look());
    else if (this.view === "Around") {
      this.eye = add(here, this.look(), this.away.Around);
      this.eye[1] = Math.max(this.eye[1], .03);
      this.middle = here;
    } else {
      const away = this.away.Chase, wanted = [away * back[0], .35 * away, away * back[1]], old = less(this.eye, this.middle);
      const off = add(old, less(wanted, old), this.jumps ? 1 : 1 - Math.exp(-9 * seconds));  // it glides round the drone, and never loses it
      this.eye = add(here, off, length(wanted) / Math.max(length(off), 1e-6));
      this.middle = here;
    }
    this.jumps = false;
    return plain(this.eye, this.middle, shape);
  }

  // Round the middle of the track, as near as all of it is in the picture.
  circle(shape) {
    const {turn, lift, times} = this.circles, [low, high] = this.ends(), flat = Math.cos(lift), way = [flat * Math.cos(turn), Math.sin(lift), flat * Math.sin(turn)];
    this.middle = low.map((x, i) => (x + high[i]) / 2);
    const far = 1.200 * length(less(high, low)) / Math.min(1, shape);
    this.eye = add(this.middle, way, far / Math.min(times, 1));
    this.jumps = false;
    const ahead = unit(less(this.middle, this.eye)), right = unit(cross(ahead, [0, 1, 0])), wanted = add(this.middle, way, far);
    return towards(this.eye, ahead, right, around(wanted, ahead, right, this.spots, shape).whole.map(x => x / Math.max(times, 1)));
  }

  // From one place that doesn't follow the drone, as wide as the whole track needs. That place is in
  // the room, until one goes further off than that.
  stay(shape) {
    const {turn, times} = this.stays[this.view], [low, high] = this.ends(), middle = low.map((x, i) => (x + high[i]) / 2), way = [Math.cos(turn), 0, Math.sin(turn)];
    const over = this.view === "Above", reach = Math.hypot(high[0] - low[0], high[2] - low[2]) / 2;
    const wanted = over ? [middle[0], high[1] + HIGH_M, middle[2]] : add([middle[0], EYES_M, middle[2]], way, reach + BESIDE_M);
    const near = this.inside(wanted), off = add(middle, less(near, middle), 1 / Math.min(times, 1));
    [this.eye, this.middle, this.jumps] = [times < 1 ? [off[0], Math.max(off[1], .1), off[2]] : near, middle, false];
    const ahead = over ? [0, -1, 0] : unit(less(middle, this.eye)), right = over ? [-way[2], 0, way[0]] : unit(cross(ahead, [0, 1, 0]));
    return towards(this.eye, ahead, right, around(near, ahead, right, this.spots, shape).whole.map(x => x / Math.max(times, 1)));
  }

  // How much larger than they are drones are drawn, or from afar they could not be seen.
  get size() { return this.stays[this.view] || this.view === "Round" ? 2.5 : this.away[this.view] ? between(.9 * this.away[this.view], 1, 3) : this.view === "Free" ? 2.5 : 1; }
}
