// The bird's-eye view of a flight: where places are in it. It begins from above and aside, with
// everything in it, and can be turned, moved and zoomed. Nothing here draws.

import {add, between, cross, dot, unit} from "./vectors.js";

const [TURN, LIFT] = [196, 24].map(x => x * Math.PI / 180), FAR_M = 6.5;
const [LOWEST, HIGHEST] = [4, 89].map(x => x * Math.PI / 180), ZOOMS = [.4, 25];
const over = ([north, east, down]) => [north, east, -down];

export class Above {
  // Fits all these places into this much room. The view is round the middle of `core`.
  constructor(core, places, wide, high) {
    const spots = core.map(over), [low, top] = [Math.min, Math.max].map(f => [0, 1].map(i => spots.reduce((a, p) => f(a, p[i]), spots[0][i])));
    this.middle = [(low[0] + top[0]) / 2, (low[1] + top[1]) / 2, .5];
    [this.scale, this.shift] = [1, [0, 0]];
    this.look(TURN, LIFT);
    const all = places.map(p => this.at(p)), [x0, y0, x1, y1] = [[Math.min, 0], [Math.min, 1], [Math.max, 0], [Math.max, 1]].map(([f, i]) => all.reduce((a, p) => f(a, p[i]), all[0][i]));
    this.scale = Math.min(wide / Math.max(x1 - x0, 1e-6), high / Math.max(y1 - y0, 1e-6));
    this.shift = [wide / 2 - this.scale * (x0 + x1) / 2, high / 2 - this.scale * (y0 + y1) / 2];
    this.first = [this.scale, this.shift];
  }

  look(turn, lift) {
    [this.turned, this.lift] = [turn, between(lift, LOWEST, HIGHEST)];
    const flat = Math.cos(this.lift);
    this.ahead = [-Math.cos(turn) * flat, -Math.sin(turn) * flat, -Math.sin(this.lift)];
    this.right = unit([this.ahead[1], -this.ahead[0], 0]);
    this.up = cross(this.right, this.ahead);
    this.eye = add(this.middle, this.ahead, -FAR_M);
  }

  turn(across, down) { this.look(this.turned + across, this.lift + down); }
  move(across, down) { this.shift = add(this.shift, [across, down]); }

  // What is at this spot stays there.
  zoom(times, spot) {
    const scale = between(this.scale * times, ZOOMS[0] * this.first[0], ZOOMS[1] * this.first[0]);
    this.shift = this.shift.map((x, i) => spot[i] + scale / this.scale * (x - spot[i]));
    this.scale = scale;
  }

  back() { this.look(TURN, LIFT); [this.scale, this.shift] = this.first; }

  // From the left upper corner. Seen from above, east is to the right of north.
  at(place) {
    const way = add(over(place), this.eye, -1), ahead = Math.max(dot(way, this.ahead), .05);
    return [this.shift[0] - this.scale * dot(way, this.right) / ahead, this.shift[1] - this.scale * dot(way, this.up) / ahead];
  }
}
