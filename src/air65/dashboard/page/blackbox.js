// A flight from Betaflight's blackbox, beside the same sticks in the simulator.

import {Run} from "./flight.js";
import {most} from "./motion.js";
import {length} from "./vectors.js";

export class Flown extends Run {
  constructor(told) {
    const none = told.rows.position.map(() => 0);
    super({...told, laps: [], best_laps: null, crossings: [], pictures: [], track: {pipes: [], joints: [], middle: [], across: [], upright: []}, rows: {...told.rows, air: none, gate: none, picture: none.map(() => -1)}, logged: true, kind: "log"});
    this.box = true;
    this.turning = told.rows.rate.map(length);
    this.most = most([told.rows.rate, told.rows.sim_rate, told.rows.asked]);
  }

  // Whether it was in the air, as its throttle says.
  flying(t) { return t >= this.told.air[0] && t <= this.told.air[1]; }

  // What was written down up to now, the last of it.
  event(t) { return this.told.events.findLast(([at]) => at <= t + 1e-9) ?? null; }
}
