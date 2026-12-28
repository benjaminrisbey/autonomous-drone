// How long the simulated drones have flown in training, all of them together: a clock at the
// top of the pages. The program says where it stands, and how fast it goes while trainings run. Between two
// answers of the program heading.js has it go on.

import {count} from "./draw.js";

const DAY = 86400, YEAR = 365.25 * DAY;
const UNITS = [["year", YEAR], ["day", DAY], ["hour", 3600], ["minute", 60], ["second", 1]];
const ALONE_MS = 10000;  // the longest that it goes on without an answer
const SLIP_S = 30;  // the trainings may be so far behind what was foreseen of them

// What it shows `since` ms after the program said where it stands, in seconds. Where it `showed`
// a little more than that already, it waits for the trainings and does not go back.
export function reads(told, since, showed = 0) {
  const now = told.s + told.a_second * Math.min(Math.max(since, 0), ALONE_MS) / 1000;
  return showed > now && showed - now < told.a_second * SLIP_S ? showed : now;
}

// That in the four largest units there are: [["24", "years"], ["102", "days"], ["07", "hours"], ["41", "minutes"]].
// Those under a day go by too fast for an "s" to come and go.
export function faces(seconds) {
  const first = seconds < YEAR ? 1 : 0;
  let left = Math.floor(seconds);
  return UNITS.slice(first, first + 4).map(([unit, size]) => {
    const n = Math.floor(left / size);
    left -= n * size;
    return size < DAY ? [String(n).padStart(2, "0"), unit + "s"] : [count(n), n === 1 ? unit : unit + "s"];
  });
}
