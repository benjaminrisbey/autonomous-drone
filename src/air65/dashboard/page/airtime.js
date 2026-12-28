// How long the simulated drones have flown in training, all of them together: a clock at the
// top of the pages. The program says where it stands, and how fast it goes while trainings run. Between two
// answers of the program heading.js has it go on.

import {count} from "./draw.js";

const DAY = 86400, YEAR = 365.25 * DAY;
const ALONE_MS = 10000;  // the longest that it goes on without an answer
const SLIP_S = 30;  // the trainings may be so far behind what was foreseen of them

// What it shows `since` ms after the program said where it stands, in seconds. Where it `showed`
// a little more than that already, it waits for the trainings and does not go back.
export function reads(told, since, showed = 0) {
  const now = told.s + told.a_second * Math.min(Math.max(since, 0), ALONE_MS) / 1000;
  return showed > now && showed - now < told.a_second * SLIP_S ? showed : now;
}

// That in years and days, or before the first year in days alone: [["24", "years"], ["102", "days"]].
export function faces(seconds) {
  const years = Math.floor(seconds / YEAR), days = Math.floor((seconds - years * YEAR) / DAY), said = (n, unit) => [count(n), n === 1 ? unit : unit + "s"];
  return [...years ? [said(years, "year")] : [], said(days, "day")];
}
