// A whole screen as text, from what the dashboard's program answered. `model` holds:
//   tab      which screen: now, runs, pilots, compare or guide, or fly, of which only the top bar is
//            drawn here, and the rest by fly.js
//   state    the answer to /state
//   watch    the key of the run that is watched
//   run      the answer to /run for that run (Now)
//   chosen   the answer to /run for the run chosen in the list (Runs)
//   pilots, compare, guide   the answers to those addresses
//   picks    what was chosen on the screens: measure, track, across
//   still    true where the screen is a picture, with nothing to choose from
// Nothing here needs a browser, so a test can draw every screen.

import {top} from "./top.js";
import {now} from "./now.js";
import {runs} from "./runs.js";
import {pilots} from "./pilots.js";
import {compare} from "./compare.js";
import {guide} from "./guide.js";

const VIEWS = {now, runs, pilots, compare, guide, fly: () => ""};

export function screen(model) {
  return top(model) + (VIEWS[model.tab] || now)(model);
}
