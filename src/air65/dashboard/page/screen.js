// A whole screen as text, from what the dashboard's program answered. `model` holds:
//   tab      which screen: now, runs, pilots, compare or wiki, or fly, of which nothing is
//            drawn here, but by fly.js
//   state    the answer to /state
//   watch    the key of the run that is watched
//   run      the answer to /run for that run (Now)
//   chosen   the answer to /run for the run chosen in the list (Runs)
//   pilots, compare   the answers to those addresses
//   picks    what was chosen on the screens: measure, track, across
//   copied   which command of the wiki was just copied
//   still    true where the screen is a picture, with nothing to choose from
// Nothing here needs a browser, so a test can draw every screen.

import {top} from "./top.js";
import {now} from "./now.js";
import {runs} from "./runs.js";
import {pilots} from "./pilots.js";
import {compare} from "./compare.js";
import {wiki} from "./wiki.js";

const VIEWS = {now, runs, pilots, compare, wiki, fly: () => ""};

export function screen(model) {
  return top(model) + (VIEWS[model.tab] || now)(model);
}
