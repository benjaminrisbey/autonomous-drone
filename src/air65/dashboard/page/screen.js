// A whole screen as text, from what the dashboard's program answered. `model` holds:
//   tab      which screen: now, runs, pilots or compare, or fly, of which nothing is drawn
//            here, but by fly.js
//   state    the answer to /state
//   watch    the key of the run that is watched
//   run      the answer to /run for that run (Now)
//   pilots, compare   the answers to those addresses
//   picks    what was chosen on the screens: measure, track, across
//   lost     whether the program has stopped answering
// Nothing here needs a browser, so a test can draw every screen.

import {esc} from "./draw.js";
import {icon} from "./icons.js";
import {top} from "./top.js";
import {now} from "./now.js";
import {runs} from "./runs.js";
import {pilots} from "./pilots.js";
import {compare} from "./compare.js";

const VIEWS = {now, runs, pilots, compare};

export function screen(model) {
  if (model.tab === "fly") return "";
  // When no answer comes any more, it says since when: that of the last one.
  const lost = model.state.lost ? `<div class="lost bad" role="status">${icon("warn", "small")}No answer since ${esc(model.state.time)}. Trying again</div>` : "";
  return top(model.tab) + lost + (VIEWS[model.tab] || now)(model);
}
