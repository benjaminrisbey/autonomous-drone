// A whole screen as text, from what the dashboard's program answered. `model` holds:
//   tab      which screen: start, now, runs, pilots, results, compare or guide, or fly, of which
//            nothing is drawn here, but by fly.js
//   simple   whether it shows only what somebody new needs. Then `runs` is one training out of the
//            results, and `compare` two of them
//   skips    whether the first page is skipped the next time
//   state    the answer to /state
//   watch    the key of the run that is watched
//   run      the answer to /run for that run (Now and the first page)
//   chosen   the answer to /run for the run chosen in the list (Runs)
//   pilots, compare, guide   the answers to those addresses
//   picks    what was chosen on the screens: measure, track, across
//   still    true where the screen is a picture, with nothing to choose from
// Nothing here needs a browser, so a test can draw every screen.

import {answer} from "./answer.js";
import {top} from "./top.js";
import {now} from "./now.js";
import {runs} from "./runs.js";
import {pilots} from "./pilots.js";
import {compare} from "./compare.js";
import {guide} from "./guide.js";
import {now as nowSimple, one} from "./now-simple.js";
import {pair, results} from "./results.js";
import {start} from "./start.js";

const VIEWS = {now, runs, pilots, compare, guide};
const SIMPLE = {now: nowSimple, runs: one, results, compare: pair, guide: model => answer({says: "How a pilot learns to fly", simple: true}) + guide(model)};
const lost = `<p class="lost-it" role="status">No answer from the dashboard's program. This page asks again by itself.</p>`;

export function screen(model) {
  if (model.tab === "fly") return "";
  if (model.tab === "start") return start(model);
  if (!model.simple) return top(model) + (VIEWS[model.tab] || now)(model);
  return (model.state.lost ? lost : "") + (SIMPLE[model.tab] || nowSimple)(model);
}
