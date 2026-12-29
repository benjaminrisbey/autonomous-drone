// One track: a card for each training, with the two things that count of its pilot there. How many of
// its drones flew clean, as a bar in the colour of how sure that is, and how long three laps take,
// beside the best human. A training that has no result there has a card that says why.

import {count, esc, fix, percent, real, sure, tenth} from "./draw.js";
import {COLOURS, no} from "./held.js";
import {MOST_COMPARED, fresh} from "./narrowing.js";
import {standard} from "./now.js";
import {how} from "./order.js";
import {bar, cells, title} from "./plates.js";

// Why a training has no result on a track, in a few words: of one that is at it, what it is doing as
// Now says it. A detector finds the joints of the pipes in pictures: it is no pilot, and nothing flies it.
export function untested(r) {
  const flies = r.kind !== "detector";
  if (r.tests.length) { const on = r.tests.map(t => t.title); return `No test on this track. Tested on ${on.length > 3 ? `${on.slice(0, 2).join(", ")} and ${on.length - 2} more` : on.join(", ")}`; }
  if (r.waits) return "Waits for its turn";
  if (r.alive) {
    const at = r.share == null ? "" : ` at ${percent(r.share)}`;
    if (r.state === "testing") return `Being tested${r.left ? `, ${r.left} left` : ""}`;
    if (r.state === "starting" || r.state === "stalled" || r.state === "out of touch") return `${r.banner}${r.state === "starting" ? "" : at}`;
    return `Still learning${r.share == null ? "" : `, ${percent(r.share)}`}${r.left ? flies ? `, tested in ${r.left}` : `, ${r.left} left` : ""}`;
  }
  return how(r) === "cut" ? `Cut short${r.share == null ? "" : ` at ${percent(r.share)}`}` : how(r) === "failed" ? "Failed" : flies ? "Not tested" : "A detector: it is not flown";
}
// Up to so many tracks have a mark each on a card, apart from the next. More stand as one strip.
const APART = 16;
// Three laps against another time: by how much, and whether that is good.
export const pace = by => by == null ? "–" : `${fix(Math.abs(by), 2)} s ${by < 0 ? "faster" : "slower"}`;
export const toned = by => by < 0 ? "good" : by > 0 ? "bad" : "q";
// The day a training was last heard of, without the time of day: "today", "yesterday", "27 Dec".
export const day = r => String(r.heard ?? "").replace(/ \d\d:\d\d$/, "");

// `some` are the trainings in their order. Those of them that are `picked` wear their colours where
// they stand: a card that is ticked does not move away from under the hand. `on` is the one that is
// marked, `test(r)` what a training did on the track, `human` the best human's three laps there and
// `places` the place of each among all that flew it.
export function cards({some, picked, on, state, human, test, places}) {
  const card = r => {
    const t = test(r), i = picked.indexOf(r), ticked = i >= 0, is = r === on, by = t && real(human) ? t.run_s - human : null, full = !ticked && picked.length >= MOST_COMPARED;
    const top = `<div class="pc-top">${ticked ? no(i) : `<i class="place">${places.has(r) ? places.get(r) + 1 : ""}</i>`}<button class="whole" data-pilot="${esc(r.key)}"${is ? ` aria-current="true"` : ""}>${title(r.name)}</button>${standard(r, state)}<input type="checkbox" class="tick" data-tick="${esc(r.key)}" aria-label="Compare ${esc(r.name)}"${ticked ? " checked" : ""}${full ? ` disabled title="Up to ${MOST_COMPARED} at once"` : ""}></div>`;
    const every = r.tests.length > 1 ? `<div class="pc-every"><span${r.tests.length > APART ? ` class="many"` : ""}>${r.tests.map(o => `<i class="${sure(o.share)}${o === t ? " in" : ""}" title="${esc(o.title)}: ${tenth(o.share)} %"></i>`).join("")}</span><span>all ${count(r.tests.length)} tracks <b>${tenth(r.tests.reduce((sum, o) => sum + o.share, 0) / r.tests.length)} %</b></span></div>` : `<div class="pc-every"><span></span><span>this track only</span></div>`;
    const body = t ? `<div class="pc-fig" title="${count(t.finished)} of ${count(t.drones)} flew clean"><b class="big">${tenth(t.share)}</b><span>% flew clean</span></div>${bar(t.share, ticked ? COLOURS[i] : sure(t.share))}<div class="pc-fig laps"><b class="big">${fix(t.run_s, 2)}</b><span>s, three laps</span><span class="${toned(by)}">${pace(by)}</span></div>${every}`
      : `<p class="pc-none">${esc(untested(r))}</p>${r.alive && !r.waits ? cells(r.share) : ""}`;
    return `<div class="pc${is ? " on" : ""}${ticked ? ` held ${COLOURS[i]}` : ""}" data-row="${esc(r.key)}">${top}${body}<p class="pc-new cut">${r.alive || r.waits ? "" : `${esc(day(r))}, `}${r.parent ? `from ${esc(r.parent)}` : "from scratch"}${fresh(r) ? `: ${esc(fresh(r))}` : ""}</p></div>`;
  };
  return `<div class="scroll grid-of" data-keep="cards">${some.map(card).join("")}</div>`;
}
