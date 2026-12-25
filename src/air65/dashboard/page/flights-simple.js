// Flights for somebody who has never seen one: what the flight came to in one line, the flights in
// one list, and on the bar to jump in only what is worth a look. flights.js does the rest, as it
// does with everything shown. Nothing here needs a browser, so a test can draw it.

import {answer} from "./answer.js";
import {esc} from "./draw.js";
import {counted, ended, large} from "./fly-says.js";

// From where to look, by the names that look.js has.
export const FROM = {"On board": "On board", Chase: "Behind", Around: "Around", Above: "Above", Trackside: "Side", Free: "Free"};
export const SPEEDS = [["Slow", .25], ["Normal", 1], ["Fast", 2]];  // times as fast as it was flown

const HOVER = /^none, a hover/, HAND = "stopped by hand", LANDED = /^(landed|finished|end of recording)/;
const choice = (some, name, says) => `<div class="seg" role="group" aria-label="${says}">${some.map(([value, words, on]) => `<button class="${on ? "on" : ""}" data-${name}="${value}" aria-pressed="${on}">${words}</button>`).join("")}</div>`;

const flew = (laps, best_s, pilot) => best_s ? `Three laps in ${best_s.toFixed(2)} s` : laps ? large(counted(laps, "lap")) : HOVER.test(pilot) ? "A hover" : "No whole lap";

// What a flight came to: {says, more}.
export function told({told: flight, box, logged, gates}) {
  if (box) return {says: `${flight.file}, flight ${flight.number}`, more: "Yellow is the simulator, with the same sticks."};
  const {verdict, ending = {}, passed, slow, laps, best_s, pilot} = flight;
  const did = flew(slow ? Math.floor(passed / gates) : laps.length, best_s, pilot), known = verdict.parts.reduce((sum, part) => sum + (part.points === null ? 0 : part.most), 0);
  const end = !logged || LANDED.test(ending.what) ? ending.what === "landed" ? ", then it landed" : "" : ending.what === HAND ? ", then it was stopped" : ending.what === "crash" ? `, then it hit ${ending.into}` : ending.what ? `. ${ended(ending.what)}` : "";
  return {says: did + end, more: verdict.most ? `${verdict.points} of ${verdict.passed ? known : 100} points` : ""};
}

// The line at the top. `run` is the flight that is shown, or null, `there` how many there are or
// null while they are being read, and `trouble` why none can be shown.
export function top({run, there, trouble}) {
  if (run) return answer(told(run));
  if (trouble) return answer({look: "r", says: "This flight can't be read", more: "Reload the page to try again."});
  if (there === 0) return answer({says: "No flights yet", beside: `<a class="does g" href="/#tab=fly"><span><b>Practise</b></span></a>`});
  return answer({says: "Reading the flights"});
}

// Which flights the list shows, and what comes first. `shown` is as ordered() has it.
export function some(runs, {passed, by}) {
  const clean = runs.filter(r => r.passed).length, not = runs.filter(r => r.passed === false).length;
  return choice([["", `All ${runs.length}`, !passed], ["yes", `Clean ${clean}`, passed === "yes"], ["no", `Not clean ${not}`, passed === "no"]], "passed", "Which flights")
    + choice([["score", "Best first", by === "score"], ["date", "Newest first", by === "date"]], "by", "Order");
}

// Why a flight wasn't clean, without where that was.
const why = reason => reason.replace(/^laps done, landing failed: /, "").replace(/, gate \d+, lap \d+$/, "").replace(HAND, "stopped");

// The list itself, the flight of that key marked. Where they are of more than one track, each says which.
export function rows(flights, key) {
  const tracks = new Set(flights.map(r => r.track)).size > 1;
  return flights.map(r => {
    const more = [r.written.replace(",", ""), tracks && r.track.replace(/^.*, (?=Track)/, ""), r.passed === false && why(r.reason)].filter(Boolean).join(", ");
    return `<button class="run${r.key === key ? " on" : ""}" data-run="${esc(r.key)}"><span class="what"><b>${esc(r.kind === "blackbox" ? `${r.file}, flight ${r.number}` : flew(r.laps, r.best_s, r.pilot))}</b><span>${esc(more)}</span></span>${r.most ? `<b class="gained">${r.points}</b>` : ""}</button>`;
  }).join("");
}

// What is worth a look on the bar: where it came closest to a pipe, and how it ended. `bad` is what
// went wrong.
export function marks({told: flight, box, logged, least, closest, seconds}) {
  if (box) return [];
  const {ending = {}} = flight, crashed = ending.what === "crash", out = [];
  if (least < .05 && !(crashed && seconds - closest < 1)) out.push({at: closest, says: `${(100 * least).toFixed(0)} cm from a pipe`, bad: true});
  if (logged && ending.what && !/^(finished|end of recording)/.test(ending.what)) out.push({at: seconds, says: ending.what === "landed" ? "Landed" : crashed ? `Hit ${ending.into}` : ending.what === HAND ? "Stopped" : "Ended", bad: ending.what !== "landed"});
  return out;
}
