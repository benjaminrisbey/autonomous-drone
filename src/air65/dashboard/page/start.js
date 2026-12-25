// The page for the first visit: the three parts of the site as three large boxes, each with a
// picture of what it is and one press to get there. simple.js decides when it is shown.

import {INK, esc, spark} from "./draw.js";
import {between} from "./now-simple.js";

const door = (to, picture, name, says, does, {small = "", first = false} = {}) =>
  `<a class="door${first ? " first" : ""}" href="${to}"><div class="shows">${picture}</div><div class="in"><h2>${name}${first ? "<em>Start here</em>" : ""}</h2><p>${says}</p><small>${esc(small)}</small><span class="does ${first ? "g" : "w"}"><b>${does}</b></span></div></a>`;

export function start(model) {
  const {state, run, skips} = model, pilots = state.runs.filter(r => r.tests.length).length, alive = state.runs.find(r => r.alive), last = state.latest;
  const learns = run ? spark(between(run), 600, 300, INK) : "";
  return `<div class="welcome"><h1>What would you like to do?</h1><div class="doors">
${door("/#tab=now", learns, "Training", "See how a pilot learns to fly.", alive ? "Watch it learn" : "See what it learnt", {small: alive ? `${alive.name} is learning now` : pilots ? `${pilots} pilot${pilots === 1 ? "" : "s"} trained` : ""})}
${door("/flights", `<img src="/page/flights.jpg" alt=""/>`, "Flights", "Watch a flight again in 3D.", "Watch a flight", {small: last ? last.best_s ? `Latest: three laps in ${last.best_s.toFixed(2)} s` : "" : "None yet"})}
${door("/#tab=fly", `<img src="/page/track.svg" alt=""/>`, "Fly", "Practise with a simulated drone, or fly the real one.", "Practise", {first: true})}
</div><label class="tick"><input type="checkbox" id="skip"${skips ? " checked" : ""}>Skip this page next time</label></div>`;
}
