// A training as somebody new needs it: a line that says how it is doing, the steps it goes through,
// whether it gets better, and how its pilot did in its test. The one at work is shown like this, and
// so is each of those in the results. `now.js` has all there is of one.

import {INK, esc, fix, count, real, box, pick, sized, chart} from "./draw.js";
import {answer, does} from "./answer.js";
import {percent, switcher} from "./now.js";
import {clean} from "./runs.js";

// How many of a hundred that is. 99.9 are not all of them.
export const in100 = share => Math.floor(100 * share + 1e-9);

// ---- How it is doing, by its state: the look of the line, what it says, and what else is needed.
const HOW = {
  waiting: run => ["", `${run.name} waits for its turn`, run.machine && `On ${run.machine}`],
  starting: run => ["", `${run.name} is starting`, "The first numbers come in a minute or two"],
  learning: run => ["", `${run.name} is learning`],
  "levelling off": run => ["", `${run.name} is learning`, "No better than ten minutes ago"],
  testing: run => ["", `${run.name} is being tested`],
  finished: run => ["go", `${run.name} has finished. ${run.tests.length ? `${in100(clean(run))} of 100 got round cleanly.` : "It wasn't tested."}`],
  stopped: run => ["wanted", `${run.name} stopped early`],
  ended: run => ["", `${run.name} is no longer running`],
  stalled: run => ["r", `${run.name} has gone silent`, run.tag],
  failed: run => ["r", `${run.name} ended with an error`],
  "out of touch": run => ["wanted", `No word from ${run.machine}`, `${run.name} goes on without it`]};

export function told(run) {
  const [look, says, more = ""] = (HOW[run.state] || HOW.ended)(run);
  return {look, says, more: more || ""};
}

// ---- The steps from start to end, and where it is among them.
function steps(run) {
  const settles = run.marks.find(mark => mark.settles)?.share, last = run.progress.find(row => row.name === "Training for")?.value;
  const all = [["starting", "Starting"], ["learning", "Learning"], settles != null && ["settling", "Settling"], (run.tests.length || run.state !== "finished" && run.kind === "pilot") && ["testing", "Testing"], ["finished", "Finished"]].filter(Boolean);
  const is = ["starting", "testing", "finished"].includes(run.state) ? run.state : run.state === "waiting" && !run.update ? "" : settles != null && run.share >= settles ? "settling" : "learning";
  const here = all.findIndex(([key]) => key === is), ill = ["failed", "stalled", "stopped"].includes(run.state);
  const says = run.state === "finished" ? last && `After ${last}` : is === "learning" || is === "settling" ? [percent(run.share), run.left && `${run.left} left`].filter(Boolean).join(", ") : "";
  return `<ol class="phases">${all.map(([, name], i) => `<li class="${i < here ? "past" : i > here ? "" : ill ? "here ill" : is === "finished" ? "here well" : "here"}"${i === here ? ` aria-current="step"` : ""}><b>${name}</b>${i === here && says ? `<span>${esc(says)}</span>` : ""}</li>`).join("")}</ol>`;
}

// ---- Whether it gets better.
// The time between two crashes, from how many there are a second: over a few lines of the log at
// once, because one alone may have none.
const AT_ONCE = 5;
const over = values => (values || []).map((_, i) => {
  const some = values.slice(Math.max(0, i + 1 - AT_ONCE), i + 1).filter(real), sum = some.reduce((a, b) => a + b, 0);
  return sum > 0 ? some.length / sum : null;
});
// What can be drawn: its key, its name, the numbers, how the last of them is written, and what it is of.
const CURVES = [
  {key: "crashes", name: "Time between crashes", of: run => over(run.series.crashes), says: v => `${fix(v, v < 10 ? 1 : 0)} s`, unit: "seconds"},
  {key: "gates", name: "Gates passed", of: run => run.series.gates, says: v => fix(v, 1), unit: "a second"},
  {key: "reward", name: "Points earned", of: run => run.series.reward, says: v => fix(v, 1), unit: "a second"},
  {key: "loss", name: "Mistakes", of: run => run.series.loss, says: v => fix(v, 3), unit: "lower is better"}];
export const between = run => over(run.series.crashes);
// Its curve over the time it trained, in minutes, or in hours where there are many. `lines` are as
// for chart(), but with `run` in place of the numbers across.
export function curveOf(lines, room, more = {}) {
  const hours = run => run.series.hours || [], ends = lines.map(({run}) => (hours(run).at(-1) || 0) + (run.alive && run.left_s || 0) / 3600);
  const long = Math.max(...ends) > 3, times = long ? 1 : 60;
  return chart({...room, lines: lines.map(({run, ...line}) => ({...line, xs: hours(run).map(h => h * times)})), xMax: Math.max(...ends) * times || 1, xName: long ? "hours" : "minutes", whole: true, ...more});
}
function better(run, picks, sizes) {
  const some = CURVES.filter(curve => run.series[curve.key]?.some(real)), it = some.find(curve => curve.key === picks.measure) || some[0];
  if (!it) return `<div class="p gets-better"><div class="h">Is it getting better?</div><div class="note">No numbers yet.</div></div>`;
  const ys = it.of(run), end = ys.findLast(real);
  return `<div class="p gets-better"><div class="h">Is it getting better?<span>${it.unit}</span></div>${some.length > 1 ? switcher(some, it.key) : ""}<div class="fit" data-fit="better">${curveOf([{run, ys, colour: INK, width: 4, name: it.says(end)}], sized(sizes, "better", 980, 420))}</div></div>`;
}

// ---- How its pilot did: a square for each of a hundred drones.
const human = track => track.records.find(record => record.who.startsWith("Best human"));
export function than(track, run_s) {
  const best = human(track);
  if (!best || !real(run_s)) return "";
  const s = best.s - run_s;
  return `<span class="${s > 0 ? "good" : ""}">${fix(Math.abs(s), 2)} s ${s > 0 ? "faster" : "slower"}</span>`;
}
function tested(run) {
  const tracks = run.tests.map(t => {
    const n = in100(t.share), best = human(t);
    return `<div><div class="hundred" role="img" aria-label="${n} of 100 drones">${Array.from({length: 100}, (_, i) => `<i class="${i < n ? "g" : ""}"></i>`).join("")}</div><b>${esc(t.title)}: ${n} clean</b><span>Three laps in <strong${best && t.run_s < best.s ? ` class="good"` : ""}>${fix(t.run_s, 2)} s</strong>${best ? `, best human ${fix(best.s, 2)} s` : ""}</span></div>`;
  }).join("");
  return `<div class="p did"><div class="h">Its test<span>of 100 drones, ${run.tests[0].laps} laps each</span></div><div class="scroll" data-keep="did">${tracks}</div></div>`;
}

// ---- What stands beside the curve: the test, or what goes on while there is none yet.
function goesOn(run) {
  const ill = run.checks.filter(check => !check.ok).map(check => `<div class="todo">${box(false)}<div><b>${esc(check.name)}</b><span>${esc(check.says)}</span></div></div>`).join("");
  const error = run.error.length ? `<div class="scroll code" data-keep="error">${esc(run.error.join("\n"))}</div>` : "";
  if (!ill && !error && !run.plain) return "";
  return `<div class="p goes"><div class="h">${error ? "The error" : run.alive ? "Right now" : "At the end"}</div>${error || `<p class="say">${esc(run.plain)}</p>${ill}`}</div>`;
}
function others(state, run) {
  const alive = state.runs.filter(r => r.alive && r.key !== run.key);
  return alive.length ? `<div class="p training"><div class="h">Also training<span>${alive.length}</span></div><div class="scroll" data-keep="others">${alive.map(r => pick({...r, tries: [], line: r.left ? `${r.left} left` : r.banner}, false, "watch", r.name, percent(r.share))).join("")}</div></div>` : "";
}
function next(state, run) {
  if (!run.tests.length) return "";
  const flies = state.race && [run.name, run.key].includes(state.race.made_by);
  return `<div class="p after"><div class="h">What next?</div>${flies ? does("g", "Practise with it", `data-tab="fly"`) : ""}${does("w", "Compare it with another", `data-tab="results" data-tick="${esc(run.key)}"`)}</div>`;
}

// The page of one training. `back` is whether it was opened from the results.
export function training(model, run, back) {
  const {state} = model, beside = back ? `<button class="helped" data-tab="results">All pilots</button>` : "";
  if (!run) return answer({says: state.runs.length ? "Reading" : "No trainings yet", more: state.runs.length ? "" : "One shows up here as soon as it starts", simple: true}) + `<div class="easy"></div>`;
  return answer({...told(run), simple: true, beside}) + steps(run) + `<div class="easy" id="one">${better(run, model.picks, model.sizes)}<div class="col">${run.tests.length ? tested(run) : goesOn(run)}${back ? "" : others(state, run)}${next(state, run)}</div></div>`;
}
export const now = model => training(model, model.run, false);
export const one = model => training(model, model.chosen, true);
