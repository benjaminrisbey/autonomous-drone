// What stands behind the numbers of a test: more of each one, shown while a pointer rests on its
// box or the keyboard is on it, and by a tap where there is no pointer.

import {esc, fix, count, nearest, real, kv, shown} from "./draw.js";

const apart = (s, less, more) => `${fix(Math.abs(s), 2)} s ${s < 0 ? less : more}`;
const laps = (s, n) => real(s) ? `${fix(s / n, 2)} s a lap` : "";
const row = (name, value) => value ? [{name, value}] : [];
const both = (a, b, says) => real(a) && real(b) ? says(a - b) : "";

// The rows of each of the four boxes of a track, as now.js draws them. `t` is a track of the
// answer to /run. What a training of before 26 December 2026 did not save is left out.
export function details(t) {
  const more = t.details, standard = t.standard, human = t.records.length ? t.records[0].s : null, timed = t.laps_timed;
  const than = standard ? `Against ${standard.name}, standard pilot` : "";
  const against = (mine, theirs) => both(mine, theirs, s => Math.abs(s) < 0.005 ? "the same" : apart(s, "faster", "slower"));
  const share = a => 100 * a.finished / a.drones, unfinished = t.drones - t.finished;
  const points = standard ? share(t) - share(standard) : 0;
  const went = finished => finished ? `flew all ${t.laps} laps` : "didn't finish";
  return [
    [
      ...row("Finished", `${fix(share(t), 1)} %`),
      ...row("Didn't finish", count(unfinished)),
      ...more && unfinished ? [
        ...row("Crashed", count(more.crashed)),
        ...row("Lost their way", count(unfinished - more.crashed)),
        ...row("In their first lap", count(more.first_lap)),
        ...row("Most on the way to", more.gate ? `gate ${more.gate}, ${count(more.at_gate)} of them` : ""),
      ] : [],
      ...row(than, standard && (Math.abs(points) < 0.05 ? "as many" : `${fix(Math.abs(points), 1)} in 100 ${points > 0 ? "more" : "fewer"}`)),
    ],
    [
      ...row("On average", laps(t.run_s, timed)),
      ...row("Against the best human", against(t.run_s, human)),
      ...more && more.human_s && t.finished ? row("Faster than the best human", `${count(more.beat_human)} of ${count(t.finished)}`) : [],
      ...more && real(more.quarter_s) ? [
        ...row("Half of them took", `${fix(more.quarter_s, 2)} to ${fix(more.three_quarters_s, 2)} s`),
        ...row("The slowest took", `${fix(more.slowest_s, 2)} s`),
      ] : [],
      ...row(than, standard && against(t.run_s, standard.run_s)),
    ],
    [
      ...row("On average", laps(t.best_run_s, timed)),
      ...more && more.fastest_laps_s.length ? [
        ...row("Its laps", more.fastest_laps_s.map(s => fix(s, 2)).join(", ") + " s"),
        ...row("That drone", went(more.fastest_finished)),
      ] : [],
      ...row("Against the middle drone", against(t.best_run_s, t.run_s)),
      ...row("Against the best human", against(t.best_run_s, human)),
      ...row(than, standard && against(t.best_run_s, standard.best_run_s)),
    ],
    [
      ...more && more.best_lap ? [
        ...row("Which lap", `${more.best_lap} of ${t.laps}`),
        ...row("Top speed in it", `${fix(more.best_lap_mps, 1)} m/s`),
        ...row("That drone", went(more.best_lap_finished)),
      ] : [],
      ...row("Top speed of any drone", real(t.fastest_mps) ? `${fix(t.fastest_mps, 1)} m/s` : ""),
      ...row("Best human, on average", laps(human, timed)),
      ...row(than, standard && against(t.best_lap_s, standard.best_lap_s)),
    ],
  ];
}

const BACK_H = 1 / 6;  // ten minutes of training
const RIVALS = 3;  // other runs at most that a number is held against

// How far a number has gone in the last ten minutes of training, and whether that is good: {by, good},
// or null where that is not known yet.
export function gone(run, key) {
  const m = run.measures.find(x => x.key === key), {hours = []} = run.series, values = run.series[key] || [];
  const known = values.map((_, i) => i).filter(i => real(values[i])), end = known.at(-1), before = known.filter(i => hours[i] <= hours[end] - BACK_H).pop();
  if (!m || before == null) return null;
  const by = values[end] - values[before], says = shown(Math.abs(by), m.digits);
  if (!Number(says)) return {by: "level", good: null};
  return {by: `${by < 0 ? "−" : "+"}${says}`, good: m.better ? by > 0 === (m.better === "higher") : null};
}

// What stands behind one of the numbers of this moment: what it means, how it was before, and how
// the runs that are shown beside this one stood at the same update.
export function lately(run, key) {
  const m = run.measures.find(x => x.key === key), {update = [], hours = []} = run.series, values = run.series[key] || [];
  const known = values.map((_, i) => i).filter(i => real(values[i]));
  if (!m || !known.length) return {says: m ? m.says : "", rows: []};
  const say = v => shown(v, m.digits), end = known[known.length - 1], now = real(run.now[key]) ? run.now[key] : values[end];
  const best = known.reduce((a, b) => (m.better === "lower" ? values[b] < values[a] : values[b] > values[a]) ? b : a);
  const before = known.filter(i => hours[i] <= hours[end] - BACK_H).pop();
  const gates = run.now.gates, crashes = run.now.crashes;
  const others = run.beside.flatMap(o => {
    const its = o.series[key] || [], i = nearest(o.series.update, its, update[end]);
    return i < 0 ? [] : [{name: `${o.name} at this update`, value: say(its[i])}];
  });
  return {says: m.says, rows: [
    ...key === "gates" && gates > 0 ? row("One gate every", `${fix(1 / gates, 2)} s`) : [],
    ...key === "crashes" && crashes > 0 ? [...row("One crash every", `${fix(1 / crashes, 0)} s`), ...row("Gates between two crashes", count(gates / crashes))] : [],
    ...m.better ? row(m.better === "lower" ? "Lowest so far" : "Highest so far", `${say(values[best])}, at update ${count(update[best])}`) : [],
    ...before != null && real(now) ? row("Ten minutes of training ago", say(values[before])) : [],
    ...row("At its first line", say(values[known[0]])),
    ...others.slice(0, RIVALS),
  ]};
}

// What a box has to hold and to say of itself for the page to show its rows, and before them what
// it means, if that is given. `id` is its own.
export const behind = (id, rows, says = "") => ({marks: ` id="${esc(id)}" tabindex="0" data-more aria-describedby="${esc(id)}-more"`, more: `<div id="${esc(id)}-more" hidden>${says ? `<p>${esc(says)}</p>` : ""}${kv(rows)}</div>`});

// ---- In the browser.

const GAP_PX = 6;  // between a box and what is shown of it, and from there to the window's edge

export function detailed() {
  const shows = document.createElement("div");
  shows.className = "details pops";
  shows.hidden = true;
  document.body.append(shows);
  let box = null, tapped = false;

  function shut() {
    box = null;
    shows.hidden = true;
  }
  function open(at) {
    if (at === box) return;
    box = at;
    shows.innerHTML = `<div>${box.querySelector("[hidden]").innerHTML}</div>`;
    shows.hidden = false;
    const r = box.getBoundingClientRect(), under = r.bottom + GAP_PX, high = shows.offsetHeight;
    shows.style.minWidth = `${r.width}px`;
    shows.style.left = `${Math.max(GAP_PX, Math.min(r.left, document.documentElement.clientWidth - shows.offsetWidth - GAP_PX))}px`;
    shows.style.top = `${under + high > innerHeight && r.top > high + GAP_PX ? r.top - GAP_PX - high : under}px`;
  }
  const at = event => event.target.closest?.("[data-more]");

  addEventListener("pointerover", event => {
    if (event.pointerType !== "mouse") return;
    if (at(event)) open(at(event)); else if (box) shut();
  });
  document.documentElement.addEventListener("pointerleave", event => { if (event.pointerType === "mouse") shut(); });
  // A finger puts the keyboard on the box before its tap is over, which must not open it: the tap
  // would shut it again.
  addEventListener("pointerdown", event => { tapped = event.pointerType !== "mouse"; }, true);
  addEventListener("click", event => {
    if (!tapped) return;
    // A tap on a number that isn't in the chart yet puts it there, and only the next one says more of it.
    if (at(event) && at(event) !== box && at(event).ariaPressed !== "false") open(at(event)); else shut();
  });
  addEventListener("focusin", event => { if (at(event)?.matches(":focus-visible") && !tapped) open(at(event)); });
  addEventListener("focusout", shut);
  // Before what the key does, which may put the keyboard on another box.
  addEventListener("keydown", () => { tapped = false; shut(); }, true);
  addEventListener("scroll", shut, {capture: true, passive: true});
  addEventListener("resize", shut);
}
