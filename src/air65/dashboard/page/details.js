// What stands behind the numbers of a test: more of each one, shown while a pointer rests on its
// box or the keyboard is on it, and by a tap where there is no pointer.

import {esc, fix, count, real, kv} from "./draw.js";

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

// What a box has to hold and to say of itself for the page to show its rows. `id` is its own.
export const behind = (id, rows) => ({marks: ` id="${esc(id)}" tabindex="0" data-more aria-describedby="${esc(id)}-more"`, more: `<div id="${esc(id)}-more" hidden>${kv(rows)}</div>`});

// ---- In the browser.

const GAP_PX = 6;  // between a box and what is shown of it, and from there to the window's edge

export function detailed() {
  const shows = document.createElement("div");
  shows.className = "details";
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
    if (at(event) && at(event) !== box) open(at(event)); else shut();
  });
  addEventListener("focusin", event => { if (at(event)?.matches(":focus-visible") && !tapped) open(at(event)); });
  addEventListener("focusout", shut);
  // Before what the key does, which may put the keyboard on another box.
  addEventListener("keydown", () => { tapped = false; shut(); }, true);
  addEventListener("scroll", shut, {capture: true, passive: true});
  addEventListener("resize", shut);
}
