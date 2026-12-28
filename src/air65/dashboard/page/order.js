// Which runs and which flights a list shows, and what comes first.

// The mark that a run has in a list, as icons.js draws it: how far it is while it learns, and else
// how it ended or what it waits for.
const ENDS = {finished: "ok", failed: "no", stalled: "warn", waiting: "wait", starting: "busy", testing: "busy", "out of touch": "warn"};
export const stands = run => ({kind: ENDS[run.state] || (run.alive ? "go" : "cut"), share: run.share ?? 0});

// The runs as they are listed: those that go on, first the ones in trouble, those that wait, and
// those that are over, each as [the name of the group, its runs].
export function grouped(runs) {
  const goes = runs.filter(r => r.alive).sort((a, b) => (b.look === "r") - (a.look === "r"));
  const over = runs.filter(r => !r.alive && !r.waits), of = state => over.filter(r => how(r) === state);
  const groups = [["Learning", goes], ["Waiting", runs.filter(r => r.waits)], ["Finished", of("finished")], ["Cut short", of("cut")], ["Failed", of("failed")]];
  return groups.filter(([, some]) => some.length);
}
// Which of five ways a run stands: "learning", "waiting", "finished", "cut" or "failed".
export const how = r => r.waits ? "waiting" : r.alive ? "learning" : r.state === "finished" || r.state === "failed" ? r.state : "cut";

// The share of its tests' drones that flew clean, over all its tracks. null for a run without tests.
export const clean = run => run.tests.length ? run.tests.reduce((sum, t) => sum + t.share, 0) / run.tests.length : null;

// Whether all the words of `typed` are in what was said, in any order.
const within = (said, typed) => { const all = said.join(" ").toLowerCase(); return typed.toLowerCase().split(/\s+/).every(word => all.includes(word)); };
// The same of what the lists say of a run,
export const like = (r, typed) => within([r.key, r.banner, r.line, r.parent || "", r.machine || "", r.group || "", ...r.tries], typed);
// and of a flight.
const flew = (r, find) => within([r.key, r.track, r.pilot, r.written, r.file, r.reason, r.passed === null ? "" : r.passed ? "passed" : "failed"], find);

// Which tracks are chosen once `track` was pressed, of `all` there are. None chosen means every one,
// so the first press leaves only its own, and the next ones add to it or take away.
export function picked(chosen, track, all) {
  const now = chosen.includes(track) ? chosen.filter(one => one !== track) : [...chosen, track];
  return now.length === all.length ? [] : now;
}

// The keys of the flight with the best score on each track, and of the one that was flown last there.
// Of equal scores the later one counts, which also stands first in the list.
export function standing(all) {
  const top = (some, over) => new Set([...Map.groupBy(some, r => r.track).values()].map(those => those.reduce((a, b) => over(b, a) ? b : a).key));
  return {
    best: top(all.filter(r => r.most), (b, a) => b.points > a.points || b.points === a.points && b.at > a.at),
    newest: top(all, (b, a) => b.at > a.at),
  };
}

// Whether it is a real flight ("yes"), a simulated one ("no"), or either ("") that was asked for.
// The kept runs all are of the simulator, and only a real drone writes blackbox files.
export const ofKind = (r, real) => !real || (r.kind !== "run" && !r.simulated) === (real === "yes");

// Those that are asked for, in order. What has no score or no time comes last either way.
export function ordered(all, {tracks, passed, real = "", pilot, by, turned, find = ""}) {
  const value = r => by === "date" ? r.at : by === "time" ? r.best_s ? -r.best_s : null : r.most ? r.points : null;
  const there = all.filter(r => flew(r, find) && (!tracks.length || tracks.includes(r.track)) && (!pilot || r.pilot === pilot) && ofKind(r, real) && (!passed || r.passed === (passed === "yes")));
  const known = there.filter(r => value(r) !== null).sort((a, b) => (value(b) - value(a) || b.at - a.at) * (turned ? -1 : 1));
  return [...known, ...there.filter(r => value(r) === null)];
}
