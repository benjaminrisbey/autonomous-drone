// Which flights a list shows, and what comes first.

// Whether all the words of `find` are in what the list says of a flight, in any order.
const like = (r, find) => { const said = [r.key, r.track, r.pilot, r.written, r.file, r.reason, r.passed === null ? "" : r.passed ? "passed" : "failed"].join(" ").toLowerCase(); return find.toLowerCase().split(/\s+/).every(word => said.includes(word)); };

// Those that are asked for, in order. What has no score or no time comes last either way.
export function ordered(all, {track, passed, pilot, by, turned, find = ""}) {
  const value = r => by === "date" ? r.at : by === "time" ? r.best_s ? -r.best_s : null : r.most ? r.points : null;
  const there = all.filter(r => like(r, find) && (!track || r.track === track) && (!pilot || r.pilot === pilot) && (!passed || r.passed === (passed === "yes")));
  const known = there.filter(r => value(r) !== null).sort((a, b) => (value(b) - value(a) || b.at - a.at) * (turned ? -1 : 1));
  return [...known, ...there.filter(r => value(r) === null)];
}
