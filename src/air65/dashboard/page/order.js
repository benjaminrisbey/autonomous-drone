// Which flights a list shows, and what comes first.

// Those that are asked for, in order. What has no score or no time comes last either way.
export function ordered(all, {track, passed, pilot, by, turned}) {
  const value = r => by === "date" ? r.at : by === "time" ? r.best_s ? -r.best_s : null : r.most ? r.points : null;
  const there = all.filter(r => (!track || r.track === track) && (!pilot || r.pilot === pilot) && (!passed || r.passed === (passed === "yes")));
  const known = there.filter(r => value(r) !== null).sort((a, b) => (value(b) - value(a) || b.at - a.at) * (turned ? -1 : 1));
  return [...known, ...there.filter(r => value(r) === null)];
}
