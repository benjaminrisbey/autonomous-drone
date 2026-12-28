// The tracks to choose from: in groups by who made them and in which season, or those that have the
// words that were typed. A track is what the dashboard's /flights/tracks says of it, with its title and,
// as `id`, the name that the ground station has for it. One that is not known there has only those two.

import {like} from "./order.js";

export const OWN = "own";
export const groupOf = t => t.maker === OWN ? "mine" : t.season ? String(t.season) : "others";
const NAMES = {mine: "Mine", others: "Others"};
// The same where the name has to say by itself what it is.
export const whole = id => ({mine: "My tracks", others: "Other flights"})[id] || `Season ${id}`;

// RaceGOW's from the newest season back, then our own, each as [its id, its name, its tracks].
export function groups(tracks) {
  const all = Map.groupBy(tracks, groupOf), order = id => id === "mine" ? -1 : id === "others" ? -2 : +id;
  return [...all].sort(([a], [b]) => order(b) - order(a)).map(([id, some]) => [id, NAMES[id] || `Season ${id}`, some.toSorted((a, b) => (a.number || 0) - (b.number || 0))]);
}
export const seasonOf = (tracks, id) => { const track = tracks.find(t => t.id === id); return track ? groupOf(track) : ""; };

// Those that are shown: of one season, or, while something is looked for, of all.
export function marked(tracks, {season, find = ""}) {
  if (find.trim()) return groups(tracks).flatMap(([, , some]) => some).filter(t => like([t.title, t.short || "", t.id, t.maker === OWN ? "mine" : t.maker || ""], find));
  const all = groups(tracks);
  return (all.find(([id]) => id === season) || all[0])?.[2] || [];
}
