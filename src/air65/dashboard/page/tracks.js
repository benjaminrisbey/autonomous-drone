// The tracks to choose from, as pictures: by who made them, and those of RaceGOW by their season.
// A track is what the dashboard's /flights/tracks says of it, with its title. One that is not
// known there has only a title, and is shown where nothing is filtered out.

import {esc} from "./draw.js";
import {drawing} from "./drawings.js";

const RACEGOW = "RaceGOW", OWN = "own";
const MAKERS = [["", "All"], [RACEGOW, RACEGOW], [OWN, "Mine"]];
export const EVERY = {maker: "", season: 0};  // filters nothing out

export const fits = (track, {maker, season}) => (!maker || track.maker === maker) && (!season || track.season === season);

// The filter once `what`, the maker or the season, was set to `value`. Only RaceGOW has seasons.
export function sifted(sift, what, value) {
  if (what === "maker") return {maker: value, season: value === RACEGOW ? sift.season : 0};
  return {maker: +value ? RACEGOW : sift.maker, season: +value};
}

const seasons = tracks => [...new Set(tracks.map(t => t.season).filter(Boolean))].sort((a, b) => b - a);

// The buttons and the drop-down that set the filter, over all `tracks` there are.
export function sieve(tracks, {maker, season}) {
  const makers = MAKERS.map(([id, name]) => `<button data-maker="${id}" class="${id === maker ? "on" : ""}" aria-pressed="${id === maker}">${name}</button>`).join("");
  const options = [[0, "Every season"], ...seasons(tracks).map(n => [n, `Season ${n}`])].map(([n, name]) => `<option value="${n}"${n === season ? " selected" : ""}>${name}</option>`).join("");
  return `<div class="seg" role="group" aria-label="Made by">${makers}</div><select data-season aria-label="Season"${maker === OWN ? " disabled" : ""}>${options}</select>`;
}

// Those that fit, in groups with a name: our own first, then RaceGOW's from the newest season back.
export function groups(tracks, sift) {
  const of = t => t.maker === OWN ? Infinity : t.season || 0, there = Map.groupBy(tracks.filter(t => fits(t, sift)), of);
  return [...there].sort(([a], [b]) => b - a).map(([n, some]) => [n === Infinity ? "Mine" : n ? `Season ${n}` : "Others", some.sort((a, b) => (a.number || 0) - (b.number || 0))]);
}

// Their pictures. Under the name of its season a track needs only its number. `id` says what a
// press on one stands for, `on` whether it is chosen, and `more` what stands under its name.
export function tiles(tracks, sift, {id = t => t.title, on, more = () => ""}) {
  const some = groups(tracks, sift);
  return some.map(([name, those]) => (some.length > 1 ? `<h3 data-group="${name}">${name}</h3>` : "")
    + those.map(t => `<button data-track="${esc(id(t))}" class="${on(t) ? "on" : ""}" aria-pressed="${on(t)}" title="${esc(t.title)}">${drawing(t.title)}<span><b>${esc(t.number ? `Track ${t.number}` : t.title)}</b>${more(t)}</span></button>`).join("")).join("")
    || `<div class="nothing">No track is like that.</div>`;
}
