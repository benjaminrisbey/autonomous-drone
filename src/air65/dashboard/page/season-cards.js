// The way to a flight in steps, as text: a large card for each season, then one for each of its tracks,
// then the flights of a track, which flight-cards.js has. Which step it is follows from what is chosen:
// the season and the track are filters like any other, so the drop-downs lead along the same way.

import {esc} from "./draw.js";
import {poster} from "./drawings.js";
import {FILTERS, LAST, wrong} from "./finding.js";
import {human} from "./fly-parts.js";
import {chosen, meets, picked} from "./sieve.js";
import {OWN, groupOf, groups, whole} from "./tracks.js";
import {bar, big, button, keys} from "./plates.js";

export const COLOURS = ["blue", "pink", "orange", "cyan", "green", "lilac", "lime"];  // in turn
const SQUARES = 42;  // of the latest flights, as many as are shown
const [FEW, MANY] = [3, 8];  // up to so many tracks lie in two columns on the card of a season, and up to so many in three

export const facts = rows => rows.filter(([, value]) => value !== "" && value != null).map(([name, value]) => `<div class="kv"><span>${name}</span><b>${esc(value)}</b></div>`).join("");

// ---- Where one is on the way.

export const PLACES = FILTERS.filter(({id}) => id === "season" || id === "track");
export const words = (only, id) => chosen(only).filter(([kind]) => kind === id).map(([, word]) => word);
// What is chosen without a place, or with that one: "season=6", "track=RaceGOW 6, Track 1" or "".
export const anywhere = only => PLACES.reduce((left, {id}) => picked(left, id, ""), only);
// The place in it, as it stands there.
export const somewhere = only => chosen(only).filter(([kind]) => PLACES.some(({id}) => id === kind)).map(one => one.join("=")).join("~");
export const placed = (only, place, tracks) => {
  const [id, title] = place.startsWith("track=") ? ["track", place.slice(6)] : ["season", place.slice(7)];
  const free = anywhere(only), season = id === "track" ? groupOf(tracks[title] || {}) : title;
  return place ? picked(picked(free, "season", season), "track", id === "track" ? title : "") : free;
};
// `flat` is whether all flights of the place are asked for, whatever tracks they are of.
export function step({only, find}, flat) {
  return flat || find || words(only, "track").length ? "flights" : words(only, "season").length === 1 ? "tracks" : "seasons";
}
// What is shown one step back, or null at the first: {only, find, flat}.
export function back({only, find}, flat, tracks) {
  const [track, ...more] = words(only, "track"), [season, ...others] = words(only, "season");
  if (find) return {only, find: "", flat};
  if (flat) return {only, find, flat: false};
  if (track) return {only: placed(only, more.length ? "" : `season=${groupOf(tracks[track] || {})}`, tracks), find, flat};
  return season && !others.length ? {only: anywhere(only), find, flat} : null;
}
export function titled({only, find}, flat, shortly) {
  const at = step({only, find}, flat), tracks = words(only, "track"), seasons = words(only, "season");
  if (at === "seasons") return "Seasons";
  if (tracks.length === 1) return tracks[0] === LAST ? "Log files" : shortly(tracks[0]);
  return seasons.length === 1 && !tracks.length ? whole(seasons[0]) : "";
}

// All tracks by their seasons, with those that only the flights know of.
export function seasonsOf({runs, tracks}) {
  const known = Object.entries(tracks).map(([title, t]) => ({...t, title, id: t.name || title}));
  const others = [...new Set(runs.map(r => r.track))].filter(title => !tracks[title]).map(title => ({title, id: title, short: title === LAST ? "Log files" : title}));
  return groups([...known, ...others]).map(([id, , some]) => [id, whole(id), some]);
}
const byTrack = all => Map.groupBy(all, r => r.track);
// What can be marked at that step, in its order.
export function marked(model, at) {
  const {all, shown} = model;
  if (at === "flights") return all.map(r => r.key);
  const flown = byTrack(all), seasons = seasonsOf(model), has = some => some.some(t => flown.has(t.title));
  return at === "seasons" ? seasons.filter(([, , some]) => has(some)).map(([id]) => id) : (seasons.find(([id]) => id === words(shown.only, "season")[0])?.[2] || []).filter(t => flown.has(t.title)).map(t => t.title);
}
export const drawn = track => track?.pipes && track.guide?.length ? poster(track) : "";

// ---- The cards.

const flights = n => `<span>${big(n)} flight${n === 1 ? "" : "s"}</span>`;
const well = some => some.filter(r => !wrong(r)).length;
const attributes = (n, marked) => `${n ? "" : " disabled"}${marked ? ` data-marked aria-current="true"` : ""}`;
const showing = on => on ? `<i class="big chosen">Chosen</i>` : "";

function season([id, name, some], i, {flown, mark, on, sifts, went}) {
  const all = some.flatMap(t => flown.get(t.title) || []), has = some.filter(t => flown.has(t.title)).length, n = all.length, tracks = `track${some.length === 1 ? "" : "s"}`;
  const judged = all.filter(r => r.kind !== "blackbox");  // a file of the drone's own doesn't say how it went
  const says = !+id && id !== "mine" && n ? "" : !n ? sifts ? "None like that" : `${some.length} ${tracks}, none flown yet` : has === some.length ? `All ${has} ${tracks} flown` : `${has} of ${some.length} ${tracks}${sifts ? "" : " flown"}`;
  const share = went || !judged.length ? "" : `<span>${big(`${Math.round(100 * well(judged) / judged.length)} %`)} went well</span>`;
  return `<button class="poster season ${n ? COLOURS[i % COLOURS.length] : "none-yet"}" data-place="season=${esc(id)}"${attributes(n, id === mark)}><em class="big">${+id ? id : ""}</em><span class="between"><b class="big">${esc(name)}</b>${showing(on === id)}</span><span class="flew">${says}</span>`
    + `<span class="minis" style="--cols:${some.length > MANY ? 4 : some.length > FEW ? 3 : 2}">${some.map(t => `<span data-mini="${esc(t.title)}"${flown.has(t.title) ? "" : ` class="not"`}><span class="way" data-own></span><b>${esc(t.number || t.short || t.title)}</b></span>`).join("")}</span>${share ? bar(well(judged) / judged.length, "") : ""}<span class="between">${flights(n)}${share}</span></button>`;
}
// `also` are keys that the foot tells of beside its own.
export function seasons(model, {mark, sifts, went, also = []}) {
  const all = seasonsOf(model), flown = byTrack(model.all), only = words(model.shown.only, "season"), some = only.length ? all.filter(([id]) => only.includes(id)) : all, on = model.runs.find(r => r.key === model.key)?.season;
  return {
    body: `<div class="strip" data-list="seasons">${some.map((one, i) => season(one, i, {flown, mark, on, sifts, went})).join("")}</div>`,
    foot: `<span class="where">${some.map(([id, name]) => `<button data-to="season=${esc(id)}" aria-label="${esc(name)}"${id === mark ? ` aria-current="true"` : ""}></button>`).join("")}</span>${keys([["h l", "move"], ["Enter", "open"], ...also])}`,
  };
}

const name_of = t => t.number ? `Track ${t.number}` : t.short || t.title;
const quickest = some => Math.min(...some.map(r => r.best_s || Infinity));
const newest = some => some.reduce((a, b) => b.at > a.at ? b : a);
function track(t, i, some, {mark, on, sifts, when}) {
  const n = some.length, best = quickest(some);
  return `<button class="poster fl ${n ? COLOURS[i % COLOURS.length] : "none-yet"}" data-place="track=${esc(t.title)}"${attributes(n, t.title === mark)}><em class="big">${t.number || ""}</em><span class="between"><b class="big">${esc(name_of(t))}</b></span><span class="flew">${n ? `Last ${esc(when(newest(some)))}` : sifts ? "None like that" : "No flights yet"}</span><span class="way" data-own></span><span class="between">${n ? flights(n) : t.gates ? `<span>${big(t.gates)} gates</span>` : "<span></span>"}${on ? showing(true) : Number.isFinite(best) ? big(best.toFixed(2)) : ""}</span></button>`;
}
function about(t, some, {when}) {
  const record = human(t.records), best = quickest(some), mine = Number.isFinite(best) ? best : null, most = 1.080 * Math.max(record || 0, mine || 0), rated = some.filter(r => r.most);
  const time = (name, s, colour) => s ? `<div class="time"><span>${name}</span>${big(s.toFixed(2))}${bar(s / most, colour)}</div>` : "";
  const latest = some.toSorted((a, b) => a.at - b.at).slice(-SQUARES);
  return `<section class="about told-of"><div class="scroll"><p class="q">${t.maker === OWN ? "My track" : t.season ? `RaceGOW, season ${t.season}` : ""}</p><h3 class="big">${esc(name_of(t))}</h3>${time("Best human", record, "lilac")}${time("My best", mine, "cyan")}`
    + `<div class="dark speeds"><div class="between"><span>Went well</span><span>${well(some)} of ${some.length}</span></div><div class="went" aria-hidden="true">${latest.map(r => `<i${wrong(r) ? ` class="bad"` : ""}></i>`).join("")}</div><div class="between q"><span>${some.length > SQUARES ? `last ${SQUARES}` : "oldest"}</span><span>newest</span></div></div>`
    + `<div class="rows">${facts([["Best score", rated.length ? Math.max(...rated.map(r => r.points)) : ""], ["Last flown", when(newest(some))], ["Gates", t.gates], ["Pipes", t.pipes?.length]])}</div></div><div class="acts">${button("Its flights", ` data-place="track=${esc(t.title)}"`, {look: "main", sign: "Enter"})}</div></section>`;
}
export function tracks(model, {mark, sifts, also = []}) {
  const {all, shown, runs, key} = model, id = words(shown.only, "season")[0], flown = byTrack(all), some = seasonsOf(model).find(([one]) => one === id)?.[2] || [], on = runs.find(r => r.key === key)?.track, it = some.find(t => t.title === mark);
  return {
    body: `<div class="deck"><div class="posters" data-list="season=${esc(id)}">${some.map((t, i) => track(t, i, flown.get(t.title) || [], {...model, mark, sifts, on: on === t.title})).join("")}</div>${it ? about(it, flown.get(it.title), model) : ""}</div>`,
    foot: keys([["h j k l", "move"], ["Enter", "open"], ["b", "back"], ...also]),
  };
}
