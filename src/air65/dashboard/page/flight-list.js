// The flights there are, in one list, and what of them is shown.

import {dialog, head} from "./dialogs.js";
import {drawing} from "./drawings.js";
import {esc, flag, seg} from "./draw.js";
import {icon} from "./icons.js";
import {ofKind, ordered, picked, standing} from "./order.js";
import {flown} from "./parts.js";
import {show} from "./patch.js";
import {EVERY, fits, sieve, sifted, tiles} from "./tracks.js";

const LAST = "No track";  // what a blackbox file has instead of one
const ALL = {sift: EVERY, tracks: [], passed: "", real: "", pilot: ""};  // filters nothing out
const RESULTS = [["", "All"], ["yes", "Passed"], ["no", "Failed"]], KINDS = [["", "All"], ["yes", "Real"], ["no", "Simulated"]];
const $ = id => document.getElementById(id);

// When a flight was: the time alone, if that was today.
export function when(r, now = new Date()) {
  const [day, time] = (r.written || "").split(", "), at = new Date(r.at * 1000);
  return at.toDateString() === now.toDateString() ? time : `${day} ${time}`;
}
// What flew it, in a word or two.
export const by = r => r.pilot ? flown({pilot: r.pilot}).small : "";

function row(r, {best, newest}, on, name) {
  const took = r.best_s ? `${r.best_s.toFixed(2)} s` : r.laps ? `${r.laps} lap${r.laps === 1 ? "" : "s"}` : "", box = r.kind === "blackbox", failed = r.passed === false;
  const says = failed && r.reason ? r.reason[0].toUpperCase() + r.reason.slice(1) : box ? `Flight ${r.number}, ${when(r)}` : `${by(r)}, ${when(r)}`;
  return `<button class="run${on ? " on" : ""}" data-run="${esc(r.key)}"${on ? ` aria-current="true"` : ""} title="${esc([box ? r.file : r.track, by(r), r.written, r.reason].filter(Boolean).join(", "))}">${box ? `<span class="pic filed">${icon("file")}</span>` : drawing(r.track)}`
    + `<span class="what"><span class="between"><span class="name"><b class="cut">${esc(box ? r.file : name)}</b>${best.has(r.key) ? flag("g", "Best") : ""}${newest.has(r.key) ? flag("b", "Newest") : ""}</span><b class="points ${r.most ? r.passed ? "good" : "bad" : "q"}">${r.most ? r.points : "\u2013"}</b></span>`
    + `<span class="between xs"><span class="long ${failed ? "bad" : "q"}">${esc(says)}</span><span class="q">${took}</span></span></span></button>`;
}

// Called once. `chosen()` is the key of the flight that is open.
export function listing({chosen}) {
  const shown = {...ALL, by: "score", turned: false, find: ""}, box = dialog("filters", "Filter");
  let runs = [], drawn = {}, drawnAt = "";  // drawn: what is known of the tracks, by their titles

  const known = track => ({title: track, ...drawn[track]});  // what tracks.js needs of it
  const sifts = r => fits(known(r.track), shown.sift);
  const some = () => ordered(runs.filter(sifts), shown);
  const shortly = track => drawn[track]?.short || track;
  const filters = () => [shown.sift.maker || shown.sift.season, shown.tracks.length, shown.passed, shown.real, shown.pilot].filter(Boolean).length;

  // The tracks that there are flights of, the known ones in their own order.
  function tracks() {
    const all = Object.keys(drawn), place = track => track === LAST ? Infinity : all.includes(track) ? all.indexOf(track) : all.length;
    return [...new Set(runs.map(r => r.track))].sort((a, b) => place(a) - place(b) || a.localeCompare(b));
  }

  function choices() {
    const all = tracks().map(known), names = [...new Set(runs.map(r => r.pilot).filter(Boolean))].sort(), n = some().length;
    const pilots = [["", "Every pilot"], ...names.map(name => [name, flown({pilot: name}).small])].map(([value, name]) => `<option value="${esc(value)}"${value === shown.pilot ? " selected" : ""}>${esc(name)}</option>`).join("");
    return `${head("Filter")}<div class="body"><div class="sieve">${sieve(all, shown.sift)}</div><div class="tracks" role="group" aria-label="Tracks">${tiles(all, shown.sift, {on: t => shown.tracks.includes(t.title)})}</div>
<div class="picks">${seg(RESULTS, shown.passed, "passed", "Result")}${seg(KINDS, shown.real, "real", "Kind")}<select data-pilot aria-label="Pilot">${pilots}</select></div></div>
<div class="ends"><button class="btn bare" data-anew${filters() ? "" : " disabled"}>Clear</button><button class="btn main" data-shut>Show ${n} flight${n === 1 ? "" : "s"}</button></div>`;
  }

  const named = n => show($("filter"), `${icon("filter")}Filter${n ? `<span class="flag race">${n}</span>` : ""}`);
  function draw() {
    const marks = standing(runs.filter(r => r.track !== LAST && ofKind(r, shown.real)));  // whatever else is filtered out
    const all = some(), n = filters(), none = runs.length ? `<div class="empty">${icon("search")}<b>No flight is like that</b><button class="btn" data-anew>Clear the filter</button></div>` : "";
    show($("flights"), all.map(r => row(r, marks, r.key === chosen(), shortly(r.track))).join("") || none);
    named(n);
    $("many").textContent = runs.length ? all.length === runs.length ? runs.length : `${all.length} of ${runs.length}` : "";
    if (box.open) box.draw(choices());
  }
  function set(changes) { Object.assign(shown, changes); draw(); }

  // The filters stand under their button, or on a phone at its foot.
  function open() {
    box.draw(choices());
    box.showModal();
    const r = $("filter").getBoundingClientRect(), larger = parseFloat(getComputedStyle(document.documentElement).getPropertyValue("--larger")) || 1;
    box.style.setProperty("--x", `${r.left / larger}px`);
    box.style.setProperty("--y", `${(r.bottom + 6) / larger}px`);
  }
  function finding(on) {
    $("finding").hidden = !on;
    $("finds").setAttribute("aria-expanded", String(on));
    if (on) { $("f-find").focus(); return; }
    $("f-find").value = "";
    set({find: ""});
  }

  box.addEventListener("click", event => {
    const {track, maker, passed, real, anew} = event.target.closest("[data-track],[data-maker],[data-passed],[data-real],[data-anew]")?.dataset || {};
    if (track) set({tracks: picked(shown.tracks, track, tracks().filter(one => fits(known(one), shown.sift)))});
    else if (maker != null) sift("maker", maker);
    else if (passed != null) set({passed});
    else if (real != null) set({real});
    else if (anew != null) set(ALL);
  });
  // Of the tracks that were chosen, those that no longer fit are let go.
  function sift(what, value) {
    const now = sifted(shown.sift, what, value);
    set({sift: now, tracks: shown.tracks.filter(track => fits(known(track), now))});
  }
  box.addEventListener("change", event => {
    const {season, pilot} = event.target.dataset;
    if (season != null) sift("season", event.target.value);
    if (pilot != null) set({pilot: event.target.value});
  });
  $("filter").addEventListener("click", open);
  $("finds").addEventListener("click", () => finding($("finding").hidden));
  $("flights").addEventListener("click", event => { if (event.target.closest("[data-anew]")) { finding(false); set(ALL); } });
  $("f-by").addEventListener("change", event => { const [by, turned] = event.target.value.split(" "); event.target.blur(); set({by, turned: Boolean(turned)}); });
  $("f-find").addEventListener("input", event => set({find: event.target.value.trim()}));
  $("f-find").addEventListener("keydown", event => { if (event.key === "Escape") finding(false); });

  named(0);

  return {
    draw,
    // Shows the flights of that pilot alone.
    of(pilot) { set({...ALL, pilot: runs.find(r => r.pilot === pilot || by(r) === pilot)?.pilot || pilot}); },
    take(now, tracks = drawn) {
      const said = JSON.stringify(now);
      if (said === drawnAt && tracks === drawn) return;
      [runs, drawn, drawnAt] = [now, tracks, said];
      draw();
    },
    find: key => runs.find(r => r.key === key),
    get first() { return some()[0]; },
    name: shortly,
    rows: () => [...document.querySelectorAll("#flights .run")].filter(node => node.offsetParent),
    above: () => ["filter", "f-by"].map($).filter(node => node.offsetParent),
  };
}
