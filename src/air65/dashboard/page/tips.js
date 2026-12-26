// Every key of the site, as "?" lists them. The part of the site that is open stands out.

import {esc} from "./draw.js";
import {VIEWS} from "./look.js";
import {TABS} from "./top.js";
import {PAGES} from "./wiki-text.js";

const names = some => some.join(", ").replace(/^(.)(.*)$/, (_, first, rest) => first + rest.toLowerCase());

// [the part of the site it is for, or "" for all of them, its name, [[keys, what they do]]]. Of the
// keys, what stands between spaces is one, but for + and "to".
export const TIPS = [
  ["", "Everywhere", [
    ["j k", "Down, up"],
    ["g g", "First"],
    ["G", "Last"],
    ["Enter", "Open, choose"],
    ["/", "Search"],
    ["Esc", "Close"],
    ["?", "These keys"],
  ]],
  ["training", "Training", [
    [`1 to ${TABS.length}`, names(TABS.map(([, name]) => name))],
  ]],
  ["flights", "Flights", [
    ["Space", "Play, pause"],
    ["← →", "One frame"],
    ["Shift + ← →", "One lap"],
    ["Alt + ← →", "One millisecond"],
    ["Ctrl + ← →", "Slower, faster"],
    ["Home", "Start of the flight"],
    [`1 to ${VIEWS.length}`, names(VIEWS)],
    ["o", "Whole track"],
    ["W A S D", "Fly the camera"],
    ["Q E", "Camera down, up"],
    ["t", "Motors, movement"],
  ]],
  ["fly", "Fly", [
    ["Esc", "Stop the motors, always"],
    ["L", "Land"],
    ["Space", "Start: hold for a second"],
    ["R", "Nobody is near the track"],
    ["Enter", "Next flight"],
    ["1 2", "Camera, track from above"],
  ], "In the air only Esc, L, 1 and 2 work."],
  ["wiki", "Wiki", [
    [`1 to ${PAGES.length}`, names(PAGES.map(([, name]) => name))],
  ]],
];

const caps = keys => keys.split(" ").map(key => key === "+" || key === "to" ? `<i>${key}</i>` : `<kbd>${esc(key)}</kbd>`).join("");

// `on` is the part that is open.
export const tips = on => TIPS.map(([part, name, keys, note]) => `<section data-of="${part || "all"}"${part === on ? ` class="on"` : ""}><h2>${name}</h2><dl>${keys.map(([some, says]) => `<div><dt>${caps(some)}</dt><dd>${esc(says)}</dd></div>`).join("")}</dl>${note ? `<p>${note}</p>` : ""}</section>`).join("");
