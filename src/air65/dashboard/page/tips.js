// Every key of the site, as "?" lists them, and over them whether the site is light or black. The part
// of the site that is open stands out.

import {esc} from "./draw.js";
import {icon} from "./icons.js";
import {VIEWS} from "./look.js";
import {PAGES} from "./parts.js";
import {tabs} from "./plates.js";

const names = some => some.join(", ").replace(/^(.)(.*)$/, (_, first, rest) => first + rest.toLowerCase());

// [the part of the site it is for, or "" for all of them, its name, [[keys, what they do]]]. Of the
// keys, what stands between spaces is one, but for + and "to".
const TIPS = [
  ["", "Everywhere", [
    ["j k", "Down, up"],
    ["g g", "First"],
    ["G", "Last"],
    ["Enter", "Open, choose"],
    [`1 to ${PAGES.length}`, names(PAGES.map(([, name]) => name))],
    ["/", "Search everything"],
    ["Esc", "Close"],
    ["?", "These keys"],
  ]],
  ["training", "Runs and pilots", [
    ["f", "Find in the list"],
    ["x", "Mark for Compare"],
  ]],
  ["training", "Compare", [
    ["f", "Find a pilot"],
    ["Enter", "Compare it, or have it stand out"],
    ["x", "Take it away"],
    ["t", "Tracks, on Pilots too"],
    ["h j k l", "Along the tracks"],
    ["[ ]", "Track before, after"],
  ]],
  ["flights", "Flights", [
    ["Space", "Play, pause"],
    ["← →", "One frame"],
    ["Shift + ← →", "One lap"],
    ["Alt + ← →", "One millisecond"],
    ["Ctrl + ← →", "Slower, faster"],
    ["Home", "Start of the flight"],
    ["v", names(VIEWS)],
    ["c", "Pick from cards or a table"],
    ["f", "Find a flight"],
    ["o", "Whole track"],
    ["W A S D", "Fly the camera"],
    ["Q E", "Camera down, up"],
    ["t", "Next tab"],
  ]],
  ["fly", "Fly", [
    ["Esc", "Stop the motors, always"],
    ["L", "Land"],
    ["Space", "Start: hold for a second"],
    ["R", "The room is clear"],
    ["Enter", "Connect, next flight"],
    ["t", "Tracks"],
    ["[ ]", "Season before, after"],
    ["p", "Practise, play the last flight"],
    ["c", "Camera or track large"],
  ], "In the air only Esc, L and c work."],
];

const HUE = {training: "lime", flights: "violet", fly: "orange"};
// An arrow key is drawn, so that it looks the same on every computer: no font of the site has arrows.
const ARROWS = {"←": ["left", "Left arrow"], "→": ["right", "Right arrow"]};
const caps = keys => keys.split(" ").map(key => key === "+" || key === "to" ? `<i>${key}</i>` : `<kbd>${ARROWS[key] ? icon(ARROWS[key][0], "", ARROWS[key][1]) : esc(key)}</kbd>`).join("");

const COLOURS = [["system", "System"], ["light", "Light"], ["black", "Black"]];
export const colours = chosen => `<span class="q">Colours</span>${tabs(COLOURS, chosen, "theme", "Colours")}`;

// `on` is the part that is open.
export const tips = on => TIPS.map(([part, name, keys, note]) => `<section data-of="${name.toLowerCase().split(" ")[0]}"${part === on ? ` class="on"` : ""}><div class="h"><h2 class="tag ${HUE[part] || "cyan"}">${name}</h2><i class="hatch ${HUE[part] || "cyan"}"></i></div><dl>${keys.map(([some, says]) => `<div><dt>${caps(some)}</dt><dd>${esc(says)}</dd></div>`).join("")}</dl>${note ? `<p>${note}</p>` : ""}</section>`).join("");
