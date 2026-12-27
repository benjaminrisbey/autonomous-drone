// The row at the top of Training in a narrow window, where the menu has no room for the names of its
// screens: those, and on a phone the search and the computer's numbers. In a wide one it isn't seen.

import {icon} from "./icons.js";
import {TABS} from "./parts.js";

export const top = tab => `<div class="top"><h1>Training</h1><button class="btn bare only" data-seek aria-label="Search">${icon("search")}</button><button class="btn bare only" data-computer aria-label="The computer's numbers">${icon("more")}</button>
<nav class="tabs" aria-label="Training">${TABS.map(([id, name]) => `<button data-tab="${id}"${tab === id ? ` class="on" aria-current="page"` : ""}>${name}</button>`).join("")}</nav></div>`;
