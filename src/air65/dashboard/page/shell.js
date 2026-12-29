// What every page of the site has besides its own: the search over everything, the list of all keys,
// the computer's numbers, the keys that move about, and that all is as large as the window.

import {computing} from "./computer.js";
import {dialog} from "./dialogs.js";
import {opens} from "./heading.js";
import {moving} from "./keys.js";
import {searching} from "./palette.js";
import {numbers} from "./parts.js";

// In a window larger than the screens were drawn for, all of it is drawn larger, by as much as
// both sides of the window allow. What the browser itself is set to enlarge comes on top: by that
// much the window is wider from outside than the page finds it from within.
function enlarge() {
  const set = outerWidth > 0 ? outerWidth / innerWidth : 1;
  document.documentElement.style.setProperty("--larger", Math.max(1, Math.min(innerWidth * set / 1440, innerHeight * set / 900)).toFixed(3));
}

// Called once by each page's own code. `state()` is the dashboard's last answer to /state, and the
// rest is as in keys.js. The numbers of the menu are keys on every page: a page's own keys come first.
export function shell({state, ...keys}) {
  const {off = () => false, own = () => ({})} = keys, search = searching(dialog, state), seek = () => { if (!off()) search(); };
  computing(dialog, state);
  const list = moving({...keys, seek, own: () => ({...numbers(), ...own()})});
  opens({seek, list: () => { if (!off()) list(); }});
  addEventListener("resize", enlarge);
  enlarge();
}
