// The line at the foot of the window in which a command is typed, as in Vim after a colon. What can
// be typed stands over it. None of the commands flies the drone: they only lead about the site.

import {esc} from "./draw.js";

// Those of `names` that begin with what was typed. The first is the one that is meant: a name that
// was typed whole, or else the first in the list.
export function meant(names, typed) {
  const so = typed.trim().toLowerCase(), some = names.filter(name => name.startsWith(so));
  return some.sort((a, b) => (b === so) - (a === so));
}

// `named()` gives what can be typed, {name: does}, and `row(n)` goes to the line of that number.
export function commands({named, row}) {
  const box = document.createElement("div");
  box.className = "typed-line";
  box.hidden = true;
  box.innerHTML = `<p aria-live="polite"></p><label>:<input aria-label="Command" autocomplete="off" autocapitalize="off" spellcheck="false" maxlength="40"></label>`;
  document.body.append(box);
  const [says, field] = [box.querySelector("p"), box.querySelector("input")];
  let does = {}, typed = "", filled = -1;  // `typed` is what Tab goes on from, and `filled` how often it did

  const fits = () => meant(Object.keys(does), typed);
  function draw() {
    const some = fits(), on = Math.max(0, filled);
    says.innerHTML = /^\d+$/.test(typed) ? "" : some.map((name, i) => i === on ? `<b>${esc(name)}</b>` : `<span>${esc(name)}</span>`).join(" ") || "No such command";
  }
  function shut() {
    if (box.hidden) return;
    field.blur();
    box.hidden = true;
  }
  field.addEventListener("input", () => { [typed, filled] = [field.value.trim(), -1]; draw(); });
  return {
    shut,
    has: node => box.contains(node),
    open() {
      does = named();
      [field.value, typed, filled] = ["", "", -1];
      box.hidden = false;
      draw();
      field.focus();
    },
    // What a key does in the field, or false where it is typed.
    press(key, back) {
      if (key === "Backspace" && !field.value) { shut(); return true; }
      if (key === "Tab") {
        const some = fits();
        if (!some.length) return true;
        filled = filled < 0 ? back ? some.length - 1 : 0 : (filled + (back ? -1 : 1) + some.length) % some.length;
        field.value = some[filled];
        draw();
        return true;
      }
      if (key !== "Enter") return false;
      const so = field.value.trim(), name = so && meant(Object.keys(does), so)[0];
      if (so && !name && !/^\d+$/.test(so)) return true;  // the line says that there is none
      shut();
      if (name) does[name](); else if (so) row(+so);
      return true;
    },
  };
}
