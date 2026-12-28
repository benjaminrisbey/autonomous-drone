// Light or black, before anything of the page is drawn: a script of its own that holds the page up,
// or a black one would flash up light. It goes with the system's own setting, also when that changes,
// until something else is chosen among the keys. That choice is kept by the browser, so each device
// has its own, and stands on <html> as data-colours for tips.js.
"use strict";
(() => {
  const KEPT = "colours", SYSTEM = matchMedia("(prefers-color-scheme: dark)"), GROUND = {light: "#DEDEDC", black: "#070707"};
  const read = () => { try { return localStorage.getItem(KEPT); } catch { return null; } };
  let chosen = read();
  function put() {
    if (!Object.hasOwn(GROUND, chosen)) chosen = "system";
    const black = chosen === "system" ? SYSTEM.matches : chosen === "black";
    document.documentElement.dataset.colours = chosen;
    document.documentElement.classList.toggle("black", black);
    document.querySelector("meta[name=theme-color]")?.setAttribute("content", black ? GROUND.black : GROUND.light);
  }
  const again = () => { put(); dispatchEvent(new Event("themed")); };
  put();
  document.addEventListener("click", event => {
    const button = event.target.closest?.("[data-theme]");
    if (!button) return;
    chosen = button.dataset.theme;
    try { localStorage.setItem(KEPT, chosen); } catch { /* it lasts until the page is shut */ }
    again();
  });
  SYSTEM.addEventListener("change", again);
  // Another window of the site was switched.
  addEventListener("storage", event => { if (event.key === KEPT) { chosen = event.newValue; again(); } });
})();
