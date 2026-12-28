// Light or black, before anything of the page is drawn: a script of its own that holds the page up,
// or a black one would flash up light. The choice is kept by the browser, so each device has its own.
// Light is what a browser has that was never told otherwise.
"use strict";
(() => {
  const KEPT = "look", GROUND = {light: "#DEDEDC", black: "#070707"};
  const read = () => { try { return localStorage.getItem(KEPT); } catch { return null; } };
  function put(black) {
    document.documentElement.classList.toggle("black", black);
    document.querySelector("meta[name=theme-color]")?.setAttribute("content", black ? GROUND.black : GROUND.light);
  }
  put(read() === "black");
  document.addEventListener("click", event => {
    if (!event.target.closest?.("[data-theme]")) return;
    const black = !document.documentElement.classList.contains("black");
    put(black);
    try { localStorage.setItem(KEPT, black ? "black" : "light"); } catch { /* it lasts until the page is shut */ }
    dispatchEvent(new Event("themed"));
  });
  // Another window of the site was switched.
  addEventListener("storage", event => { if (event.key === KEPT) { put(event.newValue === "black"); dispatchEvent(new Event("themed")); } });
})();
