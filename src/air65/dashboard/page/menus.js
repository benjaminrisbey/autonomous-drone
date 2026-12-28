// The menus that open from a word in a box's head: Columns, and More curves. Such a menu lies over all
// else on the page, for a box cuts off what stands out of it. So does the list of tracks on Compare,
// which hangs from the left end of its word, as data-menu says.

import {beside} from "./choices.js";

const OPEN = "[data-menu][open]";
const shut = keeps => { for (const menu of document.querySelectorAll(OPEN)) if (!keeps(menu)) menu.removeAttribute("open"); };

export function menus() {
  // Told of a <details> that has opened or shut. The event doesn't rise, so it is caught on its way down.
  addEventListener("toggle", ({target}) => {
    if (!target.matches?.("[data-menu]")) return;
    const word = target.querySelector("summary"), box = word.nextElementSibling;
    box.togglePopover(target.open);
    if (target.open) beside(box, word.getBoundingClientRect(), word.getBoundingClientRect().width / word.offsetWidth || 1, target.dataset.menu !== "left");
  }, true);
  // It shuts once something beside it is pressed, and once the word that it hangs from has moved.
  addEventListener("click", event => shut(menu => menu.contains(event.target)), true);
  addEventListener("scroll", event => shut(menu => !event.target.contains(menu)), {capture: true, passive: true});
  addEventListener("resize", () => shut(() => false));
  addEventListener("keydown", event => { if (event.key === "Escape") shut(() => false); });
}
