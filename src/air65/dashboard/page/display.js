// Whether the page is shown light or dark: as its device is set, unless one of the two was
// chosen in the settings. What was chosen is kept by the browser, so it holds for that device
// alone. index.html does the same before anything is drawn, so that a dark page never starts
// with a flash of light.

export const DISPLAYS = [["device", "As this device"], ["light", "Light"], ["dark", "Dark"]];
const KEPT = "display";  // the name it is kept by, as index.html reads it

// Where the browser keeps things for this page, or null: a browser that is set to keep nothing
// refuses even to be asked for the place.
function keeps() {
  try {
    return globalThis.localStorage ?? null;
  } catch {
    return null;
  }
}

// What was chosen on this device: "light" or "dark", or "device" where neither was, and where
// the browser keeps nothing.
export function chosen(place = keeps()) {
  let said = null;
  try {
    said = place.getItem(KEPT);
  } catch {
    return "device";
  }
  return said === "light" || said === "dark" ? said : "device";
}

// Keeps what was chosen. Whether the browser kept it: where it keeps nothing, what was chosen
// holds until the page is closed.
export function choose(display, place = keeps()) {
  try {
    if (display === "light" || display === "dark") place.setItem(KEPT, display);
    else place.removeItem(KEPT);
  } catch {
    return false;
  }
  return true;
}

// Whether the page is to be dark: chosen so, or left to a device that is set to dark.
export const dark = (display, deviceIsDark) => display === "dark" || display !== "light" && deviceIsDark;
