// A pointer that is moved with H, J, K and L, as in Vim, for all that no other key reaches: a place
// on a flight's line, a view that is turned, the edge of a box. To the page it is a mouse. While it
// is there the mouse's own is out of sight, and the mouse takes over again as soon as it is moved.
//
// It never flies the drone: keys.js doesn't open it on Fly, where L lands and Space starts, shuts it
// when motors run, and names what it is never to press.

const TAP_PX = 10;  // as far as one press goes
const SOON_MS = 180;  // held for longer, the key runs on
const [SLOW, FAST, GROWS_MS] = [300, 1500, 800];  // and ever quicker, in pixels a second

export const WAYS = {h: [-1, 0], j: [0, 1], k: [0, -1], l: [1, 0]};

// How many pixels a second it goes when a key has run on for so long.
export const speed = ms => SLOW + (FAST - SLOW) * Math.min(1, ms / GROWS_MS);

// Where it gets to from `at`, in a window of that size, and how far past its edge it would have been.
export function moved([x, y], [across, down], [wide, high]) {
  const within = (to, size) => Math.max(0, Math.min(size - 1, to)), to = [within(x + across, wide), within(y + down, high)];
  return [to, [x + across - to[0], y + down - to[1]]];
}

// `never` says what it doesn't press, and `past` is told how far down it was moved past the window's edge.
export function pointer({never, past}) {
  const arrow = document.createElement("div"), down = new Map();  // the keys that are held, and since when
  arrow.className = "arrow";
  arrow.hidden = true;
  document.body.append(arrow);
  let at = null, mouse = 1, held = null, due = 0, last = 0;  // `held` is what is being dragged

  const under = () => document.elementFromPoint(...at) || document.documentElement;
  const allowed = node => !node.closest(never) && !node.closest(":disabled");
  function tell(node, type, more = {}) {
    const Kind = type.startsWith("pointer") ? PointerEvent : MouseEvent;
    node.dispatchEvent(new Kind(type, {bubbles: true, cancelable: true, composed: true, view: window, clientX: at[0], clientY: at[1], pointerId: mouse, pointerType: "mouse", isPrimary: true, buttons: held ? 1 : 0, ...more}));
  }
  function place() {
    arrow.style.transform = `translate(${at[0]}px,${at[1]}px)`;
    tell(held || under(), "pointermove");
  }
  function by(across, along) {
    const [to, [, over]] = moved(at, [across, along], [innerWidth, innerHeight]);
    at = to;
    if (over && !held) past(over);
    place();
  }
  function frame(now) {
    let across = 0, along = 0;
    for (const [key, since] of down) {
      const ran = now - since - SOON_MS;
      if (ran <= 0) continue;
      const far = speed(ran) * Math.min(ran, now - last) / 1000;
      across += WAYS[key][0] * far;
      along += WAYS[key][1] * far;
    }
    last = now;
    if (across || along) by(across, along);
    due = down.size ? requestAnimationFrame(frame) : 0;
  }
  const rest = () => down.clear();

  function release(type = "pointerup") {
    const node = held;
    held = null;
    arrow.classList.remove("holds");
    tell(node, type);
  }

  addEventListener("keyup", event => down.delete(event.key.toLowerCase()));
  addEventListener("blur", rest);
  addEventListener("pointermove", event => {
    if (!event.isTrusted) return;
    mouse = event.pointerId;
    if (arrow.hidden) at = [event.clientX, event.clientY];
    else if (event.movementX || event.movementY) shut();  // a page that changes under the mouse says so too, and moves nothing
  }, {capture: true, passive: true});

  function shut() {
    if (arrow.hidden) return;
    if (held) release("pointercancel");
    rest();
    arrow.hidden = true;
    document.documentElement.classList.remove("pointed");
  }
  return {
    shut,
    get open() { return !arrow.hidden; },
    // Where the mouse was, or in the middle where it was never seen.
    show() {
      at = moved(at || [innerWidth / 2, innerHeight / 2], [0, 0], [innerWidth, innerHeight])[0];
      arrow.hidden = false;
      document.documentElement.classList.add("pointed");
      place();
    },
    go(key, times, repeats) {
      if (repeats) return;  // it runs on by itself
      by(...WAYS[key].map(way => way * TAP_PX * times));
      const now = performance.now();
      down.set(key, now);
      if (!due) { last = now; due = requestAnimationFrame(frame); }
    },
    // Presses what is under it, and gives that, or lets go of what is held.
    press() {
      if (held) { release(); return null; }
      const node = under();
      if (!allowed(node)) return null;
      for (const type of ["pointerdown", "mousedown"]) tell(node, type, {buttons: 1});
      for (const type of ["pointerup", "mouseup", "click"]) tell(node, type);
      return node;
    },
    // Takes hold of what is under it, so that moving drags it, and with the next press lets go.
    hold() {
      if (held) { release(); return; }
      const node = under();
      if (!allowed(node)) return;
      held = node;
      arrow.classList.add("holds");
      tell(node, "pointerdown");
    },
  };
}
