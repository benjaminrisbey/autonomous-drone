// The pictures of Fly that are drawn and not written: what the camera of the drone takes, with where it
// believes the next gate is, the track with the drone in it, and the drone itself as a hologram. Each
// lives in an element of its own that is put wherever the page has room for it, so that it is never
// made anew.

import {turned} from "./fly-parts.js";
import {Hologram} from "./hologram.js";
import {Viewpoint, aboard, path} from "./look.js";
import {Scene} from "./scene.js";
import {show} from "./patch.js";
import {between} from "./vectors.js";

const SHARPEST = 2, PAINT = [.784, .953, .114];
const FAR = .5;  // m between two of the marks along the way ahead, and how many there are
const MANY = 7;
const STANDS_DEG = 35;  // the way that the drone in the hangar is turned: nothing on the site moves by itself

const HOLDS = `<canvas></canvas><p class="undrawn" hidden></p>`;  // the drone, or why it isn't there

function made(look, html) {
  const node = document.createElement("div");
  node.className = look;
  node.innerHTML = html;
  return node;
}
const dark = () => document.documentElement.classList.contains("black");

export class Eyes {
  constructor(root) {
    this.root = root;
    this.kept = {
      camera: made("lens", `<canvas id="picture" width="320" height="240"></canvas><svg id="found" viewBox="0 0 320 240" preserveAspectRatio="xMidYMid meet" aria-hidden="true"></svg><p class="flat" id="blind" hidden></p>`),
      track: made("world", `<canvas id="around"></canvas><svg id="numbers" aria-hidden="true"></svg><p class="flat" id="flat" hidden></p>`),
      drone: made("holds-it", HOLDS), hangar: made("holds-it", HOLDS),
    };
    this.canvas = this.kept.camera.querySelector("canvas");
    this.point = new Viewpoint("Round");
    this.corners = fetch("/flights/drone").then(reply => reply.arrayBuffer()).then(bytes => new Float32Array(bytes));
    this.watchDrags();
  }

  // Puts each where the page has a place for it now.
  place() {
    for (const [name, node] of Object.entries(this.kept)) {
      const home = this.root.querySelector(`[data-own="${name}"]`);
      if (home && node.parentNode !== home) home.append(node);
    }
  }

  draw(model) {
    this.place();
    const s = model.state;
    if (!s) { this.hangar(); return; }
    this.hologram("drone", turned(s));
    this.camera(model);
    this.track(model);
  }

  hologram(name, attitude) {
    const node = this.kept[name];
    if (!node.offsetParent) return;
    if (node.hologram === undefined) {
      node.hologram = null;
      this.corners.then(corners => { node.hologram = new Hologram(node.firstChild, corners); }).catch(error => {
        const says = node.lastChild;
        says.hidden = false;
        says.textContent = `The drone can't be drawn: ${error.message}`;
      });
    }
    node.hologram?.draw(attitude);
  }
  hangar() {
    this.hologram("hangar", turned({heading: STANDS_DEG, pitch: 0, roll: 0}));
  }

  // What was found in the picture, in the picture's own pixels, and the way that it believes it has to go.
  camera({state: s, scene}) {
    const [w, h] = scene.camera || [320, 240], svg = this.kept.camera.querySelector("svg"), blind = this.kept.camera.querySelector("p");
    if (this.canvas.width !== w || this.canvas.height !== h) [this.canvas.width, this.canvas.height] = [w, h];
    svg.setAttribute("viewBox", `0 0 ${w} ${h}`);
    const corner = ([x, y], r = 8) => [[-1, -1], [1, -1], [1, 1], [-1, 1]].map(([i, j]) => `M${(x + i * r).toFixed(1)} ${(y + j * r * .4).toFixed(1)}V${(y + j * r).toFixed(1)}H${(x + i * r * .4).toFixed(1)}`).join("");
    const things = (s.video?.things || []).map(at => corner(at)).join("");
    show(svg, ahead(s, scene, w, h) + (things ? `<path d="${things}" fill="none" stroke="var(--dark)" stroke-width="3.600"/><path d="${things}" fill="none" stroke="var(--pink)" stroke-width="1.600"/>` : ""));
    const row = (s.checks || []).find(c => c.name === "Video"), practice = scene.real === false, none = practice || !s.picture;
    this.canvas.style.visibility = none ? "hidden" : "";
    blind.hidden = !none || practice && !!things;
    const says = practice ? "No video in practice" : row?.fix || "Waiting for the video";
    if (blind.textContent !== says) blind.textContent = says;
  }

  // ---- The track, from wherever one looks.

  track(model) {
    const node = this.kept.track, [canvas, numbers, flat] = node.children;
    if (!node.offsetParent || !model.scene.pipes) return;
    if (this.scene === undefined) {
      try {
        this.scene = new Scene(canvas, matchMedia("(max-width:699px)").matches);
        this.corners.then(corners => { this.scene.model(corners); });
      } catch (error) {
        this.scene = null;
        flat.hidden = false;
        flat.textContent = `The track can't be drawn: ${error.message}`;
      }
    }
    const {scene, point} = this, {state: s, scene: told} = model;
    if (!scene) return;
    if (this.drawn !== told.pipes) {
      this.drawn = told.pipes;
      scene.track({pipes: told.pipes, joints: told.joints});
      point.watch([...told.pipes.flat(), ...told.line || []]);
    }
    const from = model.from;
    if (from !== point.view) point.go(from);
    const wide = canvas.clientWidth, high = canvas.clientHeight;
    if (!wide || !high) return;
    const sharp = Math.min(SHARPEST, devicePixelRatio || 1) * canvas.getBoundingClientRect().width / wide, size = [wide, high].map(x => Math.round(x * sharp));
    if (canvas.width !== size[0] || canvas.height !== size[1]) [canvas.width, canvas.height] = size;
    const [at, seen] = where(s, told), turn = (seen.heading || 0) * Math.PI / 180, now = performance.now();
    const look = point.from({position: at, attitude: turned(seen)}, null, [-Math.cos(turn), -Math.sin(turn)], wide / high, Math.min(.5, (now - (this.then || now)) / 1000));
    this.then = now;
    const mark = stood(told), next = s.motors && s.next_gate != null ? s.next_gate : 0;
    scene.draw(look, {drones: [{position: at, attitude: turned(seen), trail: s.trail?.length > 1 ? s.trail : [at, at], paint: PAINT}], size: point.size, home: {at: mark.slice(0, 2), facing: [Math.cos(mark[2] * Math.PI / 180), Math.sin(mark[2] * Math.PI / 180)]}, gate: told.openings?.[next] || null, night: dark()});
    numbers.setAttribute("viewBox", `0 0 ${wide} ${high}`);
    show(numbers, `<path d="${told.line ? path(look, [...told.line, told.line[0]], wide, high) : ""}" fill="none" stroke="${dark() ? "var(--indigo)" : "var(--blue)"}" stroke-width="${wide > 400 ? 3 : 2}" stroke-linejoin="round" stroke-opacity=".8"/>${gates(look, told, next, wide, high)}`);
  }

  watchDrags() {
    const canvas = this.kept.track.querySelector("canvas"), {point} = this;
    let last = null;
    canvas.addEventListener("pointerdown", event => { last = [event.clientX, event.clientY]; canvas.setPointerCapture(event.pointerId); });
    canvas.addEventListener("pointermove", event => {
      if (!last || !event.buttons) return;
      const [across, down] = [event.clientX - last[0], event.clientY - last[1]];
      last = [event.clientX, event.clientY];
      point.drag(across, down);
    });
    canvas.addEventListener("pointerup", () => { last = null; });
    canvas.addEventListener("wheel", event => { event.preventDefault(); point.nearer(Math.exp(-event.deltaY * .0015)); }, {passive: false});
  }
}

// Where the drone is, or, until it says so, where it is to stand.
const stood = told => told.setup?.place || told.start || [0, 0, 0];
function where(s, told) {
  if (s.place) return [[s.place[0], s.place[1], s.place[2] ?? -(s.height || 0)], s];
  const [n, e, heading] = stood(told);
  return [[n, e, -.02], {heading}];
}

// The numbers of the gates. Gates of a circuit can share an opening.
function gates(look, told, next, wide, high) {
  const places = new Map();
  (told.gates || []).forEach((gate, i) => { const key = gate.slice(0, 3).map(x => x.toFixed(1)).join(" "); places.set(key, {gate, names: [...places.get(key)?.names || [], i + 1]}); });
  const small = wide < 400;
  return [...places.values()].map(({gate, names}) => {
    const on = names.includes(next + 1);
    if (small && !on) return "";
    const said = path(look, [gate.slice(0, 3)], wide, high), at = /^M(-?[\d.]+) (-?[\d.]+)/.exec(said);
    if (!at) return "";
    const text = names.join(", "), w = 9 * text.length + 12;
    return `<g transform="translate(${at[1]} ${at[2]})"><path d="M${-w / 2 + 3} -10H${w / 2 + 3}L${w / 2 - 3} 10H${-w / 2 - 3}z" fill="var(--${on ? "lime" : "dark"})" fill-opacity="${on ? 1 : .82}"/><text y="5" text-anchor="middle" fill="var(--${on ? "dark" : "white"})">${text}</text></g>`;
  }).join("");
}

// The next gate's edge and marks along the way there, as they are in the picture if the drone is where
// it believes it is.
function ahead(s, scene, w, h) {
  if (!s.motors || !scene.lens || !s.place || s.next_gate == null || scene.choice?.plan === "hover") return "";
  const look = aboard({position: where(s, scene)[0], attitude: turned(s)}, scene.lens, w / h, h), edge = scene.openings?.[s.next_gate];
  const round = edge && [...edge, edge[0]].flatMap((corner, i, all) => i ? Array.from({length: 12}, (_, k) => corner.map((x, a) => all[i - 1][a] + (x - all[i - 1][a]) * k / 12)) : []);
  const gate = round ? `<path d="${path(look, [...round, round[0]], w, h)}" fill="none" stroke="var(--dark)" stroke-width="3.400"/><path d="${path(look, [...round, round[0]], w, h)}" fill="none" stroke="var(--lime)" stroke-width="2"/>` : "";
  return gate + marks(look, scene.line, s, w, h);
}
function marks(look, line, s, w, h) {
  if (!line?.length) return "";
  const from = line.reduce((best, p, i) => { const off = Math.hypot(p[0] - s.place[0], p[1] - s.place[1], p[2] + (s.height || 0)); return off < best[0] ? [off, i] : best; }, [Infinity, 0])[1];
  let far = 0, d = "", there = 0;
  for (let i = 1; i < line.length && there < MANY; i++) {
    const a = line[(from + i - 1) % line.length], b = line[(from + i) % line.length];
    far += Math.hypot(b[0] - a[0], b[1] - a[1], b[2] - a[2]);
    if (far < FAR) continue;
    far = 0;
    const [p, q] = [a, b].map(x => /^M(-?[\d.]+) (-?[\d.]+)/.exec(path(look, [x], w, h))?.slice(1).map(Number));
    there += 1;
    if (!p || !q) continue;
    const long = Math.hypot(q[0] - p[0], q[1] - p[1]);
    if (long < .2) continue;
    const [x, y] = [(q[0] - p[0]) / long, (q[1] - p[1]) / long], size = between(16 / there, 3, 11);
    d += `M${(q[0] - size * (x + y)).toFixed(1)} ${(q[1] - size * (y - x)).toFixed(1)}L${q[0]} ${q[1]}L${(q[0] - size * (x - y)).toFixed(1)} ${(q[1] - size * (y + x)).toFixed(1)}`;
  }
  return d && `<path d="${d}" fill="none" stroke="var(--dark)" stroke-width="4.500"/><path d="${d}" fill="none" stroke="var(--lime)" stroke-width="2.400"/>`;
}
