// Draws a flight in its room with the graphics card, live, from wherever one looks: the room that was
// scanned, the pipes in its light, the drones and the way they came.

import {PER_CORNER, pipework} from "./pipework.js";
import {PAD_M} from "./flight.js";
import {up} from "./look.js";

const FARTHEST_M = 60, PIPE_M = .0107;
const BEFORE = .88;  // of the way to a wall is as far as an eye goes that is kept in the room
const NEAR_M = .02;
const DIM = [.62, .86];  // of the room and of the pipes, seen from outside the drone, so that the drone stands out

// Where a corner lands in the picture. The lens puts every corner where it belongs, and long things
// are cut into pieces so short that they follow its bend.
const LOOK = `
uniform vec3 eye, ahead, right, below;
uniform vec4 lens;  // pixels per radian, bend and middle; no pixels mean a plain camera
uniform vec2 whole;  // how wide and high the picture is: in pixels, or for each metre ahead
const vec2 PIXELS = vec2(320.0, 240.0);
vec4 put(vec3 corner, out float angle) {
  vec3 way = corner - eye;
  vec2 side = vec2(dot(way, right), dot(way, below));
  float off = max(length(side), 1e-6), far = length(way), front = dot(way, ahead);
  angle = 0.0;
  if (lens.x == 0.0) return vec4(side / whole * vec2(2.0, -2.0), front - 2.0 * NEAR, front);
  angle = atan(off, front);
  float r = angle;
  for (int i = 0; i < 4; i++) {  // Newton, to undo the bend
    float slope = max(1.0 + 3.0 * lens.y * r * r, 0.1);
    r = clamp(r - (r * (1.0 + lens.y * r * r) - angle) / slope, 0.0, 3.14159);
  }
  vec2 spot = (lens.zw + lens.x * r * side / off - PIXELS / 2.0) / whole * 2.0;
  return vec4(spot * vec2(1.0, -1.0), 2.0 * far / (far + 1.0) - 1.0, 1.0);
}
vec3 way_at(vec2 spot) {  // from -1 to 1, up is more
  vec2 side = spot * vec2(1.0, -1.0) * whole / 2.0;
  if (lens.x == 0.0) return ahead + side.x * right + side.y * below;
  side = (side + PIXELS / 2.0 - lens.zw) / lens.x;
  float r = max(length(side), 1e-6), angle = r * (1.0 + lens.y * r * r);
  return cos(angle) * ahead + sin(angle) * (side.x * right + side.y * below) / r;
}`.replaceAll("NEAR", NEAR_M.toFixed(3));

const HEAD = "#version 300 es\nprecision highp float;\nprecision highp int;\nprecision highp sampler2D;\n";

// As best_film.py develops light, and the other way.
const DEVELOPED = `
uniform float dim;
vec3 developed(vec3 x) {
  x = (x * (2.51 * x + 0.03)) / (x * (2.43 * x + 0.59) + 0.14);
  return dim * pow(clamp(x, 0.0, 1.0), vec3(1.0 / 2.2));
}
vec3 light_of(vec3 shown) {
  vec3 y = pow(shown, vec3(2.2)), a = 2.51 - 2.43 * y, b = 0.03 - 0.59 * y;
  return (sqrt(b * b + 0.56 * a * y) - b) / (2.0 * a);
}`;

const BLOTCHES = `
float chance(vec2 p) { return fract(sin(dot(p, vec2(12.9898, 78.233))) * 43758.547); }
float blotches(vec2 p) {
  vec2 cell = floor(p), u = p - cell;
  u = u * u * (3.0 - 2.0 * u);
  return mix(mix(chance(cell), chance(cell + vec2(1, 0)), u.x), mix(chance(cell + vec2(0, 1)), chance(cell + vec2(1, 1)), u.x), u.y);
}`;

// The X that is painted on the floor where the drone stood and lands again. `painted` is how much of
// the floor its paint covers there: it is worn, and its edges are not quite straight.
const X = BLOTCHES + `
uniform vec4 pad;  // its middle and where the drone faced, both north and east; all 0 for none
const vec3 YELLOW = vec3(0.90, 0.43, 0.012);
float painted(vec2 place) {
  if (pad.zw == vec2(0.0)) return 0.0;
  vec2 off = place - pad.xy, turned = vec2(dot(off, pad.zw), pad.z * off.y - pad.w * off.x);
  vec2 along = abs(vec2(turned.x + turned.y, turned.x - turned.y)) * 0.70711;
  float edge = min(max(along.x - LONG, along.y - WIDE), max(along.y - LONG, along.x - WIDE));
  float soft = max(fwidth(edge), 1e-5), fine = 1.0 - smoothstep(0.001, 0.006, soft);
  edge += 0.002 * (blotches(place * 160.0) - 0.5);
  float bare = smoothstep(0.66, 0.9, 0.6 * blotches(place * 45.0) + 0.4 * blotches(place * 230.0));
  return (1.0 - smoothstep(-0.7 * soft, 0.7 * soft, edge)) * (0.94 - 0.5 * bare * fine);
}`.replaceAll("LONG", PAD_M.long.toFixed(4)).replaceAll("WIDE", PAD_M.wide.toFixed(4));

const ROOM_VS = HEAD + LOOK + `
layout(location = 0) in vec3 corner;
layout(location = 1) in vec2 where;
out vec2 at;
out vec3 place;
out float angle;
void main() { at = where; place = corner; gl_Position = put(corner, angle); }`;

// The room with the shadows that the pipes throw in it.
const ROOM_FS = HEAD + DEVELOPED + X + `
in vec2 at;
in vec3 place;
in float angle;
uniform sampler2D light, soft, pipes;  // both ends of each pipe, one below the other
uniform vec3 eye;
uniform vec4 scanned;  // from where the room was, and 1 for an eye that is outside of it
uniform int many;
uniform vec4 lamp;  // the way to it, and its share of the light on the floor
out vec4 colour;
const float THICK = ${PIPE_M};
float left_by_pipes(vec3 facing) {
  float near = 0.0, before_lamp = 0.0;
  for (int i = 0; i < many; i++) {
    vec3 a = texelFetch(pipes, ivec2(i, 0), 0).xyz - place, line = texelFetch(pipes, ivec2(i, 1), 0).xyz - place - a;
    float long2 = max(dot(line, line), 1e-6), off = length(a + clamp(-dot(a, line) / long2, 0.0, 1.0) * line);
    near += min(THICK / max(off, THICK), 1.0) * exp(-off / 0.2);
    // Where the way to the lamp comes nearest to the pipe.
    float slant = dot(line, lamp.xyz), level = max(long2 - slant * slant, 1e-6);
    vec3 there = a + clamp((dot(a, lamp.xyz) * slant - dot(a, line)) / level, 0.0, 1.0) * line;
    float far = dot(there, lamp.xyz);
    if (far <= 0.0) continue;
    float blur = 0.12 * far, apart = length(there - far * lamp.xyz);
    before_lamp += min(THICK / (0.5 * blur + 1e-4), 1.0) * (1.0 - smoothstep(max(THICK - blur, 0.0), THICK + blur, apart));
  }
  float faces = clamp(3.0 * dot(facing, lamp.xyz), 0.0, 1.0);
  return (1.0 - 0.55 * min(near, 1.0)) * (1.0 - faces * lamp.w * min(before_lamp, 1.0));
}
void main() {
  if (angle > 2.4) discard;  // behind the lens
  vec3 facing = normalize(cross(dFdx(place), dFdy(place)) + 1e-12);
  // From outside, the walls and the ceiling that are in the way show their backs, and are left out.
  if (scanned.w > 0.0 && dot(facing, eye - place) * dot(facing, scanned.xyz - place) < 0.0) discard;
  if (dot(facing, eye - place) < 0.0) facing = -facing;
  vec3 shown = light_of(texture(light, at).rgb);
  float paint = abs(place.y) < 0.15 && facing.y > 0.0 ? painted(place.xz) : 0.0;
  if (paint > 0.0) {
    // It gets as much light as the floor round about, which throws back a fifth of it, and as unevenly.
    vec3 round_ = vec3(0.0);
    for (int i = 0; i < 8; i++) round_ += light_of(texture(light, at + 0.012 * vec2(cos(float(i) * 0.785), sin(float(i) * 0.785))).rgb) / 8.0;
    const vec3 GREY = vec3(0.3, 0.6, 0.1);
    float floor_ = dot(round_, GREY), uneven = clamp((dot(shown, GREY) + 0.02) / (floor_ + 0.02), 0.6, 1.5);
    vec3 falls = max(vec3(floor_ / 0.2), 0.8 * textureLod(soft, vec2(0.5, 0.02), 0.0).rgb);
    shown = mix(shown, YELLOW * falls * uneven, paint);
  }
  // The paint is dimmed less than the room, as the pipes are, or it would be brown.
  colour = vec4(developed(shown * left_by_pipes(facing)) * mix(1.0, min(1.0 / dim, 1.45), paint), 1.0);
}`;

const PIPE_VS = HEAD + LOOK + `
layout(location = 0) in vec3 corner;
layout(location = 1) in vec3 outward;
layout(location = 2) in vec3 paint;
layout(location = 3) in vec3 where;
out vec3 tint, facing, place, mark;
out float angle;
void main() { tint = paint; facing = outward; place = corner; mark = where; gl_Position = put(corner, angle); }`;

const PIPE_FS = HEAD + DEVELOPED + BLOTCHES + `
in vec3 tint, facing, place;
in vec3 mark;  // metres along the pipe, metres round it, and its number, or -1 for a joint
in float angle;
uniform vec3 eye;
uniform sampler2D soft, gloss;
uniform float turn;
out vec4 colour;
vec2 at(vec3 way) {  // where that is in the panorama
  float c = cos(turn), s = sin(turn);
  vec2 level = vec2(c * way.x + s * way.z, c * way.z - s * way.x);
  return vec2(atan(level.y, level.x) / 6.28318 + 0.5, clamp(0.5 - asin(clamp(way.y, -1.0, 1.0)) / 3.14159, 0.02, 0.98));
}
void main() {
  if (angle > 2.4) discard;
  vec3 out_ = normalize(facing), back = normalize(eye - place), base = tint;
  vec2 spot = mark.xy + 7.3 * mark.z;
  float smudge = blotches(spot * vec2(14.0, 60.0)), worn = blotches(spot * vec2(90.0, 700.0));
  base *= 1.0 - 0.09 * smudge - 0.10 * smoothstep(0.72, 0.95, worn);
  if (mark.z >= 0.0) {  // what the maker prints on a pipe, once in every 30 cm
    float along = mod(spot.x, 0.3), over = (mark.y - 0.012) / 0.0045;
    vec2 letter = vec2(floor(along / 0.0035), floor(over * 5.0));
    float there = step(0.0, over) * step(over, 1.0) * step(along, 0.13);
    float ink = there * step(0.45, chance(letter + mark.z)) * step(0.22, fract(along / 0.0035));
    ink = mix(ink, 0.45 * there, clamp(fwidth(mark.x) / 0.0035, 0.0, 1.0));  // too small to be read, it is a grey line
    base = mix(base, vec3(0.1, 0.13, 0.25), 0.55 * ink);
  }
  float floor_near = mix(0.45, 1.0, smoothstep(0.0, 0.05, place.y));
  vec3 light = base * floor_near * textureLod(soft, at(out_), 0.0).rgb;
  float rim = pow(1.0 - clamp(dot(out_, back), 0.0, 1.0), 5.0);
  light += (0.045 + 0.4 * rim) * (1.0 - 0.5 * worn) * floor_near * min(textureLod(gloss, at(reflect(-back, out_)), 0.0).rgb, vec3(4.0));
  colour = vec4(developed(0.8 * light), 1.0);
}`;

const GROUND_VS = `#version 300 es
out vec2 spot;
const vec2 CORNERS[3] = vec2[3](vec2(-1, -1), vec2(3, -1), vec2(-1, 3));
void main() { spot = CORNERS[gl_VertexID]; gl_Position = vec4(spot, 0.0, 1.0); }`;

// A dark floor with a line every metre, for a flight without a room.
const GROUND_FS = HEAD + LOOK + X + `
in vec2 spot;
out vec4 colour;
void main() {
  vec3 way = normalize(way_at(spot)), sky = mix(vec3(0.075, 0.085, 0.1), vec3(0.03), clamp(way.y * 1.5, 0.0, 1.0)), paint = sky;
  if (way.y < -1e-3 && eye.y > 0.0) {
    float far = -eye.y / way.y;
    vec2 at = eye.xz + far * way.xz, wide = max(fwidth(at), vec2(1e-5)), off = abs(fract(at - 0.5) - 0.5) / wide;
    float line = 1.0 - smoothstep(0.6, 2.2, min(off.x, off.y));
    line *= 1.0 - smoothstep(0.15, 0.5, max(wide.x, wide.y));  // too fine to be seen there
    paint = mix(sky, mix(vec3(0.085, 0.095, 0.11), vec3(0.3, 0.33, 0.38), line), exp(-far / 25.0));
    paint = mix(paint, vec3(0.78, 0.6, 0.02), painted(at));
  }
  colour = vec4(paint, 1.0);
}`;

const DRONE_VS = HEAD + LOOK + `
layout(location = 0) in vec3 corner;  // in the drone's axes: forward, right, down
layout(location = 1) in vec3 normal;
layout(location = 2) in vec3 paint;
uniform vec3 place;
uniform vec4 attitude, wash;
uniform float size;
out vec4 tint;
vec3 turned(vec3 v) { return v + 2.0 * cross(attitude.yzw, cross(attitude.yzw, v) + attitude.x * v); }
vec3 as_up(vec3 v) { return vec3(v.x, -v.z, v.y); }
void main() {
  float angle;
  gl_Position = put(place + as_up(turned(corner * size)), angle);
  float light = 0.62 + 0.5 * max(0.0, dot(as_up(turned(normal)), normalize(vec3(0.3, 1.0, 0.4))));
  tint = vec4(mix(paint, wash.rgb, wash.a) * light, 1.0);
}`;
const FLAT_FS = HEAD + "in vec4 tint;\nout vec4 colour;\nvoid main() { colour = tint; }";

const TRAIL_VS = HEAD + LOOK + `
layout(location = 0) in vec3 corner;
layout(location = 1) in vec2 where;  // across it, from -1 to 1, and how new it is
out vec2 at;
void main() { float angle; at = where; gl_Position = put(corner, angle); }`;
const TRAIL_FS = HEAD + `
in vec2 at;
uniform vec3 paint;
out vec4 colour;
void main() {
  float edge = 1.0 - at.x * at.x, core = smoothstep(0.55, 0.9, edge);
  colour = vec4(mix(paint, vec3(1.0), 0.45 * core), at.y * at.y * (0.35 * edge + 0.65 * core));
}`;

class Program {
  constructor(gl, vertex, fragment) {
    this.gl = gl;
    this.it = gl.createProgram();
    for (const [kind, text] of [[gl.VERTEX_SHADER, vertex], [gl.FRAGMENT_SHADER, fragment]]) {
      const shader = gl.createShader(kind);
      gl.shaderSource(shader, text);
      gl.compileShader(shader);
      gl.attachShader(this.it, shader);
    }
    gl.linkProgram(this.it);
    if (!gl.getProgramParameter(this.it, gl.LINK_STATUS)) throw new Error(gl.getAttachedShaders(this.it).map(s => gl.getShaderInfoLog(s)).join(" ") || gl.getProgramInfoLog(this.it));
    this.places = new Map();
  }

  at(name) {
    if (!this.places.has(name)) this.places.set(name, this.gl.getUniformLocation(this.it, name));
    return this.places.get(name);
  }

  // Numbers and vectors. One that the shader has no use for is left out by itself.
  set(all) { for (const [name, value] of Object.entries(all)) Array.isArray(value) ? this.gl[`uniform${value.length}fv`](this.at(name), value) : this.gl.uniform1f(this.at(name), value); }

  use(look, textures = {}) {
    const gl = this.gl;
    gl.useProgram(this.it);
    this.set(look);
    Object.entries(textures).forEach(([name, texture], i) => {
      gl.activeTexture(gl.TEXTURE0 + i);
      gl.bindTexture(gl.TEXTURE_2D, texture);
      gl.uniform1i(this.at(name), i);
    });
  }
}

// The corners of the room, from how near it is in every direction: {corners, where, faces}. With
// `coarse` only every so many of the pieces that there are.
export function skin(told, near, coarse = 1) {
  const [high, wide] = told.pieces, rows = high / coarse, columns = wide / coarse, many = (rows + 1) * (columns + 1);
  const corners = new Float32Array(3 * many), where = new Uint16Array(2 * many), faces = new Uint32Array(6 * rows * columns), spot = up(told.spot);
  for (let i = 0, n = 0; i <= rows; i++) {
    const down = (i / rows - .5) * Math.PI, level = Math.cos(down);
    for (let k = 0; k <= columns; k++, n++) {
      const turn = (k / columns - .5) * 2 * Math.PI + told.turn, one_over = near[i * coarse * wide + k * coarse % wide] / 65535 * told.most;
      const far = Math.min(told.size / Math.max(one_over, 1e-6), FARTHEST_M);
      corners.set([spot[0] + far * level * Math.cos(turn), spot[1] - far * Math.sin(down), spot[2] + far * level * Math.sin(turn)], 3 * n);
      where.set([Math.round(k / columns * 65535), Math.round(i / rows * 65535)], 2 * n);
      if (i < rows && k < columns) faces.set([n, n + 1, n + columns + 2, n, n + columns + 2, n + columns + 1], 6 * (i * columns + k));
    }
  }
  return {corners, where, faces};
}

// Keeps an eye in the room: it gives the same place, or one before the wall that it is behind.
// `before` is how much of the way to the wall it may go.
export function within(told, near, before = BEFORE) {
  const [high, wide] = told.pieces, spot = up(told.spot);
  return eye => {
    const way = eye.map((x, i) => x - spot[i]), far = Math.hypot(...way);
    if (far < 1e-6) return eye;
    const row = Math.round((Math.asin(-way[1] / far) / Math.PI + .5) * high), column = Math.round(((Math.atan2(way[2], way[0]) - told.turn) / (2 * Math.PI) + 1.5) * wide) % wide;
    const most = before * told.size / Math.max(near[row * wide + column] / 65535 * told.most, 1e-6);
    return far <= most ? eye : spot.map((x, i) => x + way[i] / far * most);
  };
}

export const NO_3D = "this browser can't draw in 3D";

export class Scene {
  // `coarse` is for a phone: a quarter of the triangles, and fewer pixels.
  constructor(canvas, coarse = false) {
    const gl = canvas.getContext("webgl2", {antialias: true, alpha: false, powerPreference: "high-performance"});
    if (!gl) throw new Error(NO_3D);
    [this.gl, this.canvas, this.coarse] = [gl, canvas, coarse];
    this.programs = {ground: new Program(gl, GROUND_VS, GROUND_FS), room: new Program(gl, ROOM_VS, ROOM_FS), pipes: new Program(gl, PIPE_VS, PIPE_FS), drone: new Program(gl, DRONE_VS, FLAT_FS), trail: new Program(gl, TRAIL_VS, TRAIL_FS)};
    this.nothing = gl.createVertexArray();
    this.trail = this.mesh([[0, 3, gl.FLOAT, 20, 0], [1, 2, gl.FLOAT, 20, 12]], null);
    gl.enable(gl.DEPTH_TEST);
    gl.depthFunc(gl.LEQUAL);
  }

  // Corners on the graphics card. `parts` say what each has: its number, how many, of which kind,
  // how far from one corner to the next, and where in that it begins.
  mesh(parts, ...buffers) {
    const gl = this.gl, array = gl.createVertexArray(), kept = buffers.map(data => {
      const buffer = gl.createBuffer();
      gl.bindBuffer(gl.ARRAY_BUFFER, buffer);
      if (data) gl.bufferData(gl.ARRAY_BUFFER, data, gl.STATIC_DRAW);
      return buffer;
    });
    gl.bindVertexArray(array);
    for (const [place, numbers, kind, step, begin, which = 0] of parts) {
      gl.bindBuffer(gl.ARRAY_BUFFER, kept[which]);
      gl.enableVertexAttribArray(place);
      gl.vertexAttribPointer(place, numbers, kind, kind !== gl.FLOAT, step, begin);
    }
    gl.bindVertexArray(null);
    return {array, buffers: kept};
  }

  texture(inner, format, kind, data, size, smooth = true) {
    const gl = this.gl, texture = gl.createTexture();
    gl.bindTexture(gl.TEXTURE_2D, texture);
    gl.pixelStorei(gl.UNPACK_ALIGNMENT, 1);
    if (size) gl.texImage2D(gl.TEXTURE_2D, 0, inner, size[1], size[0], 0, format, kind, data);
    else gl.texImage2D(gl.TEXTURE_2D, 0, inner, format, kind, data);
    for (const [name, value] of [[gl.TEXTURE_MIN_FILTER, smooth ? gl.LINEAR : gl.NEAREST], [gl.TEXTURE_MAG_FILTER, smooth ? gl.LINEAR : gl.NEAREST], [gl.TEXTURE_WRAP_S, smooth ? gl.REPEAT : gl.CLAMP_TO_EDGE], [gl.TEXTURE_WRAP_T, gl.CLAMP_TO_EDGE]]) gl.texParameteri(gl.TEXTURE_2D, name, value);
    return texture;
  }

  // The room as the server tells it: its light on the pipes, how near it is, and its picture.
  furnish(told, numbers, picture) {
    const gl = this.gl, size = ([high, wide]) => high * wide * 4;
    const soft = new Uint16Array(numbers, 0, size(told.soft)), gloss = new Uint16Array(numbers, soft.byteLength, size(told.gloss));
    this.shine = {turn: told.turn ?? 0, lamp: [...up(told.lamp), told.lamp[3]], soft: this.texture(gl.RGBA16F, gl.RGBA, gl.HALF_FLOAT, soft, told.soft), gloss: this.texture(gl.RGBA16F, gl.RGBA, gl.HALF_FLOAT, gloss, told.gloss)};
    this.room = null;
    this.inside = eye => eye;
    this.outside = () => false;
    if (!told.name || !picture) return;
    const near = new Uint16Array(numbers, soft.byteLength + gloss.byteLength), {corners, where, faces} = skin(told, near, this.coarse ? 2 : 1);
    this.inside = within(told, near);
    const upto = within(told, near, 1);
    this.outside = eye => upto(eye) !== eye;
    const mesh = this.mesh([[0, 3, gl.FLOAT, 12, 0, 0], [1, 2, gl.UNSIGNED_SHORT, 4, 0, 1]], corners, where), index = gl.createBuffer();
    gl.bindVertexArray(mesh.array);
    gl.bindBuffer(gl.ELEMENT_ARRAY_BUFFER, index);
    gl.bufferData(gl.ELEMENT_ARRAY_BUFFER, faces, gl.STATIC_DRAW);
    gl.bindVertexArray(null);
    this.room = {spot: up(told.spot), array: mesh.array, count: faces.length, light: this.texture(gl.RGBA8, gl.RGBA, gl.UNSIGNED_BYTE, picture)};
  }

  model(corners) {
    const gl = this.gl;
    this.drone = {...this.mesh([0, 1, 2].map(i => [i, 3, gl.FLOAT, 36, 12 * i]), corners), count: corners.length / 9};
  }

  track(track) {
    const gl = this.gl, old = this.pipes;
    if (old) { gl.deleteVertexArray(old.array); old.buffers.forEach(b => gl.deleteBuffer(b)); gl.deleteTexture(old.ends); }
    this.pipes = null;
    if (!track?.pipes.length) return;
    const corners = pipework(track.pipes, track.joints), many = track.pipes.length;
    const ends = new Float32Array([0, 1].flatMap(end => track.pipes.flatMap(pipe => [...up(pipe[end]), 1])));
    this.pipes = {...this.mesh([0, 1, 2, 3].map(i => [i, 3, gl.FLOAT, 48, 12 * i]), corners), count: corners.length / PER_CORNER, many, ends: this.texture(gl.RGBA32F, gl.RGBA, gl.FLOAT, ends, [2, many], false)};
  }

  // `drones` are {position, attitude, trail, paint, ghost}, drawn `size` times as large as they are.
  // `home` is where the drone stood and how it faced, for the X that is painted there.
  draw(look, {drones, size, empty, home}) {
    const gl = this.gl, {canvas} = this, bends = look.lens[0] > 0, room = empty ? null : this.room, pad = home ? [...home.at, ...home.facing] : [0, 0, 0, 0];
    const {width: wide, height: high} = canvas;
    gl.viewport(0, 0, wide, high);
    gl.depthMask(true);
    gl.clear(gl.COLOR_BUFFER_BIT | gl.DEPTH_BUFFER_BIT);
    const outside = room && !bends && this.outside(look.eye);
    if (!room || outside) {
      gl.disable(gl.DEPTH_TEST);
      this.programs.ground.use(look);
      this.programs.ground.set({pad: room ? [0, 0, 0, 0] : pad});
      gl.bindVertexArray(this.nothing);
      gl.drawArrays(gl.TRIANGLES, 0, 3);
      gl.enable(gl.DEPTH_TEST);
    }
    if (room) {
      const program = this.programs.room;
      program.use(look, {light: room.light, soft: this.shine.soft, ...(this.pipes ? {pipes: this.pipes.ends} : {pipes: room.light})});
      program.set({dim: bends ? 1 : DIM[0], lamp: this.shine.lamp, pad, scanned: [...room.spot, outside ? 1 : 0]});
      gl.uniform1i(program.at("many"), this.pipes?.many ?? 0);
      gl.bindVertexArray(room.array);
      gl.drawElements(gl.TRIANGLES, room.count, gl.UNSIGNED_INT, 0);
    }
    if (this.pipes && this.shine) {
      const program = this.programs.pipes;
      program.use(look, {soft: this.shine.soft, gloss: this.shine.gloss});
      program.set({dim: bends ? 1 : DIM[1], turn: this.shine.turn});
      gl.bindVertexArray(this.pipes.array);
      gl.drawArrays(gl.TRIANGLES, 0, this.pipes.count);
    }
    if (!bends && this.drone) {  // or they would be in front of the camera
      this.programs.drone.use(look);
      gl.bindVertexArray(this.drone.array);
      for (const {position, attitude, paint, ghost} of drones) {
        this.programs.drone.set({place: up(position), attitude, wash: ghost ? [...paint, .75] : [1, 1, 1, .12], size});
        gl.drawArrays(gl.TRIANGLES, 0, this.drone.count);
      }
      gl.enable(gl.BLEND);
      gl.blendFunc(gl.SRC_ALPHA, gl.ONE_MINUS_SRC_ALPHA);
      gl.depthMask(false);
      this.programs.trail.use(look);
      gl.bindVertexArray(this.trail.array);
      gl.bindBuffer(gl.ARRAY_BUFFER, this.trail.buffers[0]);
      for (const {trail, paint} of drones) {
        const strip = ribbon(trail.map(up), look.eye);
        gl.bufferData(gl.ARRAY_BUFFER, strip, gl.DYNAMIC_DRAW);
        this.programs.trail.set({paint});
        gl.drawArrays(gl.TRIANGLE_STRIP, 0, strip.length / 5);
      }
      gl.disable(gl.BLEND);
      gl.depthMask(true);
    }
    gl.bindVertexArray(null);
  }
}

// A flat strip along these places that faces the eye, and is never thinner than can be seen.
function ribbon(places, eye) {
  const out = new Float32Array(10 * places.length), last = places.length - 1;
  places.forEach((p, i) => {
    const a = places[Math.max(0, i - 1)], b = places[Math.min(last, i + 1)], way = b.map((x, k) => x - a[k]), to = eye.map((x, k) => x - p[k]);
    const side = [way[1] * to[2] - way[2] * to[1], way[2] * to[0] - way[0] * to[2], way[0] * to[1] - way[1] * to[0]], far = Math.hypot(...to), size = Math.max(Math.hypot(...side), 1e-9);
    const half = Math.max(.007, .0028 * far) / size;
    for (const [k, way] of [[0, -1], [1, 1]]) out.set([p[0] + way * half * side[0], p[1] + way * half * side[1], p[2] + way * half * side[2], way, i / Math.max(1, last)], 10 * i + 5 * k);
  });
  return out;
}
