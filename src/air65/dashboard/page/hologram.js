// The drone itself as a hologram, turned as it is now: only its edges shine, and one sees through it.

import {NO_3D} from "./scene.js";
import {between} from "./vectors.js";

const SHOWN = .056;  // m from the middle of the drone to the edge of what is drawn
const VERTEX = `#version 300 es
precision highp float;
layout(location = 0) in vec3 corner;  // in the drone's axes: forward, right, down
layout(location = 1) in vec3 normal;
uniform vec4 attitude;
uniform vec2 shape;
out vec3 facing;
out float high;
vec3 turned(vec3 v) { return v + 2.0 * cross(attitude.yzw, cross(attitude.yzw, v) + attitude.x * v); }
// Seen from behind and a little above, so that a roll to the right tips it to the right.
vec3 seen(vec3 v) { return vec3(v.y, -v.z * 0.88 + v.x * 0.47, v.x * 0.88 + v.z * 0.47); }
void main() {
  vec3 at = seen(turned(corner)) / ${SHOWN.toFixed(4)};
  facing = seen(turned(normal));
  high = at.y;
  gl_Position = vec4(at.xy / (1.0 + 0.16 * at.z) * shape, 0.0, 1.0);
}`;
const FRAGMENT = `#version 300 es
precision highp float;
in vec3 facing;
in float high;
uniform vec3 low, top;
out vec4 colour;
void main() {
  float rim = pow(1.0 - abs(normalize(facing).z), 2.2), line = 0.75 + 0.25 * step(0.5, fract(gl_FragCoord.y / 3.0));
  colour = vec4(mix(low, top, clamp(rim * 1.3, 0.0, 1.0)) * (0.05 + 0.85 * rim) * line, 1.0);
}`;
const BLUE = [.17, .35, 1], CYAN = [.25, .85, 1];

export class Hologram {
  // `corners` are the drone's, as /flights/drone has them: where, which way it faces, and its paint.
  constructor(canvas, corners) {
    const gl = canvas.getContext("webgl2", {antialias: true, alpha: true, premultipliedAlpha: true});
    if (!gl) throw new Error(NO_3D);
    [this.gl, this.canvas, this.count] = [gl, canvas, corners.length / 9];
    this.program = gl.createProgram();
    for (const [kind, text] of [[gl.VERTEX_SHADER, VERTEX], [gl.FRAGMENT_SHADER, FRAGMENT]]) {
      const shader = gl.createShader(kind);
      gl.shaderSource(shader, text);
      gl.compileShader(shader);
      gl.attachShader(this.program, shader);
    }
    gl.linkProgram(this.program);
    if (!gl.getProgramParameter(this.program, gl.LINK_STATUS)) throw new Error(gl.getProgramInfoLog(this.program));
    gl.useProgram(this.program);
    gl.bindBuffer(gl.ARRAY_BUFFER, gl.createBuffer());
    gl.bufferData(gl.ARRAY_BUFFER, corners, gl.STATIC_DRAW);
    for (const [place, begin] of [[0, 0], [1, 12]]) { gl.enableVertexAttribArray(place); gl.vertexAttribPointer(place, 3, gl.FLOAT, false, 36, begin); }
    this.at = Object.fromEntries(["attitude", "shape", "low", "top"].map(name => [name, gl.getUniformLocation(this.program, name)]));
    gl.uniform3fv(this.at.low, BLUE);
    gl.uniform3fv(this.at.top, CYAN);
    gl.enable(gl.BLEND);
    gl.blendFunc(gl.ONE, gl.ONE);  // light on light
  }

  draw(attitude) {
    const {gl, canvas} = this, wide = canvas.clientWidth, high = canvas.clientHeight, sharp = between((devicePixelRatio || 1) * (canvas.getBoundingClientRect().width / Math.max(1, wide)), 1, 2.500);
    if (!wide || !high) return;
    const size = [wide, high].map(x => Math.round(x * sharp));
    if (canvas.width !== size[0] || canvas.height !== size[1]) [canvas.width, canvas.height] = size;
    gl.viewport(0, 0, ...size);
    gl.clearColor(0, 0, 0, 0);
    gl.clear(gl.COLOR_BUFFER_BIT);
    gl.uniform4fv(this.at.attitude, attitude);
    gl.uniform2fv(this.at.shape, [1.250 * Math.min(1, high / wide), 1.250 * Math.min(1, wide / high)]);
    gl.drawArrays(gl.TRIANGLES, 0, this.count);
  }
}
