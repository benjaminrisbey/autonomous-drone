// The pipes of a track and their joints as triangles: white tubes, and pink joints with an arm round
// every pipe that they hold. All in the axes of the picture: north, up, east.

import {up} from "./look.js";
import {add, cross, dot, length, unit} from "./vectors.js";

const PIPE_M = .0107, JOINT_M = .017, HELD_M = .05;  // their radii, and how far from its middle a joint holds a pipe
const SIDES = 20, PIECE_M = .03, COLLAR_M = .007, LIP_M = .0018;  // the ring at the mouth of a joint: how long, and how much thicker
const WHITE = [.86, .86, .83], PINK = [.68, .07, .37];
export const PER_CORNER = 12;  // numbers: where, outward, paint, and how far along and round which pipe

// Ways that are all square to this one, once round it.
function round(way) {
  const one = unit(cross(way, Math.abs(way[1]) < .9 ? [0, 1, 0] : [1, 0, 0])), other = cross(way, one);
  return Array.from({length: SIDES + 1}, (_, k) => { const a = 2 * Math.PI * k / SIDES; return one.map((x, i) => Math.cos(a) * x + Math.sin(a) * other[i]); });
}

// Rows of corners become triangles between each two of them.
function quads(out, rows) {
  for (let i = 1; i < rows.length; i++) for (let k = 1; k < rows[i].length; k++) {
    const [a, b, c, d] = [rows[i - 1][k - 1], rows[i - 1][k], rows[i][k], rows[i][k - 1]];
    for (const corner of [a, b, c, a, c, d]) out.push(...corner);
  }
}

function tube(out, begin, end, radius, paint, number = -1) {
  const way = add(end, begin, -1), far = Math.max(length(way), 1e-9), ways = round(way.map(x => x / far)), pieces = Math.max(1, Math.ceil(far / PIECE_M));
  quads(out, Array.from({length: pieces + 1}, (_, i) => ways.map((o, k) => [...add(add(begin, way, i / pieces), o, radius), ...o, ...paint, far * i / pieces, 2 * Math.PI * radius * k / SIDES, number])));
}

function ring(out, middle, way, inner, outer, paint) {
  const ways = round(way);
  quads(out, [inner, outer].map(radius => ways.map(o => [...add(middle, o, radius), ...way, ...paint, middle[0], middle[2], -1])));
}

function ball(out, middle, radius, paint) {
  quads(out, Array.from({length: 11}, (_, i) => Array.from({length: SIDES + 1}, (_, k) => {
    const a = (i / 10 - .5) * Math.PI, b = 2 * Math.PI * k / SIDES, o = [Math.cos(a) * Math.cos(b), Math.sin(a), Math.cos(a) * Math.sin(b)];
    return [...add(middle, o, radius), ...o, ...paint, middle[0] + o[0] * radius, middle[2] + o[2] * radius, -1];
  })));
}

// The arm of a joint that holds a pipe, with a thicker ring where the pipe goes in.
function mouth(out, joint, end) {
  const way = add(end, joint, -1), far = length(way);
  if (far < COLLAR_M) return;
  const ahead = way.map(x => x / far), begin = add(end, ahead, -COLLAR_M), wide = JOINT_M + LIP_M;
  tube(out, joint, end, JOINT_M, PINK);
  tube(out, begin, end, wide, PINK);
  ring(out, begin, ahead.map(x => -x), JOINT_M, wide, PINK);
  ring(out, end, ahead, PIPE_M, wide, PINK);
}

export function pipework(pipes, joints) {
  const out = [], middles = joints.map(up);
  for (const joint of middles) ball(out, joint, JOINT_M, PINK);
  pipes.forEach((pipe, number) => {
    const [begin, end] = pipe.map(up), way = add(end, begin, -1), far = Math.max(length(way), 1e-9), at = metres => add(begin, way, Math.min(far, Math.max(0, metres)) / far);
    tube(out, begin, end, PIPE_M, WHITE, number);
    for (const joint of middles) {
      const along = dot(add(joint, begin, -1), way) / far, nearest = at(along);
      if (length(add(nearest, joint, -1)) < HELD_M / 2) for (const side of [-HELD_M, HELD_M]) mouth(out, nearest, at(along + side));
    }
  });
  return new Float32Array(out);
}
