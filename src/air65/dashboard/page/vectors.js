// Sums with places and ways in the world, and with how a drone is turned.

export const add = (a, b, k = 1) => a.map((x, i) => x + k * b[i]);
export const dot = (a, b) => a.reduce((sum, x, i) => sum + x * b[i], 0);
export const cross = (a, b) => [a[1] * b[2] - a[2] * b[1], a[2] * b[0] - a[0] * b[2], a[0] * b[1] - a[1] * b[0]];
export const length = a => Math.sqrt(dot(a, a));
export const unit = a => { const size = Math.max(length(a), 1e-9); return a.map(x => x / size); };
export const between = (x, low, high) => Math.min(high, Math.max(low, x));

// A vector of the drone's axes in the world's, by its attitude [w, x, y, z].
export function rotate([w, ...v], p) {
  const t = cross(v, p).map(x => 2 * x);
  return add(add(p, t, w), cross(v, t));
}
