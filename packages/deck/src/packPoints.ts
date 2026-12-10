// Points as the splat reads them, [x, y, w] per point — and the one place host data is sanitised.
//
// A single NaN weight poisons every grid cell its kernel touches: additive blending turns the whole
// footprint (±4σ) into NaN, which draws as a solid block. That is what a normalised sparse score
// gives for every row without a value ((value − min) / range), and it looks like a rendering bug,
// not bad input. The shader can't be trusted to catch it — WGSL compilers may assume NaN never
// occurs and fold `w == w` to true — so it is done here, on the host, in the loop that packs the
// points anyway.
//
// - a non-finite weight counts as 0;
// - a point with a non-finite coordinate is left out (weight 0), and kept out of the bounds, where an
//   Infinity would otherwise stretch the grid over nothing.
//
// The bounds cover only points that contribute (weight ≠ 0), so a category or filter that selects a
// corner of the data gets a grid over that corner, not over everything.

import type { Bounds } from "./fieldPlan";

export interface PackedPoints {
  /** [x, y, w] per point; at least one point's worth, so the buffer is never zero-sized. */
  xyw: Float32Array;
  /** Points packed (including left-out ones, which carry weight 0). */
  n: number;
  /** Bounds of the contributing points, or null if none contribute. */
  bounds: Bounds | null;
  /** The largest weight (0 if none contribute) — the fixed-point scale of the compute splat. */
  maxWeight: number;
}

export function packPoints(x: ArrayLike<number>, y: ArrayLike<number>, weights?: ArrayLike<number> | null): PackedPoints {
  const n = Math.min(x.length, y.length);
  const xyw = new Float32Array(Math.max(1, n) * 3);
  let minX = Infinity;
  let minY = Infinity;
  let maxX = -Infinity;
  let maxY = -Infinity;
  let maxWeight = 0;
  for (let i = 0; i < n; i++) {
    const px = x[i]!;
    const py = y[i]!;
    const raw = weights ? weights[i]! : 1;
    const placed = Number.isFinite(px) && Number.isFinite(py);
    const w = placed && Number.isFinite(raw) ? raw : 0;
    xyw[3 * i] = placed ? px : 0;
    xyw[3 * i + 1] = placed ? py : 0;
    xyw[3 * i + 2] = w;
    if (w === 0) continue;
    if (w > maxWeight) maxWeight = w;
    if (px < minX) minX = px;
    if (px > maxX) maxX = px;
    if (py < minY) minY = py;
    if (py > maxY) maxY = py;
  }
  return { xyw, n, bounds: minX <= maxX ? [minX, minY, maxX, maxY] : null, maxWeight };
}

export interface PackedPositions {
  /** [x, y] per point, as given: the splat leaves out a point with a non-finite coordinate itself.
   *  At least one point's worth, so the buffer is never zero-sized. */
  xy: Float32Array;
  /** Points packed. */
  n: number;
  /** Bounds of the points with finite coordinates (as f32), whatever their weights; null if there are none. */
  bounds: Bounds | null;
}

/**
 * The positions alone, for a splat that reads weights from a buffer of their own — so a weight change
 * (a filter step) repacks and uploads nothing but the weights. The bounds cover every placed point,
 * not just the contributing ones: they no longer depend on the weights, so a filter does not need a
 * scan over the points to find them.
 */
export function packPositions(x: ArrayLike<number>, y: ArrayLike<number>): PackedPositions {
  const n = Math.min(x.length, y.length);
  const xy = new Float32Array(Math.max(1, n) * 2);
  let minX = Infinity;
  let minY = Infinity;
  let maxX = -Infinity;
  let maxY = -Infinity;
  for (let i = 0; i < n; i++) {
    const px = x[i]!;
    const py = y[i]!;
    xy[2 * i] = px;
    xy[2 * i + 1] = py;
    // As the splat sees them: a value finite here may overflow to Infinity as f32.
    if (!(isFiniteF32(px) && isFiniteF32(py))) continue;
    if (px < minX) minX = px;
    if (px > maxX) maxX = px;
    if (py < minY) minY = py;
    if (py > maxY) maxY = py;
  }
  return { xy, n, bounds: minX <= maxX ? [minX, minY, maxX, maxY] : null };
}

/** Finite once stored as f32, which is how the splat reads it: 1e40 is finite here but not there. */
const isFiniteF32 = (v: number) => Number.isFinite(Math.fround(v));

/** The largest finite weight among the placed points (0 if none is positive) — the atomic splat's
 *  fixed-point scale. A point the splat leaves out (a non-finite coordinate) must not set it: one
 *  huge weight there would scale every real contribution down to nothing. */
export function maxFiniteWeight(weights: ArrayLike<number>, n: number, x: ArrayLike<number>, y: ArrayLike<number>): number {
  let m = 0;
  for (let i = 0; i < n; i++) {
    const w = Math.fround(weights[i]!);
    if (w > m && w !== Infinity && isFiniteF32(x[i]!) && isFiniteF32(y[i]!)) m = w;
  }
  return m;
}
