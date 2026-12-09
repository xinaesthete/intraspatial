// Geometry of a Multiscale: how a `(level, x, y, z)` chunk maps to level-L voxel
// extents, to a level-0 array box, and to a world AABB — plus the scalar world
// voxel size that the Nyquist selection compares against the projected pixel pitch.

import { type Aabb, length, type Vec3, worldAabbOfArrayBox } from "./math";
import { bytesPerSample, type LevelTransform, type Multiscale, worldFromArrayOf } from "./types";

const ceilDiv = (a: number, b: number): number => Math.ceil(a / b);

/** Voxel dimensions of level L. Uses the Resource's real per-level dims when known (`ms.levelDims`,
 *  e.g. a floor-halving OME-Zarr pyramid), else the `ceil(dims0 / 2^L)` idealisation. */
export function levelVoxelDims(ms: Multiscale, level: number): [number, number, number] {
  const real = ms.levelDims?.[level];
  if (real) return [Math.max(1, real[0]), Math.max(1, real[1]), Math.max(1, real[2])];
  const f = 2 ** level;
  return [Math.max(1, ceilDiv(ms.voxelDims0[0], f)), Math.max(1, ceilDiv(ms.voxelDims0[1], f)), Math.max(1, ceilDiv(ms.voxelDims0[2], f))];
}

/** Number of chunks along each axis at level L. */
export function chunkCounts(ms: Multiscale, level: number): [number, number, number] {
  const v = levelVoxelDims(ms, level);
  return [ceilDiv(v[0], ms.chunkShape[0]), ceilDiv(v[1], ms.chunkShape[1]), ceilDiv(v[2], ms.chunkShape[2])];
}

/** Actual voxel extent of one chunk (clamped at the level's border). */
export function chunkVoxelExtent(ms: Multiscale, id: { level: number; x: number; y: number; z: number }): [number, number, number] {
  const v = levelVoxelDims(ms, id.level);
  const c = ms.chunkShape;
  const e = (axisVoxels: number, cs: number, idx: number): number => Math.max(0, Math.min(cs, axisVoxels - idx * cs));
  return [e(v[0], c[0], id.x), e(v[1], c[1], id.y), e(v[2], c[2], id.z)];
}

const IDENTITY_LEVEL: LevelTransform = { scale: [1, 1, 1], translation: [0, 0, 0] };

/** Level-L array → level-0 array: the level's declared transform (`ms.levelTransforms`) when it
 *  has one, else the ratio of level 0's dims to level L's with no translation (a store that
 *  declares nothing). Level 0 is always the identity. */
export function levelToLevel0(ms: Multiscale, level: number): LevelTransform {
  if (level === 0) return IDENTITY_LEVEL;
  const declared = ms.levelTransforms?.[level];
  if (declared) return declared;
  const d0 = ms.voxelDims0;
  const dL = levelVoxelDims(ms, level);
  return { scale: [d0[0] / dL[0], d0[1] / dL[1], d0[2] / dL[2]], translation: [0, 0, 0] };
}

/** The chunk's box in **level-0 array units**, from the chunk's *fractional* coverage of its level
 *  scaled to the full extent — so every level maps to the same world box and cross-level tiles align
 *  exactly (rather than a level-L chunk being placed at `2^L·chunkShape`, which drifts from the real
 *  data when the pyramid isn't exactly halving). Returns `[min, max]`.
 *
 *  Deliberately NOT the declared `levelToLevel0`: `select` culls a coarse chunk before visiting its
 *  children, which needs every coarse box to enclose its children's, and a declared translation (or
 *  a scale other than the ratio) breaks that. Rendering by the declared placement needs a traversal
 *  that does not rely on nesting. */
export function chunkArrayBox(ms: Multiscale, id: { level: number; x: number; y: number; z: number }): [Vec3, Vec3] {
  const [cx, cy, cz] = ms.chunkShape;
  const [d0x, d0y, d0z] = ms.voxelDims0;
  const [dLx, dLy, dLz] = levelVoxelDims(ms, id.level);
  // level-voxel span of this chunk (clamped to the level) → fraction of the level → level-0 units.
  const edge = (i: number, cw: number, dL: number, d0: number): [number, number] => [
    (Math.min(i * cw, dL) / dL) * d0,
    (Math.min((i + 1) * cw, dL) / dL) * d0,
  ];
  const [lox, hix] = edge(id.x, cx, dLx, d0x);
  const [loy, hiy] = edge(id.y, cy, dLy, d0y);
  const [loz, hiz] = edge(id.z, cz, dLz, d0z);
  return [
    [lox, loy, loz],
    [hix, hiy, hiz],
  ];
}

/** The world AABB of a chunk. */
export function chunkWorldAabb(ms: Multiscale, id: { level: number; x: number; y: number; z: number }): Aabb {
  const [lo, hi] = chunkArrayBox(ms, id);
  return worldAabbOfArrayBox(worldFromArrayOf(ms), lo, hi);
}

/** World size of a level-0 voxel — the largest axis spacing (conservative; the
 *  coarsest-sampled axis governs, so the picked level never under-resolves it).
 *  Anisotropic per-axis LOD is deferred (ADR-0008 §4). */
export function worldVoxelSize0(ms: Multiscale): number {
  const a = worldFromArrayOf(ms).axes;
  return Math.max(length(a[0]), length(a[1]), length(a[2]));
}

/** World sample spacing at level L. */
export function worldVoxelSize(ms: Multiscale, level: number): number {
  return worldVoxelSize0(ms) * 2 ** level;
}

/** Decoded byte size of a chunk (its actual voxel extent × sample size). */
export function chunkApproxBytes(ms: Multiscale, id: { level: number; x: number; y: number; z: number }): number {
  const e = chunkVoxelExtent(ms, id);
  return e[0] * e[1] * e[2] * bytesPerSample(ms.dtype, ms.element);
}
