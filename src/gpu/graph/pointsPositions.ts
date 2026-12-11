// A graph `points` value as positions-registry axes: what lets a layer, or anything else over the
// same points, share the value's buffer and one extent computed for it (`docs/positions-registry.md`,
// "Graph `points` values").
//
// A source's points (scalar or vec2 elements) are packed f32 [x, y] per point, so x = (buffer,
// offset, 2) and y = (buffer, offset + 1, 2), the offset coming from a slice's byte offset. vec3
// points (a simulation's positions) are [x, y, z]: stride 3, with z. Other dtypes and elements are
// not coordinates (grid index ids are u32 points) and are refused. It is keyed by the
// value's LEASE, not its buffer: the pool hands a released buffer to the next value, and keyed by
// buffer that value would get this one's extent. The pool forgets the entry when the lease comes
// back (`BufferPool.release`).
import type { Positions } from "../spatial/positions";
import { type FieldValue, SCALAR } from "./handle";

/** The axes of a GPU-resident `points` value, keyed by its lease for `leasePositions`. Hold the
 *  value (as `pullResident`'s caller does) for as long as a lease of these positions is held. */
export function pointsPositions(v: FieldValue): Positions {
  if (v.shape.kind !== "points") throw new Error(`pointsPositions: a ${v.shape.kind} value is not points`);
  const b = v.buffer;
  if (!b) throw new Error("pointsPositions: the value is not GPU-resident (pull it with pullResident)");
  if (v.dtype !== "f32") throw new Error(`pointsPositions: ${v.dtype} points are not coordinates; positions are f32`);
  const e = v.element ?? SCALAR;
  const stride = e.kind === "scalar" ? 2 : e.kind === "vec" && (e.n === 2 || e.n === 3) ? e.n : 0;
  if (!stride) throw new Error(`pointsPositions: points of ${e.kind === "vec" ? `vec${e.n}` : e.kind} are not [x, y] or [x, y, z]`);
  const offset = (b.offset ?? 0) / 4;
  const axis = (k: number) => ({ buffer: b.buffer, offset: offset + k, stride });
  return { x: axis(0), y: axis(1), z: stride === 3 ? axis(2) : undefined, n: v.shape.n, key: b.lease };
}
