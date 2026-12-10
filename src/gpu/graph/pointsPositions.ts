// A graph `points` value as positions-registry axes: what lets a layer, or anything else over the
// same points, share the value's buffer and one extent computed for it (`docs/positions-registry.md`,
// "Graph `points` values").
//
// The value's buffer is packed [x, y] per point, so it is x = (buffer, offset, 2) and
// y = (buffer, offset + 1, 2), the offset coming from a slice's byte offset. It is keyed by the
// value's LEASE, not its buffer: the pool hands a released buffer to the next value, and keyed by
// buffer that value would get this one's extent. The pool forgets the entry when the lease comes
// back (`BufferPool.release`).
import type { Positions } from "../spatial/positions";
import type { FieldValue } from "./handle";

/** The axes of a GPU-resident `points` value, keyed by its lease for `leasePositions`. Hold the
 *  value (as `pullResident`'s caller does) for as long as a lease of these positions is held. */
export function pointsPositions(v: FieldValue): Positions {
  if (v.shape.kind !== "points") throw new Error(`pointsPositions: a ${v.shape.kind} value is not points`);
  const b = v.buffer;
  if (!b) throw new Error("pointsPositions: the value is not GPU-resident (pull it with pullResident)");
  const offset = (b.offset ?? 0) / 4;
  return {
    x: { buffer: b.buffer, offset, stride: 2 },
    y: { buffer: b.buffer, offset: offset + 1, stride: 2 },
    n: v.shape.n,
    key: b.lease,
  };
}
