// What the deck layers need to know about two positions-registry leases.
import type { AxisView, PositionsLease } from "intraspatial/gpu/spatial/positions";

const sameView = (a: AxisView | undefined, b: AxisView | undefined) =>
  a === b || (a !== undefined && b !== undefined && a.buffer === b.buffer && a.offset === b.offset && a.stride === b.stride);

/** Two leases of the same registry entry: the same points, uploaded once. A host that passes a new
 *  `positions` object for the same points each render gets the same entry, and nothing changes. */
export const sameLease = (a: PositionsLease | undefined, b: PositionsLease) =>
  a !== undefined && a.n === b.n && sameView(a.x, b.x) && sameView(a.y, b.y);

/** The host's own x and y columns, when the source is that form: a layer that can read them on the
 *  host can leave unplaced points out of its own host-side sums. */
export function hostColumns(source: { x: unknown; y: unknown } | object): { x: ArrayLike<number>; y: ArrayLike<number> } | undefined {
  if (!("x" in source) || !("y" in source)) return undefined;
  const { x, y } = source as { x: unknown; y: unknown };
  const host = (v: unknown): v is ArrayLike<number> => typeof v === "object" && v !== null && "length" in v;
  return host(x) && host(y) ? { x, y } : undefined;
}
