// What the deck layers need to know about two positions-registry leases.
import type { AxisView, PositionsLease } from "intraspatial/gpu/spatial/positions";

const sameView = (a: AxisView | undefined, b: AxisView | undefined) =>
  a === b || (a !== undefined && b !== undefined && a.buffer === b.buffer && a.offset === b.offset && a.stride === b.stride);

/** Two leases of the same registry entry: the same points, uploaded once. A host that passes a new
 *  `positions` object for the same points each render gets the same entry, and nothing changes. */
export const sameLease = (a: PositionsLease | undefined, b: PositionsLease) =>
  a !== undefined && a.n === b.n && sameView(a.x, b.x) && sameView(a.y, b.y);

/** Point `i`'s coordinates on the host, read in place from whatever layout the host gave. */
export interface HostCoords {
  x(i: number): number;
  y(i: number): number;
}

/** Coordinates from two columns. */
export const columnCoords = (x: ArrayLike<number>, y: ArrayLike<number>): HostCoords => ({ x: (i) => x[i]!, y: (i) => y[i]! });

const isHost = (v: unknown): v is ArrayLike<number> => typeof v === "object" && v !== null && "length" in v;

/** The host's own coordinates, when the source is on the host (columns, or an n×2 / n×3 array in
 *  either order): a layer that can read them leaves unplaced points out of its host-side sums.
 *  Undefined for positions only on the GPU. */
export function hostCoords(source: object): HostCoords | undefined {
  if ("array" in source) {
    const { array, n, cols, order } = source as { array: ArrayLike<number>; n: number; cols: number; order: "C" | "F" };
    return order === "F"
      ? { x: (i) => array[i]!, y: (i) => array[n + i]! }
      : { x: (i) => array[cols * i]!, y: (i) => array[cols * i + 1]! };
  }
  if (!("x" in source) || !("y" in source)) return undefined;
  const { x, y } = source as { x: unknown; y: unknown };
  return isHost(x) && isHost(y) ? columnCoords(x, y) : undefined;
}
