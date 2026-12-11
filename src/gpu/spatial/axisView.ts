// One coordinate axis of a point cloud, read in place from a GPU buffer: element i is the f32 at
// `buffer[offset + i * stride]` (offset and stride in elements, not bytes).
//
// Every layout the layers meet is a pair (or triple) of these, so none is repacked: separate columns
// are (bufX, 0, 1) and (bufY, 0, 1); an n×2 row-major array is (buf, 0, 2) and (buf, 1, 2); the same
// array column-major is (buf, 0, 1) and (buf, n, 1). See `docs/positions-registry.md`.
import { checkBindingSize } from "../device";

export interface AxisView {
  buffer: GPUBuffer;
  /** Index of element 0, in f32 elements. */
  offset: number;
  /** f32 elements from one point to the next; at least 1. */
  stride: number;
}

/** An axis as a kernel binds it: the binding starts at an aligned byte offset at or before element
 *  0, and `offset` is where element 0 sits inside the binding. */
export interface BoundAxis {
  binding: GPUBufferBinding;
  offset: number;
  stride: number;
}

/**
 * Bind the `n` elements `view` describes, and no more.
 *
 * The binding starts at the largest multiple of `minStorageBufferOffsetAlignment` at or before
 * element 0, so a view far into its buffer (y of a column-major array, at offset n) binds only what
 * it reads, not the whole buffer, which matters near `maxStorageBufferBindingSize`.
 */
export function bindAxis(device: GPUDevice, view: AxisView, n: number, who: string): BoundAxis {
  const { buffer, offset, stride } = view;
  if (!Number.isInteger(offset) || offset < 0 || !Number.isInteger(stride) || stride < 1) {
    throw new Error(`${who}: an axis needs a whole offset ≥ 0 and a whole stride ≥ 1 (got offset ${offset}, stride ${stride})`);
  }
  const align = device.limits.minStorageBufferOffsetAlignment;
  const start = offset * 4;
  const base = Math.floor(start / align) * align;
  const end = (offset + Math.max(0, n - 1) * stride + 1) * 4;
  if (end > buffer.size) {
    throw new Error(
      `${who}: ${n} points at offset ${offset}, stride ${stride} read to byte ${end}, past the ${buffer.size} byte buffer '${buffer.label || "unlabelled"}'`,
    );
  }
  checkBindingSize(device, who, end - base);
  return { binding: { buffer, offset: base, size: end - base }, offset: (start - base) / 4, stride };
}

/** Where the points live for one splat: one view per axis, and each point's weight if any. */
export interface PointSource {
  n: number;
  x: AxisView;
  y: AxisView;
  /** Each point's weight; without it every point weighs `defaultWeight`. */
  w?: AxisView;
  defaultWeight: number;
}

/** The axes of a packed `[x, y]` (stride 2) or `[x, y, w]` (stride 3) buffer. */
export function packedAxes(buffer: GPUBuffer, stride: 2 | 3): { x: AxisView; y: AxisView; w?: AxisView } {
  return {
    x: { buffer, offset: 0, stride },
    y: { buffer, offset: 1, stride },
    w: stride === 3 ? { buffer, offset: 2, stride } : undefined,
  };
}
