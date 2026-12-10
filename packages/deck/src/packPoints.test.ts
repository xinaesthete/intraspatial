import { describe, expect, it } from "vite-plus/test";
import { maxFiniteWeight, packPoints, packPositions } from "./packPoints";

describe("packPoints", () => {
  it("packs [x, y, w] with weight 1 by default", () => {
    const { xyw, n, bounds } = packPoints([1, 2], [3, 4]);
    expect(n).toBe(2);
    expect([...xyw]).toEqual([1, 3, 1, 2, 4, 1]);
    expect(bounds).toEqual([1, 3, 2, 4]);
  });

  it("treats a non-finite weight as 0 — one NaN would poison its whole kernel footprint", () => {
    const { xyw } = packPoints([1, 2, 3], [1, 2, 3], [0.5, Number.NaN, Number.POSITIVE_INFINITY]);
    expect([xyw[2], xyw[5], xyw[8]]).toEqual([0.5, 0, 0]);
  });

  it("leaves out points with non-finite coordinates, and keeps them out of the bounds", () => {
    const { xyw, bounds } = packPoints([0, Number.POSITIVE_INFINITY, 10], [0, 5, Number.NaN]);
    expect(xyw[5]).toBe(0);
    expect(xyw[8]).toBe(0);
    expect([xyw[3], xyw[4], xyw[6], xyw[7]].every(Number.isFinite)).toBe(true);
    expect(bounds).toEqual([0, 0, 0, 0]);
  });

  it("bounds only the points that contribute", () => {
    const { bounds } = packPoints([0, 100, 5], [0, 100, 6], [0, 0, 1]);
    expect(bounds).toEqual([5, 6, 5, 6]);
  });

  it("reports the largest weight, ignoring non-finite ones", () => {
    expect(packPoints([1, 2, 3], [1, 2, 3], [0.5, Number.POSITIVE_INFINITY, 2.5]).maxWeight).toBe(2.5);
    expect(packPoints([1], [1]).maxWeight).toBe(1);
  });

  it("has no bounds when nothing contributes", () => {
    expect(packPoints([1, 2], [1, 2], [0, Number.NaN]).bounds).toBeNull();
    expect(packPoints([], []).bounds).toBeNull();
  });
});

describe("packPositions", () => {
  it("packs [x, y] as given and bounds every placed point, whatever its weight", () => {
    const { xy, n, bounds } = packPositions([0, Number.NaN, 10, 3], [0, 5, Number.POSITIVE_INFINITY, 4]);
    expect(n).toBe(4);
    expect([...xy]).toEqual([0, 0, Number.NaN, 5, 10, Number.POSITIVE_INFINITY, 3, 4]);
    expect(bounds).toEqual([0, 0, 3, 4]);
  });

  it("keeps a coordinate that overflows f32 out of the bounds", () => {
    expect(packPositions([0, 1e40, 2], [0, 0, 3]).bounds).toEqual([0, 0, 2, 3]);
  });

  it("has no bounds when no point is placed", () => {
    expect(packPositions([Number.NaN], [1]).bounds).toBeNull();
    expect(packPositions([], []).bounds).toBeNull();
  });
});

describe("maxFiniteWeight", () => {
  const placed = [0, 0, 0, 0, 0];
  it("ignores non-finite weights and looks only at the first n", () => {
    expect(maxFiniteWeight([0.5, Number.NaN, Number.POSITIVE_INFINITY, 2, 9], 4, placed, placed)).toBe(2);
    expect(maxFiniteWeight([0, -1], 2, placed, placed)).toBe(0);
  });

  it("ignores the weights of points the splat leaves out", () => {
    // A huge weight on an unplaced point would otherwise shrink the fixed-point scale to nothing.
    expect(maxFiniteWeight([1, 1e30], 2, [0, Number.NaN], [0, 0])).toBe(1);
  });

  it("judges coordinates and weights as f32, as the splat reads them", () => {
    // 1e40 is finite as a JS number but Infinity as f32, so the splat leaves those points out.
    expect(maxFiniteWeight([1, 1e30], 2, [0, 1e40], [0, 0])).toBe(1);
    expect(maxFiniteWeight([1, 1e40], 2, [0, 1], [0, 0])).toBe(1);
  });
});
