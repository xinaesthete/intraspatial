import { describe, expect, it } from "vite-plus/test";
import { chunkArrayBox, levelToLevel0 } from "./multiscale";
import { levelTransformsFromNgff } from "./ngffLevels";
import { axisAlignedMultiscale } from "./syntheticLoader";
import type { Multiscale } from "./types";

const axes = [
  { name: "c", type: "channel" },
  { name: "y", type: "space" },
  { name: "x", type: "space" },
];
const scale = (...s: number[]) => ({ type: "scale", scale: s });
const translation = (...t: number[]) => ({ type: "translation", translation: t });

/** A 9 × 9 level 0 (odd) over a 4 × 4 level 1 and a 2 × 2 level 2: dims ratio 2.25 and 4.5. */
const pyramid = (levelTransforms?: Multiscale["levelTransforms"]): Multiscale => ({
  ...axisAlignedMultiscale({ voxelDims0: [9, 9, 1], chunkShape: [2, 2, 1], levelCount: 3 }),
  levelDims: [
    [9, 9, 1],
    [4, 4, 1],
    [2, 2, 1],
  ],
  levelTransforms,
});

describe("levelTransformsFromNgff", () => {
  it("reads each level's scale and translation relative to level 0, by axis name", () => {
    const meta = {
      multiscales: [
        {
          axes,
          datasets: [
            { path: "0", coordinateTransformations: [scale(1, 0.5, 0.5), translation(0, 10, 20)] },
            { path: "1", coordinateTransformations: [scale(1, 1, 1), translation(0, 10.5, 20.5)] },
            { path: "2", coordinateTransformations: [scale(1, 2, 2)] },
          ],
        },
      ],
    };
    expect(levelTransformsFromNgff(meta)).toEqual([
      { scale: [1, 1, 1], translation: [0, 0, 0] },
      { scale: [2, 2, 1], translation: [1, 1, 0] },
      { scale: [4, 4, 1], translation: [-40, -20, 0] },
    ]);
  });

  it("takes NGFF 0.5 `ome.multiscales`, a list, or the multiscale itself; x before y in the result", () => {
    const one = {
      axes: ["z", "y", "x"],
      datasets: [{ coordinateTransformations: [scale(1, 1, 1)] }, { coordinateTransformations: [scale(2, 3, 2), translation(0, 1, 0.5)] }],
    };
    const want = [
      { scale: [1, 1, 1], translation: [0, 0, 0] },
      { scale: [2, 3, 2], translation: [0.5, 1, 0] },
    ];
    expect(levelTransformsFromNgff({ ome: { multiscales: [one] } })).toEqual(want);
    expect(levelTransformsFromNgff([one])).toEqual(want);
    expect(levelTransformsFromNgff(one)).toEqual(want);
  });

  it("leaves a level that declares nothing (or something unsupported) undefined, so it falls back", () => {
    const meta = {
      multiscales: [
        {
          axes,
          datasets: [
            { coordinateTransformations: [scale(1, 1, 1)] },
            {},
            { coordinateTransformations: [{ type: "scale", path: "s.json" }] },
            { coordinateTransformations: [scale(1, 8, 8)] },
          ],
        },
      ],
    };
    const got = levelTransformsFromNgff(meta)!;
    expect(got.slice(1, 3)).toEqual([undefined, undefined]);
    expect(got[3]).toEqual({ scale: [8, 8, 1], translation: [0, 0, 0] });
    expect(levelTransformsFromNgff({})).toBeUndefined();
  });

  it("is undefined when level 0's own transform cannot be read, so every level keeps the ratio", () => {
    const coarse = { coordinateTransformations: [scale(1, 2, 2), translation(0, 1, 1)] };
    for (const level0 of [
      {},
      { coordinateTransformations: [{ type: "scale", path: "s.json" }] },
      { coordinateTransformations: [scale(1, 0, 1)] },
    ]) {
      expect(levelTransformsFromNgff({ multiscales: [{ axes, datasets: [level0, coarse] }] })).toBeUndefined();
    }
  });
});

describe("levelToLevel0 and chunkArrayBox", () => {
  it("a level that declares nothing is placed by the dims ratio, as before", () => {
    const ms = pyramid();
    expect(levelToLevel0(ms, 1)).toEqual({ scale: [2.25, 2.25, 1], translation: [0, 0, 0] });
    expect(levelToLevel0(pyramid([undefined, undefined, undefined]), 1)).toEqual(levelToLevel0(ms, 1));
    // the last chunk of level 1 ends at level 0's edge
    expect(chunkArrayBox(ms, { level: 1, x: 1, y: 1, z: 0 })).toEqual([
      [4.5, 4.5, 0],
      [9, 9, 1],
    ]);
  });

  it("levelToLevel0 gives a declared level's scale and translation; level 0 is always the identity", () => {
    const declared = { scale: [2, 2, 1] as const, translation: [1, 0.5, 0] as const };
    const ms = pyramid([{ scale: [3, 3, 3], translation: [7, 7, 7] }, declared, undefined]);
    expect(levelToLevel0(ms, 0)).toEqual({ scale: [1, 1, 1], translation: [0, 0, 0] });
    expect(levelToLevel0(ms, 1)).toBe(declared);
    expect(levelToLevel0(ms, 2)).toEqual({ scale: [4.5, 4.5, 1], translation: [0, 0, 0] });
  });

  it("chunkArrayBox ignores declared transforms: select needs coarse boxes that enclose their children", () => {
    const ms = pyramid([undefined, { scale: [2, 2, 1], translation: [1.5, 1.5, 0] }, undefined]);
    for (const id of [
      { level: 0, x: 4, y: 0, z: 0 },
      { level: 1, x: 1, y: 0, z: 0 },
      { level: 2, x: 0, y: 0, z: 0 },
    ]) {
      expect(chunkArrayBox(ms, id)).toEqual(chunkArrayBox(pyramid(), id));
    }
  });
});
