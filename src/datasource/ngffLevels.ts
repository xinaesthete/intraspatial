// Each pyramid level's placement in level-0 array space, read from OME-NGFF `multiscales`
// metadata, for `Multiscale.levelTransforms`.
//
// A dataset's `coordinateTransformations` (`scale`, then optionally `translation`) take its array
// coordinates to the multiscale's physical space. Level L relative to level 0 is then
// `scale = S_L / S_0` and `translation = (T_L − T_0) / S_0`, in level-0 array units per axis. The
// transforms act on continuous array coordinates (pixel (i, j) covers [i, i+1) × [j, j+1)), the
// same convention as `worldFromArray`. Any multiscale-level transform applies to every level alike
// and cancels.

import type { LevelTransform } from "./types";

const record = (v: unknown): Record<string, unknown> | undefined =>
  v !== null && typeof v === "object" && !Array.isArray(v) ? (v as Record<string, unknown>) : undefined;

const asList = (v: unknown): readonly unknown[] => (Array.isArray(v) ? v : []);

const numbers = (v: unknown, n: number): number[] | undefined =>
  Array.isArray(v) && v.length === n && v.every((x) => typeof x === "number" && Number.isFinite(x)) ? (v as number[]) : undefined;

/** The first multiscale of a zarr group's attributes (`ome.multiscales` in NGFF 0.5, `multiscales`
 *  before), of a `multiscales` array, or the multiscale object itself. */
function firstMultiscale(meta: unknown): Record<string, unknown> | undefined {
  const r = record(meta);
  if (r && Array.isArray(r.datasets)) return r;
  const list = Array.isArray(meta) ? meta : (record(r?.ome)?.multiscales ?? r?.multiscales);
  return Array.isArray(list) ? record(list[0]) : undefined;
}

/** One dataset's array → physical `[scale, translation]` over all `n` axes, or `undefined` when it
 *  declares nothing or something other than vector scales and translations (an affine, a `path`). */
function datasetTransform(dataset: unknown, n: number): [number[], number[]] | undefined {
  const list = record(dataset)?.coordinateTransformations;
  if (!Array.isArray(list) || list.length === 0) return undefined;
  const s = new Array<number>(n).fill(1);
  const t = new Array<number>(n).fill(0);
  for (const raw of list) {
    const ct = record(raw);
    if (ct?.type === "identity") continue;
    if (ct?.type === "scale") {
      const k = numbers(ct.scale, n);
      if (!k) return undefined;
      for (let a = 0; a < n; a++) {
        s[a]! *= k[a]!;
        t[a]! *= k[a]!;
      }
    } else if (ct?.type === "translation") {
      const u = numbers(ct.translation, n);
      if (!u) return undefined;
      for (let a = 0; a < n; a++) t[a]! += u[a]!;
    } else return undefined;
  }
  return [s, t];
}

/**
 * `Multiscale.levelTransforms` from OME-NGFF multiscales metadata (see the header): level 0 is the
 * identity, and a level whose dataset declares nothing usable is `undefined`, so `levelToLevel0`
 * places it by the dimension ratio. `undefined` (every level by the ratio) when there are no
 * datasets, or level 0's own transform cannot be read or has a scale that is not positive. Axes come from `axes` by name (`x`, `y`, `z`); without them the last two are taken
 * as y, x, and z is left unscaled.
 */
export function levelTransformsFromNgff(meta: unknown): (LevelTransform | undefined)[] | undefined {
  const ms = firstMultiscale(meta);
  const datasets = ms?.datasets;
  if (!Array.isArray(datasets) || datasets.length === 0) return undefined;
  const names = Array.isArray(ms!.axes) ? ms!.axes.map((ax) => (typeof ax === "string" ? ax : record(ax)?.name)) : undefined;
  // Without axes, the length of the first vector any dataset declares.
  const vectorLength = (d: unknown): number | undefined => {
    for (const ct of asList(record(d)?.coordinateTransformations)) {
      const v = record(ct)?.scale ?? record(ct)?.translation;
      if (Array.isArray(v)) return v.length;
    }
    return undefined;
  };
  const n = names?.length ?? datasets.map(vectorLength).find((m) => m !== undefined) ?? 0;
  const index = (name: "x" | "y" | "z"): number => (names ? names.indexOf(name) : name === "x" ? n - 1 : name === "y" ? n - 2 : -1);
  const axes = [index("x"), index("y"), index("z")];
  if (axes[0]! < 0 || axes[1]! < 0) return undefined;
  const placed = datasets.map((d) => datasetTransform(d, n));
  const pick = (v: readonly number[], a: number, none: number) => (a >= 0 ? v[a]! : none);
  // Every level is placed relative to level 0: when its own transform cannot be read, no level can be.
  const base = placed[0];
  if (!base) return undefined;
  const s0 = axes.map((a) => pick(base[0], a, 1));
  const t0 = axes.map((a) => pick(base[1], a, 0));
  if (!s0.every((v) => v > 0)) return undefined;
  return placed.map((xf, level): LevelTransform | undefined => {
    if (level === 0) return { scale: [1, 1, 1], translation: [0, 0, 0] };
    if (!xf) return undefined;
    const scale = axes.map((a, i) => pick(xf[0], a, 1) / s0[i]!);
    const translation = axes.map((a, i) => (pick(xf[1], a, 0) - t0[i]!) / s0[i]!);
    if (!scale.every((v) => v > 0 && Number.isFinite(v)) || !translation.every(Number.isFinite)) return undefined;
    return { scale: [scale[0]!, scale[1]!, scale[2]!], translation: [translation[0]!, translation[1]!, translation[2]!] };
  });
}
