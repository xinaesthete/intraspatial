// Source generators — nodes with no inputs that seed a graph with data. These are
// playground-side (data comes from params, not an upstream edge); they call the
// runtime's `Graph.points`/`Graph.grid` so the produced handles are ordinary graph
// resources from then on.

import type { GpuField, Graph, ParamSpec, Params, ShapeKind } from "../../src/gpu/graph";
import { BODY_BLOCK_COUNT, seedSwarmBody } from "../../src/gpu/sim/body";
import { seedGrayScott } from "../../src/gpu/sim/reactionDiffusion";
import { residentTable } from "./datasource/tableRegistry";

export interface SourceSpec {
  name: string;
  label: string;
  describe: string;
  outputs: { name: string; kind: ShapeKind }[];
  params: ParamSpec[];
  make(g: Graph, params: Params): Record<string, GpuField>;
}

// A real PRNG (mulberry32): a deterministic stream of good uniforms in [0,1) drawn
// sequentially. Hashing structured per-point seeds (the previous approach) gave
// biased angles and an occasional blow-up — points didn't spread radially around the
// cluster centre. A sequential stream avoids that. Seeded constant so a given set of
// params always yields the same cloud (keeps the source memoisable).
function mulberry32(seed: number): () => number {
  let a = seed >>> 0;
  return () => {
    a = (a + 0x6d2b79f5) | 0;
    let t = Math.imul(a ^ (a >>> 15), 1 | a);
    t = (t + Math.imul(t ^ (t >>> 7), 61 | t)) ^ t;
    return ((t ^ (t >>> 14)) >>> 0) / 4294967296;
  };
}

// One pair of independent standard normals (Box–Muller) from a uniform stream, so a
// "Gaussian cluster" really is a round Gaussian, centred on the cluster.
function gauss2(rng: () => number): [number, number] {
  const u1 = 1 - rng(); // in (0,1], avoids log(0)
  const u2 = rng();
  const r = Math.sqrt(-2 * Math.log(u1));
  return [r * Math.cos(2 * Math.PI * u2), r * Math.sin(2 * Math.PI * u2)];
}

const ringPoints: SourceSpec = {
  name: "ringPoints",
  label: "Ring points",
  describe: "A noisy ring of points — one loop.",
  outputs: [{ name: "points", kind: "points" }],
  params: [
    { name: "n", type: "int", default: 24, min: 4, max: 200 },
    { name: "radius", type: "number", default: 3, min: 0.5, max: 20, step: 0.5 },
    { name: "jitter", type: "number", default: 0.15, min: 0, max: 2, step: 0.05 },
  ],
  make(g, params) {
    const n = params.n as number,
      r = params.radius as number,
      j = params.jitter as number;
    const rng = mulberry32(0x9e3779b9);
    const xs: number[] = [],
      ys: number[] = [];
    for (let i = 0; i < n; i++) {
      const a = (i / n) * Math.PI * 2;
      xs.push(Math.cos(a) * r + (rng() - 0.5) * 2 * j);
      ys.push(Math.sin(a) * r + (rng() - 0.5) * 2 * j);
    }
    return { points: g.points(xs, ys) };
  },
};

const blobPoints: SourceSpec = {
  name: "blobPoints",
  label: "Blob clusters",
  describe: "A few Gaussian clusters of points.",
  outputs: [{ name: "points", kind: "points" }],
  params: [
    { name: "perCluster", type: "int", default: 24, min: 4, max: 200 },
    { name: "clusters", type: "int", default: 3, min: 1, max: 8 },
    { name: "spread", type: "number", default: 1.2, min: 0.1, max: 6, step: 0.1, describe: "cluster std dev (world units)" },
  ],
  make(g, params) {
    const per = params.perCluster as number,
      k = params.clusters as number,
      s = params.spread as number;
    const rng = mulberry32(0x9e3779b9);
    const xs: number[] = [],
      ys: number[] = [];
    for (let c = 0; c < k; c++) {
      const cx = Math.cos((c / k) * Math.PI * 2) * 6 + 8;
      const cy = Math.sin((c / k) * Math.PI * 2) * 6 + 8;
      for (let i = 0; i < per; i++) {
        const [gx, gy] = gauss2(rng);
        xs.push(cx + gx * s); // s is the cluster's std dev in world units
        ys.push(cy + gy * s);
      }
    }
    return { points: g.points(xs, ys) };
  },
};

const grayScottSeed: SourceSpec = {
  name: "grayScottSeed",
  label: "Gray–Scott seed",
  describe: "Seed grids (U, V) for reaction–diffusion.",
  outputs: [
    { name: "u", kind: "grid" },
    { name: "v", kind: "grid" },
  ],
  params: [{ name: "size", type: "int", default: 96, min: 16, max: 256 }],
  make(g, params) {
    const size = params.size as number;
    const seed = seedGrayScott(size, size, 0.05);
    return { u: g.grid(seed.u, size, size), v: g.grid(seed.v, size, size) };
  },
};

const noiseGrid: SourceSpec = {
  name: "noiseGrid",
  label: "Noise field",
  describe: "A noise grid — white (per-pixel) or value (smooth lattice) noise.",
  outputs: [{ name: "out", kind: "grid" }],
  params: [
    { name: "width", type: "int", default: 96, min: 8, max: 256 },
    { name: "height", type: "int", default: 96, min: 8, max: 256 },
    { name: "kind", type: "enum", default: "value", options: ["white", "value"] },
    { name: "scale", type: "number", default: 12, min: 2, max: 64, step: 1, describe: "value-noise feature size (px)" },
    { name: "seed", type: "int", default: 1, min: 1, max: 9999 },
    { name: "amp", type: "number", default: 1, min: 0, max: 8, step: 0.1 },
  ],
  make(g, params) {
    const w = params.width as number,
      h = params.height as number;
    const amp = params.amp as number,
      seed = params.seed as number;
    const data = new Float32Array(w * h);
    if (params.kind === "value") {
      const scale = Math.max(2, params.scale as number);
      const gw = Math.ceil(w / scale) + 2,
        gh = Math.ceil(h / scale) + 2;
      const lat = new Float32Array(gw * gh);
      const rng = mulberry32(seed);
      for (let i = 0; i < lat.length; i++) lat[i] = rng() * 2 - 1;
      const sm = (t: number) => t * t * (3 - 2 * t); // smoothstep
      for (let y = 0; y < h; y++) {
        for (let x = 0; x < w; x++) {
          const fx = x / scale,
            fy = y / scale;
          const x0 = Math.floor(fx),
            y0 = Math.floor(fy);
          const tx = sm(fx - x0),
            ty = sm(fy - y0);
          const v00 = lat[y0 * gw + x0] ?? 0,
            v10 = lat[y0 * gw + x0 + 1] ?? 0;
          const v01 = lat[(y0 + 1) * gw + x0] ?? 0,
            v11 = lat[(y0 + 1) * gw + x0 + 1] ?? 0;
          const a = v00 + (v10 - v00) * tx,
            b = v01 + (v11 - v01) * tx;
          data[y * w + x] = (a + (b - a) * ty) * amp;
        }
      }
    } else {
      const rng = mulberry32(seed);
      for (let i = 0; i < data.length; i++) data[i] = (rng() * 2 - 1) * amp;
    }
    return { out: g.grid(data, w, h) };
  },
};

const waveGrid: SourceSpec = {
  name: "waveGrid",
  label: "Wave field",
  describe: "A periodic grid — sine grating, radial rings, or checkerboard.",
  outputs: [{ name: "out", kind: "grid" }],
  params: [
    { name: "width", type: "int", default: 96, min: 8, max: 256 },
    { name: "height", type: "int", default: 96, min: 8, max: 256 },
    { name: "kind", type: "enum", default: "sine", options: ["sine", "radial", "checker"] },
    { name: "freq", type: "number", default: 6, min: 0.5, max: 40, step: 0.5, describe: "cycles across the field" },
    { name: "angle", type: "number", default: 0, min: 0, max: 180, step: 5, describe: "grating angle (deg)" },
    { name: "amp", type: "number", default: 1, min: 0, max: 8, step: 0.1 },
  ],
  make(g, params) {
    const w = params.width as number,
      h = params.height as number;
    const freq = params.freq as number,
      amp = params.amp as number;
    const ang = ((params.angle as number) * Math.PI) / 180;
    const ca = Math.cos(ang),
      sa = Math.sin(ang);
    const kind = params.kind as string;
    const data = new Float32Array(w * h);
    for (let y = 0; y < h; y++) {
      for (let x = 0; x < w; x++) {
        const u = x / w - 0.5,
          v = y / h - 0.5;
        let val: number;
        if (kind === "radial") val = Math.cos(2 * Math.PI * freq * Math.hypot(u, v));
        else if (kind === "checker") val = (Math.floor((x / w) * freq) + Math.floor((y / h) * freq)) % 2 === 0 ? 1 : -1;
        else val = Math.cos(2 * Math.PI * freq * (u * ca + v * sa)); // grating along the angle
        data[y * w + x] = val * amp;
      }
    }
    return { out: g.grid(data, w, h) };
  },
};

const grayScottSeedComplex: SourceSpec = {
  name: "grayScottSeedComplex",
  label: "Gray–Scott seed (complex)",
  describe: "Reaction–diffusion seed as a single complex field (re = U, im = V) — feeds Reaction–diffusion (complex).",
  outputs: [{ name: "state", kind: "grid" }],
  params: [{ name: "size", type: "int", default: 96, min: 16, max: 256 }],
  make(g, params) {
    const size = params.size as number;
    const seed = seedGrayScott(size, size, 0.05);
    const data = new Float32Array(size * size * 2); // interleaved [U, V] = complex (re, im)
    for (let i = 0; i < size * size; i++) {
      data[i * 2] = seed.u[i] ?? 0;
      data[i * 2 + 1] = seed.v[i] ?? 0;
    }
    return {
      state: g.source({ shape: { kind: "grid", width: size, height: size }, dtype: "f32", element: { kind: "complex" }, data }),
    };
  },
};

// A swarm seed for the dance field: N rigid-body agents on a jittered spherical shell,
// carried as one vec3 `points` field of 5N rows — blocks [pos|vel|accel|angPos|angVel]
// (see src/gpu/sim/body.ts). One feedback node carries the whole body around the loop.
const swarmSeed: SourceSpec = {
  name: "swarmSeed",
  label: "Swarm seed (body)",
  describe: "A cloud of rigid-body agents to seed the dance force-graph.",
  outputs: [{ name: "body", kind: "points" }],
  params: [
    { name: "n", type: "int", default: 220, min: 8, max: 800, describe: "agent count" },
    { name: "seed", type: "int", default: 1, min: 1, max: 9999 },
    { name: "shell", type: "number", default: 4.5, min: 1, max: 15, step: 0.5, describe: "seed shell radius" },
  ],
  make(g, params) {
    const n = params.n as number,
      seed = params.seed as number,
      shell = params.shell as number;
    return {
      body: g.source(
        {
          shape: { kind: "points", n: n * BODY_BLOCK_COUNT },
          dtype: "f32",
          element: { kind: "vec", n: 3 },
          data: seedSwarmBody(n, seed, shell),
        },
        "swarmSeed",
      ),
    };
  },
};

// A scalar seed for the caller's clock (a frame counter): outputs `start`, then the
// `clock` op adds `rate` each tick around a feedback loop.
const clockStart: SourceSpec = {
  name: "clockStart",
  label: "Clock start",
  describe: "A scalar frame counter seed for the Ceilidh caller's clock.",
  outputs: [{ name: "t", kind: "scalar" }],
  params: [{ name: "start", type: "number", default: 0, min: 0, max: 100000, step: 1 }],
  make(g, params) {
    return { t: g.source({ shape: { kind: "scalar" }, dtype: "f32", data: new Float32Array([params.start as number]) }, "clockStart") };
  },
};

/**
 * A synthetic cell table: centroids plus the per-row COLUMNS you would filter on.
 *
 * The point of a table source, as against `blobPoints`, is the extra outputs. A filter
 * graph needs a value per row to threshold, and the columns here are the two kinds a real
 * SpatialData table has: a categorical (`type`, an AnnData `obs` code) and a continuous
 * marker (`marker`, a gene / channel intensity out of `X`). `x` and `y` are exposed too
 * because a spatial crop is the same operator as any other range filter — which is the
 * argument for the mask encoding in the first place.
 *
 * Deliberately generated here rather than through `datasource/cellTable.ts`'s
 * `syntheticCellTable`. That module imports `@spatialdata/core` at the top level, so
 * reaching for it would pull the whole zarr stack into the composer's bundle for a fixture.
 * Phase 2's real-store node is where that dependency belongs, and it can produce the same
 * output ports from a real table.
 *
 * The marker is CORRELATED with position — high inside one cluster, low elsewhere — so a
 * range filter on it visibly moves the density. An uncorrelated column would thin the cloud
 * uniformly and every filter would look the same.
 */
const cellTable: SourceSpec = {
  name: "cellTable",
  label: "Cell table (synthetic)",
  describe: "Synthetic cell centroids plus filterable columns: type (categorical), marker (continuous), x, y.",
  outputs: [
    { name: "points", kind: "points" },
    { name: "type", kind: "points" },
    { name: "marker", kind: "points" },
    { name: "x", kind: "points" },
    { name: "y", kind: "points" },
  ],
  params: [
    { name: "n", type: "int", default: 1200, min: 50, max: 20000, describe: "cells" },
    { name: "types", type: "int", default: 4, min: 1, max: 12, describe: "cell types (clusters)" },
    { name: "spread", type: "number", default: 6, min: 0.5, max: 40, step: 0.5, describe: "cluster std dev (world units)" },
    { name: "seed", type: "int", default: 1, min: 1, max: 9999 },
  ],
  make(g, params) {
    const n = params.n as number;
    const types = params.types as number;
    const spread = params.spread as number;
    const rng = mulberry32(params.seed as number);

    // Cluster centres on a ring, so every type is equally far from the middle and the
    // marker gradient below is not confounded with distance from the origin.
    const centres = Array.from({ length: types }, (_, k) => {
      const a = (2 * Math.PI * k) / types;
      return [Math.cos(a) * 28, Math.sin(a) * 28] as const;
    });

    const xs = new Float32Array(n);
    const ys = new Float32Array(n);
    const type = new Float32Array(n);
    const marker = new Float32Array(n);
    for (let i = 0; i < n; i++) {
      const k = Math.floor(rng() * types) % types;
      const [gx, gy] = gauss2(rng);
      const [cx, cy] = centres[k]!;
      xs[i] = cx + gx * spread;
      ys[i] = cy + gy * spread;
      type[i] = k;
      // High in cluster 0, falling off with distance from its centre, plus noise. Gives a
      // continuous column whose range filter selects a SPATIALLY coherent subset — the
      // thing worth looking at when the mask drives a density field.
      const [hx, hy] = centres[0]!;
      const d = Math.hypot(xs[i]! - hx, ys[i]! - hy);
      marker[i] = Math.max(0, 1 - d / 60) * 100 + rng() * 8;
    }

    // Columns are `points{n}` carrying exactly n values; the cloud is `points{n}` carrying
    // 2n. Same shape, different lane count — the filter ops check the length and say so,
    // because connecting the cloud to a value port would otherwise read x as the value.
    const column = (data: Float32Array, label: string) => g.source({ shape: { kind: "points", n }, dtype: "f32", data }, label);
    return {
      points: g.points(xs, ys),
      type: column(type, "cellTable.type"),
      marker: column(marker, "cellTable.marker"),
      x: column(xs.slice(), "cellTable.x"),
      y: column(ys.slice(), "cellTable.y"),
    };
  },
};

/**
 * The same five ports as `cellTable`, fed by a real SpatialData store.
 *
 * Ports are FIXED and identical to the synthetic source's, deliberately. Making them the store's
 * actual column names would read better and would break every saved graph the moment a different
 * table was loaded — an edge names its port, so a renamed port is a dropped edge. Instead the
 * ports are stable and the CHOICE of column is a param, which is also what lets one graph be
 * pointed at a different table without rewiring.
 *
 * `typeColumn` / `markerColumn` are enums whose options come from the resident table. That works
 * with no change to the param system because `getSpec` rebuilds a source's spec from `SOURCES` on
 * every render (App.tsx), so `params` is re-read after each load.
 *
 * Loading happens in the store panel, not here; this only reads what is already resident. See
 * `datasource/tableRegistry.ts` for why the async part cannot live inside `make`.
 */
const spatialDataTable: SourceSpec = {
  name: "spatialDataTable",
  label: "SpatialData table",
  describe: "Cell centroids and columns from a loaded SpatialData store. Load a store in the panel above first.",
  outputs: [
    { name: "points", kind: "points" },
    { name: "type", kind: "points" },
    { name: "marker", kind: "points" },
    { name: "x", kind: "points" },
    { name: "y", kind: "points" },
  ],
  // A getter, not a fixed array: the options are whatever the resident table has, and the spec is
  // rebuilt per render so this is re-read after a load completes.
  get params(): ParamSpec[] {
    const r = residentTable();
    const cat = r?.available.categorical ?? [];
    const num = r?.available.numeric ?? [];
    // `(none)` keeps the enum non-empty before a store is loaded, so the control renders rather
    // than collapsing to a blank select.
    const opts = (xs: string[]) => (xs.length > 0 ? xs : [NO_COLUMN]);
    return [
      { name: "typeColumn", type: "enum", default: opts(cat)[0]!, options: opts(cat), describe: "categorical column → `type`" },
      { name: "markerColumn", type: "enum", default: opts(num)[0]!, options: opts(num), describe: "numeric column → `marker`" },
    ];
  },
  make(g, params) {
    const r = residentTable();
    // Not loaded yet: empty fields rather than a throw. The graph stays buildable, the preview is
    // empty, and pressing Load fixes it — which beats an exception that clears the canvas.
    if (!r) return emptyTablePorts(g);
    // A node added BEFORE a store was loaded holds `NO_COLUMN`, and a node carried over from
    // another table holds a column name this one does not have. Falling back to the first column
    // of the right kind matches what the enum's own default would be, so the node produces real
    // data the moment a table lands instead of a silent all-zero column that reads as a bug.
    const pick = (name: unknown, fallback: string[]): Float32Array => {
      const wanted = typeof name === "string" ? name : "";
      // `fallback` lists the columns of the right kind, so a name that exists but is the other kind
      // (a numeric `cell_type` here, a categorical in the table it came from) is not accepted.
      const chosen = fallback.includes(wanted) ? wanted : fallback[0];
      const col = chosen ? r.columns.get(chosen) : undefined;
      return col ? col.values : new Float32Array(r.n);
    };
    const column = (data: Float32Array, label: string) => g.source({ shape: { kind: "points", n: r.n }, dtype: "f32", data }, label);
    return {
      points: g.points(r.xs, r.ys),
      type: column(pick(params.typeColumn, r.available.categorical), "sdTable.type"),
      marker: column(pick(params.markerColumn, r.available.numeric), "sdTable.marker"),
      x: column(r.xs.slice(), "sdTable.x"),
      y: column(r.ys.slice(), "sdTable.y"),
    };
  },
};

/** Shown when no store is loaded, so the enum control still has something to render. */
const NO_COLUMN = "(load a store)";

function emptyTablePorts(g: Graph): Record<string, GpuField> {
  const none = () => g.source({ shape: { kind: "points", n: 0 }, dtype: "f32", data: new Float32Array(0) }, "sdTable.empty");
  return { points: g.points([], []), type: none(), marker: none(), x: none(), y: none() };
}

export const SOURCES: SourceSpec[] = [
  cellTable,
  spatialDataTable,
  ringPoints,
  blobPoints,
  grayScottSeed,
  grayScottSeedComplex,
  noiseGrid,
  waveGrid,
  swarmSeed,
  clockStart,
];

const byName = new Map(SOURCES.map((s) => [s.name, s]));
export function getSource(name: string): SourceSpec | undefined {
  return byName.get(name);
}
export function isSource(name: string): boolean {
  return byName.has(name);
}
