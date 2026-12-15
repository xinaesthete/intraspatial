import { beforeAll, describe, expect, it, vi } from "vite-plus/test";
import { chunkVoxelExtent } from "#src/datasource/multiscale";
import { axisAlignedMultiscale } from "#src/datasource/syntheticLoader";
import { TileCache } from "#src/datasource/tileCache";
import type { ChunkId, LevelTransform, Loader, Multiscale, Tile } from "#src/datasource/types";
import { getDevice, readBackBytes } from "#src/gpu/device";
import { DEFAULT_BINDING_LIMIT, defaultLimitsDevice } from "../../../test/support/defaultLimitsDevice";
import { domainContains, type PolygonDomain, polygonDomain } from "#src/spatial/domain";
import {
  type ZonalChannelData,
  type ZonalHistogram,
  type ZonalOptions,
  polygonRingBuffers,
  rasterisePolygonsCpu,
  zonalCollectCpu,
  zonalExactPlan,
  zonalExactQuantiles,
  zonalHistogramCpu,
} from "#src/spatial/zonal";
import { denseRasterPlane, residentRasterPlane } from "./histogram";
import { type ZonalTile, ZonalAccumulator, rasterisePolygonsResident, snapshotGroups, zonalHistogramGpu } from "./zonal";
import { type TiledRaster, zonalStatsTiled } from "./zonalTiled";

// GPU vs the f64 golden (`zonalHistogramCpu`): counts, CDF, totals and edges EXACTLY, moments to
// f32 accumulation. Small images and one aggregated `expect` per comparison: per-element expects
// and heavy host work are what kill the Dawn fork.

function lcg(seed: number): () => number {
  let s = seed >>> 0;
  return () => (s = (Math.imul(s, 1664525) + 1013904223) >>> 0) / 2 ** 32;
}

function mismatch(a: ArrayLike<number>, b: ArrayLike<number>, tol = 0): string | undefined {
  if (a.length !== b.length) return `length ${a.length} != ${b.length}`;
  for (let i = 0; i < a.length; i++) {
    const x = a[i]!;
    const y = b[i]!;
    if (x === y || (Number.isNaN(x) && Number.isNaN(y))) continue;
    if (!(Math.abs(x - y) <= tol * Math.max(1, Math.abs(y)))) return `index ${i}: got ${x}, want ${y}`;
  }
  return undefined;
}

function diff(gpu: ZonalHistogram, cpu: ZonalHistogram, momentTol = 1e-5): string | undefined {
  return (
    mismatch(gpu.edges, cpu.edges) ??
    mismatch(gpu.counts, cpu.counts) ??
    mismatch(gpu.cdf, cpu.cdf) ??
    mismatch(gpu.totals, cpu.totals) ??
    mismatch(gpu.moments, cpu.moments, momentTol)
  );
}

let device: GPUDevice;
function upload(data: ArrayBufferView, label: string): GPUBuffer {
  const buf = device.createBuffer({
    label,
    size: Math.max(256, Math.ceil(data.byteLength / 256) * 256),
    usage: GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_DST | GPUBufferUsage.COPY_SRC,
  });
  device.queue.writeBuffer(buf, 0, data.buffer, data.byteOffset, data.byteLength);
  return buf;
}

const W = 83;
const H = 61;

/** Labels in 0..R+1 as blobs (with a few stray labels > R), two channels with NaN/Inf/zeros. */
function scene(seed: number, R: number) {
  const rnd = lcg(seed);
  const n = W * H;
  const labels = new Uint32Array(n);
  const a = new Float32Array(n);
  const b = new Float32Array(n);
  const sup = new Float32Array(n);
  const cx = Array.from({ length: R + 2 }, () => rnd() * W);
  const cy = Array.from({ length: R + 2 }, () => rnd() * H);
  for (let i = 0; i < n; i++) {
    const x = i % W;
    const y = Math.floor(i / W);
    let best = 0;
    let bd = 12 ** 2;
    for (let k = 0; k < R + 2; k++) {
      const d = (x - cx[k]!) ** 2 + (y - cy[k]!) ** 2;
      if (d < bd) {
        bd = d;
        best = k + 1;
      }
    }
    labels[i] = best; // R + 1 and R + 2 are stray: ignored
    a[i] = rnd() < 0.15 ? 0 : Math.exp(rnd() * 4 - 2);
    b[i] = (rnd() - 0.3) * 20;
    sup[i] = rnd() < 0.85 ? 1 : rnd() < 0.5 ? 0 : -0;
  }
  a[7] = Number.NaN;
  a[9] = -Infinity;
  b[11] = Infinity;
  return { labels, a, b, sup };
}

/** A tile over the whole image from host arrays. */
function wholeTile(labels: Uint32Array | Float32Array, chans: { values: Float32Array; support?: Float32Array }[]): ZonalTile {
  return {
    labels: { buffer: upload(labels, "zonal-test:labels"), width: W, height: H, dtype: labels instanceof Float32Array ? "f32" : "u32" },
    channels: chans.map((c) => ({
      plane: denseRasterPlane(upload(c.values, "zonal-test:plane"), W, H),
      support: c.support ? { buffer: upload(c.support, "zonal-test:support"), dtype: "f32" as const } : undefined,
    })),
  };
}

describe("zonal GPU", () => {
  beforeAll(async () => {
    device = await getDevice();
  });

  it("rasterises polygons exactly as domainContains, through a frame", async () => {
    const rnd = lcg(3);
    const polys: PolygonDomain[] = [];
    for (let k = 0; k < 9; k++) {
      const cx = rnd() * 200;
      const cy = rnd() * 150;
      const ring: [number, number][] = [];
      const m = 5 + Math.floor(rnd() * 20);
      for (let v = 0; v < m; v++) {
        const t = (v / m) * 2 * Math.PI;
        const r = 10 + rnd() * 30;
        ring.push([cx + r * Math.cos(t), cy + r * Math.sin(t)]);
      }
      polys.push(
        k === 4
          ? polygonDomain([ring, ring.map(([x, y]): [number, number] => [cx + (x - cx) * 0.3, cy + (y - cy) * 0.3])])
          : polygonDomain(ring),
      );
    }
    const frame = { width: 97, height: 71, originX: 13.25, originY: 7.5, scaleX: 2, scaleY: 2 };
    const cpu = rasterisePolygonsCpu(polys, frame);
    const buffer = upload(new Uint32Array(frame.width * frame.height).fill(77), "zonal-test:raster");
    await rasterisePolygonsResident(polygonRingBuffers(polys, frame), { buffer, width: frame.width, height: frame.height }, device);
    const gpu = new Uint32Array(await readBackBytes(device, "zonal-test:rb", buffer, 0, frame.width * frame.height * 4));
    // f32 vertices can flip a centre within ~1e-4 px of an edge; any disagreement must be one.
    const bad: string[] = [];
    for (let q = 0; q < gpu.length; q++) {
      if (gpu[q] === cpu[q]) continue;
      const x = frame.originX + ((q % frame.width) + 0.5) * 2;
      const y = frame.originY + (Math.floor(q / frame.width) + 0.5) * 2;
      const near = polys.some((p) =>
        [-1e-3, 1e-3].some(
          (d) => domainContains(p, x + d, y) !== domainContains(p, x - d, y) || domainContains(p, x, y + d) !== domainContains(p, x, y - d),
        ),
      );
      if (!near) bad.push(`${q}: ${gpu[q]} != ${cpu[q]}`);
    }
    expect(bad.slice(0, 5)).toEqual([]);
    expect(cpu.filter((v) => v > 0).length).toBeGreaterThan(1000);
  });

  it("matches the golden: u32 and f32 labels, support, positive rule, auto and fixed range", async () => {
    const R = 6;
    const { labels, a, b, sup } = scene(1, R);
    const opts: ZonalOptions = { regions: R, bins: 64, channels: [{ valid: "positive" }, { range: [-2, 9] }] };
    const data: ZonalChannelData[] = [{ values: a, support: sup }, { values: b }];
    const cpu = zonalHistogramCpu(labels, data, opts);
    expect(cpu.totals.some((v, i) => i % 8 === 5 && v > 0)).toBe(true); // unsupported pixels exist
    // regions × bins = 384 fits the workgroup-private histogram.
    expect(
      diff(await zonalHistogramGpu(wholeTile(labels, [{ values: a, support: sup }, { values: b }]), opts, device), cpu),
    ).toBeUndefined();
    const f32 = Float32Array.from(labels, (l) => (l === 3 ? 3.7 : l)); // truncated: same regions
    expect(diff(await zonalHistogramGpu(wholeTile(f32, [{ values: a, support: sup }, { values: b }]), opts, device), cpu)).toBeUndefined();
  });

  it("global-atomics path: many regions × bins, past the workgroup cap", async () => {
    const R = 40;
    const { labels, a } = scene(2, R);
    const opts: ZonalOptions = { regions: R, bins: 512, channels: [{}] };
    const cpu = zonalHistogramCpu(labels, [{ values: a }], opts);
    expect(diff(await zonalHistogramGpu(wholeTile(labels, [{ values: a }]), opts, device), cpu)).toBeUndefined();
  });

  it("bins 33,808 regions × 1,024 bins, a 132 MiB counts binding past WebGPU's 128 MiB default", async (ctx) => {
    // MDV's per-sample zonal node on a real project (Casmir chondrosarcoma) failed at exactly this
    // shape. `getDevice()` now asks for the adapter's storage-binding limit, so it fits; an
    // over-limit binding would be silent, so the counts are checked, not just the absence of a throw.
    const R = 33_808;
    const bins = 1024;
    const bytes = R * bins * 4;
    expect(bytes, "the binding must actually pass the default limit").toBeGreaterThan(DEFAULT_BINDING_LIMIT);
    // CI's lavapipe offers only the default 128 MiB, so there the shape cannot fit (the next test
    // covers the refusal); on a Mac, Dawn's adapter gives `getDevice()` 1 GiB.
    if (device.limits.maxStorageBufferBindingSize < bytes) ctx.skip("this device's binding limit cannot fit the shape");
    // A small scene whose regions 1..6 become the LAST six of the 33,808, so their rows sit at the
    // end of the binding, beyond 128 MiB.
    const small = 6;
    const { labels, a } = scene(4, small);
    const big = Uint32Array.from(labels, (l) => (l === 0 ? 0 : l <= small ? R - small + l : R + 1));
    const want = zonalHistogramCpu(labels, [{ values: a }], { regions: small, bins, channels: [{ range: [0, 8] }] });
    const got = await zonalHistogramGpu(wholeTile(big, [{ values: a }]), { regions: R, bins, channels: [{ range: [0, 8] }] }, device);
    const tail = (R - small) * bins;
    expect(mismatch(got.counts.subarray(tail), want.counts)).toBeUndefined();
    let before = 0;
    for (let i = 0; i < tail; i++) before += got.counts[i]!;
    expect(before).toBe(0);
  });

  it("snapshots in one readback while the parts fit one buffer, else one readback each", () => {
    // #106: counts, totals, row accumulators, sums and edges each fit a buffer, but together they
    // can pass `maxBufferSize`, and one scratch for all of them would be an invalid buffer.
    expect(snapshotGroups([100, 20, 8], 128)).toEqual([[0, 1, 2]]);
    expect(snapshotGroups([100, 20, 9], 128)).toEqual([[0], [1], [2]]);
  });

  it("refuses the same shape on a device at the default limit, in words an app user can read", async () => {
    const small = await defaultLimitsDevice();
    await expect(ZonalAccumulator.create({ regions: 33_808, bins: 1024, channels: [{}] }, small)).rejects.toThrow(
      "zonal: 33808 rows × 1024 bins: needs 132 MiB in one GPU buffer, over this device's 128 MiB storage binding limit. " +
        "Try again with less data at once (fewer items or a coarser resolution).",
    );
  });

  it("accumulates tiles (range pass + bin pass) into the whole image's histogram, and the exact pass agrees", async () => {
    const R = 5;
    const { labels, a, b, sup } = scene(4, R);
    const opts: ZonalOptions = { regions: R, bins: 32, channels: [{ valid: "positive" }, {}] };
    const data: ZonalChannelData[] = [{ values: a, support: sup }, { values: b }];
    const cpu = zonalHistogramCpu(labels, data, opts);
    // Four uneven tiles; each its own buffers.
    const tiles: ZonalTile[] = [];
    for (const [x0, y0, x1, y1] of [
      [0, 0, 50, 20],
      [50, 0, W, 20],
      [0, 20, 30, H],
      [30, 20, W, H],
    ] as const) {
      const w = x1 - x0;
      const h = y1 - y0;
      const crop = <T extends Uint32Array | Float32Array>(src: T, make: (n: number) => T): T => {
        const out = make(w * h);
        for (let y = 0; y < h; y++) out.set(src.subarray((y0 + y) * W + x0, (y0 + y) * W + x1), y * w);
        return out;
      };
      const f = (s: Float32Array) => crop(s, (n) => new Float32Array(n));
      tiles.push({
        labels: {
          buffer: upload(
            crop(labels, (n) => new Uint32Array(n)),
            "zonal-test:tl",
          ),
          width: w,
          height: h,
          dtype: "u32",
        },
        channels: [
          {
            plane: denseRasterPlane(upload(f(a), "zonal-test:ta"), w, h),
            support: { buffer: upload(f(sup), "zonal-test:ts"), dtype: "f32" },
          },
          { plane: denseRasterPlane(upload(f(b), "zonal-test:tb"), w, h) },
        ],
      });
    }
    const acc = await ZonalAccumulator.create(opts, device);
    try {
      expect(acc.needsRange).toBe(true);
      for (const t of tiles) acc.rangeTile(t);
      acc.finalizeEdges();
      for (const t of tiles.slice(0, 3)) acc.binTile(t);
      // A read is a snapshot at the call: binning the last tile while it is pending is not in it.
      const partial = acc.read();
      acc.binTile(tiles[3]!);
      const part = await partial;
      const gpu = await acc.read();
      expect(diff(gpu, cpu, 1e-6)).toBeUndefined();
      expect(part.totals.reduce((s, v, i) => s + (i % 8 === 6 ? v : 0), 0)).toBeLessThan(
        gpu.totals.reduce((s, v, i) => s + (i % 8 === 6 ? v : 0), 0),
      );

      const qs = [0, 0.1, 0.25, 0.5, 0.75, 0.9, 1];
      const plan = zonalExactPlan(gpu, qs);
      acc.beginCollect(plan);
      for (const t of tiles) acc.collectTile(t);
      const exactGpu = zonalExactQuantiles(gpu, plan, await acc.readCollected());
      const exactCpu = zonalExactQuantiles(cpu, plan, zonalCollectCpu(labels, data, opts, cpu, plan));
      expect(mismatch(exactGpu, exactCpu)).toBeUndefined();
      // One tile collected twice: the counts no longer match the plan, and the read says so.
      acc.collectTile(tiles[0]!);
      await expect(acc.readCollected()).rejects.toThrow(/exact pass found/);
    } finally {
      acc.release();
    }
  });

  it("reads an f16 ResidentRasters plane with padded rows", async () => {
    const R = 4;
    const { labels } = scene(5, R);
    const rowWords = 64; // f16 row of 83 texels = 42 words, padded to 64
    const K = 2;
    const words = new Uint32Array(K * H * rowWords).fill(0x7e007e00); // padding = NaN: must be skipped
    const rnd = lcg(9);
    for (let k = 0; k < K; k++)
      for (let y = 0; y < H; y++)
        for (let x = 0; x < W; x += 2)
          words[(k * H + y) * rowWords + (x >> 1)] = (Math.floor(rnd() * 0x7bff) | (Math.floor(rnd() * 0x7bff) << 16)) >>> 0;
    const resident = {
      buffer: upload(words, "zonal-test:rasters"),
      rowWords,
      precision: "f16" as const,
      mean: new Float64Array(K),
      sd: new Float64Array(K),
    };
    const f16 = (h: number) => {
      const e = (h >> 10) & 31;
      const m = h & 1023;
      return (h & 0x8000 ? -1 : 1) * (e === 0 ? m * 2 ** -24 : (1 + m / 1024) * 2 ** (e - 15));
    };
    const values = new Float32Array(W * H);
    for (let y = 0; y < H; y++)
      for (let x = 0; x < W; x++) values[y * W + x] = f16((words[(1 * H + y) * rowWords + (x >> 1)]! >>> (x & 1 ? 16 : 0)) & 0xffff);
    const opts: ZonalOptions = { regions: R, bins: 128, channels: [{}] };
    const tile: ZonalTile = {
      labels: { buffer: upload(labels, "zonal-test:l"), width: W, height: H, dtype: "u32" },
      channels: [{ plane: residentRasterPlane(resident, 1, W, H) }],
    };
    expect(diff(await zonalHistogramGpu(tile, opts, device), zonalHistogramCpu(labels, [{ values }], opts))).toBeUndefined();
  });

  it("tiled driver over a pyramid level: label raster and polygons (overlapping, layered), exact table", async () => {
    const R = 5;
    const { labels, a, b } = scene(6, R);
    const ms = axisAlignedMultiscale({ voxelDims0: [W, H, 1], chunkShape: [32, 16, 1], levelCount: 1 });
    const fromArray = (img: ArrayLike<number>): { ms: typeof ms; loader: Loader<Tile>; cache: TileCache<Tile> } => ({
      ms,
      cache: new TileCache<Tile>({ maxBytes: 1 << 24 }),
      loader: {
        async getChunk(id: ChunkId): Promise<Tile> {
          const [w, h] = chunkVoxelExtent(ms, id);
          const data = new Float32Array(w * h);
          for (let y = 0; y < h; y++) for (let x = 0; x < w; x++) data[y * w + x] = img[(id.y * 16 + y) * W + id.x * 32 + x]!;
          return { id, dims: [w, h, 1], element: { kind: "scalar" }, dtype: "f32", data };
        },
      },
    });
    const support = Float32Array.from(a, (v) => (v === 0 ? 0 : 1));
    const qs = [0.1, 0.25, 0.5, 0.75, 0.9];
    const res = await zonalStatsTiled(
      {
        level: 0,
        regions: { kind: "labels", source: fromArray(labels), regions: R },
        channels: [
          { source: fromArray(a), support: fromArray(support), name: "a" },
          { source: fromArray(b), name: "b", range: [-5, 5] },
        ],
        bins: 64,
        quantiles: qs,
        exact: true,
      },
      device,
    );
    const opts: ZonalOptions = { regions: R, bins: 64, channels: [{}, { range: [-5, 5] }] };
    const data: ZonalChannelData[] = [{ values: a, support }, { values: b }];
    const cpu = zonalHistogramCpu(labels, data, opts);
    expect(diff(res.histogram, cpu, 1e-6)).toBeUndefined();
    const plan = zonalExactPlan(cpu, qs);
    expect(mismatch(res.exact!, zonalExactQuantiles(cpu, plan, zonalCollectCpu(labels, data, opts, cpu, plan)))).toBeUndefined();
    expect(res.table.columns.get("a_median")!.every((v) => Number.isFinite(v))).toBe(true);

    // Overlapping polygons, in level-0 array space; polygon k's stats = the golden over its own mask.
    const sq = (x: number, y: number, s: number) =>
      polygonDomain([
        [x, y],
        [x + s, y],
        [x + s, y + s],
        [x, y + s],
      ]);
    const polys = [sq(3.2, 2.7, 40), sq(23.1, 12.4, 40), sq(50.5, 30.3, 25.6), sq(10.1, 40.2, 15)];
    const pres = await zonalStatsTiled(
      { level: 0, regions: { kind: "polygons", polygons: polys }, channels: [{ source: fromArray(b), range: [-5, 5] }], bins: 64 },
      device,
    );
    expect(pres.tiles).toBeGreaterThan(1);
    const per = polys.map((p) =>
      zonalHistogramCpu(rasterisePolygonsCpu([p], { width: W, height: H }), [{ values: b }], {
        regions: 1,
        bins: 64,
        channels: [{ range: [-5, 5] }],
      }),
    );
    const counts = new Uint32Array(polys.length * 64);
    per.forEach((h, k) => counts.set(h.counts, k * 64));
    expect(mismatch(pres.histogram.counts, counts)).toBeUndefined();
  });

  it("tiled driver places a coarse level by its declared transform: scale ≠ dims ratio, a translation, and nothing declared", async () => {
    // Level 0 is 9 × 9 (odd), level 1 is 4 × 4: the dims ratio is 2.25. Level-1 pixel (i, j) holds
    // i + 4j, and 16 one-wide bins centred on the integers make each region's row the indicator of
    // exactly which level-1 pixels it took.
    const base: Multiscale = {
      ...axisAlignedMultiscale({ voxelDims0: [9, 9, 1], chunkShape: [2, 2, 1], levelCount: 2 }),
      levelDims: [
        [9, 9, 1],
        [4, 4, 1],
      ],
    };
    const raster = (ms: Multiscale): TiledRaster => ({
      ms,
      loader: {
        async getChunk(id: ChunkId): Promise<Tile> {
          const [w, h] = chunkVoxelExtent(ms, id);
          const data = new Float32Array(w * h);
          for (let y = 0; y < h; y++) for (let x = 0; x < w; x++) data[y * w + x] = id.x * 2 + x + 4 * (id.y * 2 + y);
          return { id, dims: [w, h, 1], element: { kind: "scalar" }, dtype: "f32", data };
        },
      },
    });
    const rect = (x0: number, x1: number, y0: number, y1: number) =>
      polygonDomain([
        [x0, y0],
        [x1, y0],
        [x1, y1],
        [x0, y1],
      ]);
    // Edges all fall between pixel centres, whichever placement is used.
    const polys = [rect(3.2, 7.5, 0.5, 2.7), rect(4.2, 4.8, 4.2, 6.9)];
    const taken = async (ms: Multiscale, levelTransform?: LevelTransform) => {
      const res = await zonalStatsTiled(
        {
          level: 1,
          levelTransform,
          regions: { kind: "polygons", polygons: polys },
          channels: [{ source: raster(ms), range: [-0.5, 15.5] }],
          bins: 16,
          blockChunks: 1,
        },
        device,
      );
      return polys.map((_, r) => [...res.histogram.counts.subarray(r * 16, r * 16 + 16)].flatMap((c, k) => (c ? [k] : [])));
    };
    const scale2 = { scale: [2, 2, 1], translation: [0, 0, 0] } as const;
    const shifted = { scale: [2, 2, 1], translation: [1.5, 1.5, 0] } as const;

    // Declared scale 2: centres at 1, 3, 5, 7. Polygon 0 takes x = 5, 7 (i = 2, 3) on row 0;
    // polygon 1 holds no centre.
    expect(await taken({ ...base, levelTransforms: [undefined, scale2] })).toEqual([[2, 3], []]);
    // With a translation of 1.5: centres at 2.5, 4.5, 6.5, 8.5. Polygon 0 takes x = 4.5, 6.5 on
    // row 0; polygon 1 takes (1, 1) and (1, 2), in chunks (0, 0) and (0, 1), which a chunk span
    // that ignored the translation would skip (4.2 / 4 is in chunk 1 on both axes).
    expect(await taken({ ...base, levelTransforms: [undefined, shifted] })).toEqual([
      [1, 2],
      [5, 9],
    ]);
    // Nothing declared: the dims ratio, as before (centres at 1.125, 3.375, 5.625, 7.875).
    expect(await taken(base)).toEqual([[1, 2], []]);
    expect(await taken({ ...base, levelTransforms: [undefined, undefined] })).toEqual([[1, 2], []]);
    // The option overrides what the multiscale declares (or does not).
    expect(await taken(base, shifted)).toEqual([
      [1, 2],
      [5, 9],
    ]);
    // Sources placed differently at the level are refused.
    await expect(
      zonalStatsTiled(
        {
          level: 1,
          regions: { kind: "polygons", polygons: polys },
          channels: [{ source: raster(base), support: raster({ ...base, levelTransforms: [undefined, scale2] }) }],
        },
        device,
      ),
    ).rejects.toThrow(/placement/);
  });

  it("tiled driver in blocks: chunk by chunk, 2×2, 3×3 and default blocks with empty chunks, and device-resident tiles with and without COPY_SRC, all agree", async () => {
    const R = 5;
    const { labels, a, b } = scene(9, R);
    // A band with no labels: those chunks hold no region, so 2×2 and 3×3 blocks have empty members.
    for (let i = 0; i < labels.length; i++) if (i % W >= 32 && i % W < 48) labels[i] = 0;
    const ms = axisAlignedMultiscale({ voxelDims0: [W, H, 1], chunkShape: [16, 16, 1], levelCount: 1 });
    const chunkOf = (img: ArrayLike<number>, id: ChunkId) => {
      const [w, h] = chunkVoxelExtent(ms, id);
      const data = new Float32Array(w * h);
      for (let y = 0; y < h; y++) for (let x = 0; x < w; x++) data[y * w + x] = img[(id.y * 16 + y) * W + id.x * 16 + x]!;
      return { data, w, h };
    };
    const host = (img: ArrayLike<number>) => ({
      ms,
      loader: {
        async getChunk(id: ChunkId): Promise<Tile> {
          const { data, w, h } = chunkOf(img, id);
          return { id, dims: [w, h, 1], element: { kind: "scalar" }, dtype: "f32", data };
        },
      },
    });
    const onDevice = (img: ArrayLike<number>) => ({
      ms,
      loader: {
        async getChunk(id: ChunkId): Promise<Tile> {
          const { data, w, h } = chunkOf(img, id);
          const buffer = upload(data, "zonal-test:device-tile");
          const lease = { id: 0, usage: buffer.usage, capacity: buffer.size };
          return { id, dims: [w, h, 1], element: { kind: "scalar" }, dtype: "f32", buffer: { buffer, byteLength: data.byteLength, lease } };
        },
      },
    });
    // Device tiles a block cannot copy in: those blocks are visited chunk by chunk.
    const noCopy = (img: ArrayLike<number>) => ({
      ms,
      loader: {
        async getChunk(id: ChunkId): Promise<Tile> {
          const { data, w, h } = chunkOf(img, id);
          const buffer = device.createBuffer({
            label: "zonal-test:no-copy-tile",
            size: Math.max(256, Math.ceil(data.byteLength / 256) * 256),
            usage: GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_DST,
          });
          device.queue.writeBuffer(buffer, 0, data.buffer, data.byteOffset, data.byteLength);
          const lease = { id: 0, usage: buffer.usage, capacity: buffer.size };
          return { id, dims: [w, h, 1], element: { kind: "scalar" }, dtype: "f32", buffer: { buffer, byteLength: data.byteLength, lease } };
        },
      },
    });
    const support = Float32Array.from(a, (v) => (v === 0 ? 0 : 1));
    const qs = [0.1, 0.25, 0.5, 0.75, 0.9];
    const opts: ZonalOptions = { regions: R, bins: 64, channels: [{}, { range: [-5, 5] }] };
    const data: ZonalChannelData[] = [{ values: a, support }, { values: b }];
    const cpu = zonalHistogramCpu(labels, data, opts);
    const want = zonalExactQuantiles(cpu, zonalExactPlan(cpu, qs), zonalCollectCpu(labels, data, opts, cpu, zonalExactPlan(cpu, qs)));
    for (const [blockChunks, src] of [
      [1, host],
      [2, host],
      [3, host],
      [2, onDevice],
      [undefined, host],
      [undefined, noCopy],
      [2, noCopy],
    ] as const) {
      const res = await zonalStatsTiled(
        {
          level: 0,
          regions: { kind: "labels", source: src(labels), regions: R },
          channels: [
            { source: src(a), support: [host(support), host(support)], name: "a" },
            { source: src(b), name: "b", range: [-5, 5] },
          ],
          bins: 64,
          quantiles: qs,
          exact: true,
          blockChunks,
        },
        device,
      );
      expect(diff(res.histogram, cpu, 1e-5), `${blockChunks} ${src.name}`).toBeUndefined();
      expect(mismatch(res.exact!, want), `${blockChunks} ${src.name}`).toBeUndefined();
    }

    // Overlapping polygons through 2×2 blocks: polygon k's counts = the golden over its own mask.
    const sq = (x: number, y: number, s: number) =>
      polygonDomain([
        [x, y],
        [x + s, y],
        [x + s, y + s],
        [x, y + s],
      ]);
    const polys = [sq(3.2, 2.7, 40), sq(23.1, 12.4, 40), sq(50.5, 30.3, 25.6), sq(60.1, 44.2, 15)];
    const counts = new Uint32Array(polys.length * 64);
    polys.forEach((p, k) =>
      counts.set(
        zonalHistogramCpu(rasterisePolygonsCpu([p], { width: W, height: H }), [{ values: b }], {
          regions: 1,
          bins: 64,
          channels: [{ range: [-5, 5] }],
        }).counts,
        k * 64,
      ),
    );
    for (const blockChunks of [1, 2]) {
      const pres = await zonalStatsTiled(
        {
          level: 0,
          regions: { kind: "polygons", polygons: polys },
          channels: [{ source: host(b), range: [-5, 5] }],
          bins: 64,
          blockChunks,
        },
        device,
      );
      expect(mismatch(pres.histogram.counts, counts), `polygons, blocks of ${blockChunks}`).toBeUndefined();
    }
    // Blocks charge the u32 visit budget for their member chunks only, as chunk by chunk does:
    // a sparse slide must not run out of budget on padding.
    const charged = async (blockChunks: number) => {
      const spy = vi.spyOn(ZonalAccumulator.prototype, "binTile");
      try {
        await zonalStatsTiled(
          {
            level: 0,
            regions: { kind: "polygons", polygons: polys.slice(2) },
            channels: [{ source: host(b), range: [-5, 5] }],
            blockChunks,
          },
          device,
        );
        return spy.mock.calls.reduce((s, [t]) => s + (t.visits ?? t.labels.width * t.labels.height), 0);
      } finally {
        spy.mockRestore();
      }
    };
    expect(await charged(3)).toBe(await charged(1));
    await expect(
      zonalStatsTiled(
        { level: 0, regions: { kind: "polygons", polygons: polys }, channels: [{ source: host(b) }], blockChunks: 0 },
        device,
      ),
    ).rejects.toThrow(/blockChunks 0/);
  });

  it("tiled driver overlaps fetches: a block's rasters together, the next block ahead, the same table either way; a signal cancels", async () => {
    const R = 5;
    const { labels, a, b } = scene(13, R);
    const ms = axisAlignedMultiscale({ voxelDims0: [W, H, 1], chunkShape: [16, 16, 1], levelCount: 1 });
    let inFlight = 0;
    let peak = 0;
    // The label pre-scan runs first, on its own: peaks count from the passes' first channel fetch.
    let passes = false;
    const signals: (AbortSignal | undefined)[] = [];
    // Each chunk resolves on a later macrotask, so requests made together are in flight together.
    const slow = (img: ArrayLike<number>, isLabels = false) => ({
      ms,
      loader: {
        async getChunk(id: ChunkId, o?: { signal?: AbortSignal }): Promise<Tile> {
          signals.push(o?.signal);
          passes ||= !isLabels;
          inFlight++;
          if (passes) peak = Math.max(peak, inFlight);
          await new Promise((r) => setTimeout(r, 1));
          inFlight--;
          const [w, h] = chunkVoxelExtent(ms, id);
          const data = new Float32Array(w * h);
          for (let y = 0; y < h; y++) for (let x = 0; x < w; x++) data[y * w + x] = img[(id.y * 16 + y) * W + id.x * 16 + x]!;
          return { id, dims: [w, h, 1], element: { kind: "scalar" }, dtype: "f32", data };
        },
      },
    });
    const run = async (prefetchBytes: number | undefined, extra: { signal?: AbortSignal; onTile?: () => void } = {}) => {
      peak = 0;
      passes = false;
      signals.length = 0;
      // Fresh sources (no caches), so every pass fetches.
      return zonalStatsTiled(
        {
          level: 0,
          regions: { kind: "labels", source: slow(labels, true), regions: R },
          channels: [
            { source: slow(a), name: "a" },
            { source: slow(b), name: "b", range: [-5, 5] },
          ],
          bins: 64,
          exact: true,
          blockChunks: 2,
          prefetchBytes,
          ...extra,
        },
        device,
      );
    };
    const serial = await run(0);
    const serialPeak = peak;
    const ahead = await run(undefined);
    const aheadPeak = peak;
    expect(diff(ahead.histogram, serial.histogram)).toBeUndefined();
    expect(mismatch(ahead.exact!, serial.exact!)).toBeUndefined();
    // A 2×2 block of 3 rasters is 12 chunks requested together; looking ahead adds the next block's.
    expect(serialPeak).toBeGreaterThanOrEqual(12);
    expect(aheadPeak).toBeGreaterThan(serialPeak);

    // A cache that holds one chunk and destroys device tiles it evicts: the look-ahead's
    // insertions must not evict a tile its block has yet to bind (blocks of 1 bind in place).
    const dead = new Set<GPUBuffer>();
    const evicting = (img: ArrayLike<number>) => {
      const src = slow(img);
      return {
        ms,
        cache: new TileCache<Tile>({
          maxBytes: 16 * 16 * 4,
          dispose: (t) => {
            if (!t.buffer) return;
            dead.add(t.buffer.buffer);
            t.buffer.buffer.destroy();
          },
        }),
        loader: {
          async getChunk(id: ChunkId, o?: { signal?: AbortSignal }): Promise<Tile> {
            const t = await src.loader.getChunk(id, o);
            const buffer = upload(t.data!, "zonal-test:evictable-tile");
            const lease = { id: 0, usage: buffer.usage, capacity: buffer.size };
            return { ...t, data: undefined, buffer: { buffer, byteLength: t.data!.byteLength, lease } };
          },
        },
      };
    };
    // Spies call through; each checks, at bind time, that no buffer it is handed was evicted.
    let boundDead = 0;
    const spies = (["rangeTile", "binTile", "collectTile"] as const).map((m) => {
      const original: unknown = Reflect.get(ZonalAccumulator.prototype, m);
      return vi.spyOn(ZonalAccumulator.prototype, m).mockImplementation(function (this: ZonalAccumulator, t: ZonalTile) {
        if ([t.labels.buffer, ...t.channels.map((c) => c.plane.buffer)].some((x) => dead.has(x))) boundDead++;
        Reflect.apply(original as (t: ZonalTile) => void, this, [t]);
      });
    });
    try {
      for (const blockChunks of [1, 2]) {
        const res = await zonalStatsTiled(
          {
            level: 0,
            regions: { kind: "labels", source: evicting(labels), regions: R },
            channels: [
              { source: evicting(a), name: "a" },
              { source: evicting(b), name: "b", range: [-5, 5] },
            ],
            bins: 64,
            exact: true,
            blockChunks,
          },
          device,
        );
        expect(diff(res.histogram, serial.histogram), `blocks of ${blockChunks}`).toBeUndefined();
        expect(mismatch(res.exact!, serial.exact!), `blocks of ${blockChunks}`).toBeUndefined();
      }
    } finally {
      for (const sp of spies) sp.mockRestore();
    }
    expect(dead.size).toBeGreaterThan(0);
    expect(boundDead).toBe(0);

    const ctl = new AbortController();
    let blocks = 0;
    await expect(
      run(undefined, {
        signal: ctl.signal,
        onTile: () => {
          if (++blocks === 2) ctl.abort(new Error("superseded"));
        },
      }),
    ).rejects.toThrow("superseded");
    expect(signals.length).toBeGreaterThan(0);
    expect(signals.every((s) => s === ctl.signal)).toBe(true);
    await expect(run(undefined, { signal: AbortSignal.abort(new Error("gone")) })).rejects.toThrow("gone");
    // Let the abandoned look-ahead settle before the next test shares the device.
    await new Promise((r) => setTimeout(r, 20));
  });
});
