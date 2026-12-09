// Zonal statistics over a pyramid level, tile by tile: every chunk of `level` that can hold a
// region is loaded (Loader / TileCache), labelled (an uploaded label tile, or polygons rasterised
// per overlap layer), and binned into ONE accumulator. Chunks are visited in blocks (default
// 1024 px a side): each block is assembled into one dense plane per channel, so the kernels run
// once per block. Per-chunk dispatches were latency-bound (a 256² chunk is ~16 workgroups); blocks
// of 16 such chunks cut the dispatch count 16-fold. Device memory is one block per channel plus the
// rows × bins counts, whatever the slide's size.
//
// Passes over the tiles: a range pass when a channel has auto edges, the bin pass, and the exact
// pass when exact quantiles are asked for. A tile is fetched once per pass, so give a `cache`
// big enough for the level (or fixed ranges and no exact pass) to read the slide once.
//
// Fetching overlaps the rest: every raster's chunks of a block are requested together, and the
// next block's are requested while the current one's arrive and are dispatched (`prefetchBytes`),
// so a decode pool behind the loaders has a block's worth of work queued rather than one raster's.
//
// Every source must share the level's grid (voxel dims, chunk shape and placement): registered
// rasters do. Polygons are in level-0 ARRAY space (x = column, y = row; pixel (i, j) covers
// [i, i+1) × [j, j+1)), and a level-L pixel is inside when its centre is, mapped to level 0 by the
// level's transform (`levelToLevel0`, as `chunkArrayBox` maps chunks): the declared scale and
// translation from the store's multiscales when the level has them, else the ratio of the dims.
import { chunkCounts, chunkVoxelExtent, levelToLevel0, levelVoxelDims } from "#src/datasource/multiscale";
import type { TileCache } from "#src/datasource/tileCache";
import { chunkKey } from "#src/datasource/tileCache";
import type { ChunkId, LevelTransform, Loader, Multiscale, Tile } from "#src/datasource/types";
import { elementLanes } from "#src/gpu/graph/handle";
import type { PolygonDomain } from "#src/spatial/domain";
import {
  type ZonalChannelOptions,
  type ZonalExactPlan,
  type ZonalHistogram,
  type ZonalTable,
  polygonLayers,
  polygonRingBuffers,
  zonalExactPlan,
  zonalExactQuantiles,
  zonalTable,
} from "#src/spatial/zonal";
import { perDevice, writeView } from "../device";
import type { ResidentBuffer } from "../graph/handle";
import { BufferPool } from "../graph/pool";
import { denseRasterPlane, type RasterMask } from "./histogram";
import { type LabelPlane, type ZonalChannelPlane, type ZonalTile, ZonalAccumulator, rasterisePolygonsResident } from "./zonal";

/** One pyramid, as the datasource layer serves it. */
export interface TiledRaster {
  readonly ms: Multiscale;
  readonly loader: Loader<Tile>;
  /** This source's own cache: keys are chunk ids, so two sources must never share one. */
  readonly cache?: TileCache<Tile>;
}

export interface ZonalTiledChannel extends ZonalChannelOptions {
  readonly source: TiledRaster;
  /** Supported where ANY of these is non-zero (numpy's `a != 0 | b != 0`; NaN counts). */
  readonly support?: TiledRaster | readonly TiledRaster[];
  /** Column prefix in the table. Default `c<index>`. */
  readonly name?: string;
}

export type ZonalRegions =
  /** Polygon k is region k (label k + 1), in level-0 array coordinates. May overlap. */
  | { readonly kind: "polygons"; readonly polygons: readonly PolygonDomain[] }
  /** A label raster on the same grid: label L is region L − 1. `regions` defaults to the
   *  largest label (found by a pre-scan of the label tiles). */
  | { readonly kind: "labels"; readonly source: TiledRaster; readonly regions?: number };

export interface ZonalTiledOptions {
  readonly level: number;
  /** Level-`level` array → level-0 array, for placing polygons over the level. Default: the
   *  sources' `levelToLevel0(ms, level)` (the declared `ms.levelTransforms`, else the dims ratio). */
  readonly levelTransform?: LevelTransform;
  readonly regions: ZonalRegions;
  readonly channels: readonly ZonalTiledChannel[];
  /** Bins per row. Default 1024. */
  readonly bins?: number;
  /** Table quantiles. Default `[0.1, 0.25, 0.5, 0.75, 0.9]`. */
  readonly quantiles?: readonly number[];
  /** Run the exact second pass for the table's quantiles (which must then include 0.25, 0.5, 0.75). */
  readonly exact?: boolean;
  /** Chunks per side visited as one block: the kernels run once per block, so bigger blocks mean
   *  fewer, larger dispatches. Default: as many as fit 1024 px (`BLOCK_PX`). `1` visits chunk by chunk,
   *  as does any block holding a device-resident tile without COPY_SRC (it cannot be copied in). */
  readonly blockChunks?: number;
  /** Called after each block of each pass, with the chunks done so far (of those that hold a region). */
  readonly onTile?: (pass: "range" | "bin" | "collect", done: number, total: number) => void;
  /** Look one block ahead (request its chunks while the current block's are still arriving, and
   *  hold them while it is assembled and dispatched) when one block's tiles, at f32 across every
   *  raster read, take at most this many bytes. Default 256 MiB (`PREFETCH_BYTES`); 0 turns the
   *  look-ahead off. */
  readonly prefetchBytes?: number;
  /** Cancels the run: passed to each loader, checked before every block, and the run rejects with
   *  its reason. */
  readonly signal?: AbortSignal;
}

export interface ZonalTiledResult {
  readonly histogram: ZonalHistogram;
  readonly table: ZonalTable;
  readonly exact?: Float64Array;
  readonly plan?: ZonalExactPlan;
  /** Chunks that held a region (the ones each pass visited). */
  readonly tiles: number;
}

const scratchPool = perDevice((device) => new BufferPool(device));

/** Default block side in pixels: 16 chunks of 256², 4 of 512². */
const BLOCK_PX = 1024;

/** Default `prefetchBytes`: one block of 42 rasters at 1024² f32 (168 MiB) still looks ahead. */
const PREFETCH_BYTES = 2 ** 28;

/** Label chunks the pre-scan requests at once. */
const SCAN_CONCURRENCY = 16;

/** A block of chunks in level pixels, with the member chunks that hold a region. */
interface Block {
  readonly x0: number;
  readonly y0: number;
  readonly w: number;
  readonly h: number;
  readonly members: ChunkId[];
}

function sameGrid(a: Multiscale, b: Multiscale, level: number, placed: boolean): boolean {
  const da = levelVoxelDims(a, level);
  const db = levelVoxelDims(b, level);
  if (!(da[0] === db[0] && da[1] === db[1] && a.chunkShape[0] === b.chunkShape[0] && a.chunkShape[1] === b.chunkShape[1])) return false;
  if (!placed) return true;
  const ta = levelToLevel0(a, level);
  const tb = levelToLevel0(b, level);
  return [0, 1].every((i) => ta.scale[i] === tb.scale[i] && ta.translation[i] === tb.translation[i]);
}

/** Cache pins a block holds, released once the block is visited (or abandoned). */
type Pins = [TileCache<Tile>, string][];

const unpinAll = (pins: Pins) => {
  for (const [cache, key] of pins) cache.unpin(key);
  pins.length = 0;
};

/**
 * Load one chunk through the source's cache. The key is pinned (into `pins`) before the cache
 * is touched, so that no other insertion evicts — and disposes — the tile while its block is
 * pending: with a look-ahead, the next block's chunks arrive while this one's are still in use.
 */
async function fetch(src: TiledRaster, id: ChunkId, pins: Pins, signal?: AbortSignal): Promise<Tile> {
  const key = chunkKey(id);
  if (src.cache) {
    src.cache.pin(key);
    pins.push([src.cache, key]);
  }
  const check = (tile: Tile): Tile => {
    if (elementLanes(tile.element) !== 1 || tile.dims[2] !== 1) throw new Error(`zonal: tile ${key} must be a scalar plane`);
    return tile;
  };
  // A hit is checked too: the cache may be shared with code that put other tiles in it.
  const hit = src.cache?.get(key);
  if (hit) return check(hit);
  signal?.throwIfAborted();
  const tile = check(await src.loader.getChunk(id, signal ? { signal } : undefined));
  signal?.throwIfAborted();
  src.cache?.set(key, tile, tile.data?.byteLength ?? tile.buffer?.byteLength ?? 0);
  return tile;
}

/** Labels → table over a pyramid level (see the header). */
export async function zonalStatsTiled(opts: ZonalTiledOptions, device?: GPUDevice): Promise<ZonalTiledResult> {
  const { level, channels, signal } = opts;
  signal?.throwIfAborted();
  if (channels.length === 0) throw new Error("zonal: no channels");
  const base = channels[0]!.source.ms;
  if (!Number.isInteger(level) || level < 0 || level >= base.levelCount) throw new Error(`zonal: level ${level} is not in the pyramid`);
  const supports = channels.map((c) =>
    c.support === undefined ? [] : Array.isArray(c.support) ? (c.support as TiledRaster[]) : [c.support as TiledRaster],
  );
  const regionSrc = opts.regions.kind === "labels" ? opts.regions.source : undefined;
  // Placement matters only for polygons, and only when it is not given.
  const placed = opts.regions.kind === "polygons" && !opts.levelTransform;
  for (const s of [...channels.map((c) => c.source), ...supports.flat(), ...(regionSrc ? [regionSrc] : [])]) {
    if (!sameGrid(base, s.ms, level, placed)) throw new Error("zonal: every source must share level dims, chunk shape and placement");
  }

  const [dLx, dLy] = levelVoxelDims(base, level);
  // Level-L array → level-0 array: x0 = sx·x + tx (and y).
  const toLevel0 = opts.levelTransform ?? levelToLevel0(base, level);
  const [sx, sy] = toLevel0.scale;
  const [tx, ty] = toLevel0.translation;
  if (!(sx > 0 && sy > 0 && Number.isFinite(sx) && Number.isFinite(sy) && Number.isFinite(tx) && Number.isFinite(ty))) {
    throw new Error("zonal: the level transform must have a positive, finite scale and a finite translation");
  }
  const [cw, ch] = base.chunkShape;
  const counts = chunkCounts(base, level);
  const all: ChunkId[] = [];
  for (let y = 0; y < counts[1]; y++) for (let x = 0; x < counts[0]; x++) all.push({ level, x, y, z: 0 });

  // Which chunks can hold a region, and how many regions there are.
  let regions: number;
  let layers: number[][] = [];
  // Polygons: the overlap layers whose boxes meet each chunk, by chunk key.
  const touching = new Map<string, Set<number>>();
  let chunks: ChunkId[];
  const polygons = opts.regions.kind === "polygons" ? opts.regions.polygons : [];
  if (opts.regions.kind === "polygons") {
    regions = polygons.length;
    if (regions === 0) throw new Error("zonal: no polygons");
    layers = polygonLayers(polygons);
    // Chunk x meets a box when b0 − tx < (x + 1)·W and b2 − tx > x·W (W = a chunk's level-0 width).
    const span = (lo: number, hi: number, size: number, n: number): [number, number] => [
      Math.max(0, Math.floor(lo / size)),
      Math.min(n - 1, Math.ceil(hi / size) - 1),
    ];
    layers.forEach((layer, li) => {
      for (const p of layer) {
        const b = polygons[p]!.bbox;
        const [x0, x1] = span(b[0] - tx, b[2] - tx, cw * sx, counts[0]);
        const [y0, y1] = span(b[1] - ty, b[3] - ty, ch * sy, counts[1]);
        for (let y = y0; y <= y1; y++)
          for (let x = x0; x <= x1; x++) {
            const key = chunkKey({ level, x, y, z: 0 });
            let set = touching.get(key);
            if (!set) touching.set(key, (set = new Set()));
            set.add(li);
          }
      }
    });
    chunks = all.filter((id) => touching.has(chunkKey(id)));
  } else {
    const src = opts.regions.source;
    let max = 0;
    const given = opts.regions.regions;
    // Per chunk: whether it holds a label, scanned SCAN_CONCURRENCY chunks at a time; `keep`
    // stays in row-major chunk order whatever order the fetches settle in.
    const held = new Array<boolean>(all.length).fill(false);
    let nextScan = 0;
    const scanner = async () => {
      try {
        await scanFrom();
      } catch (e) {
        nextScan = all.length; // the other scanners stop at their next chunk
        throw e;
      }
    };
    const scanFrom = async () => {
      while (nextScan < all.length) {
        const i = nextScan++;
        const id = all[i]!;
        const pins: Pins = [];
        let d: Float32Array | undefined;
        try {
          d = (await fetch(src, id, pins, signal)).data;
        } finally {
          unpinAll(pins);
        }
        if (!d) {
          // A device-resident label tile cannot be scanned: its labels would be missing from an
          // inferred count, so the count must be given.
          if (given === undefined) throw new Error(`zonal: label tile ${chunkKey(id)} is device-resident; pass regions.regions`);
          held[i] = true;
          continue;
        }
        let m = 0;
        for (let j = 0; j < d.length; j++) if (d[j]! > m) m = d[j]!;
        held[i] = m >= 1;
        max = Math.max(max, Math.floor(m));
      }
    };
    await Promise.all(Array.from({ length: Math.min(SCAN_CONCURRENCY, all.length) }, scanner));
    const keep = all.filter((_, i) => held[i]);
    regions = given ?? max;
    if (!(regions >= 1)) throw new Error("zonal: the label raster has no labels ≥ 1");
    chunks = keep;
  }

  // Chunks are visited in blocks of k × k: one dense plane per channel, support list and label
  // layer per block, so the kernels run once per block rather than once per chunk.
  const k = opts.blockChunks ?? Math.max(1, Math.min(Math.floor(BLOCK_PX / cw), Math.floor(BLOCK_PX / ch)));
  if (!Number.isInteger(k) || k < 1) throw new Error(`zonal: blockChunks ${k} is not a positive integer`);
  const blocks = new Map<string, Block>();
  for (const id of chunks) {
    const bx = Math.floor(id.x / k);
    const by = Math.floor(id.y / k);
    const key = `${bx}:${by}`;
    let b = blocks.get(key);
    if (!b) {
      const x0 = bx * k * cw;
      const y0 = by * k * ch;
      b = { x0, y0, w: Math.min(dLx, x0 + k * cw) - x0, h: Math.min(dLy, y0 + k * ch) - y0, members: [] };
      blocks.set(key, b);
    }
    b.members.push(id);
  }
  const blockBytes = k * cw * k * ch * 4;
  // One mask per distinct support list: channels that share their support rasters share its mask.
  const rasterIds = new Map<TiledRaster, number>();
  const listKey = (list: readonly TiledRaster[]) =>
    list
      .map((s) => {
        if (!rasterIds.has(s)) rasterIds.set(s, rasterIds.size);
        return rasterIds.get(s)!;
      })
      .join(",");
  const supportKeys = supports.map((list) => (list.length ? listKey(list) : undefined));
  // Every raster a block reads, each fetched once per block.
  const rasters = [...new Set([...channels.map((c) => c.source), ...supports.flat(), ...(regionSrc ? [regionSrc] : [])])];

  const acc = await ZonalAccumulator.create(
    { regions, bins: opts.bins, channels: channels.map(({ range, valid }) => ({ range, valid })) },
    device,
  );
  const dev = acc.device;
  const pool = scratchPool(dev);
  const leases: ResidentBuffer[] = [];
  try {
    const lease = () => {
      const l = pool.lease(blockBytes);
      leases.push(l);
      return l.buffer;
    };
    const planeBufs = channels.map(() => lease());
    const supportBufs = new Map<string, GPUBuffer>();
    for (const key of supportKeys) if (key !== undefined && !supportBufs.has(key)) supportBufs.set(key, lease());
    const labelBuf = lease();
    const scratch = new Float32Array(k * cw * k * ch);

    /** The extent of a member chunk inside its block. */
    const place = (b: Block, id: ChunkId) => {
      const [w, h] = chunkVoxelExtent(base, id);
      return { ox: id.x * cw - b.x0, oy: id.y * ch - b.y0, w, h };
    };
    const whole = (b: Block) => {
      const id = b.members[0]!;
      const p = place(b, id);
      return b.members.length === 1 && p.ox === 0 && p.oy === 0 && p.w === b.w && p.h === b.h;
    };

    /**
     * One raster's member `tiles` over block `b` as one dense `w × h` f32 plane: chunks outside the
     * block's members are 0. A block of one whole chunk binds a device-resident tile where it is;
     * otherwise host tiles are copied on the host and written once, and device tiles are copied row
     * by row (`visit` has checked they allow COPY_SRC).
     */
    const assemble = (tiles: readonly Tile[], b: Block, dst: GPUBuffer): { buffer: GPUBuffer; offset: number } => {
      const t0 = tiles[0]!;
      if (whole(b)) {
        if (t0.data) {
          writeView(dev.queue, dst, t0.data.subarray(0, b.w * b.h));
          return { buffer: dst, offset: 0 };
        }
        if (t0.buffer) return { buffer: t0.buffer.buffer, offset: t0.buffer.offset ?? 0 };
        throw new Error("zonal: a texture-resident tile cannot be reduced");
      }
      const n = b.w * b.h;
      scratch.fill(0, 0, n);
      const onDevice: [Tile, ChunkId][] = [];
      tiles.forEach((t, i) => {
        const id = b.members[i]!;
        if (!t.data) {
          if (!t.buffer) throw new Error("zonal: a texture-resident tile cannot be reduced");
          onDevice.push([t, id]);
          return;
        }
        const { ox, oy, w, h } = place(b, id);
        for (let y = 0; y < h; y++) scratch.set(t.data.subarray(y * w, y * w + w), (oy + y) * b.w + ox);
      });
      writeView(dev.queue, dst, scratch.subarray(0, n));
      if (onDevice.length) {
        const enc = dev.createCommandEncoder({ label: "zonal:assemble" });
        for (const [t, id] of onDevice) {
          const buf = t.buffer!;
          const { ox, oy, w, h } = place(b, id);
          for (let y = 0; y < h; y++)
            enc.copyBufferToBuffer(buf.buffer, (buf.offset ?? 0) + y * w * 4, dst, ((oy + y) * b.w + ox) * 4, w * 4);
        }
        dev.queue.submit([enc.finish()]);
      }
      return { buffer: dst, offset: 0 };
    };

    /** Where any raster of a support list is non-zero, over block `b`, into `dst` (host tiles only, as before). */
    const supportMask = (lists: readonly (readonly Tile[])[], b: Block, dst: GPUBuffer) => {
      const n = b.w * b.h;
      scratch.fill(0, 0, n);
      for (const tiles of lists) {
        tiles.forEach((t, i) => {
          if (!t.data) throw new Error("zonal: several support rasters must be host tiles");
          const d = t.data;
          const { ox, oy, w, h } = place(b, b.members[i]!);
          for (let y = 0; y < h; y++) {
            const row = (oy + y) * b.w + ox;
            for (let x = 0; x < w; x++) if (d[y * w + x] !== 0) scratch[row + x] = 1;
          }
        });
      }
      writeView(dev.queue, dst, scratch.subarray(0, n));
    };

    /** Run `fn` over block `b`, once per label layer, with every buffer filled from `tiles`. */
    const visitTiles = async (b: Block, tiles: Map<TiledRaster, Tile[]>, fn: (tile: ZonalTile) => void) => {
      const { w, h } = b;
      // Only member chunks can carry a label (the rest of the block is zero), and a polygon layer
      // only the members its boxes meet: just those count against the u32 visit budget, the same
      // budget as chunk by chunk.
      const visits = (layer?: number) => {
        let n = 0;
        for (const id of b.members) {
          if (layer !== undefined && !touching.get(chunkKey(id))?.has(layer)) continue;
          const p = place(b, id);
          n += p.w * p.h;
        }
        return n;
      };
      const planes: ZonalChannelPlane[] = channels.map((c, i) => {
        const at = assemble(tiles.get(c.source)!, b, planeBufs[i]!);
        return { plane: denseRasterPlane(at.buffer, w, h, at.offset) };
      });
      // Each distinct support list once per block; a single raster is bound as its values (non-zero
      // is supported, the same rule as the mask).
      const masks = new Map<string, RasterMask>();
      for (let c = 0; c < channels.length; c++) {
        const key = supportKeys[c];
        if (key === undefined) continue;
        let mask = masks.get(key);
        if (!mask) {
          const list = supports[c]!;
          const dst = supportBufs.get(key)!;
          if (list.length === 1) {
            const at = assemble(tiles.get(list[0]!)!, b, dst);
            mask = { buffer: at.buffer, byteOffset: at.offset, dtype: "f32" };
          } else {
            supportMask(
              list.map((s) => tiles.get(s)!),
              b,
              dst,
            );
            mask = { buffer: dst, dtype: "f32" };
          }
          masks.set(key, mask);
        }
        planes[c] = { ...planes[c]!, support: mask };
      }

      if (regionSrc) {
        const at = assemble(tiles.get(regionSrc)!, b, labelBuf);
        const labels: LabelPlane = { buffer: at.buffer, byteOffset: at.offset, width: w, height: h, dtype: "f32" };
        fn({ labels, channels: planes, visits: visits() });
        return;
      }
      // Pixel (i, j) of the block is level point (x0 + i + ½, y0 + j + ½): its centre in level 0 is
      // (x0·sx + tx + (i + ½)·sx, …), the frame's origin + (i + ½)·scale.
      const frame = { width: w, height: h, originX: b.x0 * sx + tx, originY: b.y0 * sy + ty, scaleX: sx, scaleY: sy };
      for (const [li, layer] of layers.entries()) {
        const n = visits(li);
        if (n === 0) continue;
        const rings = polygonRingBuffers(
          layer.map((i) => polygons[i]!),
          frame,
          layer.map((i) => i + 1),
        );
        if (rings.count === 0) continue;
        await rasterisePolygonsResident(rings, { buffer: labelBuf, width: w, height: h }, dev);
        fn({ labels: { buffer: labelBuf, width: w, height: h, dtype: "u32" }, channels: planes, visits: n });
      }
    };

    /**
     * Load block `b` and visit it. A device-resident tile joins a larger block only by a copy, which
     * needs COPY_SRC; a block holding one without it is visited chunk by chunk instead, binding each
     * tile where it is.
     */
    interface Loaded {
      readonly tiles: Map<TiledRaster, Tile[]>;
      /** The cache pins the block holds: release once it has been visited. */
      readonly pins: Pins;
    }
    const load = (b: Block): Promise<Loaded> => {
      // Every raster's members at once: the loaders (and any decode pool behind them) see the
      // whole block, not one raster at a time.
      const pins: Pins = [];
      const p = Promise.all(rasters.map((s) => Promise.all(b.members.map((id) => fetch(s, id, pins, signal))))).then(
        (got) => ({ tiles: new Map(rasters.map((s, i) => [s, got[i]!])), pins }),
        (e: unknown) => {
          // Every fetch pinned its key when called; one still in flight only inserts later.
          unpinAll(pins);
          throw e;
        },
      );
      // A look-ahead may reject (a cancelled run) before anything awaits it, or never be awaited
      // once the run has thrown: mark it handled now. Awaiting it still sees the rejection.
      p.catch(() => {});
      return p;
    };
    const visit = async (b: Block, tiles: Map<TiledRaster, Tile[]>, fn: (tile: ZonalTile) => void) => {
      const copyable = (t: Tile) => !!t.data || !t.buffer || (t.buffer.buffer.usage & GPUBufferUsage.COPY_SRC) !== 0;
      if (whole(b) || [...tiles.values()].every((ts) => ts.every(copyable))) {
        await visitTiles(b, tiles, fn);
        return;
      }
      for (let i = 0; i < b.members.length; i++) {
        const id = b.members[i]!;
        const [w, h] = chunkVoxelExtent(base, id);
        const one = new Map([...tiles].map(([s, ts]) => [s, [ts[i]!]]));
        await visitTiles({ x0: id.x * cw, y0: id.y * ch, w, h, members: [id] }, one, fn);
      }
    };

    // One block's tiles across every raster, at f32: what a look-ahead holds on the host.
    const aheadLimit = opts.prefetchBytes ?? PREFETCH_BYTES;
    if (!(aheadLimit >= 0)) throw new Error(`zonal: prefetchBytes ${aheadLimit} is not a byte count`);
    const ahead = rasters.length * blockBytes <= aheadLimit;
    const order = [...blocks.values()];

    const pass = async (name: "range" | "bin" | "collect", fn: (tile: ZonalTile) => void) => {
      let done = 0;
      let cur = order.length ? load(order[0]!) : undefined;
      let next: Promise<Loaded> | undefined;
      try {
        for (let i = 0; i < order.length; i++) {
          const b = order[i]!;
          // The next block is requested before this one's stragglers arrive, so the loaders are
          // never left idle at a block boundary, and its tiles come in while this block is
          // assembled and dispatched. Its cache pins keep this block's tiles from being evicted.
          next = ahead && i + 1 < order.length ? load(order[i + 1]!) : undefined;
          const got = await cur!;
          cur = undefined;
          try {
            signal?.throwIfAborted();
            await visit(b, got.tiles, fn);
          } finally {
            // The block's work is submitted: a tile evicted from here on is destroyed only after
            // the queue has used it.
            unpinAll(got.pins);
          }
          cur = next ?? (i + 1 < order.length ? load(order[i + 1]!) : undefined);
          next = undefined;
          done += b.members.length;
          opts.onTile?.(name, done, chunks.length);
        }
      } finally {
        // A throw abandons the loads in flight: release their pins once they land (a rejected
        // load has released its own).
        for (const p of [cur, next])
          p?.then(
            (l) => unpinAll(l.pins),
            () => {},
          );
      }
    };

    if (acc.needsRange) {
      await pass("range", (t) => acc.rangeTile(t));
      acc.finalizeEdges();
    }
    await pass("bin", (t) => acc.binTile(t));
    const histogram = await acc.read();
    signal?.throwIfAborted();
    const quantiles = opts.quantiles ?? [0.1, 0.25, 0.5, 0.75, 0.9];
    const names = channels.map((c, i) => c.name ?? `c${i}`);
    if (!opts.exact) return { histogram, table: zonalTable(histogram, { names, quantiles }), tiles: chunks.length };
    const plan = zonalExactPlan(histogram, quantiles);
    acc.beginCollect(plan);
    await pass("collect", (t) => acc.collectTile(t));
    const collected = await acc.readCollected();
    signal?.throwIfAborted();
    const exact = zonalExactQuantiles(histogram, plan, collected);
    return { histogram, table: zonalTable(histogram, { names, quantiles, exact }), exact, plan, tiles: chunks.length };
  } finally {
    acc.release();
    for (const l of leases) pool.release(l);
  }
}
