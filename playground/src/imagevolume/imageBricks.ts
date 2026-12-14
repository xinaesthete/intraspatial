// A multiscale OME-Zarr image streamed into a `BrickAtlas` for the volume compositor (ADR-0025,
// phase 3): the bricks a deck view needs, nearest first, at the detail the view can show.
//
// The store's chunks are larger than the atlas's bricks (Punch1: 512×512×32 against 64×64×32), so a
// chunk is decoded once per channel and cut into bricks; the last few decoded chunks are kept for
// the bricks next to the one asked for. Selection is the datasource's `select` over a copy of the
// image's multiscale whose chunks are the bricks, coarsened until its bricks fit the atlas's free
// slots. The coarsest level is always asked for, so there is always something to draw.

import type { Viewport } from "@deck.gl/core";
import { BrickAtlas, type BrickId } from "@intraspatial/deck";
import { Matrix4 } from "@math.gl/core";
import {
  type Camera,
  type ChunkId,
  chunkCounts,
  levelVoxelDims,
  chunkKey,
  hostSamples,
  type Multiscale,
  type Result,
  type Selection,
  select,
  type Tile,
  worldFromArrayOf,
} from "../../../src/datasource";
import { LoadScheduler } from "../datasource/loadScheduler";
import type { SpatialDataVolume } from "../datasource/spatialDataVolume";

const BRICK: [number, number, number] = [64, 64, 32];
/** 256 slots: 128 MiB for two channels of f16. */
const SLOTS: [number, number, number] = [8, 8, 4];
/** Decoded chunks kept, per channel. */
const KEEP_CHUNKS = 6;

export interface BrickStatus {
  /** Bricks the view asked for, and the finest level among them. */
  readonly shown: number;
  readonly finest: number | null;
  readonly loading: number;
  readonly queued: number;
  /** True when even the coarsest level overflows the atlas. */
  readonly over: boolean;
}

export class ImageBricks {
  readonly atlas: BrickAtlas;
  /** The image's multiscale with the bricks as its chunks. */
  readonly ms: Multiscale;
  readonly origin: [number, number, number];
  readonly voxel: [number, number, number];
  private readonly scheduler: LoadScheduler;
  private readonly floor: BrickId[] = [];
  private wanted = new Set<string>();
  private readonly chunks = new Map<string, Promise<Tile>>();
  /** Store chunks per brick, along each axis. */
  private readonly per: [number, number, number];
  private readonly budget: number;
  private shown = "";
  private requests: { key: string; id: BrickId; priority: number }[] = [];
  /** A brick of `requests` found the atlas full. */
  private turnedAway = false;
  private picked: Omit<BrickStatus, "loading" | "queued"> = { shown: 0, finest: null, over: false };

  constructor(
    device: GPUDevice,
    /** One per channel; all of one image. */
    private readonly channels: readonly SpatialDataVolume[],
    /** Called when a brick has been put in the atlas (the view should redraw). */
    private readonly onArrive: () => void,
  ) {
    const first = channels[0];
    if (!first) throw new Error("ImageBricks: no channels");
    const store = first.ms;
    this.per = store.chunkShape.map((c, i) => c / BRICK[i]!) as [number, number, number];
    if (this.per.some((n) => !Number.isInteger(n) || n < 1))
      throw new Error(`ImageBricks: the store's chunks ${store.chunkShape.join("×")} are not whole numbers of ${BRICK.join("×")} bricks`);
    // The atlas places level L at 2^L of level 0's voxels: a pyramid that does not halve (rounding
    // either way) would be drawn in the wrong place.
    for (let level = 1; level < store.levelCount; level++) {
      const dims = levelVoxelDims(store, level);
      const halves = dims.every(
        (d, i) => d === Math.ceil(store.voxelDims0[i]! / 2 ** level) || d === Math.max(1, Math.floor(store.voxelDims0[i]! / 2 ** level)),
      );
      if (!halves)
        throw new Error(
          `ImageBricks: level ${level} is ${dims.join("×")}, not level 0 (${store.voxelDims0.join("×")}) halved ${level} times`,
        );
    }
    this.ms = { ...store, chunkShape: BRICK, dtype: "f32", element: { kind: "scalar" } };
    this.atlas = new BrickAtlas(device, {
      dims: store.voxelDims0,
      levels: store.levelCount,
      brick: BRICK,
      channels: Math.min(4, channels.length),
      slots: SLOTS,
    });
    const { origin, axes } = worldFromArrayOf(store);
    this.origin = [...origin];
    this.voxel = [axes[0][0], axes[1][1], axes[2][2]];
    const coarsest = store.levelCount - 1;
    const [nx, ny, nz] = chunkCounts(this.ms, coarsest);
    for (let z = 0; z < nz; z++) for (let y = 0; y < ny; y++) for (let x = 0; x < nx; x++) this.floor.push({ level: coarsest, x, y, z });
    // Every brick takes a whole slot, edge bricks too: the budget is slots, less the floor's.
    this.budget = SLOTS[0] * SLOTS[1] * SLOTS[2] - this.floor.length;
    this.scheduler = new LoadScheduler(
      6,
      (id) => this.load(id),
      (key) => this.atlas.has(keyToId(key)),
    );
  }

  /** Asks for the bricks `viewport` needs at detail `q` (1: about a voxel per pixel). True when the
   *  set shown changed; only then is the atlas told, as that rebuilds its page table. */
  update(viewport: Viewport, q: number): boolean {
    const picked = selectInSlots(this.ms, cameraOf(viewport), this.budget, q);
    const ids = picked.ok ? picked.value.chunks.map((c) => c.id) : this.floor;
    const shown = ids.map(chunkKey).join(",");
    if (shown === this.shown) return false;
    this.shown = shown;
    this.atlas.show(ids);
    const priority = new Map(picked.ok ? picked.value.chunks.map((c) => [chunkKey(c.id), c.nearestDepth]) : []);
    const requests = [...ids, ...this.floor].map((id) => ({ key: chunkKey(id), id, priority: priority.get(chunkKey(id)) ?? -1 }));
    this.wanted = new Set(requests.map((r) => r.key));
    this.requests = requests;
    this.turnedAway = false;
    this.scheduler.reconcile(requests);
    this.picked = { shown: ids.length, finest: ids.length ? Math.min(...ids.map((id) => id.level)) : null, over: !picked.ok };
    return true;
  }

  /** What the view asked for, and how many bricks are on their way. Reads only. */
  status(): BrickStatus {
    return { ...this.picked, loading: this.scheduler.loadingCount, queued: this.scheduler.pendingCount };
  }

  destroy(): void {
    this.wanted = new Set();
    this.scheduler.reconcile([]);
    this.atlas.destroy();
  }

  private async load(id: ChunkId): Promise<void> {
    const at: ChunkId = {
      level: id.level,
      x: Math.floor(id.x / this.per[0]),
      y: Math.floor(id.y / this.per[1]),
      z: Math.floor(id.z / this.per[2]),
    };
    const tiles = await Promise.all(this.channels.map((_, c) => this.chunk(c, at)));
    if (!this.wanted.has(chunkKey(id))) return;
    const [tx, ty, tz] = tiles[0]!.dims;
    const ox = (id.x % this.per[0]) * BRICK[0];
    const oy = (id.y % this.per[1]) * BRICK[1];
    const oz = (id.z % this.per[2]) * BRICK[2];
    const ex = Math.min(BRICK[0], tx - ox);
    const ey = Math.min(BRICK[1], ty - oy);
    const ez = Math.min(BRICK[2], tz - oz);
    if (ex < 1 || ey < 1 || ez < 1) return;
    const n = this.atlas.layout.channels;
    const samples = tiles.slice(0, n).map(hostSamples);
    const data = new Float32Array(ex * ey * ez * n);
    for (let z = 0; z < ez; z++)
      for (let y = 0; y < ey; y++) {
        const from = ((oz + z) * ty + oy + y) * tx + ox;
        const to = (z * ey + y) * ex;
        for (let x = 0; x < ex; x++) for (let c = 0; c < n; c++) data[(to + x) * n + c] = samples[c]![from + x]!;
      }
    if (!this.atlas.put(id, data, [ex, ey, ez])) {
      // Every slot holds a brick drawn now (an ancestor standing in for missing bricks, say).
      this.turnedAway = true;
      return;
    }
    this.onArrive();
    // A brick arriving may free its stand-in's slot: ask again for those turned away.
    if (this.turnedAway) {
      this.turnedAway = false;
      this.scheduler.reconcile(this.requests);
    }
  }

  /** A decoded store chunk of one channel, kept while among the last few asked for. */
  private chunk(channel: number, id: ChunkId): Promise<Tile> {
    const k = `${channel}/${chunkKey(id)}`;
    let tile = this.chunks.get(k);
    if (tile) this.chunks.delete(k);
    else {
      tile = this.channels[channel]!.loader.getChunk(id);
      tile.catch(() => this.chunks.delete(k));
    }
    this.chunks.set(k, tile);
    while (this.chunks.size > KEEP_CHUNKS * this.channels.length) this.chunks.delete(this.chunks.keys().next().value!);
    return tile;
  }
}

function keyToId(key: string): BrickId {
  const [level = 0, x = 0, y = 0, z = 0] = key.split(":").map(Number);
  return { level, x, y, z };
}

/** The datasource's camera for a deck viewport, from its view-projection matrix alone. */
function cameraOf(viewport: Viewport): Camera {
  const inverse = new Matrix4(viewport.viewProjectionMatrix).invert();
  const at = (x: number, y: number, z: number): [number, number, number] => {
    const p = inverse.transform([x, y, z]);
    return [p[0]!, p[1]!, p[2]!];
  };
  // The eye is where clip w is 0: the inverse of (0, 0, 1, 0), as a point.
  const e = inverse;
  const eye: [number, number, number] = [e[8]! / e[11]!, e[9]! / e[11]!, e[10]! / e[11]!];
  const near = at(0, 0, -1);
  const far = at(0, 0, 1);
  const top = at(0, 1, -1);
  const sub = (a: readonly number[], b: readonly number[]): [number, number, number] => [a[0]! - b[0]!, a[1]! - b[1]!, a[2]! - b[2]!];
  const length = (v: readonly number[]) => Math.hypot(v[0]!, v[1]!, v[2]!);
  const nearDistance = length(sub(near, eye));
  return {
    eye,
    forward: sub(far, eye),
    up: sub(top, near),
    fovY: 2 * Math.atan(length(sub(top, near)) / nearDistance),
    aspect: viewport.width / Math.max(1, viewport.height),
    near: nearDistance,
    far: length(sub(far, eye)),
    viewportHeightPx: viewport.height,
  };
}

/** The finest selection whose bricks finer than the coarsest level (which has slots of its own)
 *  fit `slots`, coarsening everything a level at a time (as `selectWithinBudget` does for bytes);
 *  an error when even the coarsest does not. */
function selectInSlots(ms: Multiscale, cam: Camera, slots: number, q: number): Result<Selection> {
  const coarsest = ms.levelCount - 1;
  for (let minLevel = 0; minLevel < ms.levelCount; minLevel++) {
    const picked = select(ms, cam, { q, minLevel });
    if (picked.chunks.filter((c) => c.id.level < coarsest).length <= slots) return { ok: true, value: picked };
  }
  return { ok: false, error: "out of memory" };
}
