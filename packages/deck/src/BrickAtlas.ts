// The bricks of a multiscale image held on the device, for the volume compositor (ADR-0025,
// phase 3). Ported from the three.js renderer (`playground/src/datasource/volumeRenderer.ts`).
//
// A brick is a block of `brick` voxels of one level, all channels. Level L's voxel is 2^L of
// level 0's along every axis, so brick (L, x, y, z) covers level-0 bricks x·2^L to (x + 1)·2^L - 1
// on x (and so on). Bricks live in the slots of one 3D texture, the atlas. The page table has one
// texel per level-0 brick: the slot of the brick drawn there; and in the last byte its level + 1
// (0: nothing) in the low four bits, and in the high four the level of the brick the view asked for
// there. Every cell of that brick's region holds the same entry, so the march can check and jump the
// region whole (an ancestor standing in may also cover cells that show finer bricks).
//
// `show` says which bricks the view wants. Each is drawn as itself if held, else as its nearest
// held ancestor: blur that sharpens as bricks arrive, never a hole once the coarsest level is in.
// The coarsest level is never evicted; other bricks are, least recently shown first, when a `put`
// finds no free slot.
//
// Each slot also records the highest value of each channel in its brick, which lets the march skip
// bricks that are dark under the transfer function.

/** A brick: its level and its position in that level's grid of bricks. */
export interface BrickId {
  readonly level: number;
  readonly x: number;
  readonly y: number;
  readonly z: number;
}

export interface BrickAtlasLayout {
  /** Level 0's voxels along x, y, z. */
  readonly dims: readonly [number, number, number];
  readonly levels: number;
  /** Voxels along each edge of a brick, the same at every level. */
  readonly brick: readonly [number, number, number];
  /** 1 to 4. */
  readonly channels: number;
  /** Slots along x, y and z of the atlas; at most 255 each. */
  readonly slots: readonly [number, number, number];
}

/** What the march binds. */
export interface AtlasTextures {
  readonly atlas: GPUTexture;
  readonly page: GPUTexture;
  /** Per slot, the highest value of each channel in its brick. */
  readonly ranges: GPUTexture;
}

interface Held {
  readonly slot: number;
  shown: number;
}

const key = (id: BrickId): string => `${id.level}:${id.x}:${id.y}:${id.z}`;

export class BrickAtlas {
  readonly layout: BrickAtlasLayout;
  /** Level-0 bricks along x, y, z: the page table's size. */
  readonly pageDims: readonly [number, number, number];
  private readonly textures: AtlasTextures;
  private readonly format: GPUTextureFormat;
  /** Channels per texel of the atlas (3 is held as 4). */
  private readonly texelChannels: number;
  private readonly held = new Map<string, Held>();
  private readonly free: number[] = [];
  private readonly pageData: Uint8Array<ArrayBuffer>;
  private shown: readonly BrickId[] = [];
  private clock = 0;
  private dirty = true;
  private finest: number | null = null;

  constructor(
    private readonly device: GPUDevice,
    layout: BrickAtlasLayout,
  ) {
    const channels = Math.min(4, Math.max(1, Math.floor(layout.channels)));
    this.layout = { ...layout, channels };
    const [bx, by, bz] = layout.brick;
    const [sx, sy, sz] = layout.slots;
    if (Math.max(sx, sy, sz) > 255) throw new Error("BrickAtlas: at most 255 slots along an axis");
    if (layout.levels > 15) throw new Error("BrickAtlas: at most 15 levels");
    const most = device.limits.maxTextureDimension3D;
    if (sx * bx > most || sy * by > most || sz * bz > most)
      throw new Error(`BrickAtlas: slots × brick is over the device's ${most} texels along an axis`);
    this.pageDims = [Math.ceil(layout.dims[0] / bx), Math.ceil(layout.dims[1] / by), Math.ceil(layout.dims[2] / bz)];
    this.texelChannels = channels === 3 ? 4 : channels;
    this.format = channels === 1 ? "r16float" : channels === 2 ? "rg16float" : "rgba16float";
    const texture = (label: string, size: readonly number[], format: GPUTextureFormat) =>
      device.createTexture({
        label: `intraspatial:brick-atlas:${label}`,
        size: size as [number, number, number],
        dimension: "3d",
        format,
        usage: GPUTextureUsage.TEXTURE_BINDING | GPUTextureUsage.COPY_DST,
      });
    this.textures = {
      atlas: texture("atlas", [sx * bx, sy * by, sz * bz], this.format),
      page: texture("page", this.pageDims, "rgba8uint"),
      ranges: texture("ranges", [sx, sy, sz], "rgba32float"),
    };
    this.pageData = new Uint8Array(this.pageDims[0] * this.pageDims[1] * this.pageDims[2] * 4);
    for (let i = sx * sy * sz - 1; i >= 0; i--) this.free.push(i);
  }

  has(id: BrickId): boolean {
    return this.held.has(key(id));
  }

  /** Bytes on the device. */
  get byteLength(): number {
    const { atlas, page, ranges } = this.textures;
    const bytes = (t: GPUTexture, per: number) => t.width * t.height * t.depthOrArrayLayers * per;
    return bytes(atlas, this.texelChannels * 2) + bytes(page, 4) + bytes(ranges, 16);
  }

  /** Holds a brick. `data` is its voxels, all channels of a voxel together, x fastest; `extent` is
   *  how many voxels it has along each axis (fewer than `brick` at the far edges of a level). The
   *  rest of the slot repeats the edge, so filtering at the edge is clamped. False when every slot
   *  holds a brick that is shown or of the coarsest level. */
  put(id: BrickId, data: Float32Array, extent: readonly [number, number, number]): boolean {
    const k = key(id);
    const { channels, brick, slots } = this.layout;
    const [ex, ey, ez] = extent.map((v, i) => Math.min(brick[i]!, Math.max(1, Math.floor(v)))) as [number, number, number];
    if (data.length < ex * ey * ez * channels) throw new Error("BrickAtlas.put: data is shorter than its extent");
    const slot = this.held.get(k)?.slot ?? this.claim();
    if (slot === null) return false;
    const [bx, by, bz] = brick;
    const tc = this.texelChannels;
    const texels = new Uint16Array(bx * by * bz * tc);
    const high = new Float32Array(4).fill(-3.4e38);
    for (let z = 0; z < bz; z++) {
      const sz = Math.min(z, ez - 1);
      for (let y = 0; y < by; y++) {
        const sy = Math.min(y, ey - 1);
        for (let x = 0; x < bx; x++) {
          const from = ((sz * ey + sy) * ex + Math.min(x, ex - 1)) * channels;
          const to = ((z * by + y) * bx + x) * tc;
          for (let c = 0; c < channels; c++) {
            const v = data[from + c]!;
            texels[to + c] = toHalf(v);
            if (v > high[c]!) high[c] = v;
          }
        }
      }
    }
    const [sx, sy] = slots;
    const at: [number, number, number] = [slot % sx, Math.floor(slot / sx) % sy, Math.floor(slot / (sx * sy))];
    const { atlas, ranges } = this.textures;
    this.device.queue.writeTexture(
      { texture: atlas, origin: [at[0] * bx, at[1] * by, at[2] * bz] },
      texels.buffer,
      { bytesPerRow: bx * tc * 2, rowsPerImage: by },
      [bx, by, bz],
    );
    // The highest value the atlas holds, as f16 (rounding is monotonic, so the f16 of the highest):
    // filtering between f16 values cannot go above it.
    for (let c = 0; c < 4; c++) high[c] = c < channels ? Math.max(high[c]!, fromHalf(toHalf(high[c]!))) : -3.4e38;
    this.device.queue.writeTexture({ texture: ranges, origin: at }, high.buffer, { bytesPerRow: 16 }, [1, 1, 1]);
    this.held.set(k, { slot, shown: ++this.clock });
    this.dirty = true;
    return true;
  }

  /** The bricks the view wants drawn, each as itself if held, else as its nearest held ancestor. */
  show(ids: readonly BrickId[]): void {
    this.shown = ids;
    this.dirty = true;
  }

  /** The textures for a draw, with the page table brought up to date. */
  texturesForDraw(): AtlasTextures {
    if (this.dirty) this.rebuild();
    return this.textures;
  }

  /** The finest level the page table draws (as of the last `texturesForDraw`); null when none. */
  get finestDrawn(): number | null {
    return this.finest;
  }

  destroy(): void {
    this.textures.atlas.destroy();
    this.textures.page.destroy();
    this.textures.ranges.destroy();
  }

  private claim(): number | null {
    const free = this.free.pop();
    if (free !== undefined) return free;
    let oldest: string | null = null;
    let when = Infinity;
    const coarsest = this.layout.levels - 1;
    // What the view asks for now (not as of the last draw): each brick shown, or what stands in for it.
    const inUse = new Set(this.shown.flatMap((id) => this.drawnFor(id)?.k ?? []));
    for (const [k, h] of this.held) {
      if (inUse.has(k) || k.startsWith(`${coarsest}:`)) continue;
      if (h.shown < when) {
        when = h.shown;
        oldest = k;
      }
    }
    // Every slot in use: a stand-in (an ancestor drawn for a brick not yet held, not asked for
    // itself) may go where a coarser held brick can stand in instead, so finer bricks can arrive.
    if (oldest === null) {
      const asked = new Set(this.shown.map(key));
      for (const k of inUse) {
        const h = this.held.get(k)!;
        if (asked.has(k) || k.startsWith(`${coarsest}:`) || h.shown >= when) continue;
        const [level = 0, x = 0, y = 0, z = 0] = k.split(":").map(Number);
        if (!this.drawnFor({ level: level + 1, x: x >> 1, y: y >> 1, z: z >> 1 })) continue;
        when = h.shown;
        oldest = k;
      }
    }
    if (oldest === null) return null;
    const slot = this.held.get(oldest)!.slot;
    this.held.delete(oldest);
    this.dirty = true;
    return slot;
  }

  /** The brick drawn for `id`: itself if held, else its nearest held ancestor. */
  private drawnFor(id: BrickId): { h: Held; k: string; level: number } | null {
    let { level, x, y, z } = id;
    for (; level < this.layout.levels; level++, x >>= 1, y >>= 1, z >>= 1) {
      const k = key({ level, x, y, z });
      const h = this.held.get(k);
      if (h) return { h, k, level };
    }
    return null;
  }

  /** The page table from scratch: every shown brick's cells point at it or its nearest held ancestor.
   *  Coarse requests are written first, so a finer one inside them wins its cells; then no region is
   *  one entry throughout, and every cell's region is marked as its own level-0 cell. */
  private rebuild(): void {
    const page = this.pageData;
    page.fill(0);
    const [pw, ph, pd] = this.pageDims;
    const [sx, sy] = this.layout.slots;
    const written = new Uint8Array(pw * ph * pd);
    let overlap = false;
    this.finest = null;
    for (const id of [...this.shown].sort((a, b) => b.level - a.level)) {
      const drawn = this.drawnFor(id);
      if (!drawn) continue;
      const { h, level } = drawn;
      h.shown = ++this.clock;
      this.finest = Math.min(this.finest ?? level, level);
      const slot = [h.slot % sx, Math.floor(h.slot / sx) % sy, Math.floor(h.slot / (sx * sy))];
      // The cells of the brick shown (not of the ancestor standing in for it).
      const span = 2 ** id.level;
      const [x0, y0, z0] = [id.x * span, id.y * span, id.z * span];
      for (let cz = z0; cz < Math.min(z0 + span, pd); cz++) {
        for (let cy = y0; cy < Math.min(y0 + span, ph); cy++) {
          for (let cx = x0; cx < Math.min(x0 + span, pw); cx++) {
            const cell = (cz * ph + cy) * pw + cx;
            if (written[cell]) overlap = true;
            written[cell] = 1;
            const o = cell * 4;
            page[o] = slot[0]!;
            page[o + 1] = slot[1]!;
            page[o + 2] = slot[2]!;
            page[o + 3] = (id.level << 4) | (level + 1);
          }
        }
      }
    }
    if (overlap) for (let o = 3; o < page.length; o += 4) page[o]! &= 0x0f;
    this.device.queue.writeTexture({ texture: this.textures.page }, page, { bytesPerRow: pw * 4, rowsPerImage: ph }, [pw, ph, pd]);
    this.dirty = false;
  }
}

const f32 = new Float32Array(1);
const u32 = new Uint32Array(f32.buffer);

/** An f16's value, from its bits. */
function fromHalf(h: number): number {
  const sign = h & 0x8000 ? -1 : 1;
  const e = (h >> 10) & 0x1f;
  const m = h & 0x3ff;
  if (e === 0) return sign * m * 2 ** -24;
  if (e === 0x1f) return m ? Number.NaN : sign * Infinity;
  return sign * (1 + m / 1024) * 2 ** (e - 15);
}

/** The f16 nearest an f32, as its bits. */
function toHalf(v: number): number {
  f32[0] = v;
  const x = u32[0]!;
  const sign = (x >>> 16) & 0x8000;
  const e = ((x >>> 23) & 0xff) - 127 + 15;
  const m = x & 0x7fffff;
  if (e === 128 + 15) return sign | 0x7c00 | (m ? 0x200 : 0);
  if (e >= 0x1f) return sign | 0x7c00;
  if (e <= 0) return e < -10 ? sign : sign | ((((m | 0x800000) >> (1 - e)) + 0x1000) >> 13);
  // Adding, not or-ing, lets rounding carry into the exponent.
  return sign | ((e << 10) + ((m + 0x1000) >> 13));
}
