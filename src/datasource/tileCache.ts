// Tileset, chunk-identity cache, and Resolve (ADR-0008 §6–7). Framework-free: the
// TileCache is generic over its payload so the render backend can cache GPU textures
// while a cluster/analysis path caches decoded Tiles — same LRU, keyed by chunk
// identity (not the graph memo), bounded by the Resource ceiling.

import type { MemoryReporting } from "../gpu/graph/memory";
import type { ChunkId, Loader, Selection, Tile } from "./types";
import { tileBytes } from "./types";

/** Stable identity of a chunk — the TileCache key. */
export const chunkKey = (id: ChunkId): string => `${id.level}:${id.x}:${id.y}:${id.z}`;

/** The keyed collection Resolve produces — the currency between Resolve and consumers. */
export type Tileset<T = Tile> = ReadonlyMap<string, T>;

interface Entry<V> {
  v: V;
  bytes: number;
}

/**
 * LRU cache keyed by chunk identity, bounded by a byte ceiling. Insertion order in the
 * backing Map is the recency order; `get`/`set` move the entry to most-recent, and
 * `set` evicts the least-recent while over the ceiling. `dispose` frees an evicted
 * payload (e.g. a GPU texture). Deterministic — pure memoisation, no effect on values.
 *
 * A pinned key is never evicted by the ceiling (`keep` and `clear` still drop it): a reader
 * pins the chunks it holds until it is done with them, so a later `set` cannot dispose a
 * payload still in use. Pins count, and a key may be pinned before it is set. While pins hold
 * it, the cache may stay over its ceiling; the last `unpin` trims it back.
 */
export class TileCache<V> implements MemoryReporting {
  private map = new Map<string, Entry<V>>();
  private total = 0;
  private readonly maxBytes: number;
  private readonly onEvict?: (v: V) => void;
  private readonly pins = new Map<string, number>();

  constructor(opts: { maxBytes: number; dispose?: (v: V) => void }) {
    this.maxBytes = opts.maxBytes;
    this.onEvict = opts.dispose;
  }

  /** Resident bytes held (MemoryReporting) — the actual working set, since callers `set` each
   *  entry's real payload size (the render backend's fp16 texture bytes, a decode's Tile bytes). */
  get byteLength(): number {
    return this.total;
  }
  get bytes(): number {
    return this.total;
  }
  get size(): number {
    return this.map.size;
  }
  has(key: string): boolean {
    return this.map.has(key);
  }

  /** Fetch, marking the entry most-recently-used. */
  get(key: string): V | undefined {
    const e = this.map.get(key);
    if (!e) return undefined;
    this.map.delete(key);
    this.map.set(key, e);
    return e.v;
  }

  /** Insert/replace, then evict least-recent entries until within the ceiling. */
  set(key: string, v: V, bytes: number): void {
    const prev = this.map.get(key);
    if (prev) {
      this.total -= prev.bytes;
      this.map.delete(key);
    }
    this.map.set(key, { v, bytes });
    this.total += bytes;
    this.trim(key);
  }

  /** Protect `key` from eviction by the ceiling until a matching `unpin`. */
  pin(key: string): void {
    this.pins.set(key, (this.pins.get(key) ?? 0) + 1);
  }

  /** Release one `pin` of `key`; the last one lets the cache trim back to its ceiling. */
  unpin(key: string): void {
    const n = this.pins.get(key);
    if (n === undefined) return;
    if (n > 1) {
      this.pins.set(key, n - 1);
      return;
    }
    this.pins.delete(key);
    this.trim();
  }

  /** Evict least-recent unpinned entries while over the ceiling, never `newest` (a lone
   *  entry over the ceiling stays, as an entry bigger than the cache must still be served). */
  private trim(newest?: string): void {
    if (this.total <= this.maxBytes) return;
    for (const [k, e] of this.map) {
      if (this.total <= this.maxBytes) break;
      if (k === newest || this.pins.has(k)) continue;
      this.map.delete(k);
      this.total -= e.bytes;
      this.onEvict?.(e.v);
    }
  }

  /** Evict everything not in `keys` (e.g. chunks no longer in view). */
  keep(keys: ReadonlySet<string>): void {
    for (const k of [...this.map.keys()]) {
      if (keys.has(k)) continue;
      const e = this.map.get(k);
      this.map.delete(k);
      if (e) {
        this.total -= e.bytes;
        this.onEvict?.(e.v);
      }
    }
  }

  clear(): void {
    for (const e of this.map.values()) this.onEvict?.(e.v);
    this.map.clear();
    this.total = 0;
  }
}

/**
 * Resolve a Selection to a Tileset by pulling the Loader, memoised through an optional
 * decoded-Tile cache. The one effectful step (ADR-0008 §2): its only effect is
 * `loader.getChunk`. Cache hits never re-fetch.
 */
export function resolve(selection: Selection, loader: Loader, cache?: TileCache<Tile>): Promise<Tileset> {
  return resolveWith(selection, loader, tileBytes, cache);
}

/** `resolve` for any payload type; `bytesOf` sizes an entry for the cache ceiling. */
export async function resolveWith<T>(
  selection: Selection,
  loader: Loader<T>,
  bytesOf: (t: T) => number,
  cache?: TileCache<T>,
): Promise<Tileset<T>> {
  const out = new Map<string, T>();
  const pending = new Set<string>();
  await Promise.all(
    selection.chunks.map(async (sc) => {
      const key = chunkKey(sc.id);
      if (out.has(key) || pending.has(key)) return; // dedupe within one selection
      const cached = cache?.get(key);
      if (cached) {
        out.set(key, cached);
        return;
      }
      pending.add(key);
      const tile = await loader.getChunk(sc.id);
      cache?.set(key, tile, bytesOf(tile));
      out.set(key, tile);
    }),
  );
  return out;
}
