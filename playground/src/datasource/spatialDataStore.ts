// The SpatialData store, opened once at the high level and threaded by reference.
//
// One home for `readZarr`, so the whole datasource layer — cell tables, expression columns, and the
// image context / scene loaders — shares a single parse per store instead of each re-opening it.
// This module depends on NOTHING but `@spatialdata/core`, deliberately: importing it (e.g. from the
// image loader) must not drag cell-table ingestion into an image-only bundle.

import type { SpatialData } from "@spatialdata/core";
// The URL of core's parquet worker, as Vite builds it. Importing it is what puts the worker (and the
// parquet-wasm it loads on its own side) into the build.
import parquetWorkerUrl from "@spatialdata/core/parquet-worker?worker&url";
import { storeReference } from "./localStores";

const storeCache = new Map<string, Promise<SpatialData>>();
/** The stores that have finished opening, for readers that must not wait (`openedSpatialData`). */
const opened = new Map<string, SpatialData>();
/** Bumped whenever an open settles, so a UI that reads `opened` (useSyncExternalStore) re-renders. */
let settled = 0;
const listeners = new Set<() => void>();
const notify = () => {
  settled++;
  for (const fn of listeners) fn();
};

/**
 * Open a store ONCE, at the high level, and hand back the `SpatialData` to pass around.
 *
 * `@spatialdata/core`'s `readZarr`, not `zarrextra`'s `openExtraConsolidated` scattered across every
 * function. `url` may also be a `local:` key from `localStores` (a folder or zip picked from disk).
 * Cached per URL, so every reader — `listCellTables`, `readCellTable`, `listVars`,
 * `readVarColumns`, and the image loader — shares one parse and one consolidated store.
 */
export function openSpatialData(url: string): Promise<SpatialData> {
  let cached = storeCache.get(url);
  if (!cached) {
    cached = (async () => {
      const sd = await import("@spatialdata/core");
      // Parquet decodes — points tiles, shapes, feature scans — run in core's worker, not on the
      // main thread. Core does not start it itself (`ensureParquetWorker` only starts it when the
      // default is on, and it is off), and a bundled app must supply its URL. Guarded because
      // `enableParquetWorker` restarts a running worker, failing whatever it has in flight.
      if (!sd.isParquetWorkerEnabled()) sd.enableParquetWorker({ workerUrl: parquetWorkerUrl });
      return sd.readZarr(storeReference(url));
    })();
    storeCache.set(url, cached);
    // A failed open is not worth remembering: clicking Open again should try again.
    const attempt = cached;
    attempt.then(
      (sdata) => {
        if (storeCache.get(url) === attempt) opened.set(url, sdata);
        notify();
      },
      () => {
        if (storeCache.get(url) === attempt) storeCache.delete(url);
        notify();
      },
    );
  }
  return cached;
}

/** The store at `url` if it has already opened, else `undefined`. Never starts an open: for a UI
 *  that describes what is there (a node's choices) without waiting on the network. */
export function openedSpatialData(url: string): SpatialData | undefined {
  return opened.get(url);
}

/** For `useSyncExternalStore`: re-render when any open settles (a store opens, or a retry does). */
export function subscribeOpens(fn: () => void): () => void {
  listeners.add(fn);
  return () => listeners.delete(fn);
}
export function opensSettled(): number {
  return settled;
}

/**
 * The consolidated zarr tree behind a `SpatialData`.
 *
 * UPSTREAM(sd.js): we reach into `rootStore.tree` because the typed element API does not yet cover
 * the reads the datasource layer needs — decoded var-name strings, obs-column dtypes/cardinality,
 * layer enumeration, and arbitrary sparse-column selection (each marked at its call site). `readZarr`
 * is the high-level entry and `SpatialData` is what we thread; this is the *one* documented drop to
 * the raw tree. As those accessors land upstream, each marked block swaps to the accessor and the
 * surface area of this bridge shrinks. `ConsolidatedStore.tree` is the same `ZarrTree` the low-level
 * `cellTable`/`varMatrix` helpers already consume, so nothing downstream changes.
 */
export function storeTree(sdata: SpatialData): { tables?: Record<string, unknown> } {
  return sdata.rootStore.tree as unknown as { tables?: Record<string, unknown> };
}
