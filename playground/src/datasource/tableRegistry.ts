// The seam between an async store and a synchronous graph.
//
// `SourceSpec.make(g, params)` is synchronous — it returns `GpuField`s, not promises — and every
// other source here builds its data from params on the spot. A SpatialData store cannot: opening
// it is zarr over HTTP, discovering its tables is more requests, and reading a column is more
// again. Making `make` async would push a promise through `buildGraph`, the executor's pull, and
// every caller of `getSpec`, for the benefit of exactly one source.
//
// So the load happens OUTSIDE the graph and lands here. The composer's store panel drives
// `loadStore` / `loadTable`; the source node then reads whatever is resident with a plain
// synchronous lookup. A node whose table has not loaded yet produces EMPTY fields (n = 0) rather
// than throwing — the graph stays buildable and the preview is empty, which is the honest state
// and is recoverable by pressing Load. `version` bumps on every change so React re-renders the
// param dropdowns and the graph re-pulls.
//
// This is deliberately not a general async-source mechanism. If a second async source ever wants
// one, the thing to build is a real one (a source that can declare a pending state and a promise
// the executor awaits), not a second copy of this.
import type { SpatialData } from "@spatialdata/core";
import { type CellTable, listCellTables, NO_TYPE_COLUMN, openSpatialData, readCellTable, readObsColumn, type TableInfo } from "./cellTable";

/** One column, resident in row order. */
export interface ResidentColumn {
  readonly name: string;
  readonly values: Float32Array;
  /** Category names for a categorical column, so the UI can name the codes. */
  readonly categories?: string[];
}

/** A table that has finished loading: centroids in row order, plus every column read so far. */
export interface ResidentTable {
  readonly url: string;
  readonly table: string;
  readonly n: number;
  readonly xs: Float32Array;
  readonly ys: Float32Array;
  readonly columns: Map<string, ResidentColumn>;
  /** Column names offered by the store, whether or not they are resident yet. */
  readonly available: { readonly categorical: string[]; readonly numeric: string[] };
  readonly meta: CellTable;
}

export interface RegistryState {
  url: string;
  /** Tables discovered in the store, once opened. */
  tables: TableInfo[];
  /** The table currently resident, if any. */
  resident?: ResidentTable;
  status: "idle" | "loading" | "ready" | "error";
  message?: string;
}

let state: RegistryState = { url: "", tables: [], status: "idle" };
let version = 0;
const listeners = new Set<() => void>();

/** Bumped on every state change. The source's `make` closes over nothing, so this is what tells
 *  the app a rebuild would now produce different data. */
export function registryVersion(): number {
  return version;
}

export function getRegistry(): RegistryState {
  return state;
}

export function subscribeRegistry(fn: () => void): () => void {
  listeners.add(fn);
  return () => listeners.delete(fn);
}

function set(next: Partial<RegistryState>): void {
  state = { ...state, ...next };
  version++;
  for (const fn of listeners) fn();
}

// Each load takes a ticket and drops its results if a later load has started since: a slow read of
// store A must not install A's table after the user has moved on to store B.
let generation = 0;

let sdataCache: { url: string; sdata: SpatialData } | undefined;

async function openCached(url: string): Promise<SpatialData> {
  if (sdataCache?.url === url) return sdataCache.sdata;
  const sdata = await openSpatialData(url);
  sdataCache = { url, sdata };
  return sdata;
}

/** Open a store and list its tables. Does not read any cell data. */
export async function loadStore(url: string): Promise<void> {
  const mine = ++generation;
  set({ url, status: "loading", message: `opening ${url}`, tables: [], resident: undefined });
  try {
    const tables = await listCellTables(await openCached(url));
    if (mine !== generation) return;
    const usable = tables.filter((t) => t.hasCentroids);
    if (usable.length === 0) {
      set({ status: "error", message: `no table in this store has obsm/spatial centroids (${tables.length} tables seen)` });
      return;
    }
    set({ tables: usable, status: "ready", message: `${usable.length} table(s) with centroids` });
    // Nothing to choose between: read it now rather than leave a one-item dropdown to click.
    if (usable.length === 1) await loadTable(url, usable[0]!.name);
  } catch (err) {
    if (mine === generation) set({ status: "error", message: (err as Error).message });
  }
}

/**
 * Read one table's centroids and every column the filter graph might want.
 *
 * Columns are read EAGERLY — all categoricals and all numerics — rather than on demand when a
 * dropdown changes. Reading is per-column zarr I/O, and doing it lazily would mean a dropdown
 * change starts a fetch, which is precisely the async-inside-a-sync-`make` problem this module
 * exists to avoid. The cost is cells × columns, NOT just columns: every chunk of every `obs` column is
 * fetched and held as f32 (about 4 MB per column per million cells). Fine for a prototype at the sizes
 * tried; an async element op, which can await, would read only the two columns a node names.
 */
export async function loadTable(url: string, table: string): Promise<void> {
  const mine = ++generation;
  set({ url, status: "loading", message: `reading ${table}` });
  try {
    const sdata = await openCached(url);
    const info = state.tables.find((t) => t.name === table);
    // NO_TYPE_COLUMN: this reads the ROW ORDER, not the per-type split, so the grouping column is
    // irrelevant here — the columns come back separately and stay aligned to the same rows.
    const meta = await readCellTable(sdata, { table, typeColumn: NO_TYPE_COLUMN });
    if (mine !== generation) return;
    const order = meta.rowOrder;
    if (!order) {
      set({ status: "error", message: `table '${table}' produced no row order` });
      return;
    }
    const xs = Float32Array.from(order.xs);
    const ys = Float32Array.from(order.ys);

    const categorical: string[] = [];
    const numeric: string[] = [];
    const columns = new Map<string, ResidentColumn>();
    for (const c of info?.columns ?? []) {
      if (c.name === "_index") continue;
      try {
        const got = await readObsColumn(sdata, table, c.name);
        if (got.values.length !== xs.length) continue; // not a per-cell column; skip rather than misalign
        columns.set(c.name, { name: c.name, values: got.values, categories: got.categories });
        (c.kind === "categorical" ? categorical : numeric).push(c.name);
      } catch {
        // A column that will not read is not worth failing the whole table for — it just does not
        // appear in the dropdowns.
      }
    }

    if (mine !== generation) return;
    set({
      resident: { url, table, n: xs.length, xs, ys, columns, available: { categorical, numeric }, meta },
      status: "ready",
      message: `${xs.length.toLocaleString()} cells · ${columns.size} columns`,
    });
  } catch (err) {
    if (mine === generation) set({ status: "error", message: (err as Error).message });
  }
}

/** Synchronous accessor for `SourceSpec.make`. */
export function residentTable(): ResidentTable | undefined {
  return state.resident;
}
