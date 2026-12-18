// B2b — the zarr-facing half of the cell-centroid ingestion (docs/stream-b-bridge-plan.md).
//
// Reads a SpatialData **regions table** (AnnData, zarr v3) and turns it into per-`cell_type_id`
// centroid clouds, each a graph points source built through the dep-free B2a converter
// (`centroidsToField`). Heavy zarr access + all transform/placement reasoning live here on the
// playground side (ADR-0015 ownership boundary); `src/datasource/centroidsToField.ts` receives only
// resolved values.
//
//   openSpatialData(url) → SpatialData → storeTree(sdata).tables[name]
//     (readZarr opens the store once at the high level; SpatialData is threaded by reference, and
//      `rootStore.tree` is the consolidated metadata at the store root — the one place we drop to
//      the raw tree because the typed element API does not yet cover these reads; see the UPSTREAM
//      markers.)
//     obsm/spatial   [N,2] float64 → per-cell (x,y) centroids
//     obs/cell_type_id  [N] int64  → per-cell integer type id
//
// ADR-0018: a points cloud is keyed per `(table, region, cell_type)` — we group by `cell_type_id`
// into SEPARATE clouds and NEVER merge them. The centroids are carried, not host-transformed: the
// placement rides along on each cloud and is applied on the GPU (splatDensity).

import type { SpatialData } from "@spatialdata/core";
import { getArrayDtype, getArrayMetadata, isTextDataType, type ZarrDataType } from "zarrextra";
import type { Affine3 } from "../../../src/datasource";
import { centroidsToField } from "../../../src/datasource";
import type { Graph } from "../../../src/gpu/graph/graph";
import type { FieldProvenance, GpuField, ResolvedPlacement } from "../../../src/gpu/graph/handle";
import { type Affine2, IDENTITY2, type NgffAxis, resolveNgffXY } from "../../../src/spatial/ngffTransform";
import { makePointPattern, patternClouds } from "../../../src/spatial/pointPatterns";
import { openedSpatialData, openSpatialData, storeTree } from "./spatialDataStore";

/** Default target table on the Leap034 store. */
export const DEFAULT_CELL_TABLE = "Leap034_imc_cells";

// The store is opened once, at the high level, and threaded by reference — see `spatialDataStore.ts`.
// Re-exported so this module's callers (and `varMatrix`) keep a single datasource import.
export { openedSpatialData, openSpatialData, storeTree };

/** Pass as `typeColumn` to skip the split entirely and load every cell as ONE cloud.
 *
 *  Not every table has a cell-type column — a raw Xenium export has `cell_id`, counts and areas and
 *  nothing else annotated. Before this existed such a store could not be opened at all, which also
 *  shut out the expression path, where the marks come from `X` and the type column is irrelevant. */
export const NO_TYPE_COLUMN = "__none__";

/** Above this many distinct values, a column is an identifier rather than a cell type.
 *
 *  Real annotations run to tens of types, occasionally a hundred. The number that matters is not
 *  the memory but the N-way matrix, which is N×N: at N = 162254 (one "type" per cell, which is what
 *  Xenium's `cell_labels` actually is) that is a 26-billion-element allocation, and the failure
 *  surfaces far downstream as an opaque "Invalid typed array length". Catching it here means the
 *  error can name the column and the count. */
const MAX_CELL_TYPES = 512;

/** Thrown when the chosen column splits into implausibly many types. Carries the numbers so the
 *  caller can explain itself, or silently fall back to `NO_TYPE_COLUMN`, without parsing a string. */
export class TooManyTypesError extends Error {
  constructor(
    readonly column: string,
    readonly distinct: number,
    readonly rows: number,
  ) {
    super(
      `'${column}' has ${distinct} distinct values across ${rows} cells — that is an identifier, not a cell type. ` +
        `Pick a different column, or load every cell as one cloud.`,
    );
    this.name = "TooManyTypesError";
  }
}

/** A single cell type's centroid cloud, ready to add to a graph as a points source (via B2a). */
export interface CellTypeCloud {
  /** The type id this cloud was split on. For a numeric column that is the value itself; for an
   *  AnnData categorical it is the CODE, and `label` carries the human name. */
  readonly id: number;
  /** The category name, when the type column is a categorical (so it carries names). Absent for a
   *  bare integer column, where the store simply does not say what the numbers mean. */
  readonly label?: string;
  /** Number of cells of this type. */
  readonly n: number;
  /** This type's centroids, parallel arrays (for the scatter render; the GPU path packs them). */
  readonly xs: readonly number[];
  readonly ys: readonly number[];
  /** Build this cloud as a graph points source, carrying the shared placement + per-type
   *  provenance. Deferred so one read can seed many graphs / re-runs. */
  readonly source: (g: Graph) => GpuField;
}

export interface CellTable {
  /** Per-`cell_type_id` clouds, ascending by id. Never one merged cloud (ADR-0018). */
  readonly types: CellTypeCloud[];
  /** The shared array→world placement for every cloud (same table ⇒ same system). */
  readonly placement: ResolvedPlacement;
  /** The table's region + instance key (NGFF `region` / `instance_key`), for provenance/HUD. */
  readonly provenance: { region: string; instanceKey: string };
  /** Which table was read, and which `obs` column the types were split on. */
  readonly tableName: string;
  readonly typeColumn: string;
  /** Total cells read across all types. */
  readonly totalCells: number;
  /** The coordinate-system name the placement targets (mirrors `placement.system`, for the HUD). */
  readonly system: string;
  /** Human label for the HUD. */
  readonly label: string;
  /** What the store says about physical scale. See `resolveTableSpace`. */
  readonly units: TableUnits;
  /** The observation window, when the source actually knows it — as a synthetic pattern does, and a
   *  real store generally does not.
   *
   *  Absent, consumers fall back to the extent of the points, which is right for a store that never
   *  told us where the section ended and subtly wrong when the window IS known: the extent shrinks
   *  as `n` falls (no point lands exactly on the corner), so ρ = N/|W| creeps up and every density
   *  normalised statistic reads high. At 1500 points over a 1000² window that is about 5% on g(r) —
   *  small, and precisely the size of discrepancy that makes an analytic fixture look wrong. */
  readonly roi?: readonly [number, number, number, number];
  /** Centroids in **table row order**, ungrouped — the join key for any other column of the same
   *  table (`obs/*`, `X`, `layers/*`), all of which are indexed by row and know nothing about the
   *  cell-type grouping. `types[].xs` cannot serve: grouping permutes the rows.
   *
   *  This is not a merged cloud, and ADR-0018 is not being sidestepped — that rule governs points
   *  *sources* fed to the graph, which are still one per `(table, region, cell_type)`. This is the
   *  row index those columns live on, and it is the only correct way to attach an expression
   *  weight to a centroid. Absent for sources that have no table behind them (CSV, fixture). */
  readonly rowOrder?: { readonly xs: readonly number[]; readonly ys: readonly number[] };
}

/** The physical-scale story for a table, deduced where the metadata states it and left explicitly
 *  UNKNOWN where it does not. Every statistic here takes a length (the paper: a 100 µm radius, a
 *  50 µm bandwidth), so the difference between "1 world unit is 1 µm" and "we have no idea" has to
 *  survive all the way to the UI rather than being papered over with a default of 1. */
export interface TableUnits {
  /** The unit string the store gave, verbatim — e.g. "micrometer", or SpatialData's placeholder
   *  "unit". Absent when no axis metadata was found at all. */
  readonly raw?: string;
  /** Micrometres per world unit, when `raw` names a physical length. `undefined` means the store
   *  did not say — NOT that the scale is 1. */
  readonly micrometres?: number;
  /** Which spatial element the transform and unit came from (the table's annotated `region`). */
  readonly via?: string;
  /** Transform types present that the resolver does not implement; non-empty means the placement
   *  is an approximation. */
  readonly unsupported?: string[];
}

// ---- structural zarr shapes (zarrita is zarrextra's dep, not ours — no value import) ---------------

export interface ZarrChunk {
  data: ArrayLike<number | bigint>;
  shape: number[];
  stride: number[];
}
export interface ZarrArrayLike {
  readonly shape: number[];
  readonly chunks: number[];
  readonly dtype: string;
  getChunk(coords: number[]): Promise<ZarrChunk>;
}
export interface LazyZarrArrayLike {
  get(): Promise<ZarrArrayLike>;
}

/** Descend a zarrextra ZarrTree node to a named lazy-array leaf by path, e.g. `["obsm","spatial"]`.
 *  A leaf is identified by exposing a `get()`; group nodes are plain objects. */
export function leafAt(node: unknown, path: string[]): LazyZarrArrayLike {
  let cur: unknown = node;
  for (const key of path) {
    if (!cur || typeof cur !== "object") throw new Error(`cellTable: path .${path.join(".")} — '${key}' parent is not a group`);
    cur = (cur as Record<string, unknown>)[key];
  }
  if (!cur || typeof (cur as LazyZarrArrayLike).get !== "function") {
    throw new Error(`cellTable: no zarr array at .${path.join(".")}`);
  }
  return cur as LazyZarrArrayLike;
}

/** Is this tree node a zarr array (as opposed to a group)? Leaves expose `get()`. */
export const isLeaf = (v: unknown): v is LazyZarrArrayLike =>
  !!v && typeof v === "object" && typeof (v as LazyZarrArrayLike).get === "function";

/** An AnnData categorical column is a GROUP holding `codes` (int) + `categories` (string).
 *  Detected structurally rather than by the `encoding-type` attribute: the structure is what we
 *  actually need to read, and it does not depend on how the writer spelled its metadata. */
const isCategorical = (v: unknown): boolean =>
  !!v && typeof v === "object" && isLeaf((v as Record<string, unknown>).codes) && isLeaf((v as Record<string, unknown>).categories);

// ---- discovery -------------------------------------------------------------------------------

export interface ColumnInfo {
  readonly name: string;
  readonly kind: "categorical" | "numeric";
  /** Category names, for a categorical (they are small, so we read them during discovery — this is
   *  what lets the UI show real cell-type names rather than bare integers). Only read for columns
   *  still in contention. */
  readonly categories?: string[];
  /** How many categories, for a categorical — known from the array's shape without reading it. */
  readonly nCategories?: number;
  /** Heuristic plausibility as THE cell-type column; higher is better, negative disqualifies. */
  readonly score: number;
}

export interface TableInfo {
  readonly name: string;
  /** Row count, from `obsm/spatial` where present. */
  readonly nRows: number;
  /** Whether the table has the `obsm/spatial` centroids this demo needs. */
  readonly hasCentroids: boolean;
  /** Candidate type columns, best first. */
  readonly columns: ColumnInfo[];
  /** Highest-scoring column, if any scored positively. */
  readonly suggested?: string;
  /** Populated instead of the above when the table could not be inspected. */
  readonly error?: string;
}

/** How plausible is `name` as the cell-type column?
 *
 *  Deliberately a transparent heuristic rather than anything clever: it only picks a DEFAULT, and
 *  the UI always shows the full list so a wrong guess costs one click. Categoricals get a bonus
 *  because they carry names, which is the difference between "type 10 → type 3" and something a
 *  biologist can read. */
function scoreColumn(name: string, kind: "categorical" | "numeric", nCategories?: number): number {
  if (name === "_index") return -100;
  // A column with fewer than two categories partitions nothing — it cannot be the cell type
  // however promising its name. (Leap034's `annot_region` is exactly this: one category, and it
  // out-scored `cell_type_id` until this rule existed.)
  if (kind === "categorical" && nCategories !== undefined && nCategories < 2) return -100;
  let score = kind === "categorical" ? 5 : 0;
  const isCellType = /cell.?type|celltype|phenotype/i.test(name);
  if (isCellType) score += 20;
  else if (/cluster|annot|label|class|subset|population|lineage/i.test(name)) score += 10;
  // `cell_type_id` is a cell-type column that happens to end in `_id`; only penalise names where
  // the `_id` is the whole story.
  if (!isCellType && /(^|_)(id|idx|index)$/i.test(name)) score -= 8;
  if (/area|perim|diam|x$|y$|coord|intensity|mean|median|sum|count|dna|nuclei/i.test(name)) score -= 5;
  return score;
}

function describeColumns(obsNode: unknown): Array<{ name: string; kind: "categorical" | "numeric"; node: unknown }> {
  if (!obsNode || typeof obsNode !== "object") return [];
  const out: Array<{ name: string; kind: "categorical" | "numeric"; node: unknown }> = [];
  for (const [name, node] of Object.entries(obsNode as Record<string, unknown>)) {
    if (isCategorical(node)) out.push({ name, kind: "categorical", node });
    else if (isLeaf(node)) out.push({ name, kind: "numeric", node });
  }
  return out;
}

/** Read a 1-D zarr array of strings (AnnData writes `categories` as vlen-utf8). */
export async function readStrings1D(arr: ZarrArrayLike): Promise<string[]> {
  const n = arr.shape[0] ?? 0;
  const cn = arr.chunks[0] ?? (n || 1);
  const out = new Array<string>(n);
  for (let ci = 0; ci < Math.ceil(n / cn); ci++) {
    const chunk = (await arr.getChunk([ci])) as unknown as { data: ArrayLike<unknown>; stride: number[] };
    const base = ci * cn;
    const extent = Math.min(cn, n - base);
    const stride = chunk.stride[0] ?? 1;
    for (let i = 0; i < extent; i++) out[base + i] = String(chunk.data[i * stride]);
  }
  return out;
}

/** A table as the consolidated metadata describes it: no array is opened. */
export interface OpenTableInfo {
  readonly name: string;
  readonly nRows: number;
  /** Whether `obsm/spatial` has at least two columns of centroids. */
  readonly hasCentroids: boolean;
  readonly categorical: string[];
  readonly numeric: string[];
}

/** Whether a leaf holds numbers, by the dtype in its consolidated metadata. A text column
 *  (`donor = ["P1", "P2"]`) is not one, and an unknown dtype is not trusted to be. */
function isNumericLeaf(node: unknown): boolean {
  const dtype = getArrayDtype(node);
  return dtype !== undefined && !isTextDataType(dtype);
}

/**
 * The tables of an OPEN store, with their columns by kind, read from the consolidated metadata the
 * open already parsed. Synchronous on purpose: describing what a store holds (a node's choices)
 * should not wait on the network. `listCellTables` reads arrays too, for category names and the
 * cell-type guess; this does not need them.
 */
export function describeOpenTables(sdata: SpatialData): OpenTableInfo[] {
  return Object.entries(storeTree(sdata).tables ?? {}).map(([name, node]) => {
    const obsm = (node as Record<string, unknown>).obsm;
    const meta = getArrayMetadata(obsm && typeof obsm === "object" ? (obsm as Record<string, unknown>).spatial : undefined);
    // An unrecognised metadata record has no typed `shape`; only a numeric list is one.
    const spatial = meta && Array.isArray(meta.shape) ? (meta.shape as number[]) : undefined;
    // `describeColumns` calls any non-categorical leaf numeric; here only a numeric dtype counts.
    const columns = describeColumns((node as Record<string, unknown>).obs).filter(
      (c) => c.name !== "_index" && (c.kind === "categorical" || isNumericLeaf(c.node)),
    );
    return {
      name,
      nRows: spatial?.[0] ?? 0,
      hasCentroids: (spatial?.[1] ?? 0) >= 2,
      categorical: columns.filter((c) => c.kind === "categorical").map((c) => c.name),
      numeric: columns.filter((c) => c.kind === "numeric").map((c) => c.name),
    };
  });
}

/**
 * Inspect a SpatialData store: which tables are there, and which `obs` column in each one plausibly
 * holds the cell type?
 *
 * This exists because the cell-type column is NOT standardised — `cell_type_id`, `cell_type`,
 * `phenotype`, `cluster`, `annot_*` are all in the wild, sometimes as bare integers whose meaning
 * lives only in a collaborator's head. So rather than hard-code a name and fail on the next store,
 * we enumerate and rank, auto-select when there is no ambiguity, and let the user override.
 *
 * Tables that fail to inspect are reported rather than dropped: a store with one broken table and
 * one good one should still be usable, and the reason should be visible.
 */
export async function listCellTables(sdata: SpatialData): Promise<TableInfo[]> {
  // UPSTREAM(sd.js): `SpatialData.tables` gives the table keys, and `TableElement.getObsColumnNames()`
  // the obs column names — but not each column's dtype/cardinality, which is what the ranking below
  // needs to guess the cell-type column. So we walk the tree for the column KINDS. A
  // `TableElement.getObsSchema()` (name → {kind, nCategories}) would let this stay on the object.
  const tables = storeTree(sdata).tables ?? {};

  return Promise.all(
    Object.entries(tables).map(async ([name, node]): Promise<TableInfo> => {
      try {
        let nRows = 0;
        let hasCentroids = false;
        try {
          const spatial = await leafAt(node, ["obsm", "spatial"]).get();
          nRows = spatial.shape[0] ?? 0;
          hasCentroids = (spatial.shape[1] ?? 0) >= 2;
        } catch {
          hasCentroids = false;
        }
        const described = describeColumns((node as Record<string, unknown>).obs);
        const columns: ColumnInfo[] = await Promise.all(
          described.map(async ({ name: col, kind, node: colNode }) => {
            // The category COUNT comes from the array's shape (metadata we need anyway) and feeds
            // the score; the names themselves are only read for columns still in contention.
            let catArr: ZarrArrayLike | undefined;
            let nCategories: number | undefined;
            if (kind === "categorical") {
              try {
                catArr = await leafAt(colNode, ["categories"]).get();
                nCategories = catArr.shape[0] ?? 0;
              } catch {
                catArr = undefined;
              }
            }
            const score = scoreColumn(col, kind, nCategories);
            let categories: string[] | undefined;
            if (catArr && score > 0) {
              try {
                categories = await readStrings1D(catArr);
              } catch {
                categories = undefined;
              }
            }
            return { name: col, kind, categories, nCategories, score };
          }),
        );
        columns.sort((a, b) => b.score - a.score || a.name.localeCompare(b.name));
        return { name, nRows, hasCentroids, columns, suggested: columns.find((c) => c.score > 0)?.name };
      } catch (err) {
        return { name, nRows: 0, hasCentroids: false, columns: [], error: err instanceof Error ? err.message : String(err) };
      }
    }),
  );
}

/** Lift a resolved 2-D mapping into the graph's `Affine3` (z left identity — this is a 2-D front).
 *  `axes[0]` is the image of x̂ and `axes[1]` of ŷ, matching `splatDensity`'s grid placement. */
function affine3From(m: Affine2): Affine3 {
  return {
    origin: [m.tx, m.ty, 0],
    axes: [
      [m.a, m.b, 0],
      [m.c, m.d, 0],
      [0, 0, 1],
    ],
  };
}

const IDENTITY_AFFINE: Affine3 = {
  origin: [0, 0, 0],
  axes: [
    [1, 0, 0],
    [0, 1, 0],
    [0, 0, 1],
  ],
};

/** Read a full 1-D zarr array straight into a `Float32Array`, chunk by chunk. For a column that is
 *  only going to be held as f32 anyway: going through `readArray1D` first builds a boxed
 *  `number[]` of 8 bytes per value and then copies it. Handles int64 (`BigInt64Array`) too. */
async function readFloat32_1D(arr: ZarrArrayLike): Promise<Float32Array> {
  // Text would come back as NaN in every row, with the right length and no error.
  if (isTextDataType(arr.dtype as ZarrDataType)) throw new Error(`a ${arr.dtype} array is text, not numbers`);
  const n = arr.shape[0] ?? 0;
  const cn = arr.chunks[0] ?? (n || 1);
  const out = new Float32Array(n);
  for (let ci = 0; ci < Math.ceil(n / cn); ci++) {
    const chunk = await arr.getChunk([ci]);
    const base = ci * cn;
    const extent = Math.min(cn, n - base);
    const stride = chunk.stride[0] ?? 1;
    for (let i = 0; i < extent; i++) out[base + i] = Number(chunk.data[i * stride]!);
  }
  return out;
}

/** Read a full 1-D zarr array into a plain `number[]`, reassembling across its chunk grid.
 *  Handles int64 (`BigInt64Array` → `Number`) as well as float dtypes. */
async function readArray1D(arr: ZarrArrayLike): Promise<number[]> {
  const n = arr.shape[0] ?? 0;
  const cn = arr.chunks[0] ?? (n || 1);
  const out = new Array<number>(n);
  const nChunks = Math.ceil(n / cn);
  for (let ci = 0; ci < nChunks; ci++) {
    const chunk = await arr.getChunk([ci]);
    const base = ci * cn;
    const extent = Math.min(cn, n - base);
    const stride = chunk.stride[0] ?? 1;
    for (let i = 0; i < extent; i++) out[base + i] = Number(chunk.data[i * stride]!);
  }
  return out;
}

/** Read a full `[N,2]` zarr array into parallel `xs`/`ys`, reassembling across the (possibly
 *  column-chunked) grid. The Leap034 store chunks this `[24875,1]`, so column 0 (x) and column 1
 *  (y) land in separate chunks — the generic grid walk below handles that. */
async function readCentroids2D(arr: ZarrArrayLike): Promise<{ xs: number[]; ys: number[] }> {
  const rows = arr.shape[0] ?? 0;
  const cols = arr.shape[1] ?? 0;
  if (cols < 2) throw new Error(`cellTable: obsm/spatial has ${cols} columns, expected >= 2 (x,y)`);
  const cr = arr.chunks[0] ?? (rows || 1);
  const cc = arr.chunks[1] ?? (cols || 1);
  const xs = new Array<number>(rows);
  const ys = new Array<number>(rows);
  const nR = Math.ceil(rows / cr);
  // Only the chunks covering columns 0 and 1 matter.
  const colChunks = new Set([Math.floor(0 / cc), Math.floor(1 / cc)]);
  for (let ir = 0; ir < nR; ir++) {
    const rBase = ir * cr;
    const rExtent = Math.min(cr, rows - rBase);
    for (const ic of colChunks) {
      const chunk = await arr.getChunk([ir, ic]);
      const sR = chunk.stride[0] ?? 1;
      const sC = chunk.stride[1] ?? 1;
      const cBase = ic * cc;
      for (const col of [0, 1]) {
        if (Math.floor(col / cc) !== ic) continue;
        const localC = col - cBase;
        const target = col === 0 ? xs : ys;
        for (let i = 0; i < rExtent; i++) target[rBase + i] = Number(chunk.data[i * sR + localC * sC]!);
      }
    }
  }
  return { xs, ys };
}

/** Read the group attributes (NGFF `region` / `instance_key`) off the table node's zarrextra attrs.
 *  Symbol-keyed in the tree; falls back to sensible Leap034 defaults if absent. */
function readTableAttrs(tableNode: unknown): { region: string; instanceKey: string } {
  const attrs = collectAttrs(tableNode);
  const region = typeof attrs?.region === "string" ? attrs.region : "";
  const instanceKey = typeof attrs?.instance_key === "string" ? attrs.instance_key : "";
  return { region, instanceKey };
}

/** zarrextra stashes a node's zarr.json attributes under a Symbol key; pull the first symbol-keyed
 *  object that looks like NGFF regions-table attrs. */
function collectAttrs(node: unknown): Record<string, unknown> | undefined {
  return symbolAttrs(node, (v) => "region" in v || "instance_key" in v);
}

/** The generic form: the first symbol-keyed plain object on a tree node satisfying `want`. */
export function symbolAttrs(node: unknown, want: (v: Record<string, unknown>) => boolean): Record<string, unknown> | undefined {
  if (!node || typeof node !== "object") return undefined;
  for (const sym of Object.getOwnPropertySymbols(node)) {
    const v = (node as Record<symbol, unknown>)[sym];
    if (v && typeof v === "object" && !Array.isArray(v) && want(v as Record<string, unknown>)) {
      return v as Record<string, unknown>;
    }
  }
  return undefined;
}

/**
 * Resolve a table's physical space: find the spatial element it annotates, read that element's
 * `coordinateTransformations`, and take the unit off the output axes.
 *
 * A table is not itself a spatial element and carries no transform — SpatialData does not relate
 * table coordinates to a coordinate system directly. What it does carry is `region`: the name of
 * the element the rows annotate. That element (shapes, labels or an image) IS placed, and
 * `obsm/spatial` centroids live in its space, so its transform is the table's transform. This is
 * the annotation-walk that `MDV/python/mdvtools/spatial/conversion.py` performs on the Python side.
 *
 * Returns identity with `raw: undefined` when nothing can be found — which is a real answer
 * ("unplaced, scale unknown") and deliberately distinct from a resolved identity in µm.
 */
function resolveTableSpace(
  tree: Record<string, unknown>,
  region: string,
  target: string | undefined,
): { affine: Affine2; units: TableUnits } {
  for (const kind of ["shapes", "labels", "points", "images"] as const) {
    const group = tree[kind];
    const node = group && typeof group === "object" ? (group as Record<string, unknown>)[region] : undefined;
    if (!node) continue;
    // Shapes/points put `coordinateTransformations` at the top of their attrs; images and labels
    // nest theirs inside the OME multiscales block, alongside the axes the transforms index.
    const flat = symbolAttrs(node, (v) => "coordinateTransformations" in v);
    const ome = symbolAttrs(node, (v) => "ome" in v || "multiscales" in v);
    let cts: unknown = flat?.coordinateTransformations;
    let axes: NgffAxis[] | undefined;
    if (!cts && ome) {
      const block = (ome.ome as Record<string, unknown> | undefined) ?? ome;
      const ms = (block.multiscales as Array<Record<string, unknown>> | undefined)?.[0];
      cts = ms?.coordinateTransformations;
      axes = ms?.axes as NgffAxis[] | undefined;
    }
    const got = resolveNgffXY(cts, { target, axes });
    if (!got) continue;
    return {
      affine: got.affine,
      units: {
        raw: got.unit,
        micrometres: got.micrometres,
        via: `${kind}/${region}`,
        unsupported: got.unsupported.length ? got.unsupported : undefined,
      },
    };
  }
  return { affine: IDENTITY2, units: {} };
}

/**
 * Correct a table whose `region` is a raster but whose centroids are not in its pixels.
 *
 * spatialdata-io's Xenium reader does exactly this: it annotates the table to `cell_labels`, a label
 * image in pixels placed by identity, yet writes `obsm/spatial` in µm. Its shapes and points carry
 * the µm → pixel scale (1/0.2125 ≈ 4.706) and the labels do not, so taken at the region's word the
 * cells land in the raster's top-left 0.2125 of each axis.
 *
 * The test is the store's own evidence, not a known pixel size: centroids covering under half the
 * raster on both axes, and a shapes or points element with a pure, isotropic scale to the same
 * system that makes them cover nearly all of it (≥ 85% on both axes, ≤ 105%). The near-full rule
 * keeps a table cropped to one corner of a big raster from borrowing an unrelated scale. The first
 * such element's transform is the table's. This is a correction, not a requirement: a raster whose
 * shape cannot be read leaves the placement as it was.
 */
async function centroidsInVectorSpace(
  tree: Record<string, unknown>,
  region: string,
  target: string | undefined,
  space: { affine: Affine2; units: TableUnits },
  xs: ArrayLike<number>,
  ys: ArrayLike<number>,
): Promise<{ affine: Affine2; units: TableUnits }> {
  const kind = space.units.via?.split("/")[0];
  if (kind !== "labels" && kind !== "images") return space;
  const ome = symbolAttrs((tree[kind] as Record<string, unknown>)[region], (v) => "ome" in v || "multiscales" in v);
  const block = (ome?.ome as Record<string, unknown> | undefined) ?? ome;
  const path = (block?.multiscales as Array<{ datasets?: Array<{ path?: string }> }> | undefined)?.[0]?.datasets?.[0]?.path;
  if (path === undefined) return space;
  let shape: readonly number[];
  try {
    shape = (await leafAt((tree[kind] as Record<string, unknown>)[region], [path]).get()).shape;
  } catch {
    return space;
  }
  const W = shape[shape.length - 1] ?? 0;
  const H = shape[shape.length - 2] ?? 0;
  let maxX = 0;
  let maxY = 0;
  for (let i = 0; i < xs.length; i++) {
    const x = xs[i]!;
    const y = ys[i]!;
    // A non-finite centroid says nothing about which space the rest are in.
    if (!(Number.isFinite(x) && Number.isFinite(y))) continue;
    if (x > maxX) maxX = x;
    if (y > maxY) maxY = y;
  }
  if (!(W > 0 && H > 0 && maxX > 0 && maxY > 0) || maxX > W / 2 || maxY > H / 2) return space;
  for (const vector of ["shapes", "points"] as const) {
    const group = tree[vector];
    if (!group || typeof group !== "object") continue;
    for (const [name, node] of Object.entries(group as Record<string, unknown>)) {
      const got = resolveNgffXY(symbolAttrs(node, (v) => "coordinateTransformations" in v)?.coordinateTransformations, { target });
      if (!got || got.affine.b !== 0 || got.affine.c !== 0) continue;
      // resolveNgffXY falls back to the first transform when none names `target`; that one places
      // the element in some other system, which says nothing about this table.
      if (target !== undefined && got.system !== target) continue;
      const { a, d } = got.affine;
      if (!(a > 1 && Math.abs(a - d) <= 0.01 * a)) continue;
      const x = maxX * a + got.affine.tx;
      const y = maxY * d + got.affine.ty;
      if (x > W * 1.05 || y > H * 1.05 || x < W * 0.85 || y < H * 0.85) continue;
      return {
        affine: got.affine,
        units: {
          raw: got.unit,
          micrometres: got.micrometres,
          via: `${vector}/${name} (obsm/spatial is in its space, not ${region}'s pixels)`,
          unsupported: got.unsupported.length ? got.unsupported : undefined,
        },
      };
    }
  }
  return space;
}

/**
 * Read a SpatialData regions table and group its centroids into per-`cell_type_id` clouds.
 *
 * Placement and units come from the element the table ANNOTATES (`resolveTableSpace`): a table is
 * not a spatial element and carries no transform of its own, but its `region` names one that does.
 * The centroids are carried, not host-transformed — the placement rides along on each cloud and is
 * applied on the GPU.
 *
 * ADR-0018: never merges the clouds — one points source per `cell_type_id`, each carrying the
 * shared placement + its own provenance `{ region, instanceKey, cellTypeId }`.
 */
export async function readCellTable(
  sdata: SpatialData,
  opts: { table?: string; typeColumn?: string; system?: string } = {},
): Promise<CellTable> {
  const tableName = opts.table ?? DEFAULT_CELL_TABLE;
  const typeColumn = opts.typeColumn ?? "cell_type_id";
  // The whole tree, not just `.tables`: the root carries the store's coordinate-system attrs and the
  // element groups `resolveTableSpace` walks to place the table (see below).
  const tree = storeTree(sdata);
  const tables = tree.tables;
  const tableNode = tables?.[tableName];
  if (!tableNode) {
    const have = Object.keys(tables ?? {}).join(", ") || "(none)";
    throw new Error(`cellTable: no table '${tableName}' in store; available: ${have}`);
  }

  const spatialArr = await leafAt(tableNode, ["obsm", "spatial"]).get();

  // The type column is either a plain integer array or an AnnData categorical (a group of
  // `codes` + `categories`). The categorical case is the one worth having: it comes with NAMES.
  const obsNode = (tableNode as Record<string, unknown>).obs;
  const untyped = typeColumn === NO_TYPE_COLUMN;
  const colNode = untyped
    ? undefined
    : obsNode && typeof obsNode === "object"
      ? (obsNode as Record<string, unknown>)[typeColumn]
      : undefined;
  if (!untyped && !colNode) {
    const have = describeColumns(obsNode)
      .map((c) => c.name)
      .join(", ");
    throw new Error(`cellTable: no obs column '${typeColumn}' in '${tableName}'; available: ${have || "(none)"}`);
  }
  const rows = spatialArr.shape[0] ?? 0;
  let categories: string[] | undefined;
  let idArr: ZarrArrayLike | undefined;
  if (untyped) {
    idArr = undefined;
  } else if (isCategorical(colNode)) {
    idArr = await leafAt(colNode, ["codes"]).get();
    categories = await readStrings1D(await leafAt(colNode, ["categories"]).get());
  } else {
    idArr = await leafAt(obsNode, [typeColumn]).get();
  }
  if (idArr && (idArr.shape[0] ?? 0) !== rows) {
    throw new Error(`cellTable: obsm/spatial rows (${rows}) != obs/${typeColumn} length (${idArr.shape[0]})`);
  }

  const { xs, ys } = await readCentroids2D(spatialArr);
  // Untyped: every cell in one cloud, so the id is a constant.
  const ids = idArr ? await readArray1D(idArr) : new Array<number>(rows).fill(0);
  if (!untyped) {
    const distinct = new Set(ids).size;
    if (distinct > MAX_CELL_TYPES) throw new TooManyTypesError(typeColumn, distinct, rows);
  }

  const attrs = readTableAttrs(tableNode);
  const region = attrs.region || opts.system || "";
  const instanceKey = attrs.instanceKey || "cell_id";
  // The target coordinate system: the store's own declared one unless the caller overrides.
  const rootAttrs = symbolAttrs(tree, (v) => "coordinate_system" in v || "spatialdata_attrs" in v);
  const system = opts.system ?? (typeof rootAttrs?.coordinate_system === "string" ? rootAttrs.coordinate_system : "Leap034");

  const space = await centroidsInVectorSpace(
    tree as Record<string, unknown>,
    region,
    system,
    resolveTableSpace(tree as Record<string, unknown>, region, system),
    xs,
    ys,
  );
  const placement: ResolvedPlacement = { system, worldFromArray: affine3From(space.affine) };

  // Group by cell_type_id into separate clouds.
  //
  // This used to cite "ADR-0018 — never one merged cloud", which overstates it: 0018 says a points
  // field is per-`(table, region)` because *placement* belongs to the extracted cloud, so clouds
  // with different affines must not be merged. That is about coordinate systems, not cell types —
  // splitting by `cell_type_id` is this function's own choice and nothing requires it.
  //
  // It is also the eager-materialisation opposite of ADR-0005's `support` facet: N host-side copies
  // made at load time, so re-grouping by another column redoes the split and selections cannot
  // compose. See `docs/mdv-dimension-vs-support-facet.md` §7.
  const byId = new Map<number, { xs: number[]; ys: number[] }>();
  for (let i = 0; i < rows; i++) {
    const id = ids[i]!;
    let bucket = byId.get(id);
    if (!bucket) {
      bucket = { xs: [], ys: [] };
      byId.set(id, bucket);
    }
    bucket.xs.push(xs[i]!);
    bucket.ys.push(ys[i]!);
  }

  const types: CellTypeCloud[] = [...byId.entries()]
    .sort((a, b) => a[0] - b[0])
    .map(([id, cloud]) => {
      const provenance: FieldProvenance = { region, instanceKey, cellTypeId: id };
      // A categorical code of -1 is AnnData's NaN; anything past the end is a broken store. Both
      // fall back to the bare number rather than inventing a name.
      const label = untyped ? "all cells" : categories?.[id];
      return {
        id,
        label,
        n: cloud.xs.length,
        xs: cloud.xs,
        ys: cloud.ys,
        source: (g: Graph) => g.source(centroidsToField(cloud.xs, cloud.ys, { placement, provenance }), `cellType:${label ?? id}`),
      };
    });

  return {
    types,
    placement,
    provenance: { region, instanceKey },
    tableName,
    typeColumn,
    totalCells: rows,
    system,
    units: space.units,
    rowOrder: { xs, ys },
    label: untyped ? `${tableName} · ${rows} cells · untyped` : `${tableName} · ${typeColumn} · ${rows} cells · ${types.length} types`,
  };
}

/**
 * A dep-free synthetic table that flows through the identical path, so every page works with no
 * store reachable.
 *
 * The cloud comes from `src/spatial/pointPatterns` — a named process whose true g(r) is known —
 * rather than being generated here. The previous fixture was two Gaussian blobs 62 units apart with
 * spread ~3.5, which is a poor demonstration of anything the cell-stats pages measure: at the g(r)
 * panel's default range the two types have NO pairs in common, so the cross-PCF is flat zero, the
 * linked highlight lights nothing, and the matrix is two solid colours. A CSR or co-located pattern
 * shows the machinery working AND has an answer to check it against.
 */
/** One `obs` column, in TABLE ROW ORDER, as numbers.
 *
 *  `readCellTable` reads exactly one column — the one it groups on — and then throws the row order
 *  away by splitting into per-type clouds. A filter graph wants the opposite: several columns, all
 *  still aligned to `rowOrder`, because a mask is a property of the rows and every column has to
 *  index the same way as the cloud it will be applied to.
 *
 *  A categorical is returned as its integer CODES plus the category names, so the UI can offer
 *  "T cell" while the mask compares against 3. A numeric column comes back as-is. Either way the
 *  result is one value per row, which is what `points{n}` with n lanes means downstream. */
export async function readObsColumn(
  sdata: SpatialData,
  tableName: string,
  column: string,
): Promise<{ values: Float32Array; categories?: string[] }> {
  const tableNode = storeTree(sdata).tables?.[tableName];
  if (!tableNode) throw new Error(`readObsColumn: no table '${tableName}'`);
  return readObsColumnFromNode(tableNode, tableName, column);
}

/** `readObsColumn` on a table's tree node, split out so it can be tested without a store. */
export async function readObsColumnFromNode(
  tableNode: unknown,
  tableName: string,
  column: string,
): Promise<{ values: Float32Array; categories?: string[] }> {
  const obsNode = (tableNode as Record<string, unknown>).obs;
  const colNode = obsNode && typeof obsNode === "object" ? (obsNode as Record<string, unknown>)[column] : undefined;
  if (!colNode) {
    const have = describeColumns(obsNode)
      .map((c) => c.name)
      .join(", ");
    throw new Error(`readObsColumn: no obs column '${column}' in '${tableName}'; available: ${have || "(none)"}`);
  }
  if (isCategorical(colNode)) {
    const values = await readFloat32_1D(await leafAt(colNode, ["codes"]).get());
    const categories = await readStrings1D(await leafAt(colNode, ["categories"]).get());
    return { values, categories };
  }
  return { values: await readFloat32_1D(await leafAt(obsNode, [column]).get()) };
}

export function syntheticCellTable(opts: { pattern?: string; n?: number; seed?: number; types?: number; system?: string } = {}): CellTable {
  const system = opts.system ?? "fixture";
  const placement: ResolvedPlacement = { system, worldFromArray: IDENTITY_AFFINE };
  const key = opts.pattern ?? "colocalised";
  const pattern = makePointPattern(key, { n: opts.n ?? 1200, seed: opts.seed ?? 1, types: opts.types });
  const clouds = patternClouds(pattern);
  const types: CellTypeCloud[] = clouds.map((c) => {
    const provenance: FieldProvenance = { region: "synthetic", instanceKey: "cell_id", cellTypeId: c.id };
    return {
      id: c.id,
      label: c.label,
      n: c.xs.length,
      xs: c.xs,
      ys: c.ys,
      source: (g: Graph) => g.source(centroidsToField(c.xs, c.ys, { placement, provenance }), `cellType:${c.id}`),
    };
  });
  return {
    types,
    placement,
    provenance: { region: "synthetic", instanceKey: "cell_id" },
    totalCells: pattern.xs.length,
    system,
    tableName: `pattern:${key}`,
    typeColumn: "cell_type_id",
    units: {},
    // The window the process was observed through, not the extent of what landed in it.
    roi: pattern.bbox,
    label: `${key} · ${pattern.xs.length} cells · ${types.length} type${types.length === 1 ? "" : "s"}`,
  };
}
