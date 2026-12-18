// The value on a SpatialData source's edge: which stores, never the stores themselves
// (docs/spatialdata-source.md).
//
// The payload is plain JSON on purpose. The memo keys an opaque payload by `stableJSON`, so a
// downstream element op re-runs exactly when the refs change; an object holding an open store could
// not be hashed. The open `SpatialData` lives in `openSpatialData`'s per-key cache instead.
//
// A list from day one, to model MDV #820's partition by sample. The playground's element ops read
// one sample, chosen by a param; running every sample waits for the ADR-0026 `partition` slot.
import type { FieldValue, Params } from "../../../src/gpu/graph";

/** Where a store is. A tagged union rather than a string with schemes, so a host adapter (MDV)
 *  can add its own kind without anyone parsing strings. */
export type StoreRef = { readonly kind: "url"; readonly url: string } | { readonly kind: "local"; readonly key: string };

/** One sample: a store and, in general, a coordinate system within it (MDV #820 decision 1). */
export interface SampleRef {
  /** The sample's name, unique within a source. */
  readonly id: string;
  readonly store: StoreRef;
  readonly coordinateSystem?: string;
}

export interface SpatialDataSourcePayload {
  readonly samples: readonly SampleRef[];
}

export const SOURCE_VALUE_NAME = "spatialDataSource";

/** The string `openSpatialData` takes: a URL, or a `local:` key it resolves itself. */
export function storeKey(ref: StoreRef): string {
  return ref.kind === "url" ? ref.url : ref.key;
}

/** A short name for a store: the last path segment of a URL, the label of a local pick. */
function storeName(ref: StoreRef): string {
  const path = ref.kind === "url" ? ref.url : ref.key.slice(ref.key.indexOf("/") + 1);
  const segments = path.split(/[/?#]/).filter(Boolean);
  return segments.at(-1) ?? storeKey(ref);
}

/** A new sample for `store`, named after it and kept distinct from the names already taken. */
export function sampleFor(store: StoreRef, taken: readonly SampleRef[]): SampleRef {
  const base = storeName(store);
  const ids = new Set(taken.map((s) => s.id));
  let id = base;
  for (let i = 2; ids.has(id); i++) id = `${base} (${i})`;
  return { id, store };
}

function isStoreRef(v: unknown): v is StoreRef {
  if (!v || typeof v !== "object") return false;
  const r = v as Record<string, unknown>;
  return (r.kind === "url" && typeof r.url === "string") || (r.kind === "local" && typeof r.key === "string");
}

function isSampleRef(v: unknown): v is SampleRef {
  if (!v || typeof v !== "object") return false;
  const s = v as Record<string, unknown>;
  return typeof s.id === "string" && isStoreRef(s.store) && (s.coordinateSystem === undefined || typeof s.coordinateSystem === "string");
}

/** The source node's `samples` param. Anything malformed (a hand-edited saved graph) is dropped
 *  rather than carried into a payload that would fail somewhere less obvious. */
export function samplesOf(params: Params): SampleRef[] {
  const raw = params.samples;
  return Array.isArray(raw) ? raw.filter(isSampleRef) : [];
}

/** The payload on a source edge, or a run error that says what was wired instead. */
export function sourcePayloadOf(v: FieldValue | undefined): SpatialDataSourcePayload {
  if (!v) throw new Error("connect a SpatialData source to `source`");
  if (v.shape.kind !== "opaque" || v.shape.name !== SOURCE_VALUE_NAME) {
    throw new Error(`\`source\` takes a SpatialData source, got ${v.shape.kind === "opaque" ? v.shape.name : v.shape.kind}`);
  }
  const samples = (v.payload as { samples?: unknown } | undefined)?.samples;
  return { samples: Array.isArray(samples) ? samples.filter(isSampleRef) : [] };
}

/**
 * Choose by name: `""` means the first, a name must exist. A name that does not exist is an error
 * that lists the ones that do, rather than a silent fallback that reads as the right answer: a saved
 * graph pointed at another store should say its column is missing, not quietly show a different one.
 */
export function pickName(names: readonly string[], wanted: unknown, what: string, where: string): string | undefined {
  const name = typeof wanted === "string" ? wanted : "";
  if (name === "") return names[0];
  if (names.includes(name)) return name;
  throw new Error(`no ${what} '${name}' ${where}; available: ${names.join(", ") || "(none)"}`);
}

/** The sample a node reads: `""` for the first. */
export function pickSample(payload: SpatialDataSourcePayload, wanted: unknown): SampleRef {
  if (payload.samples.length === 0) throw new Error("the SpatialData source has no stores yet: add one on the source node");
  const id = pickName(
    payload.samples.map((s) => s.id),
    wanted,
    "sample",
    "in the source",
  );
  return payload.samples.find((s) => s.id === id)!;
}
