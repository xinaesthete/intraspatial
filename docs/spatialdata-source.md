# SpatialData source node

**Status.** Design note, 2026-12-18. Not an ADR: nothing here is in flight beyond the prototype
in #113. Revisit as an ADR when the string param type or the `partition` slot is built.

**Decision.** Split the playground's single `spatialDataTable` node in two kinds:

| Node | Kind | Does |
|---|---|---|
| `SpatialData source` | source (sync) | holds the *store choice*: a list of sample refs. Emits them as an opaque value. Does no I/O. |
| `SpatialData table` (later `image`, `shapes`) | **op** (async `execute`) | takes the source edge, picks an element by name, opens the store, emits columns. |

The edge carries **refs, not stores**: plain, JSON-stable data. The opened `SpatialData` lives in a
cache keyed by ref, outside the graph.

## Why this shape

| Pressure | Consequence |
|---|---|
| MDV #820 partitions nodes by *sample* (a store + coordinate system), run per sample on pull | the edge must be able to name several stores, so it is a list from day one (length 1 in the playground) |
| `SourceSpec.make` is sync, `OpType.execute` is **async** | I/O belongs in the element ops. This removes the registry-the-UI-drives workaround in #113: the op just awaits the open, and the memo caches its outputs (the executor memoises every op's outputs after `await execute`, async or not) |
| A saved graph should say what it was built against | URL or `local:` key lives in the source node's params, not a sidebar panel |
| One store feeds several elements | one source, many element nodes. Several tables = several `table` nodes |
| Edges name ports; renaming a port drops the edge | element nodes keep fixed ports (as `spatialDataTable` does now); choices are params |

## The edge value

```text
shape:    { kind: "opaque", name: "spatialDataSource" }
payload:  { samples: [ { id, store, coordinateSystem? } ] }
          store = { kind: "url", url } | { kind: "local", key: "local:<session>.<n>/<label>" }
```

- **JSON-stable on purpose.** `hashSource` keys an opaque payload by `stableJSON`, so the memo
  invalidates exactly when the refs change. An object holding an open store could not be hashed.
- **Opaque payloads already flow between ops** (`knn → fuzzyGraph → umapLayout`), so no executor
  change is needed for the value itself.
- `id` is the sample's name. In the playground a sample is one store; MDV's decision 1 (store +
  coordinate system) is the general case, hence the optional `coordinateSystem`.
- Opening is `openSpatialData(store)`, which already caches per key, now evicts failures
  (#113), and already resolves `local:` keys through `storeReference`.

## Choosing the store

URL text box plus the existing `LocalStorePicker` (Open folder… / Open .zip…) on the node. A pick
is a `local:` key, resolved like a URL.

- A `local:` key lasts one session. A graph saved with one reopens with the existing "no longer
  open — pick it again" error, surfaced on the node, not a silent empty field.
- Several samples are several rows (URL or pick, plus remove). One row is the common case.

## Element nodes

`SpatialData table`: input `source` (opaque), params `sample`, `table`, `typeColumn`,
`markerColumn`. Output ports as `cellTable`: `points`, `type`, `marker`, `x`, `y`.

- **Tier-1 op, async `execute`.** Reads the chosen sample's store, the table, and the two columns;
  everything else is never read. This replaces #113's eager read-all-columns, which existed only
  because `make` was sync.
- **No partition yet.** `sample` is a param (default: the first). That is MDV's own v1
  migration: a node over one region becomes a partition limited to that sample. Running every
  sample waits for the node-container `partition` slot (ADR-0026's next increment).
- `readObsColumn` and the zarr readers are unchanged.

## MDV #820 alignment

| MDV concept | Here |
|---|---|
| Sample = store + coordinate system | `SampleRef` |
| Host refs are opaque to intraspatial, free of node ids and regions | the payload is refs only |
| `partition: { kind: "samples", … }` on a node | not built; `sample` param stands in |
| Evaluate once per partition value, keyed per value | ADR-0026 increment; the memo already keys by payload, so a per-value run keys naturally |
| Descriptor flag: results separable by partition | same increment |
| Pull budget, on-screen pulls | MDV runtime concern; not modelled here |
| Element names usually the same per sample, sometimes not | `table` is a name per node; a per-sample override (`byRegion`) is open |

## What this needs that does not exist

| Gap | Today | Proposal |
|---|---|---|
| String param | `ParamType = number \| int \| enum \| bool`; `paramSpecsOf` drops strings | add `"string"` (and a list/record route for the sample rows); inspector renders it. The graph-wiring DSL (ADR-0024) wants strings too |
| Dependent options (`table` lists the connected store's tables) | `getSpec(name)` is per op name, not per node, and cannot see an edge | `paramsFor(current: Params, upstream: Value[])`, or free-text name validated at run with the error naming the options |
| Node-level status (loading, error, which store) | the sidebar status line | node body shows the source's state; element nodes show a run error |
| Async progress | `ExecCtx` is `{ backend }` only; the playground shows one global "Running…" flag and one error string, not attributed to a node | add an optional `ctx.report?(status)` later; for now a slow open just shows "Running…", and a failure is the run error |

## Not now

- Partitioned evaluation, the pull budget, sample metadata tables: MDV runtime and the ADR-0026
  increment.
- Images and shapes: same source, separate element nodes and data paths (the playground's image
  and volume pages are their own project).
- A `HostTable` interface for non-SpatialData hosts: this note is the SpatialData adapter. If MDV
  supplies tables itself, its adapter emits the same opaque value with its own ref kind.
- Resident columns on arrival: the columns here are host `Float32Array`s uploaded on first use,
  like every source (see #111, #112 for making the downstream ops resident).

## Decided (2026-12-18)

| Question | Answer |
|---|---|
| Source UI | custom node body (like `GroupNode`) for store rows and picker. Element nodes' names are `z.string()` in the op's schema (ADR-0026), not a new `ParamType`; the inspector reads them from `controlsOf` |
| Dependent options | `paramsFor(current, upstream)` on `OpType`, **synchronous**: an open store's consolidated metadata already lists its tables and columns (`describeOpenTables`), so nothing is fetched; a store still opening offers only the samples |
| Ref kinds | tagged union: `{ kind: "url", url } \| { kind: "local", key }`; MDV adds its own kind |
| Where | on #113's branch; `StorePanel` and the registry are deleted once the source node replaces them |

## Prototype status

#113 is the table half only: sidebar panel, single resident table, sync source. Its pieces map
across: `readObsColumn(FromNode)`, the column-kind fallback and the superseded-load guard carry
into the `table` op; `StorePanel`, the registry singleton and the eager column read go away.
