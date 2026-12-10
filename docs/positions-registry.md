# Positions registry

**Status:** design note, not started. Follows PR #95, where weights got a buffer of their own.
Placement, graph registration and f64 decided 2026-12-10 (below).

**Decision.** Positions become a **strided view into GPU buffers**, one per axis, held in a
**per-device registry** in core (`intraspatial/gpu/spatial/positions`). The registry uploads a typed
array once per device and caches its **bounds**, computed on the GPU. Layers given the same
coordinates (several `DensityLayer`s, a `TcmLayer`, a graph `points` value) then share one buffer and
one bounds result, and no host has to supply `bounds`. A graph `points` value **registers itself**,
so a layer and an op over the same points share them too. Float64 coordinates are converted to f32
**by the loader**, once; the registry sees only f32.

## Why

| Today (after #95) | Cost |
|---|---|
| Each layer packs and uploads its own `[x, y]` | N copies: 80 MB per layer at 10M rows, ~50 ms of packing each, per x/y change |
| Each layer scans x/y for bounds | one host pass per layer, per x/y change |
| `x`/`y` must be arrays | a host that already has positions on the GPU must read them back |
| Separate columns only | AnnData `obsm['spatial']` is an n×2 (or n×3) array |

Once deck adopts the page's one shared device (see `docs/webgpu-views.md`), hosts will hold more data
on the GPU, so `GPUBuffer` should be the normal input, not an exception.

## Surface

```ts
/** One axis: element i is at buffer[offset + i * stride], f32, offset and stride in elements. */
interface AxisView { buffer: GPUBuffer; offset: number; stride: number }

/** z is optional: a 2D consumer ignores it, a 3D one requires it. */
interface Positions { x: AxisView; y: AxisView; z?: AxisView; n: number }

/** Per-axis extent, over the points a consumer of that dimension draws (see Bounds). */
interface Extent { min: number[]; max: number[] }  // length 2 or 3

/** What a host may hand over. */
type PositionsSource =
  | { x: ArrayLike<number>; y: ArrayLike<number>; z?: ArrayLike<number> } // columns (MDV)
  | { array: ArrayLike<number>; n: number; cols: 2 | 3; order: "C" | "F" } // obsm['spatial']
  | Positions;                                                          // already on the GPU

/** A shared, counted reference: positions on `device`, their extents, and `release()`. */
interface PositionsLease extends Positions {
  extent2: Promise<Extent | null>;  // x, y over points with finite x and y
  extent3?: Promise<Extent | null>; // x, y, z over points with finite x, y and z; only when z is given
  release(): void;
}

function leasePositions(device: GPUDevice, source: PositionsSource): PositionsLease;
function invalidatePositions(device: GPUDevice, source: PositionsSource): void;
```

`DensityLayer` and `TcmLayer` take `positions?: PositionsSource`. `x`/`y` stay as shorthand for the
columns form. `bounds` stays as an optional override.

## Layouts

Every source the layers meet is two `AxisView`s:

| Source | x | y |
|---|---|---|
| Columns (MDV) | `bufX`, 0, 1 | `bufY`, 0, 1 |
| n×2, row-major (C) | 0, 2 | 1, 2 |
| n×3 with z, row-major | 0, 3 | 1, 3 |
| n×2, column-major (F) | 0, 1 | n, 1 |
| graph `points` value (packed `[x, y]`) | 0, 2 | 1, 2 |

The kernels take an offset and stride per axis, so none of these is repacked. z, when present, is at
offset 2, stride 3 (C) or offset 2n, stride 1 (F).
`splatDensityResident` gets `x: AxisView, y: AxisView` in place of `points` + `stride`. This adds one
binding (x and y may be the same buffer, bound twice), which leaves the atomic path at 4 of the 8
storage bindings allowed.

## Cache keys

| Input | Key | Cached | Invalidated by |
|---|---|---|---|
| Typed arrays | the array objects (`WeakMap`, per device) | the uploaded buffer(s) and the bounds | `invalidatePositions`, or the arrays being collected |
| `GPUBuffer` views | `(buffer, offset, stride)` per axis | the bounds only; never uploaded, never destroyed | `invalidatePositions` |

Layers call `invalidatePositions` when `updateTriggers: { positions }` changes, as #95 does for
weights. The cache only sees identity, never contents, so **rewriting coordinates in place without
invalidating gives a silently wrong grid**. The layer docs have to say this plainly.

## Bounds

A GPU min/max reduction, shaped like `fieldMaxResident` (per-workgroup reduction, then one atomic per
workgroup). It skips non-finite values by their bits, as the splats do since #95. One pass gives both
extents when z is present: a 2D consumer must not lose a point whose z alone is NaN, because its splat
never reads z. That is 4 + 6 values, 40 bytes, read back once per key.

- **Cost:** about one frame of latency before the first plan. Planning cannot start without bounds,
  but nothing reads them again.
- **Meaning:** every point with finite coordinates, whatever its weight. #95 already uses this rule.
- **Float bit order:** min/max on u32 works only for non-negative floats. Coordinates can be negative,
  so the reduction maps each float to an order-preserving u32 (flip the sign bit of positives, all
  bits of negatives) before the atomic.

## Float64

`obsm['spatial']` is often f64. WebGPU shaders cannot read f64.

| Option | Host passes | GPU memory, n×2 at 10M | Verdict |
|---|---|---|---|
| **Convert to f32 at load, in a worker** | one per dataset | 80 MB | **chosen** |
| Upload f64, convert to f32 in the kernel (u32 pairs) | none | 160 MB, over the default 128 MB binding limit | no |
| Upload f64, one GPU conversion pass into f32 | none | 160 MB transient + 80 MB | only if the host can't spare a worker |

f32 is precise enough for coordinates: Xenium slides span ~10⁴ µm, where f32 spacing is ~10⁻³ µm.

**The loader converts** (the sd.js/zarrita decode, in its worker), so `obsm['spatial']` reaches the
registry as a `Float32Array` and is uploaded as it is. The registry still converts any other array
it is handed, as `DensityLayer` does for weights now, but that is a fallback for small or hand-made
inputs, not the path for a dataset.

## Lifetime

- A lease counts its users. The registry destroys a buffer it uploaded when the last lease is released
  **and** no splat holding it is in flight, using the `retired` pattern `DensityLayer` uses now.
- A caller's `GPUBuffer` is never destroyed by the registry.
- State is kept per device in a `WeakMap`, like the kernels' state, so a remounted canvas with a new
  device starts clean.

## Graph `points` values

A `points` value registers itself when the executor makes it: its buffer is packed `[x, y]`, so it is
`x = (buffer, offset, 2)`, `y = (buffer, offset + 1, 2)`, the offset coming from a slice's byte
offset. Layers and ops over the same points then share one buffer, and `graph.points(xs, ys)` given
the arrays a layer already holds finds them in the registry instead of packing them again.

Two things differ from a host buffer:

| | Host `GPUBuffer` | Graph `points` value |
|---|---|---|
| Key | `(buffer, offset, stride)` | the value's **lease** (ADR-0017), not its buffer |
| Invalidated | by the host (`updateTriggers`) | by the executor, on **every write** to the lease and on its release |
| Bounds | computed when first asked for | the same: **lazily**, never for a value no consumer bounds |

Keying on the lease matters: the pool hands a released buffer to the next value with new contents, so
a buffer key would return the previous value's bounds. Invalidating on every write, not only on
release, covers a re-run that writes new contents into the same lease.

**Cost of that rule:** a value rewritten every frame (a simulation's positions) that a layer bounds
every frame would pay a reduction and a readback each frame, and the layer would wait a frame for
each. So a consumer keeps planning with the **last bounds** while new ones are computed, and swaps
them in when they arrive. Bounds lag by a frame; nothing blocks. A borrowed lease (ADR-0023) keeps the
lender's entry alive while the borrower uses it.

## 3D

**Decision (proposed).** A 3D density is a **separate layer**, not a mode of `DensityLayer`. The
registry is 3D-ready now (`z`, `extent3`), so the 3D layer needs no change to it.

The 2D and 3D layers differ in everything after the points:

| | `DensityLayer` (2D) | 3D density layer |
|---|---|---|
| Field | screen-sized grid, ≤ 4M cells | voxel volume; cost grows with the cube of resolution, so its own memory budget |
| Kernel | Gaussian, σ; density in weight per area | `splatVolume`'s compact `(1 − d²/R²)²`, R; levels mean something else |
| Drawn as | fill, edge, contour lines | a surface at a level (`IsoSurfaceLayer` ray-marches one) |
| Plan | visible rectangle + margin (`fieldPlan`) | the view frustum ∩ the data's support; needs a new plan |

**Already built:** `splatVolume` (gathers the field on the GPU, direct or via a 3D grid index; already
takes a separate `weights` buffer), `IsoSurfaceLayer` (draws a level from that field), `slabLevel`
(the field value inside a slab at a given areal density — how a 2D level carries over to a thin
section), and `fieldMaxResident` (relative levels work on any buffer).

**To build:**

| Piece | Notes |
|---|---|
| Volume plan | which box at which voxel size for this view; snapped and reused within a margin, as `fieldPlan` does |
| `splatVolume` reads `AxisView`s | the same change as the 2D splat: x, y, z by offset and stride, finiteness checked on the bits |
| The layer | registry lease → plan → `splatVolume` → `fieldMaxResident` → the iso march |
| Several levels | nested surfaces need transparency; see the volume-compositor direction (not agreed). One level first. |

**Shared with the 2D layer:** the registry and its extents, weights as their own buffer (typed or
`GPUBuffer`, with `updateTriggers`), `scale: "relative" | "absolute"`, and the device rules.

**When it matters:** for a single section a 3D density is mostly a slab — the Xenium data measured
here spans ~28 µm of z. It earns its cost on thick or serially-sectioned tissue.

## Not covered here

- **Sharing the splat.** N layers on one set of positions still splat N times. Splatting up to four
  weight sets in one pass into an rgba32float target is a separate change, worth it only if profiling
  shows the splats dominate.
- **Weighted bounds.** Fitting the grid to the filtered subset needs a weighted reduction per filter
  step. #95 dropped this on purpose.

## Decided (2026-12-10)

| Question | Decision |
|---|---|
| Where the registry lives | **Core** (`intraspatial/gpu/spatial/positions`), so graph ops and `TcmLayer` share it with the deck layers. |
| Graph `points` values | **Register automatically**, keyed by lease (above). |
| Who converts f64 | **The loader**, at decode. The registry's own conversion is only a fallback. |
| When a graph value's entry goes stale | **Every write** to its lease, and its release; consumers use the last bounds until new ones arrive. |
