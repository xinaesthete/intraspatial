# Positions registry

**Status:** design note, not started. Follows PR #95, where weights got a buffer of their own.

**Decision.** Positions become a **strided view into GPU buffers**, one per axis, held in a
**per-device registry** in core (`intraspatial/gpu/spatial/positions`). The registry uploads a typed
array once per device and caches its **bounds**, computed on the GPU. Layers given the same
coordinates (several `DensityLayer`s, a `TcmLayer`, a graph `points` value) then share one buffer and
one bounds result, and no host has to supply `bounds`. Float64 coordinates are converted to f32
**once, at load**.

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

interface Positions { x: AxisView; y: AxisView; n: number }

/** What a host may hand over. */
type PositionsSource =
  | { x: ArrayLike<number>; y: ArrayLike<number> }                   // columns (MDV)
  | { array: ArrayLike<number>; n: number; cols: number; order: "C" | "F" } // obsm['spatial']
  | Positions;                                                          // already on the GPU

/** A shared, counted reference: positions on `device`, their bounds, and `release()`. */
interface PositionsLease extends Positions {
  bounds: Promise<Bounds | null>;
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

The kernels take an offset and stride per axis, so none of these is repacked.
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

A GPU min/max reduction over each axis, shaped like `fieldMaxResident` (per-workgroup reduction,
then one atomic per workgroup). It skips non-finite values by their bits, as the splats do since #95.
The result is 16 bytes, read back once per key.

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

## Lifetime

- A lease counts its users. The registry destroys a buffer it uploaded when the last lease is released
  **and** no splat holding it is in flight, using the `retired` pattern `DensityLayer` uses now.
- A caller's `GPUBuffer` is never destroyed by the registry.
- State is kept per device in a `WeakMap`, like the kernels' state, so a remounted canvas with a new
  device starts clean.

## Not covered here

- **Sharing the splat.** N layers on one set of positions still splat N times. Splatting up to four
  weight sets in one pass into an rgba32float target is a separate change, worth it only if profiling
  shows the splats dominate.
- **z.** The layouts above ignore it. A 3D consumer adds `z: AxisView`.
- **Weighted bounds.** Fitting the grid to the filtered subset needs a weighted reduction per filter
  step. #95 dropped this on purpose.

## Open questions

1. Should the registry live in core, as proposed, or in `@intraspatial/deck`? Core lets graph ops and
   `TcmLayer` share it; deck keeps core's API smaller.
2. Should a graph `points` value register itself automatically, so a layer and an op over the same
   points share a buffer?
3. Who converts f64: the loader (sd.js/zarrita decode), or the registry when given a `Float64Array`?
