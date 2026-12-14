# @intraspatial/deck

deck.gl layers over [IntraSpatial](https://github.com/xinaesthete/intraspatial#readme)'s GPU compute. The field a layer draws is
computed on the device deck renders with and never read back. **WebGPU only.**

> **Experimental, 0.x.** Layer props may change in any `0.x` minor release; pin with `~` and see
> [`CHANGELOG.md`](https://github.com/xinaesthete/intraspatial/blob/main/packages/deck/CHANGELOG.md).

## DensityLayer

A Gaussian kernel density estimate of a point cloud, drawn as a region (density ≥ `fillLevel`) with
a fill and an outline, and iso-lines at regular intervals. Fill, outline and iso-lines each have their
own opacity (`fillOpacity`, `edgeOpacity`, `contourOpacity`), so a region can be outline-only.
Iso-lines fade out by themselves where they would crowd closer than a few line widths apart.

```ts
new DensityLayer({
  id: "density",
  x, y,                 // ArrayLike<number>, the layer's own units
  weights,              // optional; 0 leaves a point out (filters, categories)
  bandwidth: 25,        // σ, in the same units as x and y
  scale: "relative",    // levels as fractions of the peak; "absolute": weight per unit area
  fillLevel: 0.1,
  contourInterval: 0.2,
  colorRange: [[255, 255, 204], [65, 182, 196], [37, 52, 148]],
});
```

**Units are the data's.** Density is `Σ wᵢ · exp(−|p−pᵢ|²/2σ²) / 2πσ²`: weight per unit area of the
positions' own units, before any `modelMatrix`. The same σ draws the same shapes at every zoom; zoom
changes only how finely the field is sampled (`pixelsPerCell` zoomed out, `cellsPerSigma` zoomed in).
Cartesian views only.

### Deck setup

The layer needs deck on WebGPU. Ask for `float32-blendable` where the adapter has it: with it the
splat accumulates by additive blending into r32float, in hardware. Support varies by platform and
GPU ([web3dsurvey](https://web3dsurvey.com/webgpu/features/float32-blendable); about 58% of Android
devices reported it in November 2026). Without it the layer falls back to an exact fixed-point
compute splat — the same field, slower where points are dense:

```ts
import { webgpuAdapter } from "@luma.gl/webgpu";
const deviceProps = { type: "webgpu", adapters: [webgpuAdapter], optionalFeatures: ["float32-blendable"] };
```

The layer passes deck's own `GPUDevice` to the kernels it calls, which keep their state per device.
It does not adopt the device into IntraSpatial, so any number of Decks per page work, and so does a
canvas remounted with a new device (deck 9.4 does not destroy the old one).

### From a screen-pixel bandwidth

deck's `HeatmapLayer` (and MDV's contour layers built on it) take a radius in screen pixels. Its
kernel is `exp(−(r/R)²/0.0556)` with R = `radiusPixels`, which is a Gaussian with σ = R/6, peaking
at 6/√π. In an orthographic view at `zoom`, with a `modelMatrix` that scales layer units by `s`:

    σ = radiusPixels / (6 · 2^zoom · s)        (layer units)
    heatmap weight = density · 12√π · σ²       (density as this layer reports it with scale: "absolute")

so a heatmap threshold or contour spacing converts exactly to `scale: "absolute"` levels. Do the
conversion once, at the zoom the user set the bandwidth, not on every zoom.

### Filtering by weights

`x` and `y` go up together, once per change; `weights` go up on their own. A filter step that
changes only `weights` uploads one f32 per point and nothing else: positions are not repacked, and
the bounds come from `x` and `y`, not from a scan of the weighted rows. A `Float32Array` is uploaded
as it is; `weights` can also be a `GPUBuffer` the host already holds (on deck's device, which `device`
names for a check), bound with no upload at all. After writing into the same buffer, bump
`updateTriggers: { weights }`.

```ts
new DensityLayer({ id, x, y, weights: filterBuffer, device, updateTriggers: { weights: filterVersion }, bandwidth });
```

Measured (`pnpm bench:density-weights`, Dawn on an Apple M2 Max, 1024² grid, a quarter of the
rows weighted 1; medians):

| rows | host work + upload, old (repack `[x, y, w]`) | weights-only upload | splat |
| ---: | ---: | ---: | ---: |
| 1M | 7.8 ms | 0.5 ms | 2.5 ms |
| 10M | 66 ms | 5.9 ms | 18 ms |

A `GPUBuffer` of weights removes the middle column too. The splat still visits every point, but a
weight-0 point now costs only its vertex, not its footprint.

### Positions

`x`/`y` are shorthand for `positions: { x, y }`. `positions` takes any form core's positions
registry (`intraspatial/gpu/spatial/positions`) does, read in place with no repacking:

| Form | Example |
|---|---|
| Columns | `{ x, y }` (MDV) |
| An n×2 or n×3 array | `{ array: obsm, n, cols: 2, order: "C" }` (AnnData `obsm['spatial']`; `"F"` for column-major) |
| Axes already on deck's device | `{ x: { buffer, offset: 0, stride: 2 }, y: { buffer, offset: 1, stride: 2 }, n }` |

Layers given the same arrays (or the same buffer views) share one upload, and the bounds are found
once, on the GPU, unless `bounds` is given. The registry keys on identity, not contents: after
rewriting coordinates in place, set `updateTriggers: { positions: <anything new> }`, or the old
upload and bounds stay in use and the grid is silently wrong. Coordinates are f32; convert f64 in
the loader.

`TcmLayer` takes the same `positions`, and shares the upload with a `DensityLayer` over the same
points.

### Cost

The grid is reused while the view pans within a margin and re-made about every half-octave of zoom.
Because the bounds cover every placed point whatever its weight, a filter that selects a corner of the
data no longer shrinks the grid to that corner; zoomed out the grid is sized to the screen anyway.

## TcmLayer

A topographical correlation map (TCM) between two cell types: Γ_AB(x) is positive where A cells sit
among more B cells than chance (clustered with B), negative where they sit among fewer (excluded
from B). It is drawn as a diverging fill, transparent near 0 by default, with iso-lines on both sides
of 0.

Both types are **weightings of one point set**: a table's x/y, with a weight per point for each type
(0/1 for membership). A layer per pair shares the coordinates and costs two weight arrays.

```ts
new TcmLayer({
  id: "tcm-cd8-tumour",
  x, y,                 // ArrayLike<number>, the layer's own units
  weightsA: isCd8,      // 1 for type A, 0 otherwise; Γ is about where these sit
  weightsB: isTumour,   // 1 for type B
  radius: 100,          // r: how near a B cell must be to count, in the data's units
  sigma: 50,            // Γ's Gaussian σ, in the data's units
  alpha: 5,             // the extreme threshold (the paper's default)
  region: [0, 0, w, h], // where B's expected density is averaged; default: the points' bounds
});
```

**Units are the data's**, as for `DensityLayer`. The statistic is the two-pass render in
`intraspatial/gpu/spatial/tcmRender` (see `docs/cell-stats.md`), so the same caveat applies: an A
cell's mark is sampled bilinearly from a raster (`markCellsPerRadius`, default 8 cells per r), and
that sampling converges fastest for smooth kernels (`kernel`: `TOPHAT`, the paper's disk, is the
default). Γ is rendered only for the view (plus a margin), with the marks only where A cells reach it.
Domains (ρ_B·|disk ∩ W| in place of ρ_B·πr²) are not supported yet.

Deck must be on WebGPU **with `float32-blendable`**: both passes blend into r32float, and unlike
`DensityLayer` there is no compute fallback, so on a device without it (see "Deck setup" above for
how common that is) the layer reports an error and draws nothing.

Each layer renders on deck's own device with a `TcmRenderer` of its own, so any number of TCM layers
coexist. A render is synchronous — it writes, encodes and submits before the update returns — so
nothing is left waiting to be submitted when deck finalizes the layer, and it frees its buffers at
once.

## Volume compositor

Translucent volumes drawn over deck's picture, in one front-to-back march per pixel after deck
has drawn ([ADR-0025](https://github.com/xinaesthete/intraspatial/blob/main/docs/decisions/0025-volume-compositor.md)).
Deck's opaque layers (`ParticleLayer`, `TubeLayer`, …) end each line of sight, so volumes are
hidden behind them and seen in front of them. Translucent deck layers are not merged in.

| Source | Drawn as | At most |
|---|---|---|
| `DenseFieldSource`: one f32 per voxel in a `GPUBuffer`, a box and levels | nested shells, each level its own colour and alpha | 4 fields, 8 levels |
| `ImageVolumeSource`: a multiscale image held in a `BrickAtlas` | glowing, absorbing matter, each channel its own colour, window and opacity | 1 image, 4 channels |

`DeckVolumeCompositor` wires it to one Deck, without a UI framework:

```ts
const volumes = new DeckVolumeCompositor(device, () => deck);
const under: PivotPicker = (pos, viewport) => volumes.pointUnder(pos, viewport)?.position.slice() ?? null;
new Deck({
  ...,
  onAfterRender: volumes.onAfterRender,
  onInteractionStateChange: volumes.onInteractionStateChange,
  // turn and zoom about what is under the pointer, shells and glow included
  controller: { type: PivotOrbitController, getPivot: under, getAnchor: under },
});
element.addEventListener("pointermove", (e) => volumes.pointerMove(e.clientX, e.clientY));
element.addEventListener("pointerleave", volumes.pointerLeave);
volumes.set([{ field, dims, origin, voxel, levels: [{ value: 4, color: [255, 0, 0, 90] }] }]);
```

`set` asks deck for a frame when the sources change (by identity) or the options do (by value). While
the view moves the march runs at half resolution, and one full frame follows once it is still.
`pointUnder` (the first shell, else where the glow is half opaque, else deck's opaque surface) and
`VolumeCompositor.leftOut` (what the last draw had no room for) are for the host's picking and UI.

Options to `set`: `shading`, `maxSteps`, `resolution`, and `scatter` (with `light`), which lets light through the
shells as if they were wax: thin parts glow, thick cores and lobes behind others darken.

OrbitView (non-geospatial coordinates) only. `device` is deck's `GPUDevice`, as for the layers.

## Development

In this workspace, apps resolve `@intraspatial/deck` and `intraspatial` to their `src/` through the
`@intraspatial/source` export condition (see `pnpm-workspace.yaml`), so nothing needs building. The
demo is `playground/density.html`. `pnpm build` emits `dist/` against intraspatial's published
types: run the root's `pnpm build:lib` first.
