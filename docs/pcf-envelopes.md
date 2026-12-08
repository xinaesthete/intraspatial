# Cross-PCF envelopes: nulls, windows, GPU

Status: implemented (2026-12). Code: `src/spatial/pcfEnvelope.ts` (CPU runner, the reference),
`src/gpu/spatial/crossPcfEnvelope.ts` (whole-matrix GPU), `src/spatial/envelope.ts` (global rank
envelope), `src/spatial/domainMorphology.ts` (erosion / dilation).

## What a band means

A global rank envelope around `g_AB(r)` under the **shift null**: B is moved rigidly as a whole, so
each type keeps its own clustering and only their relative placement is randomised. A curve that
leaves the band says "A and B are placed relative to each other in a way that rigid moves of B
rarely produce" — association. It is not the bootstrap CI of `pcfBootstrap.ts`, which says how well
`g` is known; the two must be drawn and read differently.

The label null (shuffle A/B labels over A ∪ B) is kept on the CPU for nested or exchangeable
subsets. For two distinct self-clustered types it tests "are A and B one well-mixed population",
which is trivially false: measured, it rejected 20/20 independent clustered pairs and 89 of the top
90 real pairs. It does not run on the GPU.

## Windows: torus or eroded

| window | shift | what is tested | cost |
| --- | --- | --- | --- |
| rectangle | `torus` (default) | the whole rectangle | wrap seams decorrelate slightly (toward the null) |
| any shape | `erode`, `maxShift = R` | only cells at least R inside the edge | **the edge band is not analysed** |

A torus needs a rectangle. Wrapping round the bounding box of a concave region and clipping to it is
**refused**: each null pattern would be a patchwork with gaps and a varying B count, biased in no
predictable direction.

The eroded-window shift (spatstat `rshift(edge = "erode")`): shifts are uniform in a disc of radius
R, nothing wraps, and both the observed and every null curve are measured on `W ⊖ R` with one set of
edge weights. Every shifted cell scored there came from inside W. The compromise, which every result
carries in `window.caveat` and which should be shown next to the band:

- Association **at the boundary** (margins, invasive fronts) is not tested — those cells are dropped
  from the observed curve too.
- R must exceed the association range or the test loses power; `R ≳ 2·rMax` is a reasonable floor,
  but it is the caller's choice because it trades directly against what is left.
- Thin or very concave tissue may leave little: compare `window.area` with `window.domainArea`.
- A polygon or mask is eroded on a raster, conservatively by up to one pixel diagonal.

## Many pairs

An envelope per ordered pair at α means about α·N(N−1) pairs exit by chance. The matrix result
carries BH q-values over the tested ordered pairs; colour or filter by `q`, not by `exits`.

## The GPU path

One kernel computes every ordered pair for every simulation: each type gets its own shift per
simulation, and pair (a, b) holds a fixed and moves b — one draw of the single-pair null for every
pair at once. Row 0 is the zero shift, so the observed curve comes from the same kernel. Sums are
64-bit fixed point (weight ratios in 16.16, with coarser scales in separate sums for slivers of annuli), so results are bit-for-bit reproducible; the parity test
checks every null curve against the CPU runner given the same shifts.

`pnpm bench:pcf-envelope` on the CI's software Vulkan (lavapipe, i.e. on the CPU): 20,000 cells, 10
types, 99 simulations, 20 bins — the whole 90-pair matrix in about 5–6 s, against an estimated
7–12 s for the CPU runner pair by pair. A real GPU should be far faster; measure in the browser.

## 3D

`edtWorld` is n-dimensional already (tested in 3D), and `gridIndex.ts` / `bucketGrid.ts` take z.
Still 2D: `CellCloud`, `Domain` kinds, annulus clipping (spherical shells in 3D) and the kernel's xy
packing and 3×3 walk. Nothing in the envelope or the nulls is 2D-specific.
