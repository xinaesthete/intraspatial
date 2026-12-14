# 3D density

**Status:** design note. 3D density is already **rendered** in a prototype (PR #63, below); what is
not started is the reusable layer. Builds on the [positions registry](positions-registry.md), now
built: it takes `z`, and finds `extent3` on the GPU in the same pass as `extent2`.

**Decision (proposed).** Promote the prototype into a **separate layer**, not a mode of
`DensityLayer`. The registry needs no change for it.

**Why now:** we expect more work with genuinely 3D data, so the registry and the splats are being
shaped for it from the start rather than retrofitted. Xenium is not the main use case: a single
section is nearly flat in z.

## 2D vs 3D

The two layers share the points and differ in everything after them:

| | `DensityLayer` (2D) | 3D density layer |
|---|---|---|
| Field | screen-sized grid, ≤ 4M cells | voxel volume; cost grows with the cube of resolution, so its own memory budget |
| Kernel | Gaussian, σ; density in weight per area | `splatVolume`'s compact `(1 − d²/R²)²`, R; levels mean something else |
| Drawn as | fill, edge, contour lines | a surface at a level (`IsoSurfaceLayer` ray-marches one) |
| Plan | visible rectangle + margin (`fieldPlan`) | the view frustum ∩ the data's support; needs a new plan |

## Already built (PR #63)

| Piece | What it gives |
|---|---|
| `playground/density3d.html` (`density3d/Density3D.tsx`) | the prototype: per-gene density surfaces over a window of transcripts, up to 3 genes at once, with z stretch, relative or absolute levels, and the last surfaces kept on screen while new fields compute |
| `density3d/useVolumeDensity.ts` | the page's hooks: one position buffer for every field, fitting the box, `splatVolume` per field. A 0/1 weight buffer per gene is the prototype's shortcut, not the design (see below) |
| `fold/useMetaballs.ts` | the same splat **every frame**, straight from a simulation's position buffer (metaballs) |
| `splatVolume` | the field on the GPU, direct or via a 3D grid index; already takes a separate `weights` buffer |
| `IsoSurfaceLayer` | draws one level of that field, with depth written |
| `slabLevel` | the field value inside a slab at a given areal density: how a 2D level carries over to a thin section |
| `fieldMaxResident` | relative levels on any buffer |
| Positions registry (`positions.ts`, `axisView.ts`) | shared upload of x, y, z in any layout; `extent3` on the GPU; graph `points` values keyed by lease. The 2D splat and `TcmRenderer` already read `AxisView`s |

## Categories, not a weight buffer per gene

A transcript belongs to exactly one gene. A 0/1 weight buffer per gene costs K × n f32, and because
`splatVolume` gathers, each of the K passes reads every nearby point, nearly all of which add 0.

| Input | Memory | Work for K fields | Use |
|---|---|---|---|
| Weight buffer per field | K × n f32 | K passes over all nearby points | **dense** weights: a cell's expression of each gene |
| **Category code per point + slot table** | n u32 (Xenium's feature code already is one) | **one** pass; each point adds to its slot's sum, or to none | **proposed** for transcripts, K ≤ 4 (one vec4 sum per voxel) |
| Index built per gene (compact by code, then grid index) | that gene's points | ∝ that gene's molecules | many genes, or a rare gene in a large cloud |

Category codes plus a slot table are the default for mutually exclusive membership. Weights stay
for dense values. The same question applies to the 2D layer's transcript case.

## To build

| Piece | Notes |
|---|---|
| Volume plan | which box at which voxel size for this view; snapped and reused within a margin, as `fieldPlan` does. The page fits one box to the whole window today |
| `splatVolume` reads `AxisView`s | the change the 2D splat and `TcmRenderer` have had: x, y, z by offset and stride (`bindAxis`), finiteness checked on the bits |
| `splatVolume` takes categories | a `u32` code per point and a code → slot table; up to 4 fields in one gather |
| The layer | the page's hooks as a layer: registry lease → plan → `splatVolume` → `fieldMaxResident` → the iso march |
| Several levels | built as the [volume compositor](decisions/0025-volume-compositor.md) (phases 1–3): up to 4 fields, nested translucent levels, picking and orbit pivot from the point under the pointer. Driven from `onAfterRender` by a playground hook (`useVolumeCompositor`), not yet a layer. `IsoSurfaceLayer` stays for one opaque level. |

## Related 3D work to pick up

Separate pieces of work, each needing its own note. Listed here because the 3D layer meets each one.

| Work | Today | Where it meets this layer |
|---|---|---|
| 3D transparency | [ADR-0025](decisions/0025-volume-compositor.md) phases 1–3 built: one march after deck over fields and an image, ended by deck's opaque depth; point under the pointer for picking and pivot. Phase 4 (K-fragment buffer for translucent geometry) not started | several density levels at once; density mixed with imagery (`imagevolume.html`) |
| Volume renderer in deck, more channels | in deck: ADR-0025 phase 3, a brick-atlas image (`BrickAtlas`, up to 4 channels, a colour and window each) streamed from OME-Zarr by the playground. One image per draw; the three.js renderer remains | the image and density fields share one march |
| Scene editor in deck (revisit) | three.js playground (`multiImageScene.ts`; see [serial sections](serial-section-alignment-and-multi-viewport.md)) | placing volumes and serial sections in one 3D scene |

## Shared with the 2D layer

The registry and its extents (`extent3` here), weights as their own buffer (typed or `GPUBuffer`,
with `updateTriggers`) for dense values, `scale: "relative" | "absolute"`, and the device rules.
