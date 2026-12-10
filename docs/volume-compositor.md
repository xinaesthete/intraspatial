# Volume compositor

**Status:** design note, 2026-12-10. Not started; the shape is for review. Not an ADR.

**Decision (proposed).** Composite after deck, not inside it. Deck draws as it does now. Opaque
layers write the canvas depth, and a pass of ours then reads that depth on the same device. That
pass is one front-to-back march over every volumetric source, and it ends each ray at the opaque
depth. Do not use deck Effects on WebGPU. The spike below supports this.

## The spike: what deck and luma expose

Page `playground/depthspike.html` (prototype, throwaway): a lattice of `ParticleLayer` spheres,
which write `frag_depth`, on the page's one device. A probe pass loads the depth, counts the covered
pixels and tints the picture by depth.

| Route | Result | Why |
|---|---|---|
| A. deck `Effect` with `postRender` | **Fails.** Nothing drawn, and the device reports: *Attachment state of [RenderPipeline "spike-particles-…"] is not compatible with [RenderPassEncoder …]* | Any effect with `postRender` sends the layers into deck's own buffers, which are **colour only** (`rgba8unorm`, no depth): `@deck.gl/core/dist/lib/deck-renderer.js:101-121`. A layer that writes depth no longer matches the pass. `PostProcessEffect`'s shaders are also GLSL templates (`effects/post-process-effect.js:59-81`). |
| **B. After deck, read the canvas depth** | **Works.** 197,025 px covered, depth 0.924–0.944, tint lines up with the spheres, no errors | `device.getDefaultCanvasContext().getCurrentFramebuffer().depthStencilAttachment` is a `depth24plus` texture with usage `RENDER_ATTACHMENT \| TEXTURE_BINDING`: `@luma.gl/webgpu/dist/adapter/webgpu-canvas-context.js:173-188`. Deck submits each layer pass before `onAfterRender` (`passes/layers-pass.js`, `submitEachRenderPass`). |
| C. Deck into our framebuffer (`_framebuffer`) | **Works.** Same numbers as B | `Deck.props._framebuffer` becomes the layers' target (`lib/deck.js:1205`). luma creates a framebuffer's depth with `SAMPLE` usage (`@luma.gl/core/.../framebuffer.js:98-105`). Costs: a private prop, plus our own resize and present. |

Constraints that follow:

| Fact | Consequence |
|---|---|
| The canvas colour texture is `RENDER_ATTACHMENT` only (`webgpu-canvas-context.js:70-72`) | The pass that composites onto the canvas is a fragment pass with `loadOp: "load"`. A compute march writes its own texture, which is then blitted. |
| WebGPU won't sample a depth texture in a pass that writes it (deck's layers share one pass per viewport, depth writes on) | The compositor cannot be a deck layer drawn last. It has to be a pass after deck. |
| `depth24plus` cannot be copied to a buffer | For picking, the compositor writes its own `r32float` depth and reads one texel at the cursor. |
| A `Deck` with several views shares one canvas depth | March per viewport, inside its rectangle, with that viewport's matrices. |
| Reusing one layer instance in a remounted Deck carries the old Deck's destroyed buffers | A spike bug that cost time. Make new layer instances per Deck. |

Keep C in reserve for an offscreen target (HDR, or one Deck feeding several outputs). B needs
nothing private.

## The march

One pass per viewport. For each pixel: march from the near plane to `min(opaque depth, far)`, front
to back. Sample every source whose box the ray crosses, merge in the translucent fragments (below),
and stop once the accumulated alpha is about 1.

### Sources

Every source has a world→box transform, a sampler and a mode.

| Source | Sampler | Channels | Phase |
|---|---|---|---|
| Dense field (`splatVolume`, metaballs) | f32 storage buffer, trilinear in WGSL (what `IsoSurfaceLayer` samples now) | 1 | 1 |
| Several densities at once (category slots, see [3D density](density-3d.md)) | one `vec4` per voxel | ≤ 4 | 1 |
| Imagery volume (OME-Zarr) | brick atlas + page table, ported from `playground/src/datasource/volumeRenderer.ts` (three.js, R8, one channel) | N, one colour and transfer function each | 3 |
| Brick-atlas density (large or sparse fields) | same as imagery | ≤ 4 | later |

The atlas + page table is the common form; a dense grid is the atlas with one brick.

### Modes

| Mode | Per step | Opacity | Use |
|---|---|---|---|
| Iso | sign change of `value − level` between steps, refined by interpolation | the level's alpha (1 = opaque surface) | density levels; several levels of one field give nested translucent shells |
| Emission/absorption | transfer function `value → (rgb, σ)` | `1 − exp(−σ·Δs)` | imagery; soft density clouds |

### Depth out

| Consumer | What it gets |
|---|---|
| Other layers in the frame | Nothing new: deck has already drawn. Opaque geometry is always tested against the march. |
| Picking (world point under the cursor) | the compositor's `r32float` depth at the first sample where accumulated alpha passes 0.5, read at the cursor and unprojected with the viewport |
| Camera (orbit pivot) | the same reading, given to `PivotOrbitController`'s `getPivot` |
| Canvas depth | optionally written too (`frag_depth`), for anything drawn after the compositor |

### Geometry

| Geometry | How it enters | Notes |
|---|---|---|
| Opaque (`ParticleLayer`, `TubeLayer`, an opaque `IsoSurfaceLayer`) | draws in deck as now; its depth ends the ray | proved by the spike (route B) |
| Translucent (trails, `TraceLayer`, history) | draws in deck into a **K-fragment buffer**: per pixel, the nearest K (depth, premultiplied rgba) in a storage buffer, colour writes off. The march merges them at their depths | WBOIT can't interleave with volumes. Fragments behind the final opaque depth are dropped in the march. Memory W·H·K·8 B: about 67 MB at 2 Mpx and K = 4 |

## Phases

| Phase | Builds | Done when |
|---|---|---|
| 1. Several dense fields | the after-deck pass and the march over N dense sources, iso mode with several levels, ending at the canvas depth | 3D density shows 2–4 genes, or nested levels of one gene, in one view, translucent and correctly hidden by spheres |
| 2. Depth route | `r32float` depth, readback at the cursor, picking and pivot, multi-view viewports | clicking a translucent surface gives its world point; orbit turns about it |
| 3. Atlas source | port the three.js brick atlas + page table into the march, with N channels and emission/absorption | an OME-Zarr volume and a density field in the same march, on deck |
| 4. K-fragment buffer | the translucent-geometry path for trail layers | trails seen through and inside volumes in the right order |

## Open questions

| Question | Leaning |
|---|---|
| Where the compositor lives | a `VolumeCompositor` in `@intraspatial/deck`, driven from `onAfterRender` (a hook in the playground), with sources registered by id. Not a deck layer, since it can't be one (above) |
| Camera for the march | deck's `Viewport` matrices, inverted; check that they reproduce `IsoSurfaceLayer`'s depth exactly (not yet tested) |
| `IsoSurfaceLayer` | stays for one opaque level; phase 1 may make it a compositor source |
| Pass order with deck picking | deck's picking pass does not see the compositor; picking volumes goes through phase 2's depth |
