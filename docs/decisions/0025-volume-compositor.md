# ADR-0025 — Volume compositor: translucent volumes composited after deck

Status: **accepted** (2026-12-10; agreed after the depth spike, promoted from a design note the day
phase 1 started).
Implementation: phases 1–3 built. `packages/deck/src/VolumeCompositor.ts` (`VolumeCompositor`,
`compositeAfterDeck`, `readPointAfterDeck`), `packages/deck/src/compositorWgsl.ts` (the march),
`packages/deck/src/BrickAtlas.ts`, `packages/deck/src/DeckVolumeCompositor.ts` (the wiring to one
Deck: frames, preview while moving, readings under the pointer), with tests beside each; playground
hook `playground/src/deck/useVolumeCompositor.ts` (a thin React wrapper), used by `density3d.html` ("Surfaces: translucent
shells") and `imagevolume.html` (an OME-Zarr image with a field's shells). The spike's page was removed once phase 3 was built; its code is in the history of `playground/src/depthspike/`.

**Decision.** Composite after deck, not inside it. Deck draws as it does now. Opaque
layers write the canvas depth, and a pass of ours then reads that depth on the same device. That
pass is one front-to-back march over every volumetric source, and it ends each ray at the opaque
depth. Do not use deck Effects on WebGPU. The spike below supports this.

## The spike: what deck and luma expose

Page `playground/depthspike.html` (prototype, throwaway, since removed): a lattice of `ParticleLayer` spheres,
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
| deck places a viewport bottom-up, as for WebGL (`passes/layers-pass.js:362-374`, `getGLViewport`), and hands that to WebGPU's top-down `setViewport` unchanged | The march takes the same rectangle, `[x·r, H − (y + h)·r, w·r, h·r]`, or its shells sit a pixel off deck's surfaces (seen with fractional CSS sizes). For a view not at the top of the canvas, deck's rectangle is mirrored; matching it keeps the march on whatever deck drew |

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
| Several densities at once (category slots, see [3D density](../density-3d.md)) | one `vec4` per voxel | ≤ 4 | 1 |
| Imagery volume (OME-Zarr) | brick atlas + page table, ported from `playground/src/datasource/volumeRenderer.ts` (three.js, R8, one channel) | ≤ 4, one colour and window each | 3 (built) |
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
| Picking (world point under the cursor) | the compositor's `rgba32float` point texture: per pixel, where the first shell met is (and which level), else where deck's opaque surface is. One texel read back at the cursor. As built in phase 2; first planned as an `r32float` depth where alpha passes 0.5, but the first shell is what a click on a translucent surface means, and a world point needs no unprojecting |
| Camera (orbit pivot) | the same reading, given to `PivotOrbitController`'s `getPivot` and `getAnchor` |
| Canvas depth | optionally written too (`frag_depth`), for anything drawn after the compositor |

### Geometry

| Geometry | How it enters | Notes |
|---|---|---|
| Opaque (`ParticleLayer`, `TubeLayer`, an opaque `IsoSurfaceLayer`) | draws in deck as now; its depth ends the ray | proved by the spike (route B) |
| Translucent (trails, `TraceLayer`, history) | draws in deck into a **K-fragment buffer**: per pixel, the nearest K (depth, premultiplied rgba) in a storage buffer, colour writes off. The march merges them at their depths | WBOIT can't interleave with volumes. Fragments behind the final opaque depth are dropped in the march. Memory W·H·K·8 B: about 67 MB at 2 Mpx and K = 4 |

## Phases

| Phase | Builds | Done when | Status |
|---|---|---|---|
| 1. Several dense fields | the after-deck pass and the march over N dense sources, iso mode with several levels, ending at the canvas depth | 3D density shows 2–4 genes, or nested levels of one gene, in one view, translucent and correctly hidden by spheres | **built** (below) |
| 2. Depth route | point texture, readback at the cursor, picking and pivot | clicking a translucent surface gives its world point; orbit turns about it | **built** (below) |
| 3. Atlas source | port the three.js brick atlas + page table into the march, with N channels and emission/absorption | an OME-Zarr volume and a density field in the same march, on deck | **built** (below) |
| 4. K-fragment buffer | the translucent-geometry path for trail layers | trails seen through and inside volumes in the right order | not started |

### Phase 1 as built

| Piece | What it does |
|---|---|
| `VolumeCompositor.draw(target, views, sources)` | raw WebGPU, on the fields' own device: one fragment pass per view, scissored to its rectangle, blended (premultiplied) over `target.color`, each line of sight ended by `target.depth` |
| Sources | up to **4** dense f32 fields, and up to **8** levels across them, each with a colour and an opacity. Fields with the same box (dimensions, origin, voxel) share it |
| Prepare (compute, every draw) | each box's fields are copied into the channels of one `rgba16float` 3D texture: one filtered read samples them all. Each 8³ brick's range per channel (lowest, highest, over the voxels it interpolates) goes into an `rgba32float` texture |
| March | half a voxel of the finest field crossed. At each step every box is sampled; a level crossed since the last step is a shell, and shells met in one step are taken nearest first. Outside its box a field is 0, so box faces close cut shells. Lit from the viewer, two-sided |
| Skipping | where no level lies in the range of the brick the line is in, in any box, the line jumps to just short of the nearest brick face (or box) and steps across it. Inside a brick that holds a level, it checks again only on leaving that brick |
| Light through shells (`scatter`, added after phase 3) | a lamp fixed to the view (default upper left and behind). From each shell met, 8 samples toward the lamp over 3 × `scatter` voxels count how far the path runs inside the level (soft over a tenth of it); the shell's shade is scaled by 0.25 + 0.9 · exp(−inside / `scatter`). Thin lobes glow, thick cores and lobes behind others darken. Not scattering in the medium: no blur of light along the surface. Cost: field alone 35 → 43 ms, image and field 81 → 85 ms (benchmark view). GPU test: a slab 4 voxels deep lets more light through than one 20 deep; lit from the front instead, the thick slab's face is bright |
| Preview (`resolution` < 1) | the march runs into an `rgba16float` texture at that fraction of the size, each pixel reading deck's depth at the middle of its block. A second pass stretches it (filtered) over the target. Soft, and shells bleed about one preview pixel over opaque edges |
| `compositeAfterDeck` | for `onAfterRender`: the canvas's colour and depth, deck's viewports and their rectangles (above) |
| `DeckVolumeCompositor` (first `useVolumeCompositor` in the playground, now its thin wrapper) | the compositor for one Deck, and a `deck.redraw` when the sources change (deck cannot see them). From `onInteractionStateChange`: preview at 0.5 while the view moves, then a full frame once it has been still for 200 ms |

Checked:
- **GPU test** (Dawn): an orthographic view through a radial field. It checks the opacity of one and
  of two walls, the line ending at the depth (between the walls, behind, in front), nested levels,
  two fields met in order, and a view's rectangle. Breaking the depth cut fails it. The preview at
  0.5 matches the full draw at the centre, keeps the depth cut and its view's rectangle, and covers
  the same total opacity within 5%. Breaking its pixel mapping fails it.
- **Skipping and packing:** tests for a shell that leans into an empty neighbouring brick (both
  sides), a box entered after a jump, the third field of a shared box, and two boxes. Removing the
  brick apron (either side), landing past the face, ignoring the second range texel, or never
  holding each fail one. Mutation testing found that a line parallel to an axis never jumped: the
  brick exit divided by a tiny number came out hugely negative.
- **Frame cost** (Dawn; one 1022×1378 perspective view, 3 sparse blob fields of 160×160×38 sharing
  a box, 6 levels; old and new runs interleaved). The gain comes in about equal parts from the
  textures with skipping, and from packing:

  | | before | now |
  |---|---|---|
  | full resolution | 49 ms | 21 ms |
  | preview at 0.5 | 17 ms | 9 ms |
- **Camera agreement on the page:** the compositor was drawn over the opaque `IsoSurfaceLayer`s at
  the same field. At 1.02× the level its shells sit hidden inside the opaque surfaces everywhere, and
  at 0.98× they cover them exactly. Before the viewport fix, 1.02× showed a band along every lower
  edge.

### Phase 2 as built

| Piece | What it does |
|---|---|
| Point target | the march writes a second, unblended `rgba32float` target the size of what it marches: the first shell's position with w = 1 + its level, else deck's opaque surface (unprojected from its depth) with w = −1, else 0 |
| `readPoint(x, y)` | copies one texel of the last draw's points to a mapped buffer: `{ position, shell?: { source, level } }` or null. Null too when the last draw drew nothing (no levels) |
| `readPointAfterDeck(compositor, viewport, pos)` | the same for a pointer position as deck's controllers give it, mapped through deck's viewport rectangle (above) |
| `DeckVolumeCompositor` (first in the playground's `useVolumeCompositor`) | reads under the pointer on every move and after every frame, one reading at a time, resolving the pointer against the frame's views; a reading begun before a frame or the pointer leaving is dropped. `pointUnder(pos, viewport)` answers deck's synchronous pickers from the readings since the last frame, in that view: the nearest, as it is if taken within 2 px of `pos`; within 24 px, **an estimate**: the point on the line under `pos` at that reading's depth; else null. `readUnder(clientX, clientY)` reads at once, for a click |
| Density page | pivot and anchor: the point under the pointer, else the nearest molecule as before. A click names the gene and level of the shell under it |

Checked:
- **GPU test:** the first of two nested shells under a pixel (its source and level, its depth within
  half a step), an opaque surface in front of both, nothing in a corner, and a preview's coarser
  pixels. Taking the last shell instead of the first, or a box number for the source, fails it.
- **On the page:** a click on a green shell names TCIM; on empty space, nothing. Put through deck's
  viewport, the point read after a turn projects 0.8 px from the pointer.
- **Where a turn starts:** deck starts a rotation at `panstart`, once the pointer has moved far
  enough to be a drag, and at that position. `PivotOrbitController` now picks the pivot where the
  button went down (the position less the event's `deltaX`/`deltaY`), for molecules as for shells.
  A unit test drives a `panstart` through it; on the page, the point under the press stayed on its
  pixel (to 0.3 px) through a 16° turn.

### Phase 3 as built

| Piece | What it does |
|---|---|
| `BrickAtlas(device, layout)` | one image's bricks on the device: a 3D texture of slots (`r16float`, `rg16float` or `rgba16float` by channel count), a page table (`rgba8uint`, one texel per level-0 brick: slot; level drawn + 1 and the level asked for, four bits each) and each slot's highest value per channel (`rgba32float`). `put(id, data, extent)` converts to f16 on the host and pads short bricks by repeating the edge. `show(ids)` draws each brick as itself or its nearest held ancestor; the coarsest level is never evicted, other bricks least recently shown first |
| Level mapping | level L's voxel is 2^L of level 0's on every axis, so brick (L, x, y, z) covers level-0 bricks x·2^L … (x + 1)·2^L − 1. Unlike the three.js renderer, bricks are not stretched to a full brick at the volume's edge, so the mapping is exact at every level |
| `ImageVolumeSource` | `{ atlas, origin, voxel (per axis), channels: { window, color, opacity }[] }`, passed among the sources. At most one per draw |
| March | per step: the page table names the brick, the atlas is sampled within it (clamped half a voxel inside: no apron, so faint seams). Each channel's opacity per unit length is `opacity × clamp((v − low) / (high − low))`; their colours mix by opacity, and a step of length dt absorbs `1 − exp(−σ·dt)`. Glow is laid after the shells of the same step |
| Adaptive step | each step is half a voxel of the finest brick at the point that can show something: a field brick holding a level, or an image brick that glows (its own level). Taken where the line could not jump, so dark and empty space still jumps; the step across a face after a jump is the finest anywhere on the line. A coarse brick's step is not cut at its face, so it can run one coarse step into a finer brick |
| Skipping | the region of the brick the view asked for is dark if nothing is drawn there or the drawn brick's highest values are all at or below the low ends; the line jumps it like an empty brick of a field. Checked and jumped by that region (every cell of it holds one entry), not by level-0 cell. Not by the drawn brick's region: an ancestor standing in may also cover cells that show finer bricks |
| Point texture | w = 9 where the glow first makes the pixel half opaque before any shell: `readPoint` returns `{ position, cloud: { source } }`. The point is solved within its step, as if the glow were even along it |
| Page (`imagevolume.html`, prototype) | Punch1 (3101×2376×6822, 2 channels, HTJ2K) streamed as 64×64×32 bricks cut from the store's 512×512×32 chunks (the last six decoded chunks kept per channel). `selectWithinBudget` over the bricks, budget the atlas's 256 slots (128 MiB) less the coarsest level, nearest first through `LoadScheduler`. The shells are channel 1's coarsest level, resampled on the GPU onto cubes and softened. `PivotOrbitController` turns about the point under the pointer |

Checked:
- **GPU tests:** two channels glowing through a uniform image (opacity `1 − exp(−1.5)`, colour split 2:1)
  and ended at deck's depth; each brick read from its own slot, with level 1 standing in (values that
  vary across the brick, so the level's scale is checked); a bright brick among dark ones with
  skipping on; a field's shells inside the glow, and the readback giving the shell or the cloud,
  whichever is met first (the glow's point to 0.005 within a step of 0.0625); a dark ancestor
  standing in around a bright finer brick, which must not be jumped whole. Mutations caught: jumping
  the drawn brick's region instead of the one asked for, ignoring the level's scale, never glowing (skipping
  everything), no cloud readback, no image span, no ancestor fallback, swapped channel colours.
- **On the page:** Punch1 streams in at level 4 for the whole column (168 bricks) and level 3 when
  zoomed in; the shells show inside the glow. A click names the faint shell over the column, and,
  with the shells off, the image's glow. A click must follow a hover: the reading under the pointer
  is asynchronous.
- **Step length** leaves no mark on the picture (each step's absorption uses its own length), so it
  is checked by the benchmark below, not a test.
- **Frame cost** (Dawn; one 1022×1378 perspective view of a Punch1-shaped image, two channels, and
  a 138×75×304 field with 2 levels; field alone 35 ms). "Level 4": 168 level-4 bricks. "Mixed": the
  same, with 84 level-3 bricks over the part nearest the eye. Stepping by level 0's voxel first cost
  191 ms for level 4's image alone, capped at 1024 steps per pixel.

  | | step by finest level drawn | adaptive step | + regions |
  |---|---|---|---|
  | level 4, image | 56 ms | 62 ms | 42 ms |
  | level 4, both | 107 ms | 118 ms | 78 ms |
  | mixed, image | 108 ms | 64 ms | 44 ms |
  | mixed, both | 206 ms | 123 ms | 84 ms |
  | mixed, both, preview at 0.5 | 73 ms | 44 ms | 28 ms |

  Adaptive steps hold the cost to that of the coarse level, whatever finer bricks arrive. Checking
  by region rather than level-0 cell then saves a third: a level-4 brick was rechecked at every one
  of its level-0 cells' faces.

Known limits of phase 3: one image per draw, four channels; no apron, so brick faces can show as
faint seams; a step can overrun a coarse brick's face into a finer one by one coarse step; the
page table is rebuilt and uploaded whole on any change (1.6 MB for Punch1); 128 MiB of atlas holds
level 4 of the whole column, so finer levels arrive only when zoomed in.

Known limits of phase 1: steps are linear (a line of sight grazing a shell between two steps misses
it; `IsoSurfaceLayer`'s refinement is not ported). A full frame still
costs about 20 ms on that view. Fields are held as f16 in the textures, and filtering weights are
the GPU's (about 1/256 of a voxel). The march uses deck's `viewProjectionMatrix` directly, so it is right for views
whose common space is the layers' coordinates (OrbitView, default coordinate system), not for
geospatial ones.

## Open questions

| Question | Leaning |
|---|---|
| Where the compositor lives | settled: `VolumeCompositor` in `@intraspatial/deck`, driven from `onAfterRender` by `DeckVolumeCompositor`, which needs no UI framework. Sources are passed per draw, not registered; `leftOut` reports what a draw had no room for |
| Camera for the march | settled: deck's `viewProjectionMatrix`, inverted in doubles; agrees with `IsoSurfaceLayer` (phase 1 checks) |
| Frame cost | measured (above); the preview covers moving the view. With an image and a field, full frames are about 80 ms (preview 28 ms) after the adaptive step and region checks. Next lever: a coarser step where the pixel is already mostly opaque. Further levers if needed: prepare only when a field changes (it runs every draw, as a source's buffer may be rewritten in place), larger steps inside bricks far from any level |
| `IsoSurfaceLayer` | stays for one opaque level; phase 1 may make it a compositor source |
| Pass order with deck picking | settled: deck's picking pass does not see the compositor; picking volumes goes through phase 2's point texture |
