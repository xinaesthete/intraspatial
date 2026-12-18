# @intraspatial/deck

## 0.5.1

### Patch Changes

- Updated dependencies [8fe0149]
- Updated dependencies [7d98385]
  - intraspatial@0.10.0

## 0.5.0

### Minor Changes

- 9295afd: A volume compositor (ADR-0025): translucent volumes drawn over deck in one march after each frame,
  ended by deck's opaque depth. `VolumeCompositor` draws up to four dense fields as nested shells and
  one multiscale image (`BrickAtlas`, up to four channels) as glow, with a lower-resolution preview,
  empty and dark bricks skipped, and a step sized to the brick at each point. `DeckVolumeCompositor`
  wires it to a Deck: frames, preview while moving, and the point under the pointer for picking and
  `PivotOrbitController`. `leftOut` reports what a draw had no room for. `scatter` (with `light`) lets light through the shells as if they were wax: thin parts glow, thick ones darken.
  
  `PivotOrbitController` turns about the point under the pointer where the button went down, not
  where the drag was recognised.

### Patch Changes

- Updated dependencies [9d10961]
  - intraspatial@0.9.0

## 0.4.0

### Minor Changes

- c628bfe: A per-device positions registry, `intraspatial/gpu/spatial/positions`: `leasePositions` takes
  columns, an n×2 or n×3 array in either order, or axes already on the GPU, uploads arrays once per
  device, and finds their 2D and 3D extents on the GPU when first asked. Leases of the same source
  share one buffer and one extent; `invalidatePositions` announces an in-place rewrite.
  
  `splatDensityResident` takes `{ x, y }` axis views (buffer, offset, stride) as well as one packed
  buffer, so no layout is repacked.
  
  `DensityLayer` takes `positions` (any registry source; `x`/`y` remain as shorthand) and leases its
  points from the registry, so layers over the same coordinates share them, and its bounds come from
  the GPU instead of a host scan. `updateTriggers: { positions }` announces an in-place rewrite.
  
  `TcmLayer` takes `positions` too, sharing the lease with any `DensityLayer` over the same points.
  `TcmRenderer`'s `ResidentPoints.points` may be `{ x, y }` axis views, and the render now leaves out a
  point with a non-finite coordinate itself. `packTcmWeights` packs the two weightings alone.
  
  Graph `points` values: `pointsPositions(value)` (from `intraspatial/graph`) gives a resident points
  value's axes for `leasePositions` (`[x, y]`, or `[x, y, z]` for vec3 points; other layouts are refused), keyed by the value's lease rather than its buffer, and the buffer
  pool calls the new `forgetPositions` when the lease comes back, so a reused buffer never carries the
  previous value's extents.

### Patch Changes

- Updated dependencies [c628bfe]
  - intraspatial@0.8.0

## 0.3.0

### Minor Changes

- cab0652: `DensityLayer`: a change to `weights` alone uploads only the weights. Positions are packed once per
  `x`/`y` change, and the bounds now come from them (every placed point, whatever its weight) rather
  than from a scan of the weighted rows. `weights` may also be a `GPUBuffer`, bound with no upload,
  with an optional `device` prop to check it against and `updateTriggers: { weights }` to announce an
  in-place rewrite; `maxWeight` sets the fallback splat's scale for such a buffer. A weight-0 point
  now costs only its vertex in the blend splat.
  
  `splatDensityResident` takes `weights`, a buffer of one f32 per point read in place of any in
  `points`. Both splat paths now leave out a non-finite weight and a point with a non-finite
  coordinate, checked on the bits on the GPU.

### Patch Changes

- Updated dependencies [cab0652]
  - intraspatial@0.7.0

## 0.2.2

### Patch Changes

- Updated dependencies [743f789]
  - intraspatial@0.6.0

## 0.2.1

### Patch Changes

- Updated dependencies [a4816c2]
- Updated dependencies [f336814]
- Updated dependencies [ab66b99]
  - intraspatial@0.5.0

## 0.2.0

### Minor Changes

- 258176d: Chain views on deck's WebGPU path.
  
  - `TubeLayer`: an ordered chain of particles as an extruded tube, or with a `profile` as a protein-style cartoon (ribbons and arrows), eased between profiles. `cartoonProfile` builds the profile from a list of `ChainStructure` spans; `tubeProfile` exports the profile packing.
  - `SurfaceLayer`: a lit mesh over particles from an index list.
  - `TraceLayer`: the paths particles took, or the sheet a chain sweeps through time, from a `PositionHistory` ring of position snapshots filled by device copies (`traceSlot` finds a snapshot by age).
  - `bondFaces` (spring model): the triangles closed by bonds, for `SurfaceLayer`.
- 647a3e0: Particle views on deck's WebGPU path, drawing straight from a simulation's buffers.
  
  - `ParticleLayer`: spheres (impostors that write depth) from a buffer of positions, coloured by category through a palette. Species and radius come from a per-particle attribute buffer or from separate `radii`; a buffer may be given as a function, asked for at every draw, so a simulation's ping-pong buffers can be bound.
  - `BondLayer`: a line for each bond in a slot table (`K` `vec4u` slots per particle), coloured by bond kind.
  - `categoricalColors`, `hueRamp`, `packPalette`, `syncPalette`: palettes as the layers read them. `CATEGORY_WGSL` and `BOND_WGSL` are the shader pieces they share.
  - `SpringsGpu` exposes `attrs` and `slots` for a renderer to bind (`ATTR_FLOATS`, `ATTR_SPECIES`, `ATTR_RADIUS` give the layout), and `uploadTopology` sends a host edit of the bond table without touching positions. `createSpheroidGpuRunner` takes `hostCurrent: false` to skip the download after each advance, and returns its `gpu` and a `synced` count.
- cd8c95d: `PivotOrbitController`: deck's orbit controller, turning about a point the page picks instead of the view's target.
  
  - `getPivot(pointer, viewport)` returns the world point a drag turns about (usually the thing under the pointer); null falls back to deck's own behaviour. `getAnchor` does the same for zoom and pan, so the point under the pointer stays under it at its own depth.
  - `nearestPoint(positions, pointer, viewport, options)` finds the point nearest the pointer on screen in a packed position array, nearest the camera on ties.
  - `anchorUnder(positions, pointer, viewport, options)` gives the world point under the pointer at the nearest point's depth, which is what `getAnchor` should return. Points out of view (behind the camera, or past the near or far plane) are never picked.
- 21a7133: A 3D density field from points, and a deck layer that draws its surfaces.
  
  - `intraspatial/gpu/spatial`: `createSplatVolume` / `splatVolumeResident` fill a voxel buffer on the GPU with the kernel density of a point buffer (`(1 - d²/R²)²` within radius R). Small clouds are summed directly; from 2,048 points the points are first bucketed into the 3D grid index and each voxel reads only the 27 cells around it, with the same result. An optional `weights` buffer gives each point its own weight (a cell's expression of a gene, or 0 to leave a point out).
  - The 3D grid index accepts point buffers with more than three floats per point (`stride >= 3`).
  - `@intraspatial/deck`: `IsoSurfaceLayer` draws the surface where a voxel buffer crosses a level, by marching a ray per pixel. It writes depth, so it intersects other layers correctly. `sharedDeviceAdapter` lets Deck draw on a `GPUDevice` that already exists (luma 9.4 cannot attach one), so the field can be computed and drawn on one device. `@luma.gl/webgpu` is now a peer dependency.
- b8b6d9e: `TcmLayer`: a topographical correlation map between two cell types (`weightsA`, `weightsB` over one point set), drawn as a diverging field on deck's WebGPU device. Needs `float32-blendable`; without it the layer reports an error and draws nothing.

### Patch Changes

- Updated dependencies [65f6f15]
- Updated dependencies [129f106]
- Updated dependencies [258176d]
- Updated dependencies [129f106]
- Updated dependencies [f3154a8]
- Updated dependencies [2238112]
- Updated dependencies [a95e4ba]
- Updated dependencies [647a3e0]
- Updated dependencies [b56e125]
- Updated dependencies [dd97e2b]
- Updated dependencies [3731ac1]
- Updated dependencies [1d3cf02]
- Updated dependencies [21a7133]
- Updated dependencies [7e7e10b]
- Updated dependencies [b8b6d9e]
- Updated dependencies [b5bf639]
  - intraspatial@0.4.0

## 0.1.3

### Patch Changes

- Updated dependencies [35fd282]
  - intraspatial@0.3.0

## 0.1.2

### Patch Changes

- Updated dependencies [b9cf5ae]
- Updated dependencies [b9cf5ae]
- Updated dependencies [3a20a06]
- Updated dependencies [15635f9]
  - intraspatial@0.2.0

## 0.1.1

### Patch Changes

- 5069626: `DensityLayer`: replacing or removing a layer while its splat is in flight no longer destroys buffers that splat still uses ("[Buffer] used in submit while destroyed"). Buffers a splat holds are retired at finalize and freed when it settles, and a finalized layer submits no further work. Its GPU buffers are labelled `<layer id>:field`, `:max`, `:points` and `:ramp`, so a device error names the layer.
- Updated dependencies [d78900d]
- Updated dependencies [5069626]
  - intraspatial@0.1.1
