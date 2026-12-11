---
"intraspatial": minor
"@intraspatial/deck": minor
---

A per-device positions registry, `intraspatial/gpu/spatial/positions`: `leasePositions` takes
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

