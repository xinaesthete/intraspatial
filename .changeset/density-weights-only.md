---
"intraspatial": minor
"@intraspatial/deck": minor
---

`DensityLayer`: a change to `weights` alone uploads only the weights. Positions are packed once per
`x`/`y` change, and the bounds now come from them (every placed point, whatever its weight) rather
than from a scan of the weighted rows. `weights` may also be a `GPUBuffer`, bound with no upload,
with an optional `device` prop to check it against and `updateTriggers: { weights }` to announce an
in-place rewrite; `maxWeight` sets the fallback splat's scale for such a buffer. A weight-0 point
now costs only its vertex in the blend splat.

`splatDensityResident` takes `weights`, a buffer of one f32 per point read in place of any in
`points`. Both splat paths now leave out a non-finite weight and a point with a non-finite
coordinate, checked on the bits on the GPU.
