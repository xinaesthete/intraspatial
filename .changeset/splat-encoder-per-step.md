---
"intraspatial": patch
---

`splatDensityResident` records its splat, copy and de-pad on separate labelled command encoders (`splatDensity:resident`, `splatDensity:copy`, `splatDensity:depad`), submitted together in the same order. A device error now names the step that failed. The GPU work is unchanged.
