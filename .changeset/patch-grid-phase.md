---
"intraspatial": minor
---

`patchGrid` takes an optional lattice `phase` (per axis, in `[0, stride)`) that moves each component's grid back from its bounding box; phase 0 is SIMBA's grid, unchanged. `axisStarts` and `patchCandidates` take the phase too, and `PatchGrid` reports it as `phasePx`.
