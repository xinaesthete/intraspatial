---
"intraspatial": minor
---

GPU histogram op (R1 of the region/raster statistics plan).

- `histogram` and `histogramMasked` are new built-in graph ops over a resident raster plane. `rasterPlaneValue(plane)` in `intraspatial/graph` makes a plane a graph source. Outputs are `counts` and `cdf` (u32, rows × bins), `edges` (f32 `[lo, hi]`), `totals` (u32, rows × 4: in range, under, over, non-finite) and `moments` (f32, rows × 4: min, max, sum, mean). With a mask, row 0 is inside and row 1 outside.
- `histogramGpu(plane, { bins, range?, mask? })` in `intraspatial/gpu/spatial` runs it outside a graph and reads back a `HistogramResult`. `histogramResident` writes to caller-owned buffers; `residentRasterPlane` and `denseRasterPlane` describe the input.
- `histogramCpu` in `intraspatial/spatial` is the golden: counts, CDF, totals and edges match the GPU's exactly. `histogramRow`, `histogramQuantile` and `histogramSummary` give the median, IQR and p10/p90 from a row, off the CDF (within one bin width of exact when the two values bracketing a rank share a bin); `exactQuantile` is numpy's linear rule on sorted values.
