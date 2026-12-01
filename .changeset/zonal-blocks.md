---
"intraspatial": patch
---

`zonalStatsTiled` visits chunks in blocks (new `blockChunks` option, default 1024 px a side), so its
kernels run once per block instead of once per chunk: 2.2–2.6× faster on SIMBA's TNBC patch grids.
Channels that share a support list share one mask per block.
