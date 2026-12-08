---
"intraspatial": patch
---

`zonalStatsTiled` overlaps fetching with the rest of the run: a block's chunks are requested for
every raster at once rather than one raster after another, the next block's are requested while
the current one's arrive and are dispatched (new `prefetchBytes` option, default 256 MiB per block,
0 turns it off), and the label pre-scan reads 16 chunks at a time. New `signal` option cancels a
run; `Loader.getChunk` takes an optional `{ signal }`, which loaders may ignore.

`TileCache` gains `pin` and `unpin`: a pinned key is never evicted by the byte ceiling, and the
last `unpin` trims back to it. `zonalStatsTiled` pins each block's chunks until the block is
visited, so a small cache whose `dispose` destroys device buffers cannot free a tile still in use.
