---
"intraspatial": patch
---

Grow-only buffer pools no longer double into a buffer past the device's `maxBufferSize` (#106). `readBackBytes`' staging, the scan pools (`ensureBuf`) and the other doubling pools in `intraspatial/gpu` now grow through `grownSize`, which clamps doubling at the limit and refuses a request past it with a readable message. Before, two readbacks just over half the limit (1 GiB + 4 B, then 1 GiB + 8 B on Dawn) asked for staging past the limit and the read failed. `BufferPool.lease` gives a length whose power-of-two bucket would pass the limit a buffer of its own size, and refuses one past the limit. `ZonalAccumulator`'s snapshot reads its parts back separately when together they would not fit one buffer. New exports: `checkBufferSize`, `grownSize`, `snapshotGroups`.
