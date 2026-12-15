---
"intraspatial": patch
---

`getDevice()` now requests the adapter's own `maxStorageBufferBindingSize` and `maxBufferSize` (floored to powers of two, the binding at most half the buffer so grow-by-doubling pools stay legal, capped at 2 GiB and 4 GiB; `bufferLimits`: 1 GiB per binding on Dawn) instead of WebGPU's 128 MiB / 256 MiB defaults, so a zonal histogram of 33,808 regions × 1,024 bins (132 MiB) no longer fails. An adopted device keeps its owner's limits. Limit errors from `checkBindingSize`, `sized` and `leasePositions` now give sizes in readable units ("needs 132 MiB in one GPU buffer, over this device's 128 MiB storage binding limit") with advice an app user can act on; code matching the old text (`maxStorageBufferBindingSize of …`) should match "storage binding limit" or "buffer size limit". New helpers: `formatBytes`, `formatByteSizes`.
