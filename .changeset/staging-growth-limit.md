---
"intraspatial": patch
---

Grow-only GPU buffer pools, readback staging included, no longer double past `maxBufferSize`; a request past it throws a readable error (#106). New exports: `grownSize`, `checkBufferSize`, `snapshotGroups`.
