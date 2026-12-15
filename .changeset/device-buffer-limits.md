---
"intraspatial": patch
---

`getDevice()` requests the adapter's buffer limits instead of WebGPU's 128 MiB binding default (`bufferLimits`); adopted devices keep their own. Limit errors now read in plain units ("needs 132 MiB …, over this device's 128 MiB storage binding limit"), so match "storage binding limit" or "buffer size limit" rather than the old text. New exports: `bufferLimits`, `formatBytes`, `formatByteSizes`.
