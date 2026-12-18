---
"intraspatial": minor
---

`ParamType` gains `"string"`, a free-text param; descriptors carry it both ways. `OpType` gains an optional async `paramsFor(current, upstream)` that returns the op's params refined by what is wired in (a store's table names offered as an `enum`). A UI calls it; the executor does not.
