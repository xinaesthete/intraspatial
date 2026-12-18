---
"intraspatial": minor
---

`OpType` gains an optional `paramsFor(current, upstream)`: controls refined by what is wired in (a store's table names offered as an `enum` in place of a free-text name). It is synchronous, reading what an input already holds; a UI calls it, the executor does not.
