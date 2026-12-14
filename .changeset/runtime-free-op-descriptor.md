---
"intraspatial": minor
---

Add a runtime-free op descriptor (`intraspatial/graph/descriptor`, ADR-0026): params as a zod schema with typed `.meta()` keys, port groups, outputs derived from params and inputs, and the three kinds of control. `defineOp` makes an `OpType` from one and `descriptorOf` reads every op as one. `zod` (`^4`) is a new peer dependency.
