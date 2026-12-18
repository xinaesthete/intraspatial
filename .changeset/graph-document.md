---
"intraspatial": minor
---

A graph can be written as a document: `GraphDoc { schemaVersion, nodes }`, each node `{ id, op, opVersion, params, inputs }`, the shape MDV's computed graph uses. `validateGraph` reports every problem with a document at once, each with its node; `buildGraph` builds it into a `Graph`, handing host refs to a `resolveRef` you supply and taking ops the registry lacks from `hostOps`. The schema and validation import only zod (`intraspatial/graph/document`). A port can be marked `delayed` (feedback's `next`), the only place a cycle may close. `descriptorFromSpecs` lifts a descriptor from `ParamSpec`s for an op that is not an `OpType`. Feedback's `next` input is now optional: unwired, the loop holds its first value.
