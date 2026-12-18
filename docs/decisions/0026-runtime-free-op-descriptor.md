# ADR-0026 — A runtime-free op descriptor, shared with MDV

Status: **proposed** (2026-12-11), for [#98](https://github.com/xinaesthete/intraspatial/issues/98).
Implementation: `src/gpu/graph/descriptor.ts` (the descriptor), `src/gpu/graph/defineOp.ts`
(`OpType` ⇄ descriptor), `src/gpu/graph/ops/threshold.ts` (first op made from one),
`src/gpu/graph/document.ts` and `buildDoc.ts` (the node container, 2026-12-18).

## Decision

An op's **descriptor** says what the op is, apart from any runtime: name, `version`, label,
category, help, ports, port groups, params as a zod object, how its outputs follow from its params
and inputs, and its add-a-reader actions. It is exported from `intraspatial/graph`, and from
`intraspatial/graph/descriptor` with **zod as its only value import**, so a host takes the
vocabulary without TypeGPU or WebGPU. `OpType` is descriptor + GPU runtime; MDV's `ComputedOp`
becomes descriptor + host runtime (MDV#785).

| Part | Shape | Why |
|---|---|---|
| `params` | `z.ZodObject`; `.meta()` keys `label help units warp delta step tags widget` are typed (`GlobalMeta` augmented) | One schema validates, defaults and describes; the JSON form (`paramsJSONSchema`) carries the meta, so a UI reads only that |
| `version` | integer ≥ 1, required | Bumped when the same params and inputs would give another result; part of the memo key |
| `category` | open string; `OP_CATEGORIES` recommended | A host adds categories where none fits |
| `inputs` | ports, and **port groups** `{ name, kind, many: { min, max, member } }` | A variable set of one kind: zonal statistics' channels, anchor screen's features |
| node inputs | `NodeInputs`: a plain port's input under its name; a group's members **in order** under the group's name, `[{ member, input }]` | Member names live in one place, so they cannot disagree with a separate shape record; `input: null` is a member added but not yet wired; a list keeps the order a group is packed in (object keys would put integer-like names first) |
| node shape | `groupMembersOf(desc, inputs)`: each group's member names, read from `inputs` | Adding a channel is a shape change, not a param edit |
| concrete port | `group/member` (`groupPortKey`), never stored | Code wanting one flat name per port reads `expandInputs`/`flatInputs`: canvas handle ids, the executor, a host resolver. Input names never hold `/`; output names may |
| input | `NodeEdge { kind: "node", node, port? }` or `HostRef { kind, … }` | MDV's `kind`-tagged refs relabel with no change (MDV#789 §2) |
| `outputs` | declared ports; optional pure `deriveOutputs({ params, groups, meta })` | Outputs follow from params (which statistics) and input metadata; a host stores only where they go |
| port-name types | `defineDescriptor` is `const` over inputs and outputs; `InputNames<D>`, `OutputNames<D>` | A typed graph builder (ADR-0024) checks port names as `z.input<P>` checks params |
| output `group` | a derived output may name a group; an edge's `port` may name it (`portsNamed`) | A reader takes a column group by one name (MDV#789 §4) |
| `readers` | `{ op, label, wire? }` | "Show screen" is an add-a-reader action on zonal statistics |
| `controlsOf` | `{ values, shape, readers }` | The three kinds of control, kept apart (MDV#784) |

## Port groups are not bundles

| | Bundle (ADR-0023) | Port group |
|---|---|---|
| What it is | ONE value of fixed, named parts (a grid index's `start`, `items`, `lattice`) | MANY ports of one kind on a consumer |
| Edges | one | one per member, each from any producer |
| Who names the parts | the bundle type, statically | the user, per node |
| Count | fixed by the type | the node's shape: edited, within `min`–`max` |
| Exists so that | parts from different producers cannot be mixed | channels from different producers can be |

They meet at `combine`: a group's members could be packed into one bundle for a kernel that binds
them together. An output `group` (a column group) is the nearer relative of a bundle: one name for
several outputs. It is only a name, though: the outputs stay separate values, with no shared lease.

## Migration

- `defineOp(descriptor, runtime)` makes an `OpType`, deriving the `ParamSpec[]` the executor and
  composer still read. `threshold` is made this way and is the pattern for new ops.
- `descriptorOf(op)` gives every op a descriptor: its own, or one lifted from its `ParamSpec[]`. A
  test lifts every registered op and derives its `ParamSpec[]` back unchanged.
- `ParamSpec` is **derived**, then retired once the composer reads `controlsOf`. A param no
  `ParamType` holds (string, array, record) appears only in the JSON form.
- `OpType.version` is optional, absent ⇒ 1, until each op is made by `defineOp`; on the descriptor
  it is required.
- `PortSpec` is `PortDecl<ShapeKind | "any">`; `OpHelp` moves to the descriptor.

## Consequences

- **zod 4 is a peer dependency** (`^4`), so a host and intraspatial share one copy and one meta
  registry: with two copies, meta one writes the other's `toJSONSchema` never sees. MDV moves from
  zod 3.25 to zod 4 alongside this.
- **The GPU runtime has no port groups, optional inputs or derived outputs yet.** `defineOp`
  refuses a descriptor with any of them; the executor and `GraphNode` change when an intraspatial op
  needs one. Defaults come from the schema (`opDefaults`), so a param no `ParamSpec` holds still
  gets its default.
- `step` is a meta key beyond MDV#785's list: 153 `ParamSpec`s declare one.
- MDV's `inputs: Record<string, InputRef>` gains a second value form, a group's member list, when
  it adopts this: more than MDV#789's "relabel the kind tags", and only for nodes with a group.

## The node container (2026-12-18)

A graph as a document is `GraphDoc { schemaVersion, nodes }`, each node
`NodeDoc { id, label?, op, opVersion, params, inputs: NodeInputs }`: MDV's `ComputedGraph` and
`ComputedNodeSpec`, less MDV's own fields (`output`, `partition`, `live`, `materialised`).

| Piece | Where | Does |
|---|---|---|
| `graphDocSchema`, `parseGraphDoc` | `document.ts`, zod only | the shape, and a schema version no newer than this code reads |
| `validateGraph(doc, lookup)` | same | every problem at once, each with its node: ids, unknown ops, op version (newer an error, older a warning), params, inputs, edges to missing nodes or outputs, port kinds, host ref kinds, cycles |
| `PortDecl.delayed` | `descriptor.ts` | an input read from the previous tick (feedback's `next`), the only place a cycle may close |
| `buildGraph(doc, { resolveRef, hostOps })` | `buildDoc.ts` | validates, then builds a `Graph`; host refs go to the host's resolver, ops the registry lacks come from the host with their descriptors |

The composer builds and saves through it. `playground/src/canvasDoc.ts` turns the canvas into a
`GraphDoc`, expanding subgraph instances so the document holds only ops (an instance's ops get ids
`instance/inner`), and the composer's `buildGraph` is core's, with its sources passed as host ops.
Its save file (version 2) holds the `graph` beside the `canvas` (React Flow's nodes, edges, defs and
preview sink), which it reads first; a bare `GraphDoc` loads too, laid out in columns by producer
depth. Version 1 files still load. The canvas cannot yet show port groups or host refs, and refuses a
document that has them.

Two changes came with it. `descriptorFromSpecs` lifts a descriptor from `ParamSpec`s without an
`OpType` (the composer's sources). Feedback's `next` is optional, as the composer always let it be:
unwired, the loop holds its first value.

## Not decided here

- The port-kind list (`K` is an open string) and running MDV ops on this runtime: the convergence
  map's.
- Subgraph definitions in a document. The composer expands them into the `graph` and keeps `defs`
  only in its canvas, so a document read alone loses the grouping, not the computation.
