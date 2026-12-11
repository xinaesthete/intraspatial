# ADR-0026 — A runtime-free op descriptor, shared with MDV

Status: **proposed** (2026-12-11), for [#98](https://github.com/xinaesthete/intraspatial/issues/98).
Implementation: `src/gpu/graph/descriptor.ts` (the descriptor), `src/gpu/graph/defineOp.ts`
(`OpType` ⇄ descriptor), `src/gpu/graph/ops/threshold.ts` (first op made from one).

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
| node shape | `GroupMembers`: each group's member names, in order | Adding a channel is a shape change, not a param edit or a hand-made key |
| member key | `group/member` in the node's `inputs` | `inputs` stays a flat record; plain port names never hold `/` |
| inputs | `NodeEdge { kind: "node", node, port? }` or `HostRef { kind, … }` | MDV's `kind`-tagged refs relabel with no change (MDV#789 §2) |
| `outputs` | declared ports; optional pure `deriveOutputs({ params, groups, inputs })` | Outputs follow from params (which statistics) and input metadata; a host stores only where they go |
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

## Not decided here

- The port-kind list (`K` is an open string) and running MDV ops on this runtime: the convergence
  map's.
- The serialised node container (`{ id, op, opVersion, params, inputs }`, `fromJSON`) and whether
  `GroupMembers` is a field of it: the next increment.
