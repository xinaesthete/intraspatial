# An MCP server for compute graphs

Design note, 2026-12-18. Not an ADR: nothing here is built. It becomes one when someone starts on
phase 1.

## The idea

An agent in Claude (or another MCP host) builds and edits an intraspatial graph through tools,
runs it, reads what came out, and shows it to the user in a tile they can steer. MDV later offers
the same tools over its own graph.

The shape follows spatialdata.js's MCP server (`packages/mcp`, `apps/embed`,
`docs/plans/claude-embedding.md` in that repo), which has worked out the logistics:

- a Node server over stdio or loopback HTTP;
- data served from a loopback port under an unguessable path token, never inside tool results;
- one self-contained `ui://` tile over a controller with `getState`, `setState` and `subscribe`;
- an app-only tool the tile calls to say what it shows, and a model-facing tool that reads it back;
- the state is an existing versioned zod schema, not a new snapshot format.

Two things here have no counterpart in sd.js:

1. **The tool vocabulary mostly exists.** An op's descriptor (ADR-0026) already has its params as
   zod, `paramsJSONSchema`, ports, port groups, derived outputs and readers.
2. **The server can compute.** intraspatial runs on Node through Dawn (`backend.node.ts`). The
   server can run a graph itself and give the model numbers, with no tile open.

## The state is the node container, not the composer's file

ADR-0026 leaves the serialised node, `{ id, op, opVersion, params, inputs }` with `inputs:
NodeInputs`, as "the next increment". MDV already has it: `ComputedNodeSpec` in
`MDV/src/computed/computedSpec.ts`, inside a `ComputedGraph { schemaVersion, nodes }`. Its inputs
are kind-tagged refs (`column`, `rows`, `domain`, `frame`, `image`, `regions`, `node`), and only
`node` is an edge.

The playground's save format (`playground/src/graphDocument.ts`, #116) is not it. It is React
Flow's shape: positions, `sourceHandle`/`targetHandle`, op names inside `data`. An agent should not
write canvas coordinates, and MDV would not read them.

So the first step, worth doing whatever happens to MCP:

| Piece | Where | Note |
| --- | --- | --- |
| `GraphDoc { format, version, nodes: NodeDoc[], outputs? }`, `NodeDoc { id, op, opVersion, params, inputs }` | `intraspatial/graph/descriptor` (zod only) | Matches `ComputedNodeSpec` field for field, less MDV's `output`, `partition`, `live`, `materialised` |
| `validateGraph(doc, descriptors)` | same | Unknown op, unknown port, cycle, params against the op's schema; every problem named with its node id, not thrown one at a time |
| `buildGraph(doc, resolver)` | `intraspatial/graph` | Doc → `Graph`; host refs go to the host's resolver (priority 3) |
| the composer's file | playground | Becomes `GraphDoc` plus layout (positions, subgraph defs, preview sink) |

Subgraph definitions (`defs`) are the open part: in the doc, or expanded before an agent sees it.
Expanding is simpler and loses nothing an agent needs.

## Host refs

The server is the host. It owns a resolver that turns a ref into data; intraspatial never reads
one (priority 3). Use MDV's kind names where they mean the same thing, so a graph moves between
the two with its refs unchanged:

| Ref | Resolved by | Gives |
| --- | --- | --- |
| `{ kind: "image", store, element }` | `@spatialdata/core` + zarrextra (ADR-0010-loader) | a multiscale field; level and channels are the reading node's params, as in MDV |
| `{ kind: "points", store, element }` | same | a points field |
| `{ kind: "regions", from: "shapes", store, element }` | same | polygons, as `polygonRingSources` takes them |
| `{ kind: "columns", store, table, fields }` | same | table columns as per-instance values |

MDV says `region` where a local server says `store`. MDV has a project around its regions; a bare
server has only a folder of stores. Mapping one to the other is the host's job.

Points and shapes are where parquet enters (parquet-wasm alone is 6.6 MB in sd.js). A graph that
reads zarr points, or reads shapes as ragged arrays, would need none of it. That is one reason to
want the zarr drafts for points and shapes.

## Tools

Model-facing:

| Tool | Does |
| --- | --- |
| `list_ops` `{ category? }` | name, label, category, one line of help per op |
| `describe_op` `{ op }` | the descriptor as JSON: ports, port groups, params' JSON schema with its meta (units, ranges), outputs, readers |
| `list_stores`, `describe_store` | as sd.js's; the refs an agent can use come from here |
| `get_graph` | the doc and its revision |
| `set_graph` `{ graph, base_revision? }` | replace the doc; returns the new revision and every validation problem, per node |
| `edit_graph` `{ base_revision, edits }` | `add_node`, `remove_node`, `set_params`, `connect`, `disconnect` in one call; all or none |
| `run_graph` `{ outputs, detail? }` | run headless and summarise each output (below) |
| `show_graph` `{ outputs, view? }` | open a tile drawing those outputs |
| `graph_status` | what the tile shows, the params the user has changed there, its errors and revision |

App-only (hidden from the model): `report_graph`, which the tile calls, as sd.js's `report_view`.
The tile edits through `edit_graph` like the agent does, so both go through one revision check.

Why these choices:

- **Op params are not in the tool schemas.** More than thirty op modules, each with its own params, would make
  `edit_graph`'s `inputSchema` a union too large to be useful. `params` is a plain record there,
  checked on the server against the op's schema. `describe_op` is how an agent learns one.
- **Whole graph and patches.** An agent writing a new pipeline writes the doc; one changing a
  threshold sends one edit. Both return the same validation report.
- **Revisions.** The user can move a slider in the tile while the agent edits. A stale
  `base_revision` is refused, naming the current one, as artifact publishing works.

### What `run_graph` returns

Tool results over about 150k characters never reach a tile in Claude (sd.js's measurement), and
the model needs a summary anyway. Per output:

- kind, shape, dtype, element count, `placement` (frame, units);
- for numbers: min, max, mean, count of non-finite values, a short histogram;
- for small values (under a set size): the values;
- time, and memory from `memoryBytes`;
- errors, with the node they came from.

A large value goes by reference: a URL on the loopback server, the same way stores are served.
Writing it as zarr would let sd.js and MDV open it as they open a store.

This needs readback, which the first standing priority avoids. It is allowed here because it is
the point of a headless run and is explicitly requested. It stays bounded (a size cap per output,
counted with `instrument.ts`'s readback counter) and is never on the tile's path.

## Two places a graph runs

| | Headless (server) | Tile (browser) |
| --- | --- | --- |
| Device | Dawn on Node | the host page's WebGPU |
| For | numbers the model reads | pictures the user steers |
| Data | resolver in Node | resolver in the tile, fetching the loopback URLs |
| Readback | summaries, bounded | none: outputs stay on the device and are drawn |

Both run one graph doc through one resolver interface, with `@spatialdata/core` in both places (it
already runs in Node for sd.js's `describe_store`). Do they agree? `backendParity.gpu.test.ts`
covers this for some ops. Before a summary describes what the tile draws, the tests should cover
every op the tile draws.

Dawn in a long-running process is new here. Two known hazards:

- the pool never destroys buffers (destroying one mid-process crashes Dawn on Node), so memory only
  grows; #107's cap at `maxBufferSize` bounds one pool, not a session;
- crashes have so far been seen at teardown, which a server reaches after every run if it
  recycles.

So run graphs in a child process the server can restart, not in the server's own process.

The server has to import the built package, not the source. `tsx` cannot resolve TypeGPU's
internals, so today GPU ops run from source only under vitest with the TypeGPU plugin
(`readbackBudget.gpu.test.ts` says so). The library build ships pre-transformed kernels
(ADR-0019). So `packages/mcp` takes `intraspatial` as a workspace dependency, as `packages/deck`
does, but runs it under plain Node without the `@intraspatial/source` condition, which resolves to
the build.

## The tile

The tile draws chosen outputs; the composer stays in the playground. That keeps React Flow and
React out of it. What draws:

- **`packages/deck`**, which exists: deck.gl and luma on WebGPU, `DensityLayer`, the volume
  compositor. This is the quick route, but deck.gl is most of what makes sd.js's tile about 30 MB.
- **Render ops** (ADR-0009, open): outputs drawn into a texture by ops, and the tile presents one
  canvas. That is the small route, and the reason to finish ADR-0009.

Start on deck and measure the size. Set a size budget before adding to it. What the sandbox allows
was measured by sd.js's probe, and only in Claude Desktop: WebGPU, blob workers and WASM pass there.
Under the spec's default CSP, blob workers and WASM are blocked, and claude.ai and Claude Science
are unmeasured. intraspatial needs WebGPU and nothing else, so the tile can drop any fallback that
needs WebGL. It still needs workers for decoding chunks, and WASM for HTJ2K images.

The controls in the tile come from `controlsOf` (ADR-0026): values, shape and readers. A tile that
shows a node's controls needs no op-specific code.

## MDV

MDV's graph is the same container with more kinds of ref and some fields of its own. So the tool
layer should not know which runtime it fronts:

```ts
createGraphTools({
  descriptors,          // OpDescriptor[]: intraspatial's, MDV's, or both
  validate,             // doc → problems
  run,                  // doc + outputs → summaries (headless), if the host can
  resolveRef,           // the host's
  store,                // get/set doc with revisions
})
```

It depends only on `intraspatial/graph/descriptor`, which imports nothing but zod. MDV's server
adds its tools (datasources, charts) beside these. MDV's own embedding plan
(`docs/design/workspace/runtime-plan.md`, "Embedding charts outside MDV") asks the same of its
charts: a host with no app around it, and the zod schema as the input. Its loaders rely on
`SharedArrayBuffer`, which embedded hosts don't have, so MDV in a tile waits on that work. The
tools can come before the tile.

## Phases

1. **Node container in core.** `GraphDoc`, `validateGraph`, `buildGraph`; the composer saves
   through it. Useful without MCP, and the shape MDV reads.
2. **Headless server.** `packages/mcp`: `list_ops`, `describe_op`, the graph tools, `run_graph`;
   synthetic sources and local stores. No tile. Shows whether Dawn holds up in a server, and
   whether agents compose graphs from descriptors alone.
3. **Tile.** `show_graph`, `graph_status`, `report_graph`; drawn outputs; a size budget.
4. **Steering.** The tile shows controls and edits through revisions; the agent sees the user's
   changes.
5. **MDV.** Its server takes `createGraphTools` with its descriptors and resolver.

A skill that teaches graph composition (reading `describe_op`, wiring a reader, choosing a level)
belongs with phase 2. sd.js's store and hosting skills are the models.

## Open

- **One server or two.** Either a separate intraspatial server that reuses sd.js's store code
  (export `stores.ts` and the token server from a sd.js package), or graph tools added to sd.js's
  server. Separate is cleaner. One saves the user configuring both and agreeing store names
  across them.
- **Subgraphs.** Keep `defs` in the doc, or expand them for the agent.
- **Feedback and simulation.** Graphs with feedback edges advance in time (`advance`, `SimState`).
  `run_graph` would need a number of ticks, and the tile would need a play control. Leave out of
  phase 2.
- **Ops that need a CPU node** (wavelet nodes are CPU) run headless without trouble. In the tile
  they read back, which priority 1 forbids on the draw path. Should the tile refuse them, or allow
  them and say so?
- **How much of the descriptor an agent needs.** Help text with display maths may cost more
  context than it is worth. `describe_op` might take a `detail` level.
- **Remote hosts.** claude.ai needs a public HTTPS server; a loopback store is unreachable from
  it. Graphs on public stores work; local data does not.
