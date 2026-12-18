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

1. **The tool vocabulary has a shape already.** An op's descriptor (ADR-0026) has its params as
   zod, `paramsJSONSchema`, ports, port groups, derived outputs and readers. What it says is
   another matter: see [Descriptors an agent can use](#descriptors-an-agent-can-use).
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
Expanding is simpler and loses nothing an agent needs; the composer expands them now.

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

What a resolver gives back is expected to change. Today it hands over host arrays, which the graph
uploads at its sources. The direction is an interface that can represent device buffers (a
`GPUBuffer` or texture with its dtype, shape and placement), and for that to become the main way
data enters a graph: a column MDV already holds on the device, or a tile a decoder wrote there,
goes in without a copy through the host. That is the first standing priority applied at the
boundary. It also makes the interface the one place a headless summary reads back from, and the
place the tile's draw path never does.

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

## Descriptors an agent can use

The tools are only as useful as what `list_ops` and `describe_op` say. The people this is for
come with questions about their data: a biologist asks whether two cell types sit closer
together than chance; an ecologist asks the same of two tree species; a materials scientist asks
it of two phases. Today the descriptors answer none of these well.

### Where they stand (2026-12-18)

- **The analyses people ask for are not ops.** Cross-PCF, the topographical correlation map,
  quadrat correlation, nearest-neighbour distance, ANNI, empty space, anchor screen, zonal
  statistics and the patch grid are functions in `src/gpu/spatial`, and some are MDV ops. None
  is a registered intraspatial op, so an agent listing ops never finds them.
- **The registry is mostly simulation and plumbing.** 45 of the 66 ops core registers are
  spring-model forces, bond-table parts and bucket-grid parts. The filter, region, channel and
  UMAP packs are registered only by the playground (`playground/src/extraOps.ts`).
- **The text says how, not what for.** `getisOrd` is "local hotspot z-scores over a box
  neighbourhood", with no word on reading a z-score or testing every pixel at once. Some help is
  internal shorthand (`zonalHistogram`: "R1's counts/CDF/edges/totals/moments"). `umap`,
  `maskedDensity` and `gridIndex` are the exceptions, and the voice to copy: they say when to use
  the op and why.
- **Metadata is missing or in the wrong place.** Most core ops have no category; categories and
  much of the help live in the playground (`OP_CATEGORY`, `OP_HELP`), out of an MCP server's
  reach. Param help is patchy. Units are `world` and `cells`, never a physical unit. Ports say
  their shape (`grid`, `matrix`) but not what goes in them: `PortDecl.describe` exists and is
  mostly empty. Outputs such as a persistence diagram are `opaque`. No descriptor cites a source,
  though `docs/cell-stats.md` does.

### Three layers, one of them domain-specific

| Layer | Says | Example |
| --- | --- | --- |
| primitive op | what it computes, in terms true in any domain | cross-PCF: "for two kinds of point, how much more often they are found at distance r than if placed at random" |
| recipe | a question in one domain's words, as a subgraph of primitives | "are these two cell types colocalised?"; "do these two species avoid each other?" |
| host | the data, with its domain's names | MDV's cell-type column; a forest plot's species column |

Domain words stay in recipes and host refs. A primitive's text passes if it reads correctly to
two domains: if it needs "cell" to make sense, it is a recipe. This keeps biology from leaking
into ops other domains share. Many of these methods came from elsewhere anyway: Getis–Ord from
geography, pair correlation from physics and ecology.

Recipes are subgraph definitions, which the graph doc already has (`defs`), with a descriptor
of their own. MDV would carry the biology recipes beside its biology ops. Other domains' recipes
can live in packages of their own, and intraspatial ships none it cannot test.

### What the descriptor gains

Fields shared with MDV, none of them about a particular domain:

| Field | On | Says |
| --- | --- | --- |
| `answers` | op, recipe | the question it answers, in one line |
| `describe` | port | what goes in or comes out (the field exists; fill it) |
| `interpret` | output | how to read the value: what 1 means for a PCF, what size of z-score matters |
| `caveats` | op, recipe | assumptions and where it misleads: edge effects, the null model, testing many places at once |
| `references` | op, recipe | the method's sources, as DOIs |
| `tags` | op, recipe | the domain (recipes only) and the audience: `analysis`, `simulation`, `plumbing` |

`list_ops` filters by tag. By default it shows recipes for the host's domains, then analysis
primitives, and leaves simulation and plumbing out unless asked. A host declares its domains:
MDV says biology; a server over a folder of SpatialData stores probably does too, since that is
the format's field. A server with no domain shows primitives only.

`describe_op` gives sizes in the frame's physical unit (µm for a SpatialData store) once the
graph's frame is known, through the unit resolvers ADR-0018 added. An agent sets `sigma` in µm,
not in grid cells.

### The work

- Register the spatial statistics as ops, starting from MDV's descriptors for cross-PCF, anchor
  screen, patch grid and zonal statistics where they overlap. This waits on the runtime work
  below.
- Move categories and help from the playground into the descriptors, and register the analysis
  packs in core.
- Fill in port `describe`, param help and the new fields: analysis ops first, simulation last.
- **An evaluation.** Sets of real questions, 15–20 each, and a check that an agent with only
  `list_ops` and `describe_op` builds a sensible graph for each. Biology first, written with
  biologists rather than invented. Then a second domain, even a small one: it is the check that
  the primitives stayed domain-neutral.

### Before the statistics can be ops

No decision keeps them out of the graph. They were written as functions over host arrays that
return host arrays (`crossPCFGpu` takes `LabelledCells` and returns `{ r, g, counts }` as
`number[]`), for `playground/cellstats.html`, the parity scripts and MDV. The graph cannot yet
express what they need:

| Prerequisite | Needed by | Where it stands |
| --- | --- | --- |
| **Port groups, optional inputs, derived outputs** in the GPU runtime | zonal statistics (any number of channels), anchor screen (any number of features), cross-PCF (a types × types × bins result whose size follows from the input), any op with an optional mask or domain | in the descriptor (ADR-0026); `defineOp` refuses them, and the executor and `GraphNode` change when an op needs them |
| **A domain value**: the region the data covers, as a mask or polygon on a value | density ρ = N / \|ROI\|, edge correction (`muspan-cell-stats-plan.md` §5) | no extent or support in the value lattice (ADR-0005 `support`, ADR-0018 `boundsOf`, both unbuilt) |
| **A `table` kind** | anchor screen ("one row per sample and feature"), zonal statistics per region, patch grid | to add. Named, typed columns of one length, each a device buffer, one row per entity; MDV's `table` output is its counterpart. A column holds a scalar per row or an ndarray per row (an embedding's coordinates, a spectrum, a g(r) curve per sample), with its trailing shape declared, so a result is not flattened into many scalar columns. Unlike a bundle, whose parts the type fixes, a table's columns follow from params and inputs (`deriveOutputs`) |
| **Repeated runs**: the same subgraph many times with a shuffle | permutation envelopes, MDV's anchor screen shuffles (999 in SIMBA) | a node: it runs a subgraph definition N times, varying a seed, and reduces the results (an envelope, a rank, a p-value). Subgraph definitions exist already; the executor work is running one repeatedly with its leases recycled and the seed outside the memo key |
| **Host-side steps** stay host-side | the patch layout is data-dependent (`patch-grid.md`), so only `patchSupport` is a node | as it should be: the recipe names the host step, and the op starts where the data is on the device |

**Cross-PCF first.** It is the statistic people ask for most, and it needs derived outputs and a
domain but none of the rest. MDV's cross-PCF is a separate implementation (a worker in
`MDV/src/spatial_stats/crossPcf.ts`); making it an intraspatial op is also the chance to have
one.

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
are unmeasured. The tile needs workers for decoding chunks, and WASM for HTJ2K images.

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

It depends only on `intraspatial/graph/descriptor`, which imports nothing but zod. MDV's
descriptors are expected to become runtime-free in the same way, so the tool layer depends on
neither runtime: a host passes descriptors in and a runtime behind `run`. MDV is also expected to
gain better ndarray support; its tables would then take ndarray columns, the same column form
intraspatial's `table` kind declares, so a table crosses between the two without reshaping. MDV's server
adds its tools (datasources, charts) beside these. MDV's own embedding plan
(`docs/design/workspace/runtime-plan.md`, "Embedding charts outside MDV") asks the same of its
charts: a host with no app around it, and the zod schema as the input. Its loaders rely on
`SharedArrayBuffer`, which embedded hosts don't have, so MDV in a tile waits on that work. The
tools can come before the tile.

## Phases

1. **Node container in core.** `GraphDoc`, `validateGraph`, `buildGraph`; the composer saves
   through it. Useful without MCP, and the shape MDV reads. Started 2026-12-18: the container,
   validation and build are in core (ADR-0026, "The node container"), and the composer builds
   through it and saves the `GraphDoc` beside its canvas (save format 2). Left: port groups and
   host refs on the canvas.
2. **Descriptors and statistics.** Categories and help in core; the fields above on analysis ops;
   the first recipes. The statistics as ops, once their prerequisites land: derived outputs and a
   domain value for cross-PCF, then port groups, the `table` kind and the repeat node for the rest. Useful to
   the composer and MDV without MCP.
3. **Headless server.** `packages/mcp`: `list_ops`, `describe_op`, the graph tools, `run_graph`;
   synthetic sources and local stores. No tile. Shows whether Dawn holds up in a server, and
   with the evaluation, whether agents compose graphs from descriptors alone.
4. **Tile.** `show_graph`, `graph_status`, `report_graph`; drawn outputs; a size budget.
5. **Steering.** The tile shows controls and edits through revisions; the agent sees the user's
   changes.
6. **MDV.** Its server takes `createGraphTools` with its descriptors and resolver.

A skill that teaches graph composition (reading `describe_op`, wiring a reader, choosing a level)
belongs with phase 3. sd.js's store and hosting skills are the models.

## Open

- **One server or two.** Either a separate intraspatial server that reuses sd.js's store code
  (export `stores.ts` and the token server from a sd.js package), or graph tools added to sd.js's
  server. Separate is cleaner. One saves the user configuring both and agreeing store names
  across them.
- **Subgraphs.** Keep `defs` in the doc, or expand them for the agent.
- **Feedback and simulation.** Graphs with feedback edges advance in time (`advance`, `SimState`).
  `run_graph` would need a number of ticks, and the tile would need a play control. Leave out of
  phase 3.
- **Ops that need a CPU node** (wavelet nodes are CPU) run headless without trouble. In the tile
  they read back, which priority 1 forbids on the draw path. Should the tile refuse them, or allow
  them and say so?
- **How much of the descriptor an agent needs.** Help text with display maths may cost more
  context than it is worth. `describe_op` might take a `detail` level.
- **Remote hosts.** claude.ai needs a public HTTPS server; a loopback store is unreachable from
  it. Graphs on public stores work; local data does not.
