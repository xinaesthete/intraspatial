// The graph as a document: nodes as plain JSON, apart from any runtime or canvas. This is what an
// agent writes, a composer saves (with its layout beside it) and MDV reads: MDV's `ComputedGraph`
// (`{ schemaVersion, nodes }`, each node `{ id, op, opVersion, inputs, params }`) is the same shape,
// less the fields only MDV has. See docs/mcp-graph-server.md and ADR-0026.
//
// Runtime-free like `./descriptor`: zod is the only value import. Building a `Graph` from a document
// is `./buildDoc`'s, which needs the registry.
import { z } from "zod";
import {
  expandInputs,
  flatInputs,
  type GroupMember,
  inputProblems,
  isNodeEdge,
  type NodeInput,
  type NodeInputs,
  type OpDescriptor,
  outputsOf,
  type PortDecl,
  portsNamed,
} from "./descriptor";

/** The newest document schema this code reads. Bump when the shape changes. */
export const GRAPH_DOC_SCHEMA_VERSION = 1;

/** One node as a document stores it. */
export interface NodeDoc {
  /** Unique within the document; what a `NodeEdge` names. */
  id: string;
  label?: string;
  /** The op's registry name: what a descriptor lookup takes. */
  op: string;
  /** The op's `version` when the node was written. A result is only comparable with one made by the
   *  same version. */
  opVersion: number;
  /** Validated by the op's own schema; plain JSON here. Absent keys take the schema's defaults. */
  params: Record<string, unknown>;
  inputs: NodeInputs;
}

export interface GraphDoc {
  schemaVersion: number;
  nodes: NodeDoc[];
}

const nodeEdgeSchema = z.object({ kind: z.literal("node"), node: z.string().min(1), port: z.string().min(1).optional() });
// Any other kind is a host ref, whose fields only the host's resolver reads.
const hostRefSchema = z.looseObject({
  kind: z
    .string()
    .min(1)
    .refine((k) => k !== "node", 'a host ref\'s kind cannot be "node"'),
});
const nodeInputSchema = z.union([nodeEdgeSchema, hostRefSchema]);
const groupMemberSchema = z.object({ member: z.string().min(1), input: nodeInputSchema.nullable() });

const nodeDocSchema = z.object({
  id: z.string().min(1),
  label: z.string().optional(),
  op: z.string().min(1),
  opVersion: z.number().int().nonnegative(),
  params: z.record(z.string(), z.unknown()),
  inputs: z.record(z.string(), z.union([nodeInputSchema, z.array(groupMemberSchema)])),
});

export const graphDocSchema = z.object({
  schemaVersion: z.number().int().positive(),
  nodes: z.array(nodeDocSchema),
});

/** One thing wrong with a document. `node` names the node it is about; absent ⇒ the document. An
 *  `error` stops the graph from running; a `warning` does not. */
export interface GraphProblem {
  severity: "error" | "warning";
  node?: string;
  message: string;
}

export type ParseGraphDocResult = { ok: true; doc: GraphDoc } | { ok: false; problems: GraphProblem[] };

/** Read a document from JSON already parsed. Checks the shape only; `validateGraph` checks it
 *  against the ops. */
export function parseGraphDoc(json: unknown): ParseGraphDocResult {
  const r = graphDocSchema.safeParse(json);
  if (!r.success) {
    return {
      ok: false,
      problems: r.error.issues.map((i) => ({ severity: "error", message: `${i.path.join(".") || "document"}: ${i.message}` })),
    };
  }
  if (r.data.schemaVersion > GRAPH_DOC_SCHEMA_VERSION) {
    return {
      ok: false,
      problems: [
        {
          severity: "error",
          message: `written with schema version ${r.data.schemaVersion}; this code reads up to ${GRAPH_DOC_SCHEMA_VERSION}`,
        },
      ],
    };
  }
  return { ok: true, doc: r.data as GraphDoc };
}

/** The descriptor an op name stands for, or `undefined` for an op the host does not have. */
export type DescriptorLookup = (op: string) => OpDescriptor | undefined;

export interface ValidateOptions {
  /** Host ref kinds the host can resolve. Absent ⇒ any kind is accepted. */
  refKinds?: ReadonlySet<string>;
}

/** Every problem with a document, checked against the ops `lookup` finds. Empty, or warnings only ⇒
 *  the graph can be built. Problems are collected, not thrown, so an author sees them all at once.
 *
 *  Checks: ids unique; each op known, its version no newer than the op's (older is a warning), its
 *  params valid for the op's schema; inputs complete and of the op's shape; each edge to a node that
 *  exists and an output it has, of a kind the input takes; no cycle except through a `delayed` input;
 *  each host ref of a kind the host resolves. */
export function validateGraph(doc: GraphDoc, lookup: DescriptorLookup, opts: ValidateOptions = {}): GraphProblem[] {
  const problems: GraphProblem[] = [];
  const report: Report = (severity, message, node) => problems.push({ severity, node, message });

  const byId = new Map<string, NodeDoc>();
  for (const n of doc.nodes) {
    if (byId.has(n.id)) report("error", `two nodes have the id "${n.id}"`, n.id);
    else byId.set(n.id, n);
  }

  // Per node: its descriptor, and its outputs when its params parse, for the edges into its readers.
  const descs = new Map<string, OpDescriptor>();
  const outputs = new Map<string, PortDecl[]>();
  for (const n of byId.values()) {
    const desc = lookup(n.op);
    if (!desc) report("error", `unknown op "${n.op}"`, n.id);
    else {
      descs.set(n.id, desc);
      const outs = checkNode(n, desc, report);
      if (outs) outputs.set(n.id, outs);
    }
  }
  for (const [id, desc] of descs) checkInputs(byId.get(id)!, desc, { byId, outputs, refKinds: opts.refKinds }, report);
  for (const cycle of cyclesOf(byId, descs)) {
    const path = [...cycle, cycle[0]].join(" → ");
    report("error", `cycle ${path}: a cycle must pass through a delayed input (feedback's "next")`, cycle[0]);
  }
  return problems;
}

type Report = (severity: GraphProblem["severity"], message: string, node?: string) => void;

/** A node's op version and params; its outputs when the params parse, else `undefined`. */
function checkNode(n: NodeDoc, desc: OpDescriptor, report: Report): PortDecl[] | undefined {
  if (n.opVersion > desc.version) {
    report("error", `written by ${n.op} version ${n.opVersion}; this op is version ${desc.version}`, n.id);
  } else if (n.opVersion < desc.version) {
    report("warning", `written by ${n.op} version ${n.opVersion}; the op is now version ${desc.version}, and its results may differ`, n.id);
  }
  const parsed = desc.params.safeParse(n.params);
  if (!parsed.success) {
    for (const i of parsed.error.issues) report("error", `param ${i.path.join(".") || "(params)"}: ${i.message}`, n.id);
    return undefined;
  }
  try {
    return outputsOf(desc, { params: n.params, inputs: n.inputs });
  } catch (e) {
    report("error", message(e), n.id);
    return undefined;
  }
}

interface InputContext {
  byId: ReadonlyMap<string, NodeDoc>;
  outputs: ReadonlyMap<string, PortDecl[]>;
  refKinds?: ReadonlySet<string>;
}

/** A node's inputs: complete, of the op's shape, and each wired to something that exists. */
function checkInputs(n: NodeDoc, desc: OpDescriptor, ctx: InputContext, report: Report): void {
  let ports: PortDecl[];
  let wired: Record<string, NodeInput>;
  try {
    for (const p of inputProblems(desc, n.inputs)) report("error", p, n.id);
    ports = expandInputs(desc, n.inputs);
    wired = flatInputs(desc, n.inputs);
  } catch (e) {
    report("error", message(e), n.id);
    return;
  }
  for (const port of ports) {
    const input = wired[port.name];
    const problem = input && inputProblem(port, input, ctx);
    if (problem) report("error", `input "${port.name}"${problem}`, n.id);
  }
}

/** What is wrong with one wired input, after its port name; `undefined` ⇒ nothing. */
function inputProblem(port: PortDecl, input: NodeInput, ctx: InputContext): string | undefined {
  if (!isNodeEdge(input)) {
    return ctx.refKinds && !ctx.refKinds.has(input.kind) ? `: no host ref of kind "${input.kind}"` : undefined;
  }
  if (!ctx.byId.has(input.node)) return `: no node "${input.node}"`;
  const outs = ctx.outputs.get(input.node);
  if (!outs) return undefined; // the producer's own problems are reported on it
  const taken = portsNamed(outs, input.port);
  if (taken.length === 0) {
    return `: node "${input.node}" ${input.port === undefined ? "has several outputs: name one" : `has no output "${input.port}"`}`;
  }
  const wrong = taken.find((out) => port.kind !== "any" && out.kind !== "any" && out.kind !== port.kind);
  return wrong ? ` takes ${port.kind}; "${input.node}".${wrong.name} is ${wrong.kind}` : undefined;
}

/** The node ids each node reads within one tick: its node edges, less those into `delayed` inputs.
 *  Nodes with unknown ops or malformed inputs contribute none (their problems are reported apart). */
export function tickDependencies(node: NodeDoc, desc: OpDescriptor | undefined): string[] {
  if (!desc) return [];
  const delayed = new Set(desc.inputs.filter((d) => !("many" in d) && d.delayed).map((d) => d.name));
  const deps: string[] = [];
  for (const [name, v] of Object.entries(node.inputs)) {
    if (delayed.has(name)) continue;
    const inputs = Array.isArray(v) ? (v as readonly GroupMember[]).map((m) => m.input) : [v as NodeInput];
    for (const i of inputs) if (i && isNodeEdge(i)) deps.push(i.node);
  }
  return deps;
}

/** The cycles among nodes that read each other within a tick, one for each edge that closes one,
 *  as the node ids along it. */
function cyclesOf(byId: ReadonlyMap<string, NodeDoc>, descs: ReadonlyMap<string, OpDescriptor>): string[][] {
  const cycles: string[][] = [];
  const state = new Map<string, "visiting" | "done">();
  const stack: string[] = [];
  const visit = (id: string) => {
    state.set(id, "visiting");
    stack.push(id);
    for (const dep of tickDependencies(byId.get(id)!, descs.get(id))) {
      if (!byId.has(dep)) continue;
      const s = state.get(dep);
      if (s === "visiting") cycles.push(stack.slice(stack.indexOf(dep)));
      else if (s === undefined) visit(dep);
    }
    stack.pop();
    state.set(id, "done");
  };
  for (const id of byId.keys()) if (!state.has(id)) visit(id);
  return cycles;
}

const message = (e: unknown) => (e instanceof Error ? e.message : String(e));
