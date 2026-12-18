// A graph document (`./document`) built into a runtime `Graph`. The document says which ops and
// edges; the host says what its refs are (`resolveRef`) and supplies any op the registry does not
// have (`hostOps`: the playground's generated sources, say). intraspatial never reads a host ref.
import { descriptorOf } from "./defineOp";
import { type HostRef, isNodeEdge, type NodeInput, type OpDescriptor } from "./descriptor";
import { type DescriptorLookup, type GraphDoc, type GraphProblem, type NodeDoc, tickDependencies, validateGraph } from "./document";
import { type FeedbackHandle, Graph } from "./graph";
import type { GpuField } from "./handle";
import { getOp, hasOp } from "./registry";

/** An op the host supplies: its descriptor, and how to add it to a graph. */
export interface HostOp {
  descriptor: OpDescriptor;
  /** Add the node to `graph`. `inputs` are keyed by input name; `params` are parsed by the
   *  descriptor's schema. Returns one handle per output, by name. */
  build(graph: Graph, inputs: Record<string, GpuField>, params: Record<string, unknown>): Record<string, GpuField>;
}

export interface BuildOptions {
  /** A host ref → a handle in `graph`, typically a source (`graph.source`, `graph.grid`). Required
   *  when the document has host refs. */
  resolveRef?(ref: HostRef, at: { node: string; input: string }, graph: Graph): GpuField;
  /** Ops the registry does not have, by name. They shadow nothing: a name the registry has is an
   *  error here. */
  hostOps?: Readonly<Record<string, HostOp>>;
  /** Host ref kinds `resolveRef` takes, for validation. */
  refKinds?: ReadonlySet<string>;
}

export interface BuiltGraph {
  graph: Graph;
  /** Each document node's output handles, by output name. Keyed by document node id; the handles'
   *  `producer` is the runtime's node id, which differs. */
  outputs: Map<string, Record<string, GpuField>>;
  /** Warnings from validation (an op newer than the node that names it, say). */
  warnings: GraphProblem[];
}

/** Thrown by `buildGraph` when the document has errors. */
export class GraphDocError extends Error {
  constructor(readonly problems: GraphProblem[]) {
    super(problems.map((p) => (p.node ? `${p.node}: ${p.message}` : p.message)).join("\n"));
    this.name = "GraphDocError";
  }
}

const FEEDBACK = "feedback";

/** The descriptors a build sees: the host's ops, then the registry's. */
export function lookupWith(hostOps: Readonly<Record<string, HostOp>> = {}): DescriptorLookup {
  return (op) => hostOps[op]?.descriptor ?? (hasOp(op) ? descriptorOf(getOp(op)) : undefined);
}

/** Validate `doc`, then build it into a fresh `Graph`. Throws `GraphDocError` with every error if
 *  validation finds any. Feedback nodes are built from `init` and closed with `next` once every node
 *  exists; their state key is the document node id, so state survives a rebuild. */
export function buildGraph(doc: GraphDoc, opts: BuildOptions = {}): BuiltGraph {
  const hostOps = opts.hostOps ?? {};
  for (const name of Object.keys(hostOps)) {
    if (hasOp(name)) throw new Error(`buildGraph: host op "${name}" has the name of a registered op`);
  }
  const lookup = lookupWith(hostOps);
  const problems = validateGraph(doc, lookup, { refKinds: opts.refKinds });
  const errors = problems.filter((p) => p.severity === "error");
  if (errors.length) throw new GraphDocError(errors);

  const graph = new Graph();
  const byId = new Map(doc.nodes.map((n) => [n.id, n]));
  const outputs = new Map<string, Record<string, GpuField>>();
  const feedbacks: [NodeDoc, FeedbackHandle][] = [];

  const handleFor = (node: NodeDoc, input: string, v: NodeInput): GpuField => {
    if (!isNodeEdge(v)) {
      if (!opts.resolveRef) throw new Error(`buildGraph: ${node.id}.${input} is a "${v.kind}" host ref, and no resolveRef was given`);
      return opts.resolveRef(v, { node: node.id, input }, graph);
    }
    const outs = outputs.get(v.node)!;
    // Validation has checked the port names one output, or the producer has only one.
    return v.port === undefined ? Object.values(outs)[0]! : outs[v.port]!;
  };

  const build = (node: NodeDoc) => {
    const desc = lookup(node.op)!;
    if (node.op === FEEDBACK) {
      const init = handleFor(node, "init", node.inputs.init as NodeInput);
      const fb = graph.feedback(init, node.id);
      feedbacks.push([node, fb]);
      outputs.set(node.id, { state: fb.state });
      return;
    }
    // Port groups and optional inputs never reach here from a registered op (`defineOp` refuses
    // them), so every input is a plain, wired port.
    const inputs: Record<string, GpuField> = {};
    for (const d of desc.inputs) {
      const v = node.inputs[d.name];
      if (v === undefined || Array.isArray(v)) continue;
      inputs[d.name] = handleFor(node, d.name, v as NodeInput);
    }
    const params = desc.params.parse(node.params) as Record<string, unknown>;
    const host = hostOps[node.op];
    if (host) {
      outputs.set(node.id, host.build(graph, inputs, params));
      return;
    }
    const handles = graph.op(node.op, inputs, params);
    outputs.set(node.id, Object.fromEntries(getOp(node.op).outputs.map((o, i) => [o.name, handles[i]!])));
  };

  // Validation has ruled out cycles within a tick, so a depth-first walk over tick dependencies
  // builds every producer before its readers.
  const done = new Set<string>();
  const visit = (id: string) => {
    if (done.has(id)) return;
    done.add(id);
    const node = byId.get(id)!;
    for (const dep of tickDependencies(node, lookup(node.op))) visit(dep);
    build(node);
  };
  for (const n of doc.nodes) visit(n.id);

  for (const [node, fb] of feedbacks) {
    const next = node.inputs.next;
    if (next !== undefined && !Array.isArray(next)) fb.close(handleFor(node, "next", next as NodeInput));
  }
  return { graph, outputs, warnings: problems };
}
