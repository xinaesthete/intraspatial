// Turn the React Flow canvas into a graph document, build it with the core's `buildGraph`, then pull
// or advance a chosen output. The canvas state is the explicit graph; `canvasToDoc` says what of it
// runs, and the generated sources join the build as host ops.
import type { Edge, Node } from "@xyflow/react";
import type { FieldValue, GpuField, GraphMemo, GraphProblem, SimState } from "../../src/gpu/graph";
import { advance, buildGraph as buildDoc, createSimState, type Graph, GraphDocError, pull } from "../../src/gpu/graph";
import { browserBackend } from "../../src/gpu/graph/backend.browser";
import { canvasToDoc, SOURCE_HOST_OPS } from "./canvasDoc";
import { getSpec } from "./specs";
import type { DefLibrary } from "./subgraphs";

export interface NodeData {
  opName: string;
  params: Record<string, unknown>;
  [key: string]: unknown;
}

export interface BuildResult {
  graph: Graph;
  /** Each canvas op node's output handles (an expanded instance's ops as `inst/orig`). */
  produced: Map<string, Record<string, GpuField>>;
}

const FEEDBACK = "feedback";

export function graphHasFeedback(nodes: Node[]): boolean {
  return nodes.some((n) => (n.data as unknown as NodeData).opName === FEEDBACK);
}

/** Build the canvas into a runtime graph. Throws with every problem the document has, each named by
 *  its node's label. */
export function buildGraph(nodes: Node[], edges: Edge[], defs: DefLibrary = {}): BuildResult {
  const doc = canvasToDoc(nodes, edges, defs);
  try {
    const { graph, outputs } = buildDoc(doc, { hostOps: SOURCE_HOST_OPS });
    return { graph, produced: outputs };
  } catch (e) {
    if (!(e instanceof GraphDocError)) throw e;
    const ops = new Map(doc.nodes.map((n) => [n.id, n.op]));
    throw new Error(e.problems.map((p) => describeProblem(p, ops)).join("\n"));
  }
}

function describeProblem(p: GraphProblem, ops: ReadonlyMap<string, string>): string {
  const op = p.node === undefined ? undefined : ops.get(p.node);
  if (op === undefined) return p.message;
  let label = op;
  try {
    label = getSpec(op).label;
  } catch {
    // an unknown op: the message names it
  }
  return `${label} (${p.node}): ${p.message}`;
}

function pickHandle(produced: BuildResult["produced"], nodeId: string, port?: string): GpuField {
  const map = produced.get(nodeId);
  if (!map) throw new Error("node not in graph");
  const handle = port ? map[port] : Object.values(map)[0];
  if (!handle) throw new Error("node has no output to pull");
  return handle;
}

/** Build + pull one output of one node (one tick from the seed for feedback graphs).
 *  A persistent `cache` reuses unchanged upstream nodes. */
export async function runNode(
  nodes: Node[],
  edges: Edge[],
  nodeId: string,
  port?: string,
  cache?: GraphMemo,
  defs: DefLibrary = {},
  onValue?: (key: string, value: FieldValue) => void,
): Promise<FieldValue> {
  const { graph, produced } = buildGraph(nodes, edges, defs);
  return pull(graph, pickHandle(produced, nodeId, port), {
    ctx: { backend: browserBackend },
    cache,
    onValue: wrapOnValue(produced, onValue),
  });
}

/** The executor reports values keyed by *graph* node id (`fdwt#3:coeffs`); the UI keys
 *  by *canvas* node id (`fwd:coeffs`). `produced` links them (each handle's `producer`
 *  is the graph id), so translate back to canvas keys for the caller. */
function wrapOnValue(
  produced: Map<string, Record<string, GpuField>>,
  onValue?: (key: string, value: FieldValue) => void,
): ((key: string, value: FieldValue) => void) | undefined {
  if (!onValue) return undefined;
  const g2c = new Map<string, string>();
  for (const [cid, ports] of produced) {
    for (const portName in ports) {
      // `portName` comes from `for..in ports`, so the entry is always present; `f?.` would
      // just bake a literal "undefined:undefined" key if the invariant broke, hiding it.
      // biome-ignore lint/style/noNonNullAssertion: own enumerable key of `ports`, provably present
      const f = ports[portName]!;
      g2c.set(`${f.producer}:${f.outPort}`, `${cid}:${portName}`);
    }
  }
  return (key, value) => onValue(g2c.get(key) ?? key, value);
}

/** Build + advance a feedback graph by `steps` ticks, persisting `state` across
 *  calls so the simulation continues frame to frame. */
export async function advanceNode(
  nodes: Node[],
  edges: Edge[],
  nodeId: string,
  port: string | undefined,
  opts: { steps?: number; state: SimState; reset?: boolean; defs?: DefLibrary; onValue?: (key: string, value: FieldValue) => void },
): Promise<FieldValue> {
  const { graph, produced } = buildGraph(nodes, edges, opts.defs ?? {});
  return advance(graph, pickHandle(produced, nodeId, port), {
    ctx: { backend: browserBackend },
    steps: opts.steps,
    state: opts.state,
    reset: opts.reset,
    onValue: wrapOnValue(produced, opts.onValue),
  });
}

export type { SimState };
export { createSimState };
