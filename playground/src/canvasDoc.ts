// The composer's canvas as a graph document (`intraspatial/graph/document`), and back.
//
// The canvas holds more than a document: groups, their interface nodes, instances of reusable
// subgraphs, positions. `canvasToDoc` keeps what runs. Instances are expanded and edges through
// groups and interfaces are resolved to the op that produces the value, so a document node id is a
// canvas op id (`inst/orig` inside an expanded instance). `docToCanvas` goes the other way for a
// document with no canvas beside it (one an agent wrote), laying its nodes out in columns.
//
// The playground's generated sources are not registry ops: they reach the core build as host ops.
import type { Edge, Node } from "@xyflow/react";
import type { GraphDoc, HostOp, NodeDoc } from "../../src/gpu/graph";
import { descriptorFromSpecs, isNodeEdge, lookupWith, tickDependencies } from "../../src/gpu/graph";
import { isOpNode, resolveSource } from "./grouping";
import { SOURCES } from "./sources";
import { getSpec } from "./specs";
import type { DefLibrary } from "./subgraphs";
import { expandInstances } from "./subgraphs";

/** The generated sources as host ops: lifted descriptors, built by their own `make`. */
export const SOURCE_HOST_OPS: Readonly<Record<string, HostOp>> = Object.fromEntries(
  SOURCES.map((s): [string, HostOp] => [
    s.name,
    {
      descriptor: descriptorFromSpecs({
        name: s.name,
        label: s.label,
        describe: s.describe,
        category: "Sources",
        inputs: [],
        outputs: s.outputs,
        params: s.params,
      }),
      build: (graph, _inputs, params) => s.make(graph, params),
    },
  ]),
);

/** Every op the composer offers, registry and sources, as descriptors. */
export const lookupComposerOp = lookupWith(SOURCE_HOST_OPS);

interface OpData {
  opName: string;
  params?: Record<string, unknown>;
  label?: unknown;
}

/** What runs on the canvas, as a document. Does not validate: `validateGraph` and `buildGraph` do. */
export function canvasToDoc(canvasNodes: Node[], canvasEdges: Edge[], defs: DefLibrary = {}): GraphDoc {
  const { nodes: all, edges: allEdges } = expandInstances(canvasNodes, canvasEdges, defs);
  const ops = all.filter(isOpNode);
  const docs = new Map<string, NodeDoc>();
  for (const n of ops) {
    const data = n.data as unknown as OpData;
    docs.set(n.id, {
      id: n.id,
      ...(typeof data.label === "string" ? { label: data.label } : {}),
      op: data.opName,
      opVersion: lookupComposerOp(data.opName)?.version ?? 1,
      params: data.params ?? {},
      inputs: {},
    });
  }
  for (const e of allEdges) {
    const target = docs.get(e.target);
    if (!target || !e.targetHandle) continue;
    const inputs = target.inputs as Record<string, unknown>;
    if (Object.hasOwn(inputs, e.targetHandle)) continue; // the first edge into a port wins, as it always has
    const from = resolveSource(all, allEdges, e.source, e.sourceHandle ?? "out");
    if (from && docs.has(from.node)) inputs[e.targetHandle] = { kind: "node", node: from.node, port: from.port };
  }
  return { schemaVersion: 1, nodes: [...docs.values()] };
}

const COLUMN = 280;
const ROW = 170;

/** A document as canvas nodes and edges, each node in the column of its longest chain of producers.
 *  Throws on what the canvas cannot show yet: host refs and port groups. */
export function docToCanvas(doc: GraphDoc): { nodes: Node[]; edges: Edge[] } {
  const byId = new Map(doc.nodes.map((n) => [n.id, n]));
  const depth = new Map<string, number>();
  const depthOf = (id: string, path: Set<string>): number => {
    const known = depth.get(id);
    if (known !== undefined) return known;
    const node = byId.get(id);
    if (!node || path.has(id)) return 0; // a missing node or a cycle: validation reports both
    path.add(id);
    const deps = tickDependencies(node, lookupComposerOp(node.op)).filter((d) => byId.has(d));
    const d = deps.length ? 1 + Math.max(...deps.map((dep) => depthOf(dep, path))) : 0;
    path.delete(id);
    depth.set(id, d);
    return d;
  };

  const rows = new Map<number, number>();
  const nodes: Node[] = doc.nodes.map((n) => {
    const col = depthOf(n.id, new Set());
    const row = rows.get(col) ?? 0;
    rows.set(col, row + 1);
    const data: Record<string, unknown> = { opName: n.op, params: n.params };
    if (n.label !== undefined) data.label = n.label;
    return { id: n.id, type: "op", position: { x: 80 + col * COLUMN, y: 80 + row * ROW }, data };
  });

  const edges: Edge[] = [];
  for (const n of doc.nodes) {
    for (const [input, v] of Object.entries(n.inputs)) {
      if (Array.isArray(v)) throw new Error(`node ${n.id}: the composer cannot show port groups yet ("${input}")`);
      const ref = v as Exclude<typeof v, readonly unknown[]>;
      if (!isNodeEdge(ref)) throw new Error(`node ${n.id}: the composer cannot show "${ref.kind}" host refs yet ("${input}")`);
      const producer = byId.get(ref.node);
      const port = ref.port ?? (producer ? onlyOutput(producer.op) : undefined) ?? "out";
      edges.push({ id: `e${edges.length + 1}`, source: ref.node, sourceHandle: port, target: n.id, targetHandle: input });
    }
  }
  return { nodes, edges };
}

/** An op's first output, for an edge that names no port. `undefined` for an op the composer lacks:
 *  loading names those. */
function onlyOutput(op: string): string | undefined {
  try {
    return getSpec(op).outputs[0]?.name;
  } catch {
    return undefined;
  }
}
