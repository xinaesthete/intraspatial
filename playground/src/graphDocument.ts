// The composer's save format. Version 2 holds two views of one graph:
// - `graph`: what runs, as a graph document (`intraspatial/graph/document`): op nodes and the edges
//   between them, with instances expanded and groups resolved. Any reader can use it: an agent,
//   MDV, a script. It is written from the canvas on every save.
// - `canvas`: what the composer shows: React Flow's nodes and edges (groups, interface nodes,
//   instances), the reusable subgraph definitions and the node being previewed. React Flow's
//   per-session fields (selection, measured size, drag state) are dropped.
// The composer reads `canvas`. A file with only a graph (a bare document, or one an agent wrote)
// is laid out on load. Version 1 files, which were the canvas alone, still load.
//
// Loading is forgiving where the op registry has moved on and strict where it can't be:
// params an op has gained since the save get their defaults, but an op that no longer exists
// fails the load with its name, rather than producing a graph that throws on the first pull.

import type { Edge, Node } from "@xyflow/react";
import { type GraphDoc, parseGraphDoc } from "../../src/gpu/graph";
import { canvasToDoc, docToCanvas } from "./canvasDoc";
import { defaultParamsFor, getSpec } from "./specs";
import type { DefLibrary, SubgraphDef } from "./subgraphs";

const FORMAT = "intraspatial-graph";
const VERSION = 2;

export interface Sink {
  node: string;
  port?: string;
}

/** What the composer holds, in the form it holds it. */
export interface GraphState {
  nodes: Node[];
  edges: Edge[];
  defs: DefLibrary;
  sink: Sink | null;
}

interface SavedNode {
  id: string;
  type?: string;
  position: { x: number; y: number };
  data: Record<string, unknown>;
}

interface SavedEdge {
  id: string;
  source: string;
  sourceHandle?: string | null;
  target: string;
  targetHandle?: string | null;
}

interface SavedDef {
  name: string;
  label: string;
  nodes: SavedNode[];
  edges: SavedEdge[];
}

export interface GraphDocument {
  format: typeof FORMAT;
  version: typeof VERSION;
  /** Absent when the canvas cannot be flattened (an instance of a missing subgraph, say). */
  graph?: GraphDoc;
  canvas: { nodes: SavedNode[]; edges: SavedEdge[]; defs: Record<string, SavedDef> };
  sink: Sink | null;
}

const saveNode = (n: Node): SavedNode => ({ id: n.id, type: n.type, position: { x: n.position.x, y: n.position.y }, data: n.data });
const saveEdge = (e: Edge): SavedEdge => ({
  id: e.id,
  source: e.source,
  sourceHandle: e.sourceHandle,
  target: e.target,
  targetHandle: e.targetHandle,
});
const saveDef = (d: SubgraphDef): SavedDef => ({
  name: d.name,
  label: d.label,
  nodes: d.nodes.map(saveNode),
  edges: d.edges.map(saveEdge),
});

export function toDocument(state: GraphState): GraphDocument {
  const defs: Record<string, SavedDef> = {};
  for (const [name, d] of Object.entries(state.defs)) defs[name] = saveDef(d);
  let graph: GraphDoc | undefined;
  try {
    graph = canvasToDoc(state.nodes, state.edges, state.defs);
  } catch {
    // The canvas still saves; only the flattened view is missing until the canvas is fixed.
  }
  return {
    format: FORMAT,
    version: VERSION,
    ...(graph ? { graph } : {}),
    canvas: { nodes: state.nodes.map(saveNode), edges: state.edges.map(saveEdge), defs },
    sink: state.sink,
  };
}

export function serializeGraph(state: GraphState): string {
  return `${JSON.stringify(toDocument(state), null, 2)}\n`;
}

const isRecord = (v: unknown): v is Record<string, unknown> => typeof v === "object" && v !== null && !Array.isArray(v);

function readNode(v: unknown, where: string, unknownOps: Set<string>): Node {
  if (!isRecord(v) || typeof v.id !== "string" || !isRecord(v.position) || !isRecord(v.data)) {
    throw new Error(`${where}: a node is missing its id, position or data`);
  }
  const { x, y } = v.position;
  if (typeof x !== "number" || typeof y !== "number") throw new Error(`${where}: node ${v.id} has a non-numeric position`);
  const type = typeof v.type === "string" ? v.type : undefined;
  let data = v.data;
  if (type === "op") {
    const opName = data.opName;
    if (typeof opName !== "string") throw new Error(`${where}: op node ${v.id} has no opName`);
    let defaults: Record<string, unknown> = {};
    try {
      defaults = defaultParamsFor(getSpec(opName));
    } catch {
      unknownOps.add(opName);
    }
    const saved = isRecord(data.params) ? data.params : {};
    data = { ...data, params: { ...defaults, ...saved } };
  }
  return { id: v.id, type, position: { x, y }, data };
}

function readEdge(v: unknown, where: string): Edge {
  if (!isRecord(v) || typeof v.id !== "string" || typeof v.source !== "string" || typeof v.target !== "string") {
    throw new Error(`${where}: an edge is missing its id, source or target`);
  }
  const handle = (h: unknown) => (typeof h === "string" ? h : null);
  return { id: v.id, source: v.source, sourceHandle: handle(v.sourceHandle), target: v.target, targetHandle: handle(v.targetHandle) };
}

const readList = <T>(v: unknown, where: string, read: (item: unknown) => T): T[] => {
  if (!Array.isArray(v)) throw new Error(`${where} is not a list`);
  return v.map(read);
};

/** Parse a saved graph: a composer file (version 1 or 2) or a bare graph document. Throws with a
 *  readable message when the text is none of these. */
export function parseGraph(text: string): GraphState {
  let raw: unknown;
  try {
    raw = JSON.parse(text);
  } catch (e) {
    throw new Error(`not JSON: ${e instanceof Error ? e.message : String(e)}`);
  }
  if (isRecord(raw) && raw.format === undefined && raw.schemaVersion !== undefined) return fromGraphDoc(raw, null);
  if (!isRecord(raw) || raw.format !== FORMAT) {
    throw new Error(`not a saved graph (expected "format": "${FORMAT}", or a graph document with "schemaVersion")`);
  }
  if (raw.version === 1) return readCanvas(raw, raw.sink);
  if (raw.version !== VERSION) throw new Error(`saved with format version ${String(raw.version)}; this composer reads up to ${VERSION}`);
  if (raw.canvas !== undefined) {
    if (!isRecord(raw.canvas)) throw new Error("canvas is not an object");
    return readCanvas(raw.canvas, raw.sink);
  }
  if (raw.graph === undefined) throw new Error("the file has neither a canvas nor a graph");
  return fromGraphDoc(raw.graph, raw.sink);
}

/** A graph document with no canvas: checked, laid out, then read like a saved canvas. */
function fromGraphDoc(json: unknown, sink: unknown): GraphState {
  const parsed = parseGraphDoc(json);
  if (!parsed.ok) throw new Error(`not a graph document: ${parsed.problems.map((p) => p.message).join("; ")}`);
  const { nodes, edges } = docToCanvas(parsed.doc);
  return readCanvas({ nodes, edges }, sink);
}

/** The canvas half: nodes, edges, subgraph definitions (a version 1 file is this alone). */
function readCanvas(raw: Record<string, unknown>, rawSink: unknown): GraphState {
  const unknownOps = new Set<string>();
  const nodes = readList(raw.nodes, "nodes", (n) => readNode(n, "graph", unknownOps));
  const edges = readList(raw.edges, "edges", (e) => readEdge(e, "graph"));
  const defs = readDefs(raw.defs, unknownOps);
  if (unknownOps.size) throw new Error(`uses ops this composer does not have: ${[...unknownOps].join(", ")}`);
  return { nodes, edges, defs, sink: readSink(rawSink) };
}

function readDefs(raw: unknown, unknownOps: Set<string>): DefLibrary {
  const defs: DefLibrary = {};
  if (raw === undefined) return defs;
  if (!isRecord(raw)) throw new Error("defs is not an object");
  for (const [name, d] of Object.entries(raw)) {
    if (!isRecord(d)) throw new Error(`subgraph ${name} is not an object`);
    const where = `subgraph ${name}`;
    defs[name] = {
      name,
      label: typeof d.label === "string" ? d.label : name,
      nodes: readList(d.nodes, `${where} nodes`, (n) => readNode(n, where, unknownOps)),
      edges: readList(d.edges, `${where} edges`, (e) => readEdge(e, where)),
    };
  }
  return defs;
}

function readSink(raw: unknown): Sink | null {
  if (!isRecord(raw) || typeof raw.node !== "string") return null;
  return typeof raw.port === "string" ? { node: raw.node, port: raw.port } : { node: raw.node };
}

/** The composer numbers new ids from a counter (`x101`, `e102`, `group#103`…). After a load it
 *  must start past every number already in use, or a new node could take an existing id. */
export function nextIdSeq(state: GraphState, floor = 100): number {
  let max = floor - 1;
  const see = (id: string) => {
    const m = /(\d+)$/.exec(id);
    if (m) max = Math.max(max, Number(m[1]));
  };
  const scan = (nodes: Node[], edges: Edge[]) => {
    for (const n of nodes) see(n.id);
    for (const e of edges) see(e.id);
  };
  scan(state.nodes, state.edges);
  for (const d of Object.values(state.defs)) scan(d.nodes, d.edges);
  return max + 1;
}
