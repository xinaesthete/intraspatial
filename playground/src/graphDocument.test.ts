import type { Node } from "@xyflow/react";
import { describe, expect, it } from "vite-plus/test";
import { EXAMPLES } from "./examples";
import type { GraphState } from "./graphDocument";
import { nextIdSeq, parseGraph, serializeGraph, toDocument } from "./graphDocument";

const stateOf = (i: number): GraphState => {
  const ex = EXAMPLES[i];
  if (!ex) throw new Error(`no example ${i}`);
  return { nodes: ex.nodes, edges: ex.edges, defs: ex.defs ?? {}, sink: ex.sink };
};

const opNode = (id: string, opName: string, params: Record<string, unknown>): Node => ({
  id,
  type: "op",
  position: { x: 1, y: 2 },
  data: { opName, params },
});

describe("graph document", () => {
  it("round-trips every example, subgraph definitions included", () => {
    for (let i = 0; i < EXAMPLES.length; i++) {
      const state = stateOf(i);
      const again = parseGraph(serializeGraph(state));
      expect(toDocument(again)).toEqual(toDocument(state));
    }
    expect(EXAMPLES.some((ex) => ex.defs && Object.keys(ex.defs).length > 0)).toBe(true);
  });

  it("drops React Flow's session fields", () => {
    const node = { ...opNode("a", "splatDensity", {}), selected: true, dragging: true, measured: { width: 10, height: 20 } };
    const [saved] = toDocument({ nodes: [node], edges: [], defs: {}, sink: null }).canvas.nodes;
    expect(Object.keys(saved ?? {}).sort()).toEqual(["data", "id", "position", "type"]);
  });

  it("fills params an op has gained since the save, keeping the saved ones", () => {
    const text = serializeGraph({ nodes: [opNode("a", "splatDensity", { sigma: 7 })], edges: [], defs: {}, sink: null });
    const params = parseGraph(text).nodes[0]?.data.params as Record<string, unknown>;
    expect(params.sigma).toBe(7);
    expect(Object.keys(params).length).toBeGreaterThan(1);
  });

  it("names ops the registry no longer has", () => {
    const text = serializeGraph({ nodes: [opNode("a", "noSuchOp", {})], edges: [], defs: {}, sink: null });
    expect(() => parseGraph(text)).toThrow(/noSuchOp/);
  });

  it("rejects text that is not a saved graph", () => {
    expect(() => parseGraph("{")).toThrow(/not JSON/);
    expect(() => parseGraph('{"nodes": []}')).toThrow(/not a saved graph/);
    expect(() => parseGraph('{"format": "intraspatial-graph", "version": 99, "nodes": [], "edges": []}')).toThrow(/version 99/);
    expect(() => parseGraph('{"format": "intraspatial-graph", "version": 2}')).toThrow(/neither a canvas nor a graph/);
  });

  it("starts new ids past every numbered id in the graph and its definitions", () => {
    const state: GraphState = {
      nodes: [opNode("x140", "splatDensity", {})],
      edges: [{ id: "e7", source: "x140", target: "x140" }],
      defs: { D: { name: "D", label: "D", nodes: [opNode("group#212", "splatDensity", {})], edges: [] } },
      sink: null,
    };
    expect(nextIdSeq(state)).toBe(213);
    expect(nextIdSeq({ nodes: [], edges: [], defs: {}, sink: null })).toBe(100);
  });
});

describe("graph document: versions and readers", () => {
  it("writes the graph that runs beside the canvas", () => {
    const state: GraphState = {
      nodes: [opNode("p", "blobPoints", {}), opNode("s", "splatDensity", {})],
      edges: [{ id: "e1", source: "p", sourceHandle: "points", target: "s", targetHandle: "points" }],
      defs: {},
      sink: { node: "s" },
    };
    const doc = toDocument(state);
    expect(doc.version).toBe(2);
    expect(doc.graph?.nodes.map((n) => [n.id, n.op, n.inputs])).toEqual([
      ["p", "blobPoints", {}],
      ["s", "splatDensity", { points: { kind: "node", node: "p", port: "points" } }],
    ]);
  });

  it("still reads a version 1 file", () => {
    const v1 = {
      format: "intraspatial-graph",
      version: 1,
      nodes: [{ id: "a", type: "op", position: { x: 0, y: 0 }, data: { opName: "splatDensity", params: { sigma: 3 } } }],
      edges: [],
      defs: {},
      sink: { node: "a" },
    };
    const state = parseGraph(JSON.stringify(v1));
    expect(state.nodes[0]?.data.params).toMatchObject({ sigma: 3 });
    expect(state.sink).toEqual({ node: "a" });
  });

  it("lays out a bare graph document, producers to the left", () => {
    const doc = {
      schemaVersion: 1,
      nodes: [
        { id: "t", op: "threshold", opVersion: 1, params: {}, inputs: { in: { kind: "node", node: "s" } } },
        { id: "s", op: "splatDensity", opVersion: 1, params: {}, inputs: { points: { kind: "node", node: "p" } } },
        { id: "p", op: "blobPoints", opVersion: 1, params: {}, inputs: {} },
      ],
    };
    const state = parseGraph(JSON.stringify(doc));
    const x = (id: string) => state.nodes.find((n) => n.id === id)!.position.x;
    expect(x("p")).toBeLessThan(x("s"));
    expect(x("s")).toBeLessThan(x("t"));
    expect(state.edges.map((e) => [e.source, e.sourceHandle, e.target, e.targetHandle])).toEqual([
      ["s", "density", "t", "in"],
      ["p", "points", "s", "points"],
    ]);
  });

  it("refuses a document the canvas cannot show", () => {
    const doc = { schemaVersion: 1, nodes: [{ id: "t", op: "threshold", opVersion: 1, params: {}, inputs: { in: { kind: "image" } } }] };
    expect(() => parseGraph(JSON.stringify(doc))).toThrow(/cannot show "image" host refs/);
    expect(() => parseGraph('{"schemaVersion": 1, "nodes": [{"id": "a"}]}')).toThrow(/not a graph document/);
  });
});
