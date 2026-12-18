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
    const [saved] = toDocument({ nodes: [node], edges: [], defs: {}, sink: null }).nodes;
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
