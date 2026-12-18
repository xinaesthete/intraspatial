import { describe, expect, it } from "vite-plus/test";
import { isNodeEdge, validateGraph } from "../../src/gpu/graph";
import { buildGraph } from "./buildGraph";
import { canvasToDoc, lookupComposerOp } from "./canvasDoc";
import { EXAMPLES } from "./examples";
import { parseGraph, serializeGraph } from "./graphDocument";
import { registerExtraOps } from "./extraOps";

registerExtraOps();

describe("canvas → graph document", () => {
  it.each(EXAMPLES.map((ex, i) => [ex.label, i] as const))("%s: its document is valid and builds", (_label, i) => {
    const ex = EXAMPLES[i]!;
    const doc = canvasToDoc(ex.nodes, ex.edges, ex.defs ?? {});
    expect(validateGraph(doc, lookupComposerOp).filter((p) => p.severity === "error")).toEqual([]);
    const { produced } = buildGraph(ex.nodes, ex.edges, ex.defs ?? {});
    expect(ex.sink ? produced.has(ex.sink.node) : true).toBe(true);
  });

  it("expands instances and resolves edges through groups to the producing op", () => {
    const ex = EXAMPLES.find((e) => e.defs && Object.keys(e.defs).length > 0)!;
    const doc = canvasToDoc(ex.nodes, ex.edges, ex.defs);
    const ids = new Set(doc.nodes.map((n) => n.id));
    // Every edge in the document joins two op nodes it holds: no group, interface or instance.
    for (const n of doc.nodes) {
      for (const v of Object.values(n.inputs)) {
        for (const i of Array.isArray(v) ? v.map((m) => m.input) : [v]) if (i && isNodeEdge(i)) expect(ids.has(i.node)).toBe(true);
      }
    }
    expect(doc.nodes.some((n) => n.id.includes("/"))).toBe(true); // an expanded instance's ops
  });

  it("a document written from the canvas loads without its canvas, and runs the same", () => {
    const ex = EXAMPLES[0]!;
    const saved = JSON.parse(serializeGraph({ nodes: ex.nodes, edges: ex.edges, defs: ex.defs ?? {}, sink: ex.sink }));
    const alone = parseGraph(JSON.stringify(saved.graph));
    expect(canvasToDoc(alone.nodes, alone.edges, alone.defs)).toEqual(saved.graph);
  });
});
