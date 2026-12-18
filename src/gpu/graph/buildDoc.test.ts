import { describe, expect, it } from "vite-plus/test";
import { z } from "zod";
import { buildGraph, GraphDocError, type HostOp } from "./buildDoc";
import { defineDescriptor } from "./descriptor";
import type { GraphDoc, NodeDoc } from "./document";
import type { Graph } from "./graph";
import "./ops/index";

const node = (id: string, op: string, inputs: NodeDoc["inputs"] = {}, params: Record<string, unknown> = {}): NodeDoc => ({
  id,
  op,
  opVersion: 1,
  params,
  inputs,
});
const edge = (n: string) => ({ kind: "node" as const, node: n });
const doc = (...nodes: NodeDoc[]): GraphDoc => ({ schemaVersion: 1, nodes });

const resolveRef = (_ref: unknown, _at: unknown, graph: Graph) => graph.points([1, 2, 3], [4, 5, 6]);

/** The runtime graph's structure with its ids replaced by build order, so two builds compare. */
function structure(graph: Graph) {
  const ids = [...graph.nodes.keys()];
  const at = (id: string) => ids.indexOf(id);
  return [...graph.nodes.values()].map((n) => ({
    op: n.op,
    params: n.params,
    inputs: Object.fromEntries(Object.entries(n.inputs).map(([k, e]) => [k, [at(e.node), e.port]])),
  }));
}

describe("buildGraph", () => {
  it("builds the graph the builder would, readers after producers whatever the node order", () => {
    // Readers first: the build must still add producers before them.
    const d = doc(
      node("t", "threshold", { in: edge("z") }, { thresh: 1.96 }),
      node("z", "getisOrd", { grid: edge("s") }, { radius: 2 }),
      node("s", "splatDensity", { points: { kind: "cells" } }, { width: 8, height: 8, sigma: 1 }),
    );
    const built = buildGraph(d, { resolveRef });

    const { graph: hand } = buildGraph(doc(), {});
    const pts = hand.points([1, 2, 3], [4, 5, 6]);
    const s = hand.op1("splatDensity", { points: pts }, { width: 8, height: 8, sigma: 1 });
    const z = hand.op1("getisOrd", { grid: s }, { radius: 2 });
    hand.op1("threshold", { in: z }, { thresh: 1.96 });

    expect(structure(built.graph)).toEqual(structure(hand));
    expect(Object.keys(built.outputs.get("s")!)).toEqual(["density"]);
    expect(built.outputs.get("t")!.out!.producer).toBe([...built.graph.nodes.keys()].at(-1));
  });

  it("throws every error at once", () => {
    const d = doc(node("t", "threshold"), node("u", "noSuchOp"));
    expect(() => buildGraph(d)).toThrow(GraphDocError);
    try {
      buildGraph(d);
    } catch (e) {
      expect((e as GraphDocError).problems.map((p) => p.node)).toEqual(["u", "t"]);
    }
  });

  it("needs resolveRef for a host ref", () => {
    expect(() => buildGraph(doc(node("t", "threshold", { in: { kind: "grid" } })))).toThrow(/no resolveRef/);
  });

  it("closes a feedback loop, keyed by the document id", () => {
    const d = doc(
      node("seed", "splatDensity", { points: { kind: "cells" } }, { width: 8, height: 8 }),
      node("fb", "feedback", { init: edge("seed"), next: edge("t") }),
      node("t", "threshold", { in: edge("fb") }),
    );
    const { graph, outputs } = buildGraph(d, { resolveRef });
    const fb = [...graph.nodes.values()].find((n) => n.op === "feedback")!;
    expect(fb.stableKey).toBe("fb");
    expect(fb.inputs.next!.node).toBe(outputs.get("t")!.out!.producer);
  });

  it("builds host ops, and refuses one named like a registered op", () => {
    const ring: HostOp = {
      descriptor: defineDescriptor({
        name: "ring",
        version: 1,
        label: "Ring",
        inputs: [],
        outputs: [{ name: "points", kind: "points" }],
        params: z.object({ n: z.number().int().default(4) }),
      }),
      build: (graph, _inputs, params) => {
        const n = params.n as number;
        const t = Array.from({ length: n }, (_, i) => (2 * Math.PI * i) / n);
        return { points: graph.points(t.map(Math.cos), t.map(Math.sin)) };
      },
    };
    const d = doc(node("r", "ring"), node("s", "splatDensity", { points: edge("r") }, { width: 8, height: 8 }));
    const { outputs } = buildGraph(d, { hostOps: { ring } });
    expect(outputs.get("r")!.points!.shape).toEqual({ kind: "points", n: 4 });
    expect(() => buildGraph(d, { hostOps: { threshold: ring } })).toThrow(/name of a registered op/);
  });

  it("passes warnings back", () => {
    const d: GraphDoc = { schemaVersion: 1, nodes: [{ ...node("t", "threshold", { in: { kind: "grid" } }), opVersion: 0 }] };
    const { warnings } = buildGraph(d, { resolveRef: (_r, _a, g) => g.grid([0, 1], 2, 1) });
    expect(warnings.map((w) => w.severity)).toEqual(["warning"]);
  });
});
