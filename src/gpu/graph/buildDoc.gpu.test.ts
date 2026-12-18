import { describe, expect, it } from "vite-plus/test";
import { buildGraph, Graph, type GraphDoc, pullData } from "./index";

// A document built by `buildGraph` runs to the same values as the graph written by hand. Own file ⇒
// own fork (Dawn teardown isolation, ADR-0002/0003).

const xs = Array.from({ length: 60 }, (_, i) => (i < 40 ? 20 + (i % 7) * 0.6 : (i * 13) % 40));
const ys = Array.from({ length: 60 }, (_, i) => (i < 40 ? 20 + Math.floor(i / 7) * 0.6 : (i * 29) % 40));
const splat = { width: 40, height: 40, sigma: 2, bbox: [0, 0, 40, 40] };

describe("buildGraph — runs", () => {
  it("a built document pulls the same values as the hand-built graph", async () => {
    const doc: GraphDoc = {
      schemaVersion: 1,
      nodes: [
        { id: "s", op: "splatDensity", opVersion: 1, params: splat, inputs: { points: { kind: "cells" } } },
        { id: "z", op: "getisOrd", opVersion: 1, params: { radius: 2 }, inputs: { grid: { kind: "node", node: "s" } } },
        { id: "t", op: "threshold", opVersion: 1, params: { thresh: 1.96 }, inputs: { in: { kind: "node", node: "z" } } },
      ],
    };
    const built = buildGraph(doc, { resolveRef: (_ref, _at, g) => g.points(xs, ys) });
    const fromDoc = await pullData(built.graph, built.outputs.get("t")!.out!);

    const g = new Graph();
    const s = g.op1("splatDensity", { points: g.points(xs, ys) }, splat);
    const t = g.op1("threshold", { in: g.op1("getisOrd", { grid: s }, { radius: 2 }) }, { thresh: 1.96 });
    const byHand = await pullData(g, t);

    expect(fromDoc.length).toBe(40 * 40);
    expect([...fromDoc]).toEqual([...byHand]);
    expect(fromDoc.some((v) => v === 1)).toBe(true); // the cluster is a hotspot
  });
});
