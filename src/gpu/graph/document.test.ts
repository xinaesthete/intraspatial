import { describe, expect, it } from "vite-plus/test";
import { z } from "zod";
import { lookupWith } from "./buildDoc";
import { defineDescriptor } from "./descriptor";
import { type GraphDoc, type NodeDoc, parseGraphDoc, validateGraph } from "./document";
import "./ops/index";

const lookup = lookupWith();
const node = (id: string, op: string, inputs: NodeDoc["inputs"] = {}, params: Record<string, unknown> = {}, opVersion = 1): NodeDoc => ({
  id,
  op,
  opVersion,
  params,
  inputs,
});
const edge = (n: string, port?: string) => (port ? { kind: "node" as const, node: n, port } : { kind: "node" as const, node: n });
const doc = (...nodes: NodeDoc[]): GraphDoc => ({ schemaVersion: 1, nodes });

/** Host ref → splat → hotspots → threshold: a chain over three registered ops. */
const chain = () =>
  doc(
    node("s", "splatDensity", { points: { kind: "cells", table: "cells" } }, { width: 40, height: 40, sigma: 2 }),
    node("z", "getisOrd", { grid: edge("s") }, { radius: 2 }),
    node("t", "threshold", { in: edge("z", "z") }, { thresh: 1.96 }),
  );

const messages = (d: GraphDoc, opts?: Parameters<typeof validateGraph>[2]) =>
  validateGraph(d, lookup, opts).map((p) => `${p.node}: ${p.message}`);

describe("parseGraphDoc", () => {
  it("reads a document and refuses a malformed one", () => {
    expect(parseGraphDoc(chain()).ok).toBe(true);
    const bad = parseGraphDoc({ schemaVersion: 1, nodes: [{ id: "a", op: "threshold", params: {}, inputs: {} }] });
    expect(bad.ok).toBe(false);
    expect(!bad.ok && bad.problems[0]!.message).toMatch(/nodes\.0\.opVersion/);
  });

  it("refuses a newer schema version", () => {
    const r = parseGraphDoc({ schemaVersion: 99, nodes: [] });
    expect(!r.ok && r.problems[0]!.message).toMatch(/schema version 99/);
  });

  it("does not take a node edge without its node for a host ref", () => {
    expect(parseGraphDoc(doc(node("t", "threshold", { in: { kind: "node" } }))).ok).toBe(false);
  });
});

describe("validateGraph", () => {
  it("passes a valid chain", () => {
    expect(validateGraph(chain(), lookup)).toEqual([]);
  });

  it("reports every problem at once, each with its node", () => {
    const d = doc(
      node("a", "threshold", { in: edge("missing") }, { thresh: 99 }),
      node("a", "threshold"),
      node("u", "noSuchOp"),
      node("s", "splatDensity", { points: { kind: "cells" }, extra: { kind: "cells" } }, { width: 10, height: 10 }),
    );
    expect(messages(d)).toEqual(
      expect.arrayContaining([
        `a: two nodes have the id "a"`,
        `u: unknown op "noSuchOp"`,
        expect.stringMatching(/^a: param thresh: /),
        `s: no input "extra"`,
      ]),
    );
  });

  it("checks inputs: missing, to no node, to no output, of the wrong kind", () => {
    const d = doc(
      node("s", "splatDensity", { points: { kind: "cells" } }, { width: 10, height: 10 }),
      node("t1", "threshold"),
      node("t2", "threshold", { in: edge("ghost") }),
      node("t3", "threshold", { in: edge("s", "nope") }),
      node("p", "splatDensity", { points: edge("s") }, { width: 10, height: 10 }),
    );
    expect(messages(d)).toEqual([
      `t1: missing input "in"`,
      `t2: input "in": no node "ghost"`,
      `t3: input "in": node "s" has no output "nope"`,
      `p: input "points" takes points; "s".density is grid`,
    ]);
  });

  it("refuses a cycle within a tick, and allows one through feedback's next", () => {
    expect(messages(doc(node("a", "threshold", { in: edge("b") }), node("b", "threshold", { in: edge("a") })))).toEqual([
      `a: cycle a → b → a: a cycle must pass through a delayed input (feedback's "next")`,
    ]);
    const loop = doc(
      node("seed", "splatDensity", { points: { kind: "cells" } }, { width: 10, height: 10 }),
      node("fb", "feedback", { init: edge("seed"), next: edge("t") }),
      node("t", "threshold", { in: edge("fb") }),
    );
    expect(validateGraph(loop, lookup)).toEqual([]);
  });

  it("compares op versions: newer is an error, older a warning", () => {
    const problems = validateGraph(
      doc(node("t", "threshold", { in: { kind: "grid" } }, {}, 2), node("u", "threshold", { in: { kind: "grid" } }, {}, 0)),
      lookup,
    );
    expect(problems.map((p) => [p.node, p.severity])).toEqual([
      ["t", "error"],
      ["u", "warning"],
    ]);
  });

  it("checks host ref kinds when the host names them", () => {
    expect(messages(chain(), { refKinds: new Set(["cells"]) })).toEqual([]);
    expect(messages(chain(), { refKinds: new Set(["image"]) })).toEqual([`s: input "points": no host ref of kind "cells"`]);
  });

  it("checks port groups against their declaration", () => {
    const stack = defineDescriptor({
      name: "stack",
      version: 1,
      label: "Stack",
      inputs: [{ name: "channels", kind: "grid", many: { min: 1, max: 2, member: "channel" } }],
      outputs: [{ name: "out", kind: "grid" }],
      params: z.object({}),
    });
    const look = (op: string) => (op === "stack" ? stack : lookup(op));
    const grid = { kind: "grid" };
    expect(validateGraph(doc(node("k", "stack", { channels: [{ member: "a", input: grid }] })), look)).toEqual([]);
    expect(validateGraph(doc(node("k", "stack", { channels: [{ member: "a", input: null }] })), look).map((p) => p.message)).toEqual([
      `missing input "channels/a"`,
    ]);
    const three = ["a", "b", "c"].map((member) => ({ member, input: grid }));
    expect(validateGraph(doc(node("k", "stack", { channels: three })), look).map((p) => p.message)).toEqual([
      `stack: group "channels" has 3 members, wants 1–2`,
    ]);
  });
});
