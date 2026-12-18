import { readFileSync } from "node:fs";
import { describe, expect, it } from "vite-plus/test";
import { z } from "zod";
import { defineOp, descriptorOf, opDefaults, paramSpecsOf } from "./defineOp";
import {
  controlsOf,
  defaultParamsOf,
  defineDescriptor,
  expandInputs,
  flatInputs,
  groupMembersOf,
  groupPortKey,
  type InputNames,
  inputProblems,
  type NodeInputs,
  outputsOf,
  type OutputNames,
  paramsJSONSchema,
  parseGroupPortKey,
  portsNamed,
} from "./descriptor";
import type { ParamSpec } from "./op";
import { thresholdOp } from "./ops/threshold";
import { listOps } from "./registry";
import "./ops/index";

// MDV's zonal statistics and anchor screen, as descriptors: the cases MDV#789 asked the descriptor
// to cover (port groups, outputs derived from params, the three kinds of control).
const STATS = ["median", "iqr", "mean", "supportFraction"] as const;

const zonalStats = defineDescriptor({
  name: "zonalStats",
  version: 1,
  label: "Zonal statistics",
  category: "Spatial & TDA",
  inputs: [
    { name: "regions", kind: "regions" },
    { name: "frame", kind: "frame", optional: true },
    { name: "channels", kind: "raster", many: { min: 1, member: "channel" } },
    { name: "support", kind: "raster", many: { member: "support raster" } },
  ],
  outputs: [{ name: "table", kind: "columns" }],
  params: z.object({
    stats: z.array(z.enum(STATS)).min(1).default(["median", "iqr", "supportFraction"]).meta({ label: "Statistics", widget: "multiselect" }),
    support: z.record(z.string(), z.array(z.string())).default({}).meta({ help: "support rasters per channel" }),
    minSupportFraction: z.number().min(0).max(1).default(0).meta({ step: 0.05 }),
  }),
  deriveOutputs: ({ params, groups }) =>
    (groups.channels ?? []).flatMap((c) => params.stats.map((s) => ({ name: `${c}_${s}`, kind: "column", group: c }))),
  readers: [{ op: "anchorScreen", label: "Show screen", wire: { anchor: "collagen_median" } }],
});

// A node's inputs with the given channel members, each wired to a raster unless named in `unwired`.
const raster = { kind: "raster", element: "imc", channel: 3 };
const withChannels = (channels: string[], unwired: string[] = []): NodeInputs => ({
  channels: channels.map((member) => ({ member, input: unwired.includes(member) ? null : raster })),
});

describe("port groups", () => {
  const inputs: NodeInputs = {
    regions: { kind: "node", node: "grid" },
    channels: [
      { member: "collagen", input: raster },
      { member: "Cu", input: null },
    ],
    support: [{ member: "tissue", input: raster }],
  };

  it("expand to one port per member, in order, named group/member", () => {
    const ports = expandInputs(zonalStats, inputs);
    expect(ports.map((p) => p.name)).toEqual(["regions", "frame", "channels/collagen", "channels/Cu", "support/tissue"]);
    expect(ports[2]).toMatchObject({ kind: "raster", label: "collagen", group: "channels" });
    expect(groupMembersOf(zonalStats, inputs)).toEqual({ channels: ["collagen", "Cu"], support: ["tissue"] });
  });

  it("keep list order, even for integer-like member names", () => {
    const ports = expandInputs(zonalStats, withChannels(["10", "2", "b", "1"]));
    expect(ports.filter((p) => p.group === "channels").map((p) => p.label)).toEqual(["10", "2", "b", "1"]);
  });

  it("flatten to the wired inputs, one per concrete port", () => {
    expect(flatInputs(zonalStats, inputs)).toEqual({
      regions: { kind: "node", node: "grid" },
      "channels/collagen": raster,
      "support/tissue": raster,
    });
  });

  it("name a member by its first slash only", () => {
    expect(parseGroupPortKey(groupPortKey("channels", "a/b"))).toEqual({ group: "channels", member: "a/b" });
    expect(parseGroupPortKey("regions")).toBeUndefined();
  });

  it("reject a shape the descriptor forbids", () => {
    expect(() => expandInputs(zonalStats, withChannels([]))).toThrow(/wants 1/);
    expect(() => expandInputs(zonalStats)).toThrow(/wants 1/);
    expect(() => expandInputs(zonalStats, withChannels(["a", "a"]))).toThrow(/repeats/);
    expect(() => expandInputs(zonalStats, withChannels([""]))).toThrow(/empty member/);
    expect(() => expandInputs(zonalStats, { ...withChannels(["a"]), regions: [] })).toThrow(/a port, not a group/);
    expect(() => expandInputs(zonalStats, { channels: raster })).toThrow(/give a member list/);
  });

  it("say which inputs a node lacks or has spare", () => {
    expect(inputProblems(zonalStats, { ...inputs, bands: raster })).toEqual(['missing input "channels/Cu"', 'no input "bands"']);
    expect(inputProblems(zonalStats, { ...withChannels(["Cu"]), regions: raster })).toEqual([]);
  });
});

describe("derived outputs", () => {
  it("follow the params and the shape", () => {
    const outs = outputsOf(zonalStats, { params: { stats: ["median"] }, inputs: withChannels(["collagen", "Cu"]) });
    expect(outs.map((o) => o.name)).toEqual(["collagen_median", "Cu_median"]);
    // Defaults apply: the params are parsed before derivation. An unwired member still has columns.
    expect(outputsOf(zonalStats, { params: {}, inputs: withChannels(["Cu"], ["Cu"]) })).toHaveLength(3);
  });

  it("let an edge take a column group by name", () => {
    const outs = outputsOf(zonalStats, { params: {}, inputs: withChannels(["collagen", "Cu"]) });
    expect(portsNamed(outs, "Cu").map((o) => o.name)).toEqual(["Cu_median", "Cu_iqr", "Cu_supportFraction"]);
    expect(portsNamed(outs, "Cu_iqr").map((o) => o.name)).toEqual(["Cu_iqr"]);
    expect(portsNamed(outs, undefined)).toEqual([]);
  });

  it("reject params the schema refuses", () => {
    expect(() => outputsOf(zonalStats, { params: { stats: ["mode"] }, inputs: withChannels(["Cu"]) })).toThrow();
  });

  it("fall back to the declared outputs", () => {
    expect(outputsOf(thresholdOp.descriptor!, { params: {} }).map((o) => o.name)).toEqual(["out"]);
  });
});

describe("port names", () => {
  it("stay literal types", () => {
    const ins: InputNames<typeof zonalStats>[] = ["regions", "frame", "channels", "support"];
    const outs: OutputNames<typeof zonalStats>[] = ["table"];
    // @ts-expect-error not an input of zonalStats
    const bad: InputNames<typeof zonalStats> = "bands";
    expect([ins, outs, bad]).toHaveLength(3);
  });
});

describe("controls", () => {
  it("separate value edits, shape changes and reader actions", () => {
    const c = controlsOf(zonalStats);
    expect(c.values.map((v) => [v.name, v.label])).toEqual([
      ["stats", "Statistics"],
      ["support", "support"],
      ["minSupportFraction", "minSupportFraction"],
    ]);
    expect(c.values[0]!.schema).toMatchObject({ widget: "multiselect", items: { enum: [...STATS] } });
    expect(c.shape.map((g) => g.name)).toEqual(["channels", "support"]);
    expect(c.readers).toEqual([{ op: "anchorScreen", label: "Show screen", wire: { anchor: "collagen_median" } }]);
  });
});

describe("params", () => {
  it("carry their meta into the JSON form", () => {
    const { properties, required } = paramsJSONSchema(zonalStats.params);
    expect(properties.minSupportFraction).toMatchObject({ type: "number", minimum: 0, maximum: 1, step: 0.05, default: 0 });
    expect(required).toEqual([]);
    expect(defaultParamsOf(zonalStats)).toEqual({ stats: ["median", "iqr", "supportFraction"], support: {}, minSupportFraction: 0 });
  });

  it("are typed in .meta()", () => {
    // @ts-expect-error `step` is a number (the GlobalMeta augmentation in descriptor.ts)
    expect(z.number().meta({ step: "0.1" }).meta()).toEqual({ step: "0.1" });
  });

  it("give the ParamSpecs a ParamType can hold, and leave the rest to the JSON form", () => {
    expect(paramSpecsOf(zonalStats).map((s) => s.name)).toEqual(["minSupportFraction"]);
  });
});

describe("review edge cases", () => {
  const plain = { name: "x", version: 1, label: "X", outputs: [{ name: "out", kind: "grid" as const }] };

  it("read only a group's own members, and only own inputs", () => {
    const desc = defineDescriptor({ ...plain, inputs: [{ name: "toString", kind: "grid", many: {} }], params: z.object({}) });
    expect(expandInputs(desc)).toEqual([]);
    const req = defineDescriptor({ ...plain, inputs: [{ name: "toString", kind: "grid" }], params: z.object({}) });
    expect(inputProblems(req, {})).toEqual(['missing input "toString"']);
    expect(inputProblems(req, { toString: { kind: "node", node: "a" } })).toEqual([]);
  });

  it("resolve a param zod moved into $defs", () => {
    const desc = { params: z.object({ gain: z.number().default(1).meta({ id: "gain", step: 0.1 }) }) };
    expect(paramsJSONSchema(desc.params).properties.gain).toMatchObject({ type: "number", default: 1, step: 0.1 });
    expect(defaultParamsOf(desc)).toEqual({ gain: 1 });
    expect(paramSpecsOf(desc)).toEqual([{ name: "gain", type: "number", default: 1, step: 0.1 }]);
  });

  it("resolve a $defs key with JSON Pointer escapes", () => {
    const desc = { params: z.object({ gain: z.number().default(1).meta({ id: "a/b~c", step: 0.1 }) }) };
    expect(paramsJSONSchema(desc.params).properties.gain).toMatchObject({ type: "number", default: 1, step: 0.1 });
    expect(defaultParamsOf(desc)).toEqual({ gain: 1 });
  });

  it("keep __proto__ as an own name", () => {
    const params = z.object({ ["__proto__"]: z.number().default(3) });
    expect(Object.hasOwn(paramsJSONSchema(params).properties, "__proto__")).toBe(true);
    expect(Object.hasOwn(defaultParamsOf({ params }), "__proto__")).toBe(true);
    const lifted = descriptorOf({ ...thresholdOp, descriptor: undefined, params: [{ name: "__proto__", type: "number", default: 3 }] });
    expect(paramSpecsOf(lifted).map((s) => s.name)).toEqual(["__proto__"]);
    const desc = defineDescriptor({ ...plain, inputs: [{ name: "__proto__", kind: "grid" }], params: z.object({}) });
    const inputs = JSON.parse('{"__proto__":{"kind":"node","node":"a"}}') as NodeInputs;
    expect(inputProblems(desc, inputs)).toEqual([]);
    expect(Object.hasOwn(flatInputs(desc, inputs), "__proto__")).toBe(true);
    const grouped = defineDescriptor({ ...plain, inputs: [{ name: "__proto__", kind: "grid", many: {} }], params: z.object({}) });
    const members = JSON.parse('{"__proto__":[{"member":"m","input":null}]}') as NodeInputs;
    expect(Object.hasOwn(groupMembersOf(grouped, members), "__proto__")).toBe(true);
  });

  it("turn an integer's exclusive bound inclusive, and leave out an open continuous range", () => {
    const params = z.object({
      n: z.number().int().gt(0).lt(10).default(1),
      m: z.number().int().gte(3).gt(0.5).default(3),
      x: z.number().gt(0).default(1),
    });
    expect(paramSpecsOf({ params })).toEqual([
      { name: "n", type: "int", default: 1, min: 1, max: 9 },
      { name: "m", type: "int", default: 3, min: 3 },
    ]);
  });

  it("take defaults from zod, keeping their runtime type", () => {
    const at = new Date("2026-01-01T00:00:00Z");
    const params = z.object({ at: z.date().default(at), n: z.number(), o: z.number().optional() });
    const d = defaultParamsOf({ params });
    expect(d).toEqual({ at });
    expect(d.at).toBeInstanceOf(Date);
  });

  it("keep a large finite bound, drop zod's integer sentinel", () => {
    const desc = { params: z.object({ a: z.number().min(0).max(1e20).default(1), n: z.number().int().default(2) }) };
    expect(paramSpecsOf(desc)).toEqual([
      { name: "a", type: "number", default: 1, min: 0, max: 1e20 },
      { name: "n", type: "int", default: 2 },
    ]);
  });

  it("carry a plain string param both ways", () => {
    const params = z.object({ table: z.string().default(""), kind: z.enum(["a", "b"]).default("a") });
    expect(paramSpecsOf({ params })).toEqual([
      { name: "table", type: "string", default: "" },
      { name: "kind", type: "enum", default: "a", options: ["a", "b"] },
    ]);
    const lifted = descriptorOf({ ...thresholdOp, descriptor: undefined, params: [{ name: "table", type: "string", default: "cells" }] });
    expect(lifted.params.parse({})).toEqual({ table: "cells" });
    expect(() => lifted.params.parse({ table: 3 })).toThrow();
  });

  it("default a param no ParamSpec holds, as a fresh copy", () => {
    const op = defineOp(defineDescriptor({ ...plain, inputs: [], params: z.object({ weights: z.array(z.number()).default([1]) }) }), {
      inferShapes: () => [{ kind: "scalar" }],
      execute: async () => [],
    });
    expect(op.params).toEqual([]);
    const a = opDefaults(op);
    expect(a).toEqual({ weights: [1] });
    (a.weights as number[]).push(2);
    expect(opDefaults(op)).toEqual({ weights: [1] });
  });

  it("refuse on the GPU runtime what it cannot build yet", () => {
    const run = { inferShapes: () => [], execute: async () => [] };
    const base = { ...plain, params: z.object({}) };
    expect(() => defineOp({ ...base, inputs: [{ name: "a", kind: "grid", optional: true }] }, run)).toThrow(/optional inputs/);
    expect(() => defineOp({ ...base, inputs: [], deriveOutputs: () => [] }, run)).toThrow(/derived outputs/);
    expect(() => defineOp({ ...base, inputs: [{ name: "g", kind: "grid", many: {} }] }, run)).toThrow(/port groups/);
  });
});

describe("defineDescriptor", () => {
  const base = { name: "x", label: "X", inputs: [], outputs: [], params: z.object({}) };
  it("wants an integer version from 1", () => {
    expect(() => defineDescriptor({ ...base, version: 0 })).toThrow(/version/);
    expect(() => defineDescriptor({ ...base, version: 1.5 })).toThrow(/version/);
  });
  it("keeps / out of input names, not output names", () => {
    expect(() => defineDescriptor({ ...base, version: 1, inputs: [{ name: "a/b", kind: "grid" }] })).toThrow(/"\/"/);
    expect(defineDescriptor({ ...base, version: 1, outputs: [{ name: "a/b", kind: "grid" }] }).outputs).toHaveLength(1);
  });
});

describe("OpType as descriptor + runtime", () => {
  it("threshold derives the ParamSpecs it used to declare", () => {
    expect(thresholdOp.version).toBe(1);
    expect(thresholdOp.params).toEqual([
      { name: "thresh", type: "number", default: 0.5, min: -10, max: 10, step: 0.01 },
      { name: "soft", type: "bool", default: false, describe: "logistic ramp instead of a hard step" },
      { name: "softness", type: "number", default: 10, min: 0.1, max: 100, step: 0.1 },
    ]);
    expect(descriptorOf(thresholdOp)).toBe(thresholdOp.descriptor);
  });

  // Every op not yet migrated still reads as a descriptor, and lifting loses nothing a ParamSpec says.
  const normalise = (specs: readonly ParamSpec[]) =>
    specs.map((s) => Object.fromEntries(Object.entries(s).filter(([, v]) => v !== undefined)) as ParamSpec);

  it.each(listOps().map((op) => [op.name, op] as const))("%s lifts to a descriptor and back", (_, op) => {
    const desc = descriptorOf(op);
    expect(desc.version).toBe(op.version ?? 1);
    expect(normalise(paramSpecsOf(desc))).toEqual(normalise(op.params));
  });
});

describe("runtime-free", () => {
  // A host imports intraspatial/graph/descriptor for the vocabulary alone: no TypeGPU, no WebGPU, no
  // registry. Only zod may be a value import.
  it.each(["descriptor.ts", "defineOp.ts"])("%s imports values from zod only", (file) => {
    const src = readFileSync(new URL(`./${file}`, import.meta.url), "utf8");
    const valueImports = [...src.matchAll(/^import\s+(?!type\b)[^;]*?from\s+"([^"]+)"/gms)].map((m) => m[1]);
    for (const spec of valueImports) expect(["zod", "./descriptor"]).toContain(spec);
  });
});
