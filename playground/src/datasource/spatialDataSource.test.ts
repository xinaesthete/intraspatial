import { describe, expect, it } from "vite-plus/test";
import { Graph } from "../../../src/gpu/graph";
import { hashSource } from "../../../src/gpu/graph/memo";
import { getSource } from "../sources";
import { pickName, pickSample, sampleFor, samplesOf, sourcePayloadOf, storeKey } from "./spatialDataSource";

const url = (u: string) => ({ kind: "url" as const, url: u });
const local = (key: string) => ({ kind: "local" as const, key });

describe("sample refs", () => {
  it("open a URL as itself and a local pick by its key", () => {
    expect(storeKey(url("http://h/a.zarr/"))).toBe("http://h/a.zarr/");
    expect(storeKey(local("local:abc.1/b.zarr/"))).toBe("local:abc.1/b.zarr/");
  });

  it("are named after the store, kept distinct", () => {
    const a = sampleFor(url("http://h/p/leap034.zarr/"), []);
    expect(a.id).toBe("leap034.zarr");
    expect(sampleFor(url("http://other/leap034.zarr"), [a]).id).toBe("leap034.zarr (2)");
    expect(sampleFor(local("local:abc.3/cells.zarr.zip"), []).id).toBe("cells.zarr.zip");
  });

  it("drop malformed entries from a saved graph", () => {
    const good = { id: "a", store: url("http://h/a") };
    expect(samplesOf({ samples: [good, { id: "b", store: "http://h/b" }, { store: url("x") }, null] })).toEqual([good]);
    expect(samplesOf({})).toEqual([]);
  });
});

describe("the source edge", () => {
  const spec = getSource("spatialDataSource")!;
  const value = (samples: unknown) => {
    const g = new Graph();
    const f = spec.make(g, { samples }).source!;
    return g.nodes.get(f.producer)!.source!;
  };

  it("carries the refs as an opaque payload", () => {
    const samples = [{ id: "a", store: url("http://h/a") }];
    expect(sourcePayloadOf(value(samples))).toEqual({ samples });
  });

  it("keys the memo by the refs, so element nodes re-read exactly when they change", () => {
    const a = [{ id: "a", store: url("http://h/a") }];
    expect(hashSource(value(a))).toBe(hashSource(value(structuredClone(a))));
    expect(hashSource(value(a))).not.toBe(hashSource(value([{ id: "a", store: url("http://h/b") }])));
  });

  it("says what was wired when it is not a source", () => {
    expect(() => sourcePayloadOf(undefined)).toThrow("connect a SpatialData source");
    expect(() => sourcePayloadOf({ shape: { kind: "points", n: 1 }, dtype: "f32", data: new Float32Array(2) })).toThrow("got points");
  });
});

describe("choosing by name", () => {
  it("takes the first for an empty name and refuses one that does not exist", () => {
    expect(pickName(["a", "b"], "", "table", "in s")).toBe("a");
    expect(pickName(["a", "b"], "b", "table", "in s")).toBe("b");
    expect(pickName([], "", "table", "in s")).toBeUndefined();
    expect(() => pickName(["a", "b"], "c", "table", "in s")).toThrow("no table 'c' in s; available: a, b");
  });

  it("needs at least one sample", () => {
    expect(() => pickSample({ samples: [] }, "")).toThrow("no stores yet");
    const s = { id: "x", store: url("u") };
    expect(pickSample({ samples: [s] }, "")).toBe(s);
  });
});
