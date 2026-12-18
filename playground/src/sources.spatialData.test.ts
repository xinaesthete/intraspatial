import { beforeEach, describe, expect, it, vi } from "vite-plus/test";

vi.mock("./datasource/tableRegistry", () => ({ residentTable: vi.fn() }));

import { Graph } from "../../src/gpu/graph";
import type { GpuField } from "../../src/gpu/graph";
import type { ResidentTable } from "./datasource/tableRegistry";
import { residentTable } from "./datasource/tableRegistry";
import { syntheticCellTable } from "./datasource/cellTable";
import { getSource } from "./sources";

const resident = vi.mocked(residentTable);

function table(): ResidentTable {
  const columns = new Map([
    ["cell_type", { name: "cell_type", values: Float32Array.of(0, 1, 2), categories: ["T", "B", "NK"] }],
    ["area", { name: "area", values: Float32Array.of(10, 20, 30) }],
    ["intensity", { name: "intensity", values: Float32Array.of(5, 6, 7) }],
  ]);
  return {
    url: "u",
    table: "cells",
    n: 3,
    xs: Float32Array.of(1, 2, 3),
    ys: Float32Array.of(4, 5, 6),
    columns,
    available: { categorical: ["cell_type"], numeric: ["area", "intensity"] },
    // `meta` is carried for the panel; the source never reads it.
    meta: syntheticCellTable(),
  };
}

const spec = getSource("spatialDataTable")!;
const dataOf = (g: Graph, f: GpuField) => Array.from(g.nodes.get(f.producer)!.source!.data!);

beforeEach(() => resident.mockReset());

describe("spatialDataTable source", () => {
  it("keeps the same five ports as cellTable, so saved graphs survive a table change", () => {
    expect(spec.outputs.map((o) => o.name)).toEqual(getSource("cellTable")!.outputs.map((o) => o.name));
  });

  it("offers the resident table's columns as enum options, by kind", () => {
    resident.mockReturnValue(table());
    const [type, marker] = spec.params;
    expect(type).toMatchObject({ name: "typeColumn", options: ["cell_type"] });
    expect(marker).toMatchObject({ name: "markerColumn", options: ["area", "intensity"] });
  });

  it("still renders a control before anything is loaded", () => {
    resident.mockReturnValue(undefined);
    for (const p of spec.params) expect(p).toMatchObject({ type: "enum", options: ["(load a store)"] });
  });

  it("yields empty fields, not an exception, before a table is loaded", () => {
    resident.mockReturnValue(undefined);
    const g = new Graph();
    const out = spec.make(g, { typeColumn: "(load a store)", markerColumn: "(load a store)" });
    for (const name of ["type", "marker", "x", "y"]) expect(dataOf(g, out[name]!)).toEqual([]);
  });

  it("emits the chosen columns in row order", () => {
    resident.mockReturnValue(table());
    const g = new Graph();
    const out = spec.make(g, { typeColumn: "cell_type", markerColumn: "intensity" });
    expect(dataOf(g, out.type!)).toEqual([0, 1, 2]);
    expect(dataOf(g, out.marker!)).toEqual([5, 6, 7]);
    expect(dataOf(g, out.x!)).toEqual([1, 2, 3]);
    expect(dataOf(g, out.y!)).toEqual([4, 5, 6]);
  });

  it("falls back to the first column of the right kind when the named one is absent", () => {
    resident.mockReturnValue(table());
    const g = new Graph();
    // A node added before a store loaded holds the placeholder; one carried over from another
    // table holds a name this table lacks. Both should produce real data, not a zero column.
    const out = spec.make(g, { typeColumn: "(load a store)", markerColumn: "not_in_this_table" });
    expect(dataOf(g, out.type!)).toEqual([0, 1, 2]);
    expect(dataOf(g, out.marker!)).toEqual([10, 20, 30]);
  });

  it("does not accept a retained name that is the wrong kind of column", () => {
    resident.mockReturnValue(table());
    const g = new Graph();
    // `area` exists in this table but is numeric: as `typeColumn` it must fall back, not leak through.
    const out = spec.make(g, { typeColumn: "area", markerColumn: "cell_type" });
    expect(dataOf(g, out.type!)).toEqual([0, 1, 2]);
    expect(dataOf(g, out.marker!)).toEqual([10, 20, 30]);
  });

  it("gives the graph its own copy of x and y, so mutating one port cannot touch the table", () => {
    const t = table();
    resident.mockReturnValue(t);
    const g = new Graph();
    const out = spec.make(g, { typeColumn: "cell_type", markerColumn: "area" });
    const x = g.nodes.get(out.x!.producer)!.source!.data!;
    expect(x).not.toBe(t.xs);
  });
});
