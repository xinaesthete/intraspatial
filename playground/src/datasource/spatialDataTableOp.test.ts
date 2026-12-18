import { beforeEach, describe, expect, it, vi } from "vite-plus/test";

vi.mock("./cellTable", async (importOriginal) => ({
  ...(await importOriginal<typeof import("./cellTable")>()),
  openSpatialData: vi.fn(),
  listCellTables: vi.fn(),
  readCellTable: vi.fn(),
  readObsColumn: vi.fn(),
}));

import type { FieldValue, ParamSpec } from "../../../src/gpu/graph";
import type { ColumnInfo, TableInfo } from "./cellTable";
import { listCellTables, openSpatialData, readCellTable, readObsColumn, syntheticCellTable } from "./cellTable";
import { SOURCE_VALUE_NAME } from "./spatialDataSource";
import { spatialDataTableOp as op } from "./spatialDataTableOp";

const col = (name: string, kind: ColumnInfo["kind"]): ColumnInfo => ({ name, kind, score: 0 });
const info = (name: string, columns: ColumnInfo[], hasCentroids = true): TableInfo => ({ name, nRows: 3, hasCentroids, columns });

const COLUMNS: Record<string, Float32Array> = {
  cell_type: Float32Array.of(0, 1, 2),
  region: Float32Array.of(1, 1, 0),
  area: Float32Array.of(10, 20, 30),
  intensity: Float32Array.of(5, 6, 7),
};

beforeEach(() => {
  vi.mocked(openSpatialData)
    .mockReset()
    .mockImplementation(async (key) => ({ key }) as never);
  vi.mocked(listCellTables)
    .mockReset()
    .mockResolvedValue([
      info("no_centroids", [], false),
      info("cells", [
        col("_index", "categorical"),
        col("cell_type", "categorical"),
        col("region", "categorical"),
        col("area", "numeric"),
        col("intensity", "numeric"),
      ]),
      info("nuclei", [col("area", "numeric")]),
    ]);
  vi.mocked(readCellTable)
    .mockReset()
    .mockResolvedValue({ ...syntheticCellTable(), rowOrder: { xs: [1, 2, 3], ys: [4, 5, 6] } });
  vi.mocked(readObsColumn)
    .mockReset()
    .mockImplementation(async (_sdata, _table, name) => ({ values: COLUMNS[name]! }));
});

const source = (...urls: string[]): FieldValue => ({
  shape: { kind: "opaque", name: SOURCE_VALUE_NAME },
  dtype: "f32",
  payload: { samples: urls.map((url, i) => ({ id: `s${i}`, store: { kind: "url", url } })) },
});
const run = (params: Record<string, unknown>, src = source("http://h/a.zarr")) =>
  op.execute({ backend: undefined as never }, [src], params);
const data = (v: FieldValue) => Array.from(v.data!);

describe("SpatialData table op", () => {
  it("keeps the same five ports as the cellTable source, so saved graphs survive", () => {
    expect(op.outputs.map((o) => o.name)).toEqual(["points", "type", "marker", "x", "y"]);
  });

  it("reads the first table with centroids and the first column of each kind by default", async () => {
    const [points, type, marker, x, y] = await run({});
    expect(points!.shape).toEqual({ kind: "points", n: 3 });
    expect(data(points!)).toEqual([1, 4, 2, 5, 3, 6]);
    expect(data(type!)).toEqual([0, 1, 2]);
    expect(data(marker!)).toEqual([10, 20, 30]);
    expect([data(x!), data(y!)]).toEqual([
      [1, 2, 3],
      [4, 5, 6],
    ]);
    expect(vi.mocked(readCellTable).mock.calls[0]![1]).toEqual({ table: "cells", typeColumn: "__none__" });
  });

  it("reads only the two columns it names", async () => {
    const [, type, marker] = await run({ typeColumn: "region", markerColumn: "intensity" });
    expect(data(type!)).toEqual([1, 1, 0]);
    expect(data(marker!)).toEqual([5, 6, 7]);
    expect(
      vi
        .mocked(readObsColumn)
        .mock.calls.map((c) => c[2])
        .sort(),
    ).toEqual(["intensity", "region"]);
  });

  it("opens the chosen sample's store", async () => {
    await run({ sample: "s1" }, source("http://h/a.zarr", "http://h/b.zarr"));
    expect(vi.mocked(openSpatialData)).toHaveBeenCalledWith("http://h/b.zarr");
  });

  it("refuses a name the store lacks, listing the ones it has", async () => {
    await expect(run({ typeColumn: "area" })).rejects.toThrow("no categorical column 'area' in cells; available: cell_type, region");
    await expect(run({ table: "no_centroids" })).rejects.toThrow("available: cells, nuclei");
    await expect(run({ sample: "s9" })).rejects.toThrow("no sample 's9'");
  });

  it("gives zeros for a kind of column the table does not have", async () => {
    const [, type] = await run({ table: "nuclei" });
    expect(data(type!)).toEqual([0, 0, 0]);
  });

  it("refuses a column that is not one value per row", async () => {
    vi.mocked(readObsColumn).mockResolvedValueOnce({ values: Float32Array.of(1) });
    await expect(run({ markerColumn: "area", typeColumn: "cell_type" })).rejects.toThrow("values for 3 rows");
  });

  it("does not know the row count until it runs", () => {
    expect(op.inferShapes([{ kind: "opaque", name: SOURCE_VALUE_NAME }], {})).toEqual(Array(5).fill({ kind: "points", n: 0 }));
  });
});

describe("its params for a wired source", () => {
  const byName = (specs: ParamSpec[]) => Object.fromEntries(specs.map((s) => [s.name, s]));

  it("offers the store's samples, tables and columns as choices", async () => {
    const p = byName(await op.paramsFor!({ table: "cells" }, [source("http://h/a", "http://h/b")]));
    expect(p.sample).toMatchObject({ type: "enum", options: ["s0", "s1"] });
    expect(p.table).toMatchObject({ type: "enum", options: ["cells", "nuclei"] });
    expect(p.typeColumn).toMatchObject({ type: "enum", options: ["cell_type", "region"] });
    expect(p.markerColumn).toMatchObject({ type: "enum", options: ["area", "intensity"] });
  });

  it("lists the columns of the table the node holds", async () => {
    const p = byName(await op.paramsFor!({ table: "nuclei" }, [source("http://h/a")]));
    expect(p.typeColumn).toMatchObject({ type: "string" });
    expect(p.markerColumn).toMatchObject({ type: "enum", options: ["area"] });
  });

  it("keeps a held name the store lacks, so the inspector shows what the run will refuse", async () => {
    const p = byName(await op.paramsFor!({ markerColumn: "gone" }, [source("http://h/a")]));
    expect(p.markerColumn!.options).toEqual(["gone", "area", "intensity"]);
  });

  it("fails with the run's message when nothing is wired", async () => {
    await expect(op.paramsFor!({}, [undefined])).rejects.toThrow("connect a SpatialData source");
  });
});
