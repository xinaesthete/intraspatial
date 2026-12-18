import { beforeEach, describe, expect, it, vi } from "vite-plus/test";

// The registry's job is sequencing and bookkeeping around store I/O, so the I/O is replaced; the
// zarr reading itself is covered in playground-obs-column.test.ts.
vi.mock("./cellTable", async (importOriginal) => ({
  syntheticCellTable: (await importOriginal<typeof import("./cellTable")>()).syntheticCellTable,
  NO_TYPE_COLUMN: "__none__",
  openSpatialData: vi.fn(async () => ({})),
  listCellTables: vi.fn(),
  readCellTable: vi.fn(),
  readObsColumn: vi.fn(),
}));

import * as cellTable from "./cellTable";
import { getRegistry, loadStore, loadTable, registryVersion, residentTable, subscribeRegistry } from "./tableRegistry";

const listCellTables = vi.mocked(cellTable.listCellTables);
const readCellTable = vi.mocked(cellTable.readCellTable);
const readObsColumn = vi.mocked(cellTable.readObsColumn);

const info = (name: string, hasCentroids: boolean, columns: Array<[string, "categorical" | "numeric"]> = []) => ({
  name,
  nRows: 3,
  hasCentroids,
  columns: columns.map(([n, kind]) => ({ name: n, kind, score: 0 })),
});

beforeEach(() => {
  vi.clearAllMocks();
});

describe("loadStore", () => {
  it("keeps only the tables that have centroids", async () => {
    listCellTables.mockResolvedValue([info("cells", true), info("more", true), info("bins", false)]);
    await loadStore("http://store/a");
    expect(getRegistry().tables.map((t) => t.name)).toEqual(["cells", "more"]);
    expect(getRegistry().status).toBe("ready");
  });

  it("is an error, with the table count, when none has centroids", async () => {
    listCellTables.mockResolvedValue([info("bins", false), info("other", false)]);
    await loadStore("http://store/b");
    expect(getRegistry().status).toBe("error");
    expect(getRegistry().message).toContain("2 tables seen");
  });

  it("reports a failure to open the store instead of throwing", async () => {
    listCellTables.mockRejectedValue(new Error("404"));
    await loadStore("http://store/c");
    expect(getRegistry()).toMatchObject({ status: "error", message: "404" });
  });

  it("drops the previously resident table", async () => {
    const two = [info("cells", true, [["area", "numeric"]]), info("more", true)];
    listCellTables.mockResolvedValue(two);
    readCellTable.mockResolvedValue({ ...cellTable.syntheticCellTable(), rowOrder: { xs: [1, 2, 3], ys: [4, 5, 6] } });
    readObsColumn.mockResolvedValue({ values: Float32Array.of(1, 2, 3) });
    await loadStore("http://store/d");
    await loadTable("http://store/d", "cells");
    expect(residentTable()).toBeDefined();
    await loadStore("http://store/e");
    expect(residentTable()).toBeUndefined();
  });
});

describe("a store with a single usable table", () => {
  it("loads that table without being asked", async () => {
    listCellTables.mockResolvedValue([info("cells", true, [["area", "numeric"]]), info("bins", false)]);
    readCellTable.mockResolvedValue({ ...cellTable.syntheticCellTable(), rowOrder: { xs: [1, 2, 3], ys: [4, 5, 6] } });
    readObsColumn.mockResolvedValue({ values: Float32Array.of(1, 2, 3) });
    await loadStore("http://store/one");
    expect(residentTable()).toMatchObject({ table: "cells", n: 3 });
    expect(getRegistry().status).toBe("ready");
  });

  it("leaves the choice to the user when there are several", async () => {
    listCellTables.mockResolvedValue([info("a", true), info("b", true)]);
    await loadStore("http://store/two");
    expect(residentTable()).toBeUndefined();
    expect(readCellTable).not.toHaveBeenCalled();
  });
});

describe("loadTable", () => {
  const url = "http://store/t";
  const centroids = { ...cellTable.syntheticCellTable(), rowOrder: { xs: [1, 2, 3], ys: [4, 5, 6] } };

  async function open(columns: Array<[string, "categorical" | "numeric"]>) {
    listCellTables.mockResolvedValue([info("cells", true, columns), info("more", true)]);
    readCellTable.mockResolvedValue(centroids);
    await loadStore(url);
  }

  it("reads centroids and splits columns into categorical and numeric", async () => {
    await open([
      ["cell_type", "categorical"],
      ["area", "numeric"],
    ]);
    readObsColumn.mockImplementation(async (_s, _t, c) =>
      c === "cell_type" ? { values: Float32Array.of(0, 1, 0), categories: ["T", "B"] } : { values: Float32Array.of(9, 8, 7) },
    );
    await loadTable(url, "cells");
    const r = residentTable()!;
    expect(r.n).toBe(3);
    expect(Array.from(r.xs)).toEqual([1, 2, 3]);
    expect(Array.from(r.ys)).toEqual([4, 5, 6]);
    expect(r.available).toEqual({ categorical: ["cell_type"], numeric: ["area"] });
    expect(r.columns.get("cell_type")?.categories).toEqual(["T", "B"]);
    expect(getRegistry().message).toBe("3 cells · 2 columns");
  });

  it("reads the row order, not a per-type split", async () => {
    await open([["area", "numeric"]]);
    readObsColumn.mockResolvedValue({ values: Float32Array.of(1, 2, 3) });
    await loadTable(url, "cells");
    expect(readCellTable).toHaveBeenLastCalledWith(expect.anything(), { table: "cells", typeColumn: "__none__" });
  });

  it("skips _index, columns of the wrong length, and columns that fail to read", async () => {
    await open([
      ["_index", "numeric"],
      ["short", "numeric"],
      ["broken", "numeric"],
      ["area", "numeric"],
    ]);
    readObsColumn.mockImplementation(async (_s, _t, c) => {
      if (c === "short") return { values: Float32Array.of(1, 2) };
      if (c === "broken") throw new Error("bad chunk");
      return { values: Float32Array.of(1, 2, 3) };
    });
    await loadTable(url, "cells");
    expect(residentTable()!.available.numeric).toEqual(["area"]);
    expect(readObsColumn).not.toHaveBeenCalledWith(expect.anything(), "cells", "_index");
    expect(getRegistry().status).toBe("ready");
  });

  it("is an error when the table produced no row order", async () => {
    await open([["area", "numeric"]]);
    readCellTable.mockResolvedValue({ ...cellTable.syntheticCellTable(), rowOrder: undefined });
    await loadTable(url, "cells");
    expect(getRegistry()).toMatchObject({ status: "error", message: "table 'cells' produced no row order" });
  });
});

describe("overlapping loads", () => {
  it("drops a slow read that a later load has superseded", async () => {
    const rows = { ...cellTable.syntheticCellTable(), rowOrder: { xs: [1, 2, 3], ys: [4, 5, 6] } };
    listCellTables.mockResolvedValue([info("a", true), info("b", true)]);
    await loadStore("http://store/A");
    let finishA!: () => void;
    readCellTable.mockImplementationOnce(() => new Promise((resolve) => (finishA = () => resolve(rows))));
    readObsColumn.mockResolvedValue({ values: Float32Array.of(1, 2, 3) });
    const slowA = loadTable("http://store/A", "a");
    await loadStore("http://store/B");
    finishA();
    await slowA;
    // A's table must not be installed under B's listing.
    expect(residentTable()).toBeUndefined();
    expect(getRegistry().url).toBe("http://store/B");
  });

  it("drops a failure from a superseded load too", async () => {
    listCellTables.mockResolvedValue([info("a", true), info("b", true)]);
    await loadStore("http://store/A2");
    let failA!: () => void;
    readCellTable.mockImplementationOnce(() => new Promise((_, reject) => (failA = () => reject(new Error("late")))));
    const slowA = loadTable("http://store/A2", "a");
    await loadStore("http://store/B2");
    failA();
    await slowA;
    expect(getRegistry().status).toBe("ready");
  });
});

describe("subscription", () => {
  it("notifies listeners and bumps the version on each change, until unsubscribed", async () => {
    listCellTables.mockResolvedValue([info("cells", true), info("more", true)]);
    const fn = vi.fn();
    const off = subscribeRegistry(fn);
    const v0 = registryVersion();
    await loadStore("http://store/s");
    expect(fn).toHaveBeenCalled();
    expect(registryVersion()).toBeGreaterThan(v0);
    off();
    fn.mockClear();
    await loadStore("http://store/s2");
    expect(fn).not.toHaveBeenCalled();
  });
});
