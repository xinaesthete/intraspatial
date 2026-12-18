import { describe, expect, it } from "vite-plus/test";
import { readObsColumnFromNode } from "./cellTable";

/** A zarr array leaf holding `values` in chunks of `chunk`, the shape `leafAt(...).get()` yields. */
function leaf(values: ArrayLike<number | bigint | string>, chunk = values.length || 1, dtype = "float32") {
  return {
    get: async () => ({
      shape: [values.length],
      chunks: [chunk],
      dtype,
      getChunk: async ([ci]: number[]) => {
        const start = (ci ?? 0) * chunk;
        const data = Array.from(values).slice(start, start + chunk);
        return { data: data as ArrayLike<number | bigint>, shape: [data.length], stride: [1] };
      },
    }),
  };
}

const table = (obs: Record<string, unknown>) => ({ obs });

describe("readObsColumnFromNode", () => {
  it("reads a numeric column in row order", async () => {
    const got = await readObsColumnFromNode(table({ area: leaf([3, 1, 2]) }), "t", "area");
    expect(Array.from(got.values)).toEqual([3, 1, 2]);
    expect(got.categories).toBeUndefined();
  });

  it("reassembles a column across several chunks, with a short final chunk", async () => {
    const got = await readObsColumnFromNode(table({ area: leaf([1, 2, 3, 4, 5], 2) }), "t", "area");
    expect(Array.from(got.values)).toEqual([1, 2, 3, 4, 5]);
  });

  it("returns a categorical as integer codes plus category names", async () => {
    const cell_type = { codes: leaf([2, 0, 1, 0], 4, "int8"), categories: leaf(["B", "T", "NK"], 3, "string") };
    const got = await readObsColumnFromNode(table({ cell_type }), "t", "cell_type");
    expect(Array.from(got.values)).toEqual([2, 0, 1, 0]);
    expect(got.categories).toEqual(["B", "T", "NK"]);
  });

  it("accepts int64 columns, which zarr hands back as bigint", async () => {
    const got = await readObsColumnFromNode(table({ id: leaf([10n, 20n], 2, "int64") }), "t", "id");
    expect(Array.from(got.values)).toEqual([10, 20]);
  });

  it("names the available columns when the requested one is missing", async () => {
    const node = table({ area: leaf([1]), cell_type: { codes: leaf([0]), categories: leaf(["T"]) } });
    await expect(readObsColumnFromNode(node, "cells", "nope")).rejects.toThrow(
      "no obs column 'nope' in 'cells'; available: area, cell_type",
    );
  });

  it("refuses a text column rather than returning NaN in every row", async () => {
    await expect(readObsColumnFromNode(table({ donor: leaf(["P1", "P2"], 2, "string") }), "t", "donor")).rejects.toThrow(
      "text, not numbers",
    );
  });

  it("says so when the table has no obs group at all", async () => {
    await expect(readObsColumnFromNode({}, "cells", "x")).rejects.toThrow("available: (none)");
  });
});
