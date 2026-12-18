import { describe, expect, it, vi } from "vite-plus/test";

const readZarr = vi.fn();
vi.mock("@spatialdata/core", () => ({
  isParquetWorkerEnabled: () => true,
  enableParquetWorker: vi.fn(),
  readZarr: (...args: unknown[]) => readZarr(...args),
}));

import { openSpatialData } from "./spatialDataStore";

describe("openSpatialData", () => {
  it("lets a failed open be retried", async () => {
    readZarr.mockRejectedValueOnce(new Error("network down")).mockResolvedValueOnce({ ok: true });
    await expect(openSpatialData("http://store/retry")).rejects.toThrow("network down");
    await expect(openSpatialData("http://store/retry")).resolves.toEqual({ ok: true });
    expect(readZarr).toHaveBeenCalledTimes(2);
  });

  it("keeps a successful open cached", async () => {
    readZarr.mockClear();
    readZarr.mockResolvedValue({ ok: true });
    const a = await openSpatialData("http://store/cached");
    const b = await openSpatialData("http://store/cached");
    expect(a).toBe(b);
    expect(readZarr).toHaveBeenCalledTimes(1);
  });
});
