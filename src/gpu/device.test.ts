// The pure parts of `device.ts`: the buffer limits `getDevice()` asks for, and how byte counts
// read in its messages. The GPU-facing parts are in `bindingSize.gpu.test.ts`.
import { describe, expect, it } from "vite-plus/test";
import { bufferLimits, formatByteSizes, formatBytes, grownSize } from "./device";

const MiB = 2 ** 20;
const GiB = 2 ** 30;

describe("bufferLimits", () => {
  it("floors the adapter's limits to powers of two", () => {
    // What the Dawn adapter here reports for both: neither a power of two nor a multiple of 4.
    expect(bufferLimits({ maxBufferSize: 4294967295, maxStorageBufferBindingSize: 4294967295 })).toEqual({
      maxBufferSize: 2 * GiB,
      maxStorageBufferBindingSize: GiB,
    });
    expect(bufferLimits({ maxBufferSize: 6 * GiB, maxStorageBufferBindingSize: 1.5 * GiB })).toEqual({
      maxBufferSize: 4 * GiB,
      maxStorageBufferBindingSize: GiB,
    });
  });

  it("gives an adapter at WebGPU's defaults the defaults", () => {
    expect(bufferLimits({ maxBufferSize: 256 * MiB, maxStorageBufferBindingSize: 128 * MiB })).toEqual({
      maxBufferSize: 256 * MiB,
      maxStorageBufferBindingSize: 128 * MiB,
    });
  });

  it("caps the binding at 2 GiB and the buffer at 4 GiB", () => {
    expect(bufferLimits({ maxBufferSize: 64 * GiB, maxStorageBufferBindingSize: 64 * GiB })).toEqual({
      maxBufferSize: 4 * GiB,
      maxStorageBufferBindingSize: 2 * GiB,
    });
  });

  it("keeps the binding at most half the buffer, so a pool doubling a legal binding stays a legal buffer", () => {
    expect(bufferLimits({ maxBufferSize: 256 * MiB, maxStorageBufferBindingSize: GiB })).toEqual({
      maxBufferSize: 256 * MiB,
      maxStorageBufferBindingSize: 128 * MiB,
    });
    for (const [buffer, binding] of [
      [4294967295, 4294967295],
      [512 * MiB, 512 * MiB],
      [64 * GiB, 64 * GiB],
    ] as const) {
      const got = bufferLimits({ maxBufferSize: buffer, maxStorageBufferBindingSize: binding });
      expect(2 * got.maxStorageBufferBindingSize).toBeLessThanOrEqual(got.maxBufferSize);
    }
  });
});

describe("formatBytes", () => {
  it("uses binary units to three significant figures", () => {
    expect(formatBytes(0)).toBe("0 B");
    expect(formatBytes(1023)).toBe("1023 B");
    expect(formatBytes(1024)).toBe("1 KiB");
    expect(formatBytes(12.5 * 1024)).toBe("12.5 KiB");
    expect(formatBytes(138_477_568)).toBe("132 MiB");
    expect(formatBytes(128 * MiB)).toBe("128 MiB");
    expect(formatBytes(1.25 * GiB)).toBe("1.25 GiB");
  });

  it("gives a pair exactly when rounding would print them the same", () => {
    expect(formatByteSizes(138_477_568, 128 * MiB)).toEqual(["132 MiB", "128 MiB"]);
    expect(formatByteSizes(128 * MiB + 4, 128 * MiB)).toEqual(["134,217,732 bytes", "134,217,728 bytes"]);
    expect(formatByteSizes(128 * MiB, 128 * MiB)).toEqual(["128 MiB", "128 MiB"]);
  });
});

/** Only `limits.maxBufferSize` is read. */
function withBufferLimit(maxBufferSize: number): GPUDevice {
  const limits = { maxBufferSize } as GPUSupportedLimits;
  return { limits } as GPUDevice;
}

describe("grownSize", () => {
  it("doubles what the pool held, and never asks for less than the request or the floor", () => {
    const dev = withBufferLimit(256 * MiB);
    expect(grownSize(dev, "p", 100, 0)).toBe(256);
    expect(grownSize(dev, "p", 1000, 600)).toBe(1200);
    expect(grownSize(dev, "p", 5000, 600)).toBe(5000);
  });

  it("clamps doubling at the buffer limit, so a legal request never becomes an invalid buffer", () => {
    // #106: holding 1 GiB + 4 B and asked for 1 GiB + 8 B, unclamped doubling asked for 2 GiB + 8 B.
    expect(grownSize(withBufferLimit(2 * GiB), "p", GiB + 8, GiB + 4)).toBe(2 * GiB);
    expect(grownSize(withBufferLimit(256 * MiB), "p", 128 * MiB + 8, 128 * MiB + 4)).toBe(256 * MiB);
    // A limit that is not a multiple of 4 (Dawn's adapter reports 4294967295) clamps to one that is.
    expect(grownSize(withBufferLimit(4294967295), "p", 3 * GiB, 3 * GiB - 4)).toBe(4294967292);
    // A request of exactly the limit is legal.
    expect(grownSize(withBufferLimit(256 * MiB), "p", 256 * MiB, 200 * MiB)).toBe(256 * MiB);
  });

  it("refuses a request past the buffer limit, in readable units", () => {
    expect(() => grownSize(withBufferLimit(256 * MiB), "reading back zonal", 300 * MiB, 0)).toThrow(
      "reading back zonal: needs 300 MiB in one GPU buffer, over this device's 256 MiB buffer size limit. " +
        "Try again with less data at once (fewer items or a coarser resolution).",
    );
  });
});
