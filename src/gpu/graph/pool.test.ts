// BufferPool against the device's buffer limit, on a stand-in device: a real one from `getDevice()`
// has a power-of-two limit, where a power-of-two bucket never passes it.
import { describe, expect, it } from "vite-plus/test";
import { BufferPool } from "./pool";

const STORAGE = 0x80;

/** Reads only `limits.maxBufferSize` and calls `createBuffer`. */
function stubDevice(maxBufferSize: number): { device: GPUDevice; sizes: number[] } {
  const sizes: number[] = [];
  const limits = { maxBufferSize } as GPUSupportedLimits;
  const createBuffer = (desc: GPUBufferDescriptor) => {
    sizes.push(desc.size);
    return { size: desc.size } as GPUBuffer;
  };
  return { device: { limits, createBuffer } as GPUDevice, sizes };
}

describe("BufferPool and maxBufferSize", () => {
  it("buckets to a power of two while that fits the limit", () => {
    const { device, sizes } = stubDevice(3000);
    new BufferPool(device).lease(1500, STORAGE);
    expect(sizes).toEqual([2048]);
  });

  it("gives a length whose bucket would pass the limit a buffer of its own size, not an invalid one", () => {
    const { device, sizes } = stubDevice(3000);
    const pool = new BufferPool(device);
    const a = pool.lease(2050, STORAGE);
    expect(sizes).toEqual([2052]);
    expect(a.byteLength).toBe(2050);
    // Released and leased again at the same length, it is reused rather than reallocated.
    pool.release(a);
    pool.lease(2050, STORAGE);
    expect(sizes).toEqual([2052]);
  });

  it("refuses a length past the limit", () => {
    const { device, sizes } = stubDevice(3000);
    expect(() => new BufferPool(device).lease(3001, STORAGE)).toThrow(
      "BufferPool: needs 3,001 bytes in one GPU buffer, over this device's 3,000 bytes buffer size limit.",
    );
    expect(sizes).toEqual([]);
  });
});
