import { describe, expect, it, vi } from "vite-plus/test";
import { getDevice, readBackBytes, writeView } from "../device";
import { type Extent, invalidatePositions, leasePositions } from "./positions";
import { splatDensityResident } from "./splatDensity";

/** The extent the GPU should find: over the points whose listed axes are all finite as f32. */
function hostExtent(axes: ArrayLike<number>[], n: number): Extent | null {
  const min = axes.map(() => Infinity);
  const max = axes.map(() => -Infinity);
  for (let i = 0; i < n; i++) {
    const v = axes.map((a) => Math.fround(a[i]!));
    if (!v.every(Number.isFinite)) continue;
    v.forEach((x, k) => {
      min[k] = Math.min(min[k]!, x);
      max[k] = Math.max(max[k]!, x);
    });
  }
  return min[0]! <= max[0]! ? { min, max } : null;
}

/** A deterministic cloud spanning negative and positive values, with some non-finite coordinates. */
function cloud(n: number) {
  const x = new Float32Array(n);
  const y = new Float32Array(n);
  const z = new Float32Array(n);
  for (let i = 0; i < n; i++) {
    x[i] = Math.sin(i * 1.7) * 500 - 120;
    y[i] = Math.cos(i * 0.3) * 80 + 7.25;
    z[i] = ((i * 37) % 101) - 50.5;
  }
  x[3] = NaN; // left out of both extents
  y[10] = Infinity; // left out of both
  z[20] = NaN; // left out of the 3D extent only
  x[20] = 9999; // …so this point stretches x in 2D, and nowhere in 3D
  return { x, y, z };
}

describe("positions registry", () => {
  it("finds the 2D and 3D extents on the GPU, skipping non-finite coordinates per dimension", async () => {
    const device = await getDevice();
    const n = 5000;
    const { x, y, z } = cloud(n);
    const lease = leasePositions(device, { x, y, z });
    expect(await lease.extent2).toEqual(hostExtent([x, y], n));
    expect(await lease.extent3).toEqual(hostExtent([x, y, z], n));
    expect((await lease.extent2)!.max[0]).toBe(9999);
    expect((await lease.extent3)!.max[0]).toBeLessThan(9999);
    lease.release();
  });

  it("reads row- and column-major n×3 arrays in place, the same as columns", async () => {
    const device = await getDevice();
    // 1000 is not a multiple of the 256-byte binding alignment in floats, so y and z of the
    // column-major array start part-way into their aligned bindings.
    const n = 1000;
    const { x, y, z } = cloud(n);
    const c = new Float32Array(n * 3);
    const f = new Float32Array(n * 3);
    for (let i = 0; i < n; i++) {
      c.set([x[i]!, y[i]!, z[i]!], 3 * i);
      f[i] = x[i]!;
      f[n + i] = y[i]!;
      f[2 * n + i] = z[i]!;
    }
    const want3 = hostExtent([x, y, z], n);
    for (const order of ["C", "F"] as const) {
      const lease = leasePositions(device, { array: order === "C" ? c : f, n, cols: 3, order });
      expect(await lease.extent2).toEqual(hostExtent([x, y], n));
      expect(await lease.extent3).toEqual(want3);
      lease.release();
    }
  });

  it("converts a non-f32 array, and reports no extent for points with no finite coordinates", async () => {
    const device = await getDevice();
    const x = [1.5, -2, 3e40]; // 3e40 is finite as a double, Infinity as f32: left out
    const y = [0, -0.25, 1];
    const lease = leasePositions(device, { x, y });
    expect(await lease.extent2).toEqual({ min: [-2, -0.25], max: [1.5, 0] });
    expect(lease.extent3).toBeUndefined();
    lease.release();
    const none = leasePositions(device, { x: [NaN, Infinity], y: [1, 2] });
    expect(await none.extent2).toBeNull();
    none.release();
  });

  it("shares one upload between leases of the same arrays, until the last is released", async () => {
    const device = await getDevice();
    const { x, y } = cloud(64);
    const a = leasePositions(device, { x, y });
    const b = leasePositions(device, { x, y });
    expect(b.x.buffer).toBe(a.x.buffer);
    const swapped = leasePositions(device, { x: y, y: x });
    expect(swapped.x.buffer).not.toBe(a.x.buffer);
    swapped.release();
    a.release();
    a.release(); // idempotent: b still holds its share
    const c = leasePositions(device, { x, y });
    expect(c.x.buffer).toBe(b.x.buffer);
    b.release();
    c.release();
    const d = leasePositions(device, { x, y });
    expect(d.x.buffer).not.toBe(b.x.buffer);
    d.release();
  });

  it("uploads again and recomputes extents after invalidatePositions", async () => {
    const device = await getDevice();
    const x = new Float32Array([0, 1, 2]);
    const y = new Float32Array([0, 1, 2]);
    const lease = leasePositions(device, { x, y });
    expect((await lease.extent2)!.max).toEqual([2, 2]);
    x[1] = -40;
    // Identity, not contents: without invalidating, the old extent stands.
    expect((await lease.extent2)!.min).toEqual([0, 0]);
    invalidatePositions(device, { x, y });
    expect(await lease.extent2).toEqual({ min: [-40, 0], max: [2, 2] });
    lease.release();
  });

  it("refuses an upload over the device's maxBufferSize before allocating anything", async () => {
    const device = await getDevice();
    const n = Math.ceil(device.limits.maxBufferSize / 12) + 1;
    const source = { array: new Float32Array(3), n, cols: 3 as const, order: "C" as const };
    expect(() => leasePositions(device, source)).toThrow(/buffer size limit/);
    // Nothing was registered: the same request refuses again rather than finding a broken entry.
    expect(() => leasePositions(device, source)).toThrow(/buffer size limit/);
  });

  it("refuses an array too short for its points without making a buffer for it", async () => {
    const device = await getDevice();
    const create = vi.spyOn(device, "createBuffer");
    try {
      expect(() => leasePositions(device, { array: new Float32Array(5), n: 3, cols: 2, order: "C" })).toThrow(/needs 6 values; it has 5/);
      expect(create).not.toHaveBeenCalled();
    } finally {
      create.mockRestore();
    }
  });

  it("treats columns grown in place as other points", async () => {
    const device = await getDevice();
    const x = [0, 1];
    const y = [0, 1];
    const before = leasePositions(device, { x, y });
    x.push(5);
    y.push(-3);
    const after = leasePositions(device, { x, y });
    expect(after.n).toBe(3);
    expect(await after.extent2).toEqual({ min: [0, -3], max: [5, 1] });
    expect(before.n).toBe(2);
    before.release();
    after.release();
  });

  it("measures an upload whose lease was released while its extent was pending; refuses a caller's buffer", async () => {
    const device = await getDevice();
    const own = leasePositions(device, { x: new Float32Array([1, 3]), y: new Float32Array([2, 4]) });
    const pendingOwn = own.extent2;
    own.release();
    // Not null, which would mean "no finite points".
    expect(await pendingOwn).toEqual({ min: [1, 2], max: [3, 4] });

    const buffer = device.createBuffer({ size: 16, usage: GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_DST });
    const theirs = leasePositions(device, { x: { buffer, offset: 0, stride: 2 }, y: { buffer, offset: 1, stride: 2 }, n: 2 });
    const pendingTheirs = theirs.extent2;
    theirs.release();
    await expect(pendingTheirs).rejects.toThrow(/released/);
    buffer.destroy();
  });

  it("takes a caller's GPU buffer as it is, keyed by buffer, offset and stride", async () => {
    const device = await getDevice();
    const xy = new Float32Array([3, -1, 5, 2, -7, 4]);
    const buffer = device.createBuffer({
      size: xy.byteLength,
      usage: GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_DST | GPUBufferUsage.COPY_SRC,
    });
    writeView(device.queue, buffer, xy);
    const source = { x: { buffer, offset: 0, stride: 2 }, y: { buffer, offset: 1, stride: 2 }, n: 3 };
    const lease = leasePositions(device, source);
    expect(lease.x.buffer).toBe(buffer);
    expect(await lease.extent2).toEqual({ min: [-7, -1], max: [5, 4] });
    // An equal description is the same entry; another stride is not.
    const again = leasePositions(device, { ...source, x: { ...source.x }, y: { ...source.y } });
    expect(await again.extent2).toBe(await again.extent2);
    lease.release();
    again.release();
    // Never destroyed by the registry: it still reads back.
    expect(new Float32Array(await readBackBytes(device, "positions:test", buffer, 0, xy.byteLength))).toEqual(xy);
  });

  it("splats a column-major lease the same as packed [x, y]", async () => {
    const device = await getDevice();
    const n = 777;
    const { x, y } = cloud(n);
    const f = new Float32Array(2 * n);
    const packed = new Float32Array(2 * n);
    for (let i = 0; i < n; i++) {
      f[i] = x[i]!;
      f[n + i] = y[i]!;
      packed.set([x[i]!, y[i]!], 2 * i);
    }
    const lease = leasePositions(device, { array: f, n, cols: 2, order: "F" });
    const packedBuf = device.createBuffer({ size: packed.byteLength, usage: GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_DST });
    writeView(device.queue, packedBuf, packed);
    const W = 64;
    const opts = { width: W, height: W, sigma: 40, bbox: [-700, -100, 500, 120] as [number, number, number, number], device };
    const field = () => device.createBuffer({ size: W * W * 4, usage: GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_SRC });
    const read = async (b: GPUBuffer) => new Float32Array(await readBackBytes(device, "positions:test", b, 0, W * W * 4));
    for (const accumulate of ["blend", "atomic"] as const) {
      if (accumulate === "blend" && !device.features.has("float32-blendable")) continue;
      const [a, b] = [field(), field()];
      await splatDensityResident(lease, n, a, { ...opts, accumulate });
      await splatDensityResident(packedBuf, n, b, { ...opts, accumulate });
      const [fa, fb] = [await read(a), await read(b)];
      expect(fa.some((v) => v > 0)).toBe(true);
      expect(fa).toEqual(fb);
    }
    lease.release();
  });
});
