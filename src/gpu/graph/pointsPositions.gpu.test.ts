// A graph `points` value through the positions registry: keyed by its lease, so a pooled buffer
// handed to the next value never brings the previous value's extent with it.
import { describe, expect, it } from "vite-plus/test";
import { getDevice } from "../device";
import { leasePositions } from "../spatial/positions";
import { nodeBackend } from "./backend.node";
import type { FieldValue } from "./handle";
import { pointsPositions } from "./pointsPositions";

async function residentPoints(xy: number[]): Promise<FieldValue> {
  const buffer = await nodeBackend.upload(new Float32Array(xy));
  return { shape: { kind: "points", n: xy.length / 2 }, dtype: "f32", buffer };
}

describe("pointsPositions", () => {
  it("leases a resident points value's [x, y] in place", async () => {
    const device = await getDevice();
    const v = await residentPoints([1, -2, 3, 4, -5, 0]);
    const lease = leasePositions(device, pointsPositions(v));
    expect(lease.x).toMatchObject({ buffer: v.buffer!.buffer, offset: 0, stride: 2 });
    expect(await lease.extent2).toEqual({ min: [-5, -2], max: [3, 4] });
    lease.release();
    nodeBackend.release(v.buffer!);
  });

  it("never hands a released value's extent to the next value in the same buffer", async () => {
    const device = await getDevice();
    const first = await residentPoints([0, 0, 1, 1]);
    const held = leasePositions(device, pointsPositions(first));
    expect(await held.extent2).toEqual({ min: [0, 0], max: [1, 1] });
    nodeBackend.release(first.buffer!);
    // The pool's free list hands the same buffer to the next value of that size.
    const second = await residentPoints([10, 20, 30, 40]);
    expect(second.buffer!.buffer).toBe(first.buffer!.buffer);
    const next = leasePositions(device, pointsPositions(second));
    expect(await next.extent2).toEqual({ min: [10, 20], max: [30, 40] });
    // A lease still held over the released value refuses, rather than measure the new contents.
    await expect(held.extent2).rejects.toThrow(/released/);
    held.release();
    next.release();
    nodeBackend.release(second.buffer!);
  });

  it("rejects an extent asked for just before the value is released, rather than measure the next value", async () => {
    const device = await getDevice();
    const v = await residentPoints([0, 0, 1, 1]);
    const lease = leasePositions(device, pointsPositions(v));
    const pending = lease.extent2; // waits on the pipeline before it reads the buffer
    nodeBackend.release(v.buffer!);
    await expect(pending).rejects.toThrow(/released/);
    lease.release();
  });

  it("reads vec3 points as [x, y, z]", async () => {
    const device = await getDevice();
    const buffer = await nodeBackend.upload(new Float32Array([1, 2, 3, 4, 5, 6]));
    const v: FieldValue = { shape: { kind: "points", n: 2 }, dtype: "f32", element: { kind: "vec", n: 3 }, buffer };
    const lease = leasePositions(device, pointsPositions(v));
    expect(await lease.extent3).toEqual({ min: [1, 2, 3], max: [4, 5, 6] });
    lease.release();
    nodeBackend.release(buffer);
  });

  it("refuses points that are not coordinates", async () => {
    const buffer = await nodeBackend.upload(new Float32Array(4));
    expect(() => pointsPositions({ shape: { kind: "points", n: 4 }, dtype: "u32", buffer })).toThrow(/u32/);
    expect(() => pointsPositions({ shape: { kind: "points", n: 1 }, dtype: "f32", element: { kind: "quaternion" }, buffer })).toThrow(
      /quaternion/,
    );
    nodeBackend.release(buffer);
  });

  it("refuses a value that is not resident points", async () => {
    expect(() => pointsPositions({ shape: { kind: "points", n: 2 }, dtype: "f32", data: new Float32Array(4) })).toThrow(/resident/);
    expect(() => pointsPositions({ shape: { kind: "scalar" }, dtype: "f32", data: new Float32Array(1) } as never)).toThrow(/not points/);
  });
});
