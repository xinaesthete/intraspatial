// The two guards that stand between a grow-only buffer pool and a silently wrong answer.
//
// Background: every pool in this repo is grow-only and most double on growth, so a bind group
// written `{ buffer }` binds however big an earlier, larger call made the buffer. Past
// `maxStorageBufferBindingSize` that bind group is invalid, the command buffer is invalid,
// every dispatch does nothing, and the readback returns the PREVIOUS call's contents — with no
// exception and a healthy-looking (in fact faster) timing. Measured 2026-08-01 in
// `streamCompact`: 132 MB of data in a 160 MB pooled buffer reported the previous call's
// answer, 3,913,615 rows, in 7 ms.
//
// This is worse than the other silent-failure modes the repo has recorded, because it does not
// produce zeroes: the non-zero assertion that catches the 65535 workgroup cap, the ~2 s
// watchdog and the 9th storage binding does not catch this one.
import { describe, expect, it } from "vite-plus/test";
import { adapterLimits, DEFAULT_BINDING_LIMIT, defaultLimitsDevice } from "../../test/support/defaultLimitsDevice";
import { bufferLimits, checkBindingSize, getDevice, readBackBytes, sized } from "./device";

describe("sized", () => {
  it("binds the requested length, not the buffer's capacity", async () => {
    const device = await getDevice();
    // A pooled buffer that has been grown well past what this call needs.
    const buf = device.createBuffer({ size: 4096, usage: GPUBufferUsage.STORAGE, label: "pooled" });
    expect(sized(buf, 256)).toEqual({ buffer: buf, size: 256 });
    buf.destroy();
  });

  it("refuses a length the buffer cannot hold", async () => {
    const device = await getDevice();
    const buf = device.createBuffer({ size: 256, usage: GPUBufferUsage.STORAGE, label: "small" });
    // This is the guard against the OTHER way to get it wrong: hand-computing a binding size
    // that has drifted from the size the buffer was allocated with. WebGPU would reject it as
    // a validation error, i.e. silently.
    expect(() => sized(buf, 512)).toThrow("sized: 512 B is not a valid binding length into the 256 B buffer 'small'");
    expect(() => sized(buf, 0)).toThrow(/not a valid binding length/);
    buf.destroy();
  });
});

describe("checkBindingSize", () => {
  it("passes at the limit and throws one byte past it", async () => {
    const device = await getDevice();
    const max = device.limits.maxStorageBufferBindingSize;
    // Boundary is inclusive — a binding of exactly the limit is legal.
    expect(() => checkBindingSize(device, "probe", max)).not.toThrow();
    expect(() => checkBindingSize(device, "probe", max + 1)).toThrow(/storage binding limit/);
  });

  it("names the caller and the sizes in readable units, with advice for whoever sees it in an app", async () => {
    // The repro from MDV: a zonal histogram of 33,808 rows × 1,024 bins on a 128 MiB device.
    const device = await defaultLimitsDevice();
    expect(() => checkBindingSize(device, "zonal: 33808 rows × 1024 bins", 33_808 * 1024 * 4)).toThrow(
      "zonal: 33808 rows × 1024 bins: needs 132 MiB in one GPU buffer, over this device's 128 MiB storage binding limit. " +
        "Try again with less data at once (fewer items or a coarser resolution).",
    );
    // One word past the limit rounds to the limit, so both are given exactly.
    expect(() => checkBindingSize(device, "probe", DEFAULT_BINDING_LIMIT + 4)).toThrow(
      "probe: needs 134,217,732 bytes in one GPU buffer, over this device's 134,217,728 bytes storage binding limit.",
    );
  });

  it("gets the adapter's own limits from getDevice(), floored to powers of two", async () => {
    const device = await getDevice();
    // `getDevice()` asks for `bufferLimits(adapter.limits)`. The Dawn adapter on a Mac reports
    // 4294967295, which gives 2 GiB per buffer and 1 GiB per binding; CI's lavapipe offers only the 128 MiB default, which it
    // keeps. A power of two is what keeps the Tier-2 pool's buckets from rounding a legal size past
    // the limit — re-read `sized`'s note if this changes.
    const want = bufferLimits(await adapterLimits());
    expect({ maxBufferSize: device.limits.maxBufferSize, maxStorageBufferBindingSize: device.limits.maxStorageBufferBindingSize }).toEqual(
      want,
    );
    expect(want.maxStorageBufferBindingSize).toBeGreaterThanOrEqual(DEFAULT_BINDING_LIMIT);
    expect(Math.log2(want.maxStorageBufferBindingSize) % 1).toBe(0);
    expect(Math.log2(want.maxBufferSize) % 1).toBe(0);
  });

  it("leaves a device that asked for nothing at WebGPU's default", async () => {
    // What an adopted device with default limits has, and what the tests that cross the limit use.
    const device = await defaultLimitsDevice();
    expect(device.limits.maxStorageBufferBindingSize).toBe(DEFAULT_BINDING_LIMIT);
    expect(Math.floor(device.limits.maxStorageBufferBindingSize / 4)).toBe(33_554_432);
  });
});

describe("readBackBytes staging", () => {
  it("reads past half the buffer limit twice without growing staging into an invalid buffer (#106)", async () => {
    // Staging grows by doubling: holding 128 MiB + 4 B and asked for 128 MiB + 8 B, it used to ask
    // for 256 MiB + 8 B, past this device's 256 MiB limit. The copy into that invalid buffer and its
    // map fail validation, so the read came back wrong or rejected.
    const device = await defaultLimitsDevice();
    const half = device.limits.maxBufferSize / 2;
    expect(half).toBe(DEFAULT_BINDING_LIMIT);
    const words = half / 4 + 2;
    const src = device.createBuffer({
      label: "staging-probe",
      size: words * 4,
      usage: GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_SRC | GPUBufferUsage.COPY_DST,
    });
    const marks = new Uint32Array(words);
    for (let i = 0; i < words; i += 4099) marks[i] = i ^ 0x5a5a5a5a;
    marks[words - 1] = 0xdeadbeef;
    device.queue.writeBuffer(src, 0, marks.buffer, 0, marks.byteLength);
    const wrong = (got: Uint32Array) => {
      for (let i = 0; i < got.length; i++) if (got[i] !== marks[i]) return `word ${i}: got ${got[i]}, want ${marks[i]}`;
      return undefined;
    };
    const first = new Uint32Array(await readBackBytes(device, "staging-probe", src, 0, half + 4));
    expect(wrong(first)).toBeUndefined();
    const second = new Uint32Array(await readBackBytes(device, "staging-probe", src, 0, half + 8));
    expect(second.length).toBe(words);
    expect(wrong(second)).toBeUndefined();
    src.destroy();
  });

  it("refuses a read past the buffer limit, in readable units", async () => {
    const device = await defaultLimitsDevice();
    const src = device.createBuffer({ label: "tiny", size: 256, usage: GPUBufferUsage.COPY_SRC });
    await expect(readBackBytes(device, "too-big", src, 0, device.limits.maxBufferSize + 4)).rejects.toThrow(
      "reading back too-big: needs 268,435,460 bytes in one GPU buffer, over this device's 268,435,456 bytes buffer size limit.",
    );
    src.destroy();
  });
});
