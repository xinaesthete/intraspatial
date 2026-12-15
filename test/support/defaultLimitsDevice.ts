// A device at WebGPU's DEFAULT limits, for GPU tests that probe a limit.
//
// `getDevice()` asks for the adapter's own buffer limits (`bufferLimits`: 1 GiB per storage binding
// on Dawn here), so a test that wants to cross the storage-binding limit on it would need gigabytes
// of input. WebGPU's default is 128 MiB, which is also what an adapter at the floor, or a host that
// adopts a device with default limits, gives — so tests cross that one, on this device.
//
// Its own Dawn Instance and adapter, held for the process lifetime for the reason `device.ts`
// gives: an Instance that is collected while its device lives faults the next dispatch. Never
// destroyed, likewise.
import { create } from "webgpu";
import { getDevice } from "../../src/gpu/device";

/** WebGPU's default `maxStorageBufferBindingSize`: 128 MiB. */
export const DEFAULT_BINDING_LIMIT = 134_217_728;

// oxlint-disable-next-line no-unused-vars -- never read: holding the references IS the point (see above)
let held: { gpu: GPU; adapter: GPUAdapter; device: GPUDevice } | undefined;
let pending: Promise<{ adapter: GPUAdapter; device: GPUDevice }> | undefined;

function open(): Promise<{ adapter: GPUAdapter; device: GPUDevice }> {
  pending ??= (async () => {
    // Installs Dawn's globals (GPUBufferUsage, …), which the kernels read.
    await getDevice();
    const gpu = create([]);
    const adapter = await gpu.requestAdapter();
    if (!adapter) throw new Error("defaultLimitsDevice: no WebGPU adapter");
    const device = await adapter.requestDevice({ label: "default-limits" });
    held = { gpu, adapter, device };
    return { adapter, device };
  })();
  return pending;
}

export async function defaultLimitsDevice(): Promise<GPUDevice> {
  return (await open()).device;
}

/** What the adapter offers — the same adapter `getDevice()` asked. Not every adapter offers more
 *  than the defaults: CI's lavapipe (Mesa's software Vulkan) is at 128 MiB per storage binding. */
export async function adapterLimits(): Promise<GPUSupportedLimits> {
  return (await open()).adapter.limits;
}
