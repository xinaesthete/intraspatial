// Headless WebGPU device for Node via the Dawn (`webgpu`) binding.
//
// In the browser `navigator.gpu` is used directly. Under Node we load the Dawn N-API addon
// — but only then, and only via a dynamic import: `webgpu` is an OPTIONAL peer of the
// published package, so a browser bundle must never try to resolve it. The specifier is
// held in a variable so bundlers leave the import alone (`@vite-ignore` covers Vite).
// (Bun segfaults on the compute path — see docs/decisions/0002-runtime-node-not-bun.md.)

type DawnModule = { create(args: string[]): GPU; globals: Record<string, unknown> };

async function loadDawn(): Promise<GPU> {
  const specifier = "webgpu";
  let dawn: DawnModule;
  try {
    dawn = (await import(/* @vite-ignore */ specifier)) as DawnModule;
  } catch (e) {
    throw new Error(
      "intraspatial: no `navigator.gpu` and the optional `webgpu` (Dawn) package is not installed — " +
        "install it for headless Node use, or run in a WebGPU-capable browser.",
      { cause: e },
    );
  }
  // Make GPUBufferUsage, GPUMapMode, etc. available as globals (the browser has them already).
  Object.assign(globalThis, dawn.globals);
  return dawn.create([]);
}

let devicePromise: Promise<GPUDevice> | undefined;

/**
 * Strong references to the Dawn **Instance** and adapter, held for the process lifetime.
 *
 * These are not tidiness — they are the fix for the crash that made GPU work outside
 * vitest look impossible. `create([])` returns Dawn's Instance, which owns the native
 * event loop and the mutexes every later device call takes. If it is left as a local it
 * becomes unreachable the moment `getDevice()` resolves, V8 collects it whenever it next
 * feels like it, and the N-API finaliser destroys the Instance *out from under the still
 * live device*. The next dispatch then locks a destroyed mutex:
 *
 *     libc++abi: terminating due to uncaught exception of type std::__1::system_error:
 *     mutex lock failed: Invalid argument
 *
 * — or simply segfaults, depending on where the collection lands. That is why the
 * failures looked random and environment-dependent: they were GC-timing dependent. It is
 * also why a *non-allocating* busy loop never reproduced it while `knnBruteForceCpu` or
 * writing zarr chunks did — allocation is what triggers the collection.
 *
 * The adapter is retained for the same reason: it sits between the Instance and the
 * device and is likewise dropped by the spec-shaped API once a device exists.
 */
// oxlint-disable-next-line no-unused-vars -- never read: holding the reference IS the point (see above)
let instanceRef: GPU | undefined;
// oxlint-disable-next-line no-unused-vars -- likewise
let adapterRef: GPUAdapter | undefined;

/** The largest storage binding `getDevice()` asks for: 2 GiB keeps every byte offset of a binding
 *  inside a signed 32-bit integer, and is already 16× WebGPU's default. */
const MAX_REQUESTED_BINDING = 2 ** 31;
/** The largest buffer `getDevice()` asks for. A buffer may outgrow one binding: a positions buffer
 *  binds each of its columns separately. */
const MAX_REQUESTED_BUFFER = 2 ** 32;

/**
 * The buffer limits `getDevice()` requests: the adapter's own, rather than WebGPU's defaults of
 * 128 MiB per storage binding and 256 MiB per buffer, which real workloads pass (a zonal histogram
 * of 33,808 rows × 1,024 bins is 132 MiB in one binding).
 *
 * Each is floored to a power of two, so the Tier-2 pool's power-of-two buckets still never round
 * a legal size past the limit (see `sized`) — Dawn reports 4294967295 for both, which is neither
 * a power of two nor a multiple of 4. They are capped (`MAX_REQUESTED_*`).
 *
 * The binding is at most half the buffer, as WebGPU's defaults are. The grow-only pools here
 * (`ensureBuf` in `scan/prefixSum.ts`, `readBackBytes`' staging, …) grow to
 * `max(request, 2 × capacity)`, and a request past the binding limit is refused first, so a
 * capacity never passes twice the binding limit. With the buffer limit at twice the binding, that
 * doubling stays a legal allocation; with both equal, a legal request could double into an invalid
 * buffer that the pool would then hand out. On Dawn this gives 1 GiB per binding, 2 GiB per buffer.
 *
 * An adapter at the defaults gets the defaults. Asking for a limit allocates nothing; it only stops
 * the device refusing a large binding.
 *
 * An adopted device (`adoptDevice`) keeps the limits its owner requested.
 */
export function bufferLimits(adapter: Pick<GPUSupportedLimits, "maxBufferSize" | "maxStorageBufferBindingSize">): {
  maxBufferSize: number;
  maxStorageBufferBindingSize: number;
} {
  const maxBufferSize = Math.min(floorPow2(adapter.maxBufferSize), MAX_REQUESTED_BUFFER);
  const maxStorageBufferBindingSize = Math.min(floorPow2(adapter.maxStorageBufferBindingSize), MAX_REQUESTED_BINDING, maxBufferSize / 2);
  return { maxBufferSize, maxStorageBufferBindingSize };
}

function floorPow2(n: number): number {
  let p = 1;
  while (p * 2 <= n) p *= 2;
  return p;
}

/** Get (and cache) a headless GPUDevice, with the adapter's buffer limits (`bufferLimits`). */
export function getDevice(): Promise<GPUDevice> {
  devicePromise ??= (async () => {
    const gpu: GPU = (globalThis as { navigator?: { gpu?: GPU } }).navigator?.gpu ?? (await loadDawn());
    instanceRef = gpu;
    const adapter = await gpu.requestAdapter();
    if (!adapter) throw new Error("intraspatial: no WebGPU adapter available");
    adapterRef = adapter;
    // Request float32-blendable when available so the spatial front can additively
    // blend density into an r32float render target (the no-atomics splat path).
    // Harmless for the compute kernels; falls back cleanly if unsupported.
    const requiredFeatures = (["float32-blendable"] as GPUFeatureName[]).filter((f) => adapter.features.has(f));
    // Labelled so validation errors on a device intraspatial created itself say so. A host's device
    // (`adoptDevice`) keeps the host's labels — its queue is shared with everything on the page.
    const device = await adapter.requestDevice({
      label: "intraspatial",
      requiredFeatures,
      requiredLimits: bufferLimits(adapter.limits),
      defaultQueue: { label: "intraspatial" },
    });
    reportUncapturedErrors(device);
    return device;
  })();
  return devicePromise;
}

/**
 * A per-device memo: `make(device)` runs once per device, and its result is kept for that device.
 *
 * This is what a kernel module's cache wants instead of a module singleton. Everything it caches —
 * pipelines, a TypeGPU root, pooled buffers, staging — belongs to the device that made it and is
 * invalid on any other, yet a page can hold several live devices: deck.gl 9.4 never destroys a
 * finalised Deck's device, so a remounted canvas brings a second one, and several Decks bring one
 * each. `getDevice()` / `adoptDevice` model exactly one per page, so a caller holding its own device
 * (a deck layer, or the graph executor over `interop/adoptDevice`'s backend) must be able to say
 * which one it means. Held weakly: a device nobody references takes its state with it.
 */
export function perDevice<T>(make: (device: GPUDevice) => T): (device: GPUDevice) => T {
  const cache = new WeakMap<GPUDevice, T>();
  return (device) => {
    if (cache.has(device)) return cache.get(device)!;
    const made = make(device);
    cache.set(device, made);
    return made;
  };
}

/** `perDevice` for async state, where the device is optional: omitted, it is the library's own
 *  (`getDevice()`), which is every existing caller's behaviour. The promise is cached, so concurrent
 *  first callers share one build. */
export function deviceScoped<T>(make: (device: GPUDevice) => Promise<T>): (device?: GPUDevice) => Promise<T> {
  const get = perDevice(make);
  return async (device) => get(device ?? (await getDevice()));
}

/** WebGPU validation errors are NOT exceptions and do not reach the console on their own: an
 *  invalid pipeline or bind group simply produces nothing. That failure mode is a blank canvas
 *  with no diagnostic, which is the worst kind to debug, so surface them. */
function reportUncapturedErrors(device: GPUDevice): void {
  const report = (err: unknown) => console.error("[webgpu]", (err as GPUError | undefined)?.message ?? err);
  if (typeof device.addEventListener === "function") {
    device.addEventListener("uncapturederror", (e) => report((e as GPUUncapturedErrorEvent).error));
  } else {
    // Dawn's Node binding is not an EventTarget, so the listener above silently never attaches —
    // which is how a shader that failed to compile produced an all-zero field and no diagnostic
    // at all. Fall back to the property form.
    (device as { onuncapturederror?: (e: GPUUncapturedErrorEvent) => void }).onuncapturederror = (e) => report(e.error);
  }
}

let adopted: GPUDevice | undefined;

/**
 * Use a device created elsewhere — a renderer's — as the one `getDevice()` returns, so this
 * library's buffers and textures can be drawn by that renderer directly. GPU resources cannot cross
 * devices, so this must run before any GPU work here; it throws if a different device already
 * exists, and is a no-op for the same one.
 *
 * The device should carry `float32-blendable`: the Gram splat blends into `r32float`, and without
 * the feature its pipeline fails validation and the rasters come back as zeros.
 */
export function adoptDevice(device: GPUDevice): void {
  if (adopted === device) return;
  if (devicePromise) throw new Error("intraspatial: a GPU device already exists; adoptDevice must run before any GPU work");
  if (!device.features.has("float32-blendable")) {
    console.warn("intraspatial: the adopted device lacks float32-blendable; additive r32float splats (the Gram form) will fail");
  }
  adopted = device;
  reportUncapturedErrors(device);
  devicePromise = Promise.resolve(device);
}

/**
 * Release the device, adapter and Dawn Instance so a batch process can exit.
 *
 * **Call this exactly once, as the last thing the process does.** It is not a general
 * "I'm done with the GPU for now" — releasing while any GPU object is still reachable
 * (a pooled buffer, a cached pipeline, a TypeGPU root) faults when those objects are
 * finalised against a destroyed Instance. Measured: releasing right after the k-NN and
 * then writing zarr crashed 3 runs of 3; moving the same call to the end of the process
 * gave exit 0, 3 of 3.
 *
 * The pairing with `instanceRef` is the whole story:
 *   • hold the Instance while any GPU work or GPU object may still exist — otherwise
 *     the finaliser can destroy it mid-flight and the next dispatch faults;
 *   • drop it once the process is finished — otherwise the retained handle keeps the
 *     event loop alive and the process computes its answer correctly and never exits.
 *
 * A browser page wants neither half: it holds one device for its lifetime and there is
 * no process to exit. Long-running servers should simply never call this.
 *
 * Best-effort: `destroy()` failures are swallowed, because by the time a caller asks for
 * this it already has its readbacks and a noisy teardown should not fail work that has
 * already succeeded.
 */
export async function releaseDevice(): Promise<void> {
  const pending = devicePromise;
  const borrowed = adopted !== undefined;
  devicePromise = undefined;
  adopted = undefined;
  adapterRef = undefined;
  instanceRef = undefined;
  // An adopted device belongs to whoever created it; forget it, never destroy it.
  if (!pending || borrowed) return;
  try {
    (await pending).destroy();
  } catch {
    // Teardown is advisory; the caller already has its readbacks.
  }
}

/** WebGPU's floor guarantee for `maxComputeWorkgroupsPerDimension`. Used rather than the
 *  adapter's reported limit so the dispatch shape is identical on every machine — a grid that
 *  folds differently per device is one more thing to rule out when two runs disagree. */
export const MAX_WORKGROUPS_PER_DIM = 65535;

/**
 * Fold a linear workgroup count into a 2-D dispatch grid.
 *
 * A 1-D dispatch past `maxComputeWorkgroupsPerDimension` is NOT clamped: Dawn invalidates the
 * command buffer, the pass never runs, and the only outward sign is that it got faster. The
 * kernel rebuilds the linear index as `wid.x + wid.y * gridX`, where `gridX` is `x` here (or
 * `num_workgroups.x`, which saves a uniform field).
 */
export function dispatchGrid(workgroups: number, maxPerDim: number = MAX_WORKGROUPS_PER_DIM): { x: number; y: number } {
  const wg = Math.max(1, workgroups);
  const x = Math.min(wg, maxPerDim);
  const y = Math.ceil(wg / x);
  if (y > maxPerDim) {
    throw new Error(`dispatchGrid: ${workgroups} workgroups exceeds ${maxPerDim}^2 and cannot be folded into a 2-D grid`);
  }
  return { x, y };
}

/**
 * Encode one compute pass — one pipeline, one bind group at slot 0, one dispatch — and submit it.
 * The encoder and the pass share `label`, so a validation error from either names the kernel.
 * Multi-pass encodes are written out where they happen.
 */
export function submitDispatch(
  device: GPUDevice,
  label: string,
  pipeline: GPUComputePipeline,
  bindGroup: GPUBindGroup,
  x: number,
  y = 1,
  z = 1,
): void {
  const enc = device.createCommandEncoder({ label });
  const pass = enc.beginComputePass({ label });
  pass.setPipeline(pipeline);
  pass.setBindGroup(0, bindGroup);
  pass.dispatchWorkgroups(x, y, z);
  pass.end();
  device.queue.submit([enc.finish()]);
}

/**
 * Refuse a storage binding larger than the device allows, rather than discovering it as a
 * wrong answer.
 *
 * An over-large binding is a *validation* error, and a validation error is silence: the bind
 * group is invalid, the command buffer is invalid, every dispatch does nothing, and the
 * readback returns whatever the buffer held before. No exception, and the timing looks fast
 * and healthy — a killed dispatch is quicker than a real one.
 *
 * WebGPU's default limit is 128 MiB (2^27), i.e. ~33.5M f32. `getDevice()` asks for the
 * adapter's own limit instead (`bufferLimits`: 1 GiB on Dawn here); an adopted device has
 * whatever its owner asked for. Raising it is a device-wide decision, not one a kernel can take.
 *
 * The message is written for whoever is using the app, since that is who sees it: sizes in
 * readable units, and advice they can act on (less data at once) rather than a developer's.
 */
export function checkBindingSize(device: GPUDevice, who: string, bytes: number): void {
  const max = device.limits.maxStorageBufferBindingSize;
  if (bytes > max) {
    const [need, limit] = formatByteSizes(bytes, max);
    throw new Error(
      `${who}: needs ${need} in one GPU buffer, over this device's ${limit} storage binding limit. ` +
        `Try again with less data at once (fewer items or a coarser resolution).`,
    );
  }
}

const BYTE_UNITS = ["B", "KiB", "MiB", "GiB", "TiB"];

/** A byte count in binary units, to three significant figures: 132 MiB, 12.5 KiB, 1.25 GiB. */
export function formatBytes(bytes: number): string {
  let value = bytes;
  let unit = 0;
  while (Math.abs(value) >= 1024 && unit < BYTE_UNITS.length - 1) {
    value /= 1024;
    unit++;
  }
  const shown = unit === 0 ? String(value) : String(Number(value.toPrecision(3)));
  return `${shown} ${BYTE_UNITS[unit]}`;
}

/** Two byte counts for one message, e.g. a size and the limit it passed. When rounding would
 *  print them the same ("128 MiB, over 128 MiB") both are given exactly, in bytes. */
export function formatByteSizes(a: number, b: number): [string, string] {
  const [fa, fb] = [formatBytes(a), formatBytes(b)];
  if (fa !== fb || a === b) return [fa, fb];
  return [`${a.toLocaleString("en-US")} bytes`, `${b.toLocaleString("en-US")} bytes`];
}

/**
 * Refuse a buffer larger than the device allows. Over `maxBufferSize`, `createBuffer` returns an
 * invalid buffer, and every copy, map or dispatch that touches it fails validation — silence, as
 * `checkBindingSize` explains. The message is for whoever is using the app, as that one's is.
 */
export function checkBufferSize(device: GPUDevice, who: string, bytes: number): void {
  const max = device.limits.maxBufferSize;
  if (bytes > max) {
    const [need, limit] = formatByteSizes(bytes, max);
    throw new Error(
      `${who}: needs ${need} in one GPU buffer, over this device's ${limit} buffer size limit. ` +
        `Try again with less data at once (fewer items or a coarser resolution).`,
    );
  }
}

/**
 * The size a grow-only pool should allocate to hold `bytes` when it holds `held`: at least double
 * what it held (so a run of slowly growing requests allocates O(log n) times), but never past
 * `maxBufferSize`.
 *
 * Every pool here grows like this, and unclamped doubling turns a legal request into an illegal
 * buffer: holding 1 GiB + 4 B and asked for 1 GiB + 8 B, it asks for 2 GiB + 8 B, past a 2 GiB
 * limit — and then caches that invalid buffer for every later call. `getDevice()` keeps the
 * binding limit at half the buffer limit (`bufferLimits`), which saves pools fed only bound sizes,
 * but not a readback larger than one binding, nor any pool on an adopted device whose owner asked
 * for equal limits. Throws (`checkBufferSize`) if `bytes` itself is too large.
 *
 * Sizes stay multiples of 4 when `bytes` and `floor` are: the clamp rounds the limit down to 4.
 */
export function grownSize(device: GPUDevice, who: string, bytes: number, held: number, floor = 256): number {
  checkBufferSize(device, who, bytes);
  const max = device.limits.maxBufferSize;
  return Math.max(bytes, Math.min(Math.max(held * 2, floor), max - (max % 4)));
}

/**
 * A buffer binding sized to **this call**, not to the pooled buffer behind it.
 *
 * Every pool in this repo is grow-only, and most grow by doubling, so `{ buffer }` on its own
 * binds however big some earlier, larger call made the buffer. Once that capacity passes
 * `maxStorageBufferBindingSize` the bind group is invalid and the dispatch silently returns
 * the previous call's data — see `checkBindingSize` above. Measured 2026-08-01 in
 * `streamCompact`: 132 MB of data in a 160 MB pooled buffer reported the *previous* call's
 * answer, 3,913,615 rows, in 7 ms.
 *
 * Doubling is what makes this bite early: a buffer holding 70 MB can have a 134 MB capacity,
 * so the binding crosses the limit while the data is only half way there.
 *
 * (Note the Tier-2 pool in `graph/pool.ts` is *not* exposed to this, because it buckets to
 * powers of two and the limit is itself a power of two — `bucket(x) <= L` whenever `x <= L`.
 * `getDevice()` keeps that true by flooring the limits it requests to powers of two
 * (`bufferLimits`); an adopted device whose owner asked for some other number does not.)
 */
export function sized(buffer: GPUBuffer, bytes: number): GPUBufferBinding {
  if (bytes <= 0 || bytes > buffer.size) {
    const [length, size] = formatByteSizes(bytes, buffer.size);
    throw new Error(`sized: ${length} is not a valid binding length into the ${size} buffer '${buffer.label || "unlabelled"}'`);
  }
  return { buffer, size: bytes };
}

/**
 * Compile a shader module and surface its diagnostics as an exception.
 *
 * `createShaderModule` never throws. A module that failed to compile yields an invalid pipeline,
 * which yields an invalid bind group, which yields an invalid command buffer — and the only thing
 * the console shows is a cascade of "invalid due to a previous error" with the actual WGSL message
 * nowhere in it. The root cause is in `getCompilationInfo()`, so ask for it.
 *
 * Awaiting this costs one round-trip per pipeline, at pipeline-construction time only, which is
 * cached in every consumer here.
 */
export async function compileShader(device: GPUDevice, code: string, label: string): Promise<GPUShaderModule> {
  const module = device.createShaderModule({ code, label });
  const info = await module.getCompilationInfo();
  const errors = info.messages.filter((m) => m.type === "error");
  if (errors.length > 0) {
    const detail = errors.map((m) => `  ${m.lineNum}:${m.linePos} ${m.message}`).join("\n");
    throw new Error(`WGSL compile failed in '${label}':\n${detail}`);
  }
  return module;
}

/**
 * `queue.writeBuffer` from a typed-array view, by way of the view's own buffer.
 *
 * Under TypeScript 5.9's lib a `Float32Array` is `Float32Array<ArrayBufferLike>` — it may sit
 * on a `SharedArrayBuffer` — and `@webgpu/types`' `BufferSource` only admits views over a plain
 * `ArrayBuffer`, so passing the view needs a cast that hides the question. `writeBuffer` itself
 * accepts `ArrayBuffer | SharedArrayBuffer`, so the view's `buffer` + `byteOffset` + `byteLength`
 * says exactly what is meant with no cast. Partial writes spell the byte range out at the call
 * site instead of using this.
 */
export function writeView(queue: GPUQueue, dst: GPUBuffer, view: ArrayBufferView, dstOffset = 0): void {
  queue.writeBuffer(dst, dstOffset, view.buffer, view.byteOffset, view.byteLength);
}

// ---------------------------------------------------------------------------------------
// Raw readback
// ---------------------------------------------------------------------------------------

/** Grow-only staging buffers for `readBackBytes`, keyed by caller WITHIN a device: a key alone would
 *  hand one device's staging buffer to another, and the copy into it would fail validation (which
 *  is silence — see `checkBindingSize`). Never destroyed — mid-process `.destroy()` is what
 *  segfaults Dawn-on-Node's teardown (ADR-0002/0003). */
const stagingPool = perDevice(() => new Map<string, { buf: GPUBuffer; cap: number }>());
/** The last read queued on each staging buffer: reads sharing a key run one at a time, since a copy
 *  into a buffer that is still mapped (or awaiting its map) fails. */
const stagingTail = perDevice(() => new Map<string, Promise<unknown>>());

/**
 * Copy `bytes` out of a storage buffer and return them **verbatim**.
 *
 * The dtype-agnostic readback. `GpuBackend.readbackF32` goes through a cached TypeGPU wrapper,
 * which decodes each word as an IEEE float — correct for an f32 field, and mangling for a u32
 * one. Reinterpreting those floats back to bits is not a fix either: a u32 whose bit pattern is a
 * signalling NaN can have its payload canonicalised on the way through a JS number. So a non-f32
 * buffer is read as bytes and viewed by the caller.
 *
 * A second TypeGPU wrapper over the same `GPUBuffer` is what this avoids: every wrapper frees its
 * buffer when the root is torn down, and the pool recycles buffers, so a u32-schema wrapper
 * alongside the f32 one would double-free at exit (the note on `wrapperFor` in `backend.node.ts`).
 * Raw `mapAsync` on a pooled MAP_READ buffer is Dawn-stable since the Instance-lifetime fix of
 * 2026-07-29, and `test/dawn-limits-sweep.gpu.test.ts` pins exactly this pattern.
 */
export function readBackBytes(device: GPUDevice, key: string, src: GPUBuffer, srcOffset: number, bytes: number): Promise<ArrayBuffer> {
  const tails = stagingTail(device);
  const read = (tails.get(key) ?? Promise.resolve()).then(() => readNow(device, key, src, srcOffset, bytes));
  // The next read waits for this one to finish, whether or not it succeeded.
  tails.set(
    key,
    read.catch(() => undefined),
  );
  return read;
}

async function readNow(device: GPUDevice, key: string, src: GPUBuffer, srcOffset: number, bytes: number): Promise<ArrayBuffer> {
  const pool = stagingPool(device);
  const got = pool.get(key);
  let staging = got?.buf;
  if (!got || got.cap < bytes) {
    const cap = grownSize(device, `reading back ${key}`, bytes, got?.cap ?? 0);
    staging = device.createBuffer({ size: cap, usage: GPUBufferUsage.MAP_READ | GPUBufferUsage.COPY_DST, label: key });
    pool.set(key, { buf: staging, cap });
  }
  const enc = device.createCommandEncoder({ label: `${key}:readBack` });
  enc.copyBufferToBuffer(src, srcOffset, staging!, 0, bytes);
  device.queue.submit([enc.finish()]);
  await staging!.mapAsync(GPUMapMode.READ, 0, bytes);
  const copy = staging!.getMappedRange(0, bytes).slice(0);
  staging!.unmap();
  return copy;
}
