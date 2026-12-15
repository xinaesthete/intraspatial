// A per-device registry of point coordinates on the GPU, shared by every consumer of the same points.
//
// A host hands over positions in whatever form it has them: separate columns (MDV), an n×2 or n×3
// array in either order (AnnData `obsm['spatial']`), or axes already on the GPU. The registry
// uploads typed arrays once per device, describes every form as per-axis `AxisView`s (no repacking),
// and computes the points' extents on the GPU, once per source, when a consumer first asks for them.
// Several layers over the same arrays then share one buffer and one extent. See
// `docs/positions-registry.md`.
//
// Keys are identity, never contents: rewriting coordinates in place without `invalidatePositions`
// leaves the old extents (and, for arrays, the old upload) in use, which draws a silently wrong grid.
//
// GRAPH VALUES. A pooled buffer holds one value, then another: keyed by buffer, a lease of the next
// value would get the previous value's extents. So a graph `points` value is keyed by its LEASE
// token (`Positions.key`), which the pool makes afresh for every value and never writes into twice,
// and the pool calls `forgetPositions` when the lease comes back.
//
// LIFETIME. A lease counts as one user. When the last is released the registry destroys the buffer
// it uploaded (a caller's own buffer is never destroyed) and forgets the entry. A consumer must not
// release while GPU work it encoded from the lease may still be submitted: release it once that work
// has settled, as `DensityLayer` does with its retired buffers.
import { compileShader, formatByteSizes, readBackBytes } from "../device";
import { type AxisView, bindAxis } from "./axisView";

export type { AxisView } from "./axisView";

/** Points on the GPU, one view per axis. `z` is optional: a 2D consumer ignores it. */
export interface Positions {
  x: AxisView;
  y: AxisView;
  z?: AxisView;
  n: number;
  /** What the axes' contents belong to, when the buffer is reused for other values: a graph value's
   *  lease token. Given, it keys the entry in place of the buffer, and `forgetPositions` with it
   *  ends the entry. See `pointsPositions` in the graph runtime. */
  key?: object;
}

/** Per-axis extent: `min` and `max` have one entry per axis (2 or 3). */
export interface Extent {
  min: number[];
  max: number[];
}

/** What a host may hand over. */
export type PositionsSource =
  /** Separate columns, each of length ≥ n (n is the shortest). */
  | { x: ArrayLike<number>; y: ArrayLike<number>; z?: ArrayLike<number> }
  /** An n×cols array, row-major ("C": x0 y0 x1 y1 …) or column-major ("F": x0 x1 … y0 y1 …). */
  | { array: ArrayLike<number>; n: number; cols: 2 | 3; order: "C" | "F" }
  /** Axes already on the GPU, f32. Never uploaded, never destroyed by the registry. */
  | Positions;

/** A counted reference to positions on one device. */
export interface PositionsLease extends Positions {
  /** x and y over the points whose x and y are finite; null when none are. Computed on first use. */
  readonly extent2: Promise<Extent | null>;
  /** x, y and z over the points whose x, y and z are finite; only when the source has z. */
  readonly extent3: Promise<Extent | null> | undefined;
  /** Give the reference back. Idempotent. */
  release(): void;
}

interface Entry {
  key: string;
  positions: Positions;
  /** The buffer the registry uploaded, which it destroys; undefined for a caller's own axes. */
  owned?: GPUBuffer;
  /** The source the upload came from, to upload again on `invalidatePositions`. */
  source: PositionsSource;
  users: number;
  extents?: Promise<{ e2: Extent | null; e3: Extent | null }>;
  /** Holds the reduction's output, per entry so two entries' reductions never share it. */
  out?: GPUBuffer;
  /** Reductions started and not yet settled; the buffers outlive them. */
  running: number;
  /** Every lease is released: free the buffers once no reduction is running. */
  released: boolean;
  /** The value behind a keyed entry was released (`forgetPositions`): its buffer now holds
   *  something else, so its extents are never computed again. */
  forgotten: boolean;
}

const registries = new WeakMap<GPUDevice, Map<string, Entry>>();
/** Per device, the entry keys made for each `Positions.key`, for `forgetPositions`. */
const byValue = new WeakMap<GPUDevice, WeakMap<object, Set<string>>>();

function registry(device: GPUDevice): Map<string, Entry> {
  let r = registries.get(device);
  if (!r) {
    r = new Map();
    registries.set(device, r);
  }
  return r;
}

/** A stable small id per object, for keys built from several objects. */
const ids = new WeakMap<object, number>();
let nextId = 1;
function idOf(o: object): number {
  let id = ids.get(o);
  if (id === undefined) {
    id = nextId++;
    ids.set(o, id);
  }
  return id;
}

const isGpuPositions = (s: PositionsSource): s is Positions => "n" in s && "x" in s && typeof s.x === "object" && "stride" in s.x;
const isArraySource = (s: PositionsSource): s is { array: ArrayLike<number>; n: number; cols: 2 | 3; order: "C" | "F" } => "array" in s;

const columnsN = (s: { x: ArrayLike<number>; y: ArrayLike<number>; z?: ArrayLike<number> }) =>
  Math.min(s.x.length, s.y.length, s.z?.length ?? Infinity);

const axisKey = (a: AxisView | undefined) => (a ? `${idOf(a.buffer)}@${a.offset}/${a.stride}` : "-");

function keyOf(source: PositionsSource): string {
  if (isGpuPositions(source)) {
    const owner = source.key ? `value:${idOf(source.key)}` : "gpu";
    return `${owner}:${source.n}:${axisKey(source.x)}:${axisKey(source.y)}:${axisKey(source.z)}`;
  }
  if (isArraySource(source)) return `array:${idOf(source.array)}:${source.n}:${source.cols}:${source.order}`;
  // The length is in the key: columns grown in place are other points, needing a bigger upload.
  return `columns:${columnsN(source)}:${idOf(source.x)}:${idOf(source.y)}:${source.z ? idOf(source.z) : "-"}`;
}

/** Positions on `device` for `source`, shared with every other lease of the same source. */
export function leasePositions(device: GPUDevice, source: PositionsSource): PositionsLease {
  const r = registry(device);
  const key = keyOf(source);
  let entry = r.get(key);
  if (!entry) {
    entry = makeEntry(device, key, source);
    r.set(key, entry);
    if (isGpuPositions(source) && source.key) {
      let values = byValue.get(device);
      if (!values) byValue.set(device, (values = new WeakMap()));
      let keys = values.get(source.key);
      if (!keys) values.set(source.key, (keys = new Set()));
      keys.add(key);
    }
  }
  entry.users++;
  return leaseOf(device, entry);
}

/** Tell the registry that `source`'s coordinates changed in place: an uploaded array is uploaded
 *  again, and extents are computed afresh when next asked for. A no-op for a source with no lease. */
export function invalidatePositions(device: GPUDevice, source: PositionsSource): void {
  const entry = registries.get(device)?.get(keyOf(source));
  if (!entry) return;
  // From `source`, not the entry's: the same key means the same arrays, even if the descriptor the
  // entry was made from has since been pointed at others.
  if (entry.owned) upload(device, entry.owned, source, entry.positions.n);
  entry.extents = undefined;
}

/** The value `key` names was released, and its buffer goes to another: end every entry made for
 *  it. A lease still held over it keeps its axes, but its extents reject from now on. Called by the
 *  graph runtime's buffer pool on every release; a no-op for a key with no entries. */
export function forgetPositions(device: GPUDevice, key: object): void {
  const values = byValue.get(device);
  const keys = values?.get(key);
  if (!keys) return;
  values!.delete(key);
  const r = registries.get(device);
  for (const k of keys) {
    const entry = r?.get(k);
    if (!entry) continue;
    r!.delete(k);
    entry.forgotten = true;
    entry.extents = undefined;
  }
}

function leaseOf(device: GPUDevice, entry: Entry): PositionsLease {
  let released = false;
  const { x, y, z, n } = entry.positions;
  return {
    x,
    y,
    z,
    n,
    get extent2() {
      return extentsOf(device, entry).then((e) => e.e2);
    },
    get extent3() {
      return z ? extentsOf(device, entry).then((e) => e.e3) : undefined;
    },
    release() {
      if (released) return;
      released = true;
      if (--entry.users > 0) return;
      // A forgotten entry's key may name a newer entry for the same value by now: not this one.
      if (!entry.forgotten) registries.get(device)?.delete(entry.key);
      entry.released = true;
      // A reduction in flight may still submit work reading these: it frees them when it settles.
      if (entry.running === 0) free(entry);
    },
  };
}

function free(entry: Entry): void {
  entry.owned?.destroy();
  entry.out?.destroy();
}

// ---------------------------------------------------------------------------------------------
// Upload
// ---------------------------------------------------------------------------------------------

function makeEntry(device: GPUDevice, key: string, source: PositionsSource): Entry {
  if (isGpuPositions(source)) return { key, source, positions: { ...source }, users: 0, running: 0, released: false, forgotten: false };
  // One buffer per source. Columns go in column-major, so every form is at most cols·n floats.
  const { n, cols } = isArraySource(source) ? { n: source.n, cols: source.cols } : { n: columnsN(source), cols: source.z ? 3 : 2 };
  // Over the limit, createBuffer gives an invalid buffer and every kernel reading it reads zeros, so
  // refuse here. (Each axis's binding is checked against maxStorageBufferBindingSize by `bindAxis`.)
  const size = Math.max(16, n * cols * 4);
  if (size > device.limits.maxBufferSize) {
    const [need, limit] = formatByteSizes(size, device.limits.maxBufferSize);
    throw new Error(
      `leasePositions: ${n} points × ${cols} need ${need} in one GPU buffer, over this device's ${limit} buffer size limit. ` +
        `Try again with fewer points at once.`,
    );
  }
  checkLength(source, n);
  const owned = device.createBuffer({
    label: `positions:${key}`,
    size,
    usage: GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_DST,
  });
  upload(device, owned, source, n);
  const columnMajor = !isArraySource(source) || source.order === "F";
  const axis = (k: number): AxisView =>
    columnMajor ? { buffer: owned, offset: k * n, stride: 1 } : { buffer: owned, offset: k, stride: cols };
  const positions: Positions = { x: axis(0), y: axis(1), z: cols === 3 ? axis(2) : undefined, n };
  return { key, source, owned, positions, users: 0, running: 0, released: false, forgotten: false };
}

function upload(device: GPUDevice, dst: GPUBuffer, source: PositionsSource, n: number): void {
  if (isGpuPositions(source)) return;
  const write = (data: Float32Array, at: number) => device.queue.writeBuffer(dst, at * 4, data.buffer, data.byteOffset, data.byteLength);
  if (isArraySource(source)) {
    checkLength(source, n);
    write(f32(source.array, n * source.cols), 0);
    return;
  }
  write(f32(source.x, n), 0);
  write(f32(source.y, n), n);
  if (source.z) write(f32(source.z, n), 2 * n);
}

/** An array too short for its points throws: before any buffer is made for it, and again on each
 *  upload (an array rewritten in place may have been swapped for a shorter one). */
function checkLength(source: PositionsSource, n: number): void {
  if (!isArraySource(source) || source.array.length >= n * source.cols) return;
  throw new Error(
    `leasePositions: an n×${source.cols} array of ${n} points needs ${n * source.cols} values; it has ${source.array.length}`,
  );
}

/** The first `n` values as f32: a Float32Array's own memory, otherwise a converted copy. Converting
 *  here is the fallback for small or hand-made inputs; a dataset's loader converts f64 in its worker. */
function f32(a: ArrayLike<number>, n: number): Float32Array {
  if (a instanceof Float32Array) return a.subarray(0, n);
  const out = new Float32Array(n);
  for (let i = 0; i < n; i++) out[i] = a[i]!;
  return out;
}

// ---------------------------------------------------------------------------------------------
// Extents
// ---------------------------------------------------------------------------------------------
//
// One pass gives both extents. A 2D consumer must not lose a point whose z alone is NaN (its splat
// never reads z), so the 2D extent is over finite x and y, and the 3D one over finite x, y and z.
//
// min/max on u32 is float order only for non-negative floats. Coordinates can be negative, so each
// float is mapped to an order-preserving u32 first: flip the sign bit of a positive, every bit of a
// negative. Each workgroup reduces into workgroup atomics, then adds one global atomic per value.

const WG = 256;
const MAX_GROUPS = 1024;
/** [x2, y2, x3, y3, z3] minima, then the same maxima, as order-preserving keys. */
const SLOTS = 5;

const SHADER = /* wgsl */ `
struct Uni {
  n: u32, hasZ: u32, step: u32, pad: u32,
  xo: u32, xs: u32, yo: u32, ys: u32,
  zo: u32, zs: u32, pad1: u32, pad2: u32,
};
@group(0) @binding(0) var<uniform> U: Uni;
@group(0) @binding(1) var<storage, read> X: array<u32>;
@group(0) @binding(2) var<storage, read> Y: array<u32>;
@group(0) @binding(3) var<storage, read> Z: array<u32>;
@group(0) @binding(4) var<storage, read_write> out: array<atomic<u32>>;

var<workgroup> wmin: array<atomic<u32>, ${SLOTS}>;
var<workgroup> wmax: array<atomic<u32>, ${SLOTS}>;

fn finiteBits(b: u32) -> bool { return (b & 0x7f800000u) != 0x7f800000u; }
fn orderKey(b: u32) -> u32 { return select(b | 0x80000000u, ~b, (b & 0x80000000u) != 0u); }

@compute @workgroup_size(${WG})
fn extent(@builtin(global_invocation_id) gid: vec3u, @builtin(local_invocation_index) li: u32) {
  if (li < ${SLOTS}u) {
    atomicStore(&wmin[li], 0xffffffffu);
    atomicStore(&wmax[li], 0u);
  }
  workgroupBarrier();
  var lo = array<u32, ${SLOTS}>(0xffffffffu, 0xffffffffu, 0xffffffffu, 0xffffffffu, 0xffffffffu);
  var hi = array<u32, ${SLOTS}>(0u, 0u, 0u, 0u, 0u);
  for (var i = gid.x; i < U.n; i = i + U.step) {
    let bx = X[U.xo + i * U.xs];
    let by = Y[U.yo + i * U.ys];
    if (finiteBits(bx) && finiteBits(by)) {
      let kx = orderKey(bx);
      let ky = orderKey(by);
      lo[0] = min(lo[0], kx); hi[0] = max(hi[0], kx);
      lo[1] = min(lo[1], ky); hi[1] = max(hi[1], ky);
      if (U.hasZ == 1u) {
        let bz = Z[U.zo + i * U.zs];
        if (finiteBits(bz)) {
          let kz = orderKey(bz);
          lo[2] = min(lo[2], kx); hi[2] = max(hi[2], kx);
          lo[3] = min(lo[3], ky); hi[3] = max(hi[3], ky);
          lo[4] = min(lo[4], kz); hi[4] = max(hi[4], kz);
        }
      }
    }
  }
  for (var k = 0u; k < ${SLOTS}u; k = k + 1u) {
    atomicMin(&wmin[k], lo[k]);
    atomicMax(&wmax[k], hi[k]);
  }
  workgroupBarrier();
  if (li < ${SLOTS}u) {
    atomicMin(&out[li], atomicLoad(&wmin[li]));
    atomicMax(&out[${SLOTS}u + li], atomicLoad(&wmax[li]));
  }
}
`;

interface Ctx {
  pipeline: GPUComputePipeline;
  uni: GPUBuffer;
}

const contexts = new WeakMap<GPUDevice, Promise<Ctx>>();

function getCtx(device: GPUDevice): Promise<Ctx> {
  let ctx = contexts.get(device);
  if (!ctx) {
    ctx = (async () => {
      const module = await compileShader(device, SHADER, "positions:extent");
      const pipeline = device.createComputePipeline({
        label: "positions:extent",
        layout: "auto",
        compute: { module, entryPoint: "extent" },
      });
      const uni = device.createBuffer({
        label: "positions:extent:uniforms",
        size: 48,
        usage: GPUBufferUsage.UNIFORM | GPUBufferUsage.COPY_DST,
      });
      return { pipeline, uni };
    })();
    contexts.set(device, ctx);
  }
  return ctx;
}

const RELEASED = "positions: the lease was released before its extent was read";
const FORGOTTEN = "positions: the value these points belonged to was released; its buffer now holds another";

function extentsOf(device: GPUDevice, entry: Entry): Promise<{ e2: Extent | null; e3: Extent | null }> {
  if (entry.forgotten) {
    return Promise.reject(new Error(FORGOTTEN));
  }
  if (!entry.extents) {
    entry.running++;
    entry.extents = computeExtents(device, entry).finally(() => {
      if (--entry.running === 0 && entry.released) free(entry);
    });
  }
  return entry.extents;
}

async function computeExtents(device: GPUDevice, entry: Entry): Promise<{ e2: Extent | null; e3: Extent | null }> {
  const { pipeline, uni } = await getCtx(device);
  const { x, y, z, n } = entry.positions;
  // Forgotten meanwhile: the buffer may hold the next value now, which must not be measured as this.
  if (entry.forgotten) throw new Error(FORGOTTEN);
  // Released meanwhile: an upload of ours is kept until this settles, so it is measured as asked. A
  // caller's own buffer may be gone by now; say so rather than answer null ("no finite points").
  if (entry.released && !entry.owned) throw new Error(RELEASED);
  const who = "positions:extent";
  // No await from here to the submit: the uniform buffer is shared by every entry on the device.
  const bx = bindAxis(device, x, n, who);
  const by = bindAxis(device, y, n, who);
  const bz = z ? bindAxis(device, z, n, who) : bx;
  entry.out ??= device.createBuffer({
    label: `${who}:out`,
    size: SLOTS * 2 * 4,
    usage: GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_DST | GPUBufferUsage.COPY_SRC,
  });
  const groups = Math.max(1, Math.min(MAX_GROUPS, Math.ceil(n / WG)));
  device.queue.writeBuffer(
    uni,
    0,
    new Uint32Array([n, z ? 1 : 0, groups * WG, 0, bx.offset, bx.stride, by.offset, by.stride, bz.offset, bz.stride, 0, 0]),
  );
  device.queue.writeBuffer(
    entry.out,
    0,
    new Uint32Array([...new Array<number>(SLOTS).fill(0xffffffff), ...new Array<number>(SLOTS).fill(0)]),
  );
  const enc = device.createCommandEncoder({ label: who });
  const pass = enc.beginComputePass({ label: who });
  pass.setPipeline(pipeline);
  pass.setBindGroup(
    0,
    device.createBindGroup({
      label: who,
      layout: pipeline.getBindGroupLayout(0),
      entries: [
        { binding: 0, resource: { buffer: uni } },
        { binding: 1, resource: bx.binding },
        { binding: 2, resource: by.binding },
        { binding: 3, resource: bz.binding },
        { binding: 4, resource: { buffer: entry.out } },
      ],
    }),
  );
  if (n > 0) pass.dispatchWorkgroups(groups);
  pass.end();
  device.queue.submit([enc.finish()]);
  const keys = new Uint32Array(await readBackBytes(device, who, entry.out, 0, SLOTS * 2 * 4));
  const at = (slots: number[]): Extent | null => {
    if (keys[slots[0]!]! > keys[SLOTS + slots[0]!]!) return null;
    return { min: slots.map((s) => fromKey(keys[s]!)), max: slots.map((s) => fromKey(keys[SLOTS + s]!)) };
  };
  return { e2: at([0, 1]), e3: z ? at([2, 3, 4]) : null };
}

const scratch = new DataView(new ArrayBuffer(4));
/** The float an order-preserving key came from (the inverse of the shader's `orderKey`). */
function fromKey(k: number): number {
  scratch.setUint32(0, k & 0x80000000 ? k ^ 0x80000000 : ~k >>> 0);
  return scratch.getFloat32(0);
}
