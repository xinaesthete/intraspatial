// A weights-only update (a filter step, as MDV drives the layer) against the full repack it replaces:
// the layer, on Dawn, splats into its field after changing only `weights`; the reference splats the
// same plan from `packPoints`' stride-3 [x, y, w] — the path every update used to take. The fields
// must be identical, and the positions must not have been uploaded again.
import { OrthographicViewport } from "@deck.gl/core";
import { describe, expect, it, vi } from "vite-plus/test";
import { getDevice, readBackBytes } from "../../../src/gpu/device";
import { splatDensityResident } from "../../../src/gpu/spatial/splatDensity";
import { packPoints } from "./packPoints";

vi.mock("intraspatial/gpu/spatial/splatDensity", () => import("../../../src/gpu/spatial/splatDensity"));
vi.mock("intraspatial/gpu/spatial/fieldMax", () => import("../../../src/gpu/spatial/fieldMax"));
vi.mock("intraspatial/gpu/spatial/positions", () => import("../../../src/gpu/spatial/positions"));
// Only the draw needs luma's Model, and nothing is drawn here.
vi.mock("@luma.gl/engine", () => ({
  Model: class {
    shaderInputs = { setProps() {} };
    setBindings() {}
    draw() {}
    destroy() {}
  },
}));

const { DensityLayer } = await import("./DensityLayer");
type Layer = InstanceType<typeof DensityLayer>;

/** Points over the unit square, with the inputs the layer must sanitise mixed in. */
function cloud(n: number) {
  let s = 11;
  const rnd = () => {
    s = (s * 1103515245 + 12345) & 0x7fffffff;
    return s / 0x7fffffff;
  };
  const x = new Float32Array(n);
  const y = new Float32Array(n);
  for (let i = 0; i < n; i++) {
    x[i] = rnd();
    y[i] = rnd();
  }
  x[7] = Number.NaN;
  y[19] = Number.POSITIVE_INFINITY;
  /** A filter: 1 on a quarter of the rows, 0 elsewhere, plus a fractional weight and bad values. */
  const filter = (k: number) => {
    const w = new Float32Array(n);
    for (let i = 0; i < n; i++) w[i] = (i + k) % 4 === 0 ? 1 : 0;
    w[3 + k] = 0.5;
    w[40 + k] = Number.NaN;
    w[41 + k] = Number.POSITIVE_INFINITY;
    return w;
  };
  return { x, y, filter };
}

async function mount(device: GPUDevice, props: ConstructorParameters<typeof DensityLayer>[0]) {
  const writes: string[] = [];
  const queue = device.queue;
  // Record what each update uploads, without changing it.
  const spyQueue = new Proxy(queue, {
    get(target, key) {
      if (key === "writeBuffer") {
        return (b: GPUBuffer, ...rest: unknown[]) => {
          writes.push(b.label);
          return (target.writeBuffer as (...a: unknown[]) => void)(b, ...rest);
        };
      }
      const v = Reflect.get(target, key);
      return typeof v === "function" ? v.bind(target) : v;
    },
  });
  const handle = new Proxy(device, {
    get(target, key) {
      if (key === "queue") return spyQueue;
      const v = Reflect.get(target, key);
      return typeof v === "function" ? v.bind(target) : v;
    },
  });
  const context = {
    device: { type: "webgpu", handle, createBuffer: (p: { id?: string }) => ({ id: p.id, destroy() {} }) },
    viewport: new OrthographicViewport({ width: 256, height: 256, target: [0.5, 0.5, 0], zoom: 8 }),
    shaderAssembler: {},
    defaultShaderModules: [],
    resourceManager: { unsubscribe() {} },
    onError: (e: Error) => {
      throw e;
    },
  };
  const layer = new DensityLayer(props);
  Object.assign(layer, { context, internalState: { needsRedraw: false, uniformTransitions: { clear() {} }, finalize() {} } });
  layer.initializeState();
  layer.updateState({ props: layer.props, oldProps: {}, context, changeFlags: { somethingChanged: true } } as never);
  await settled(layer);
  return { layer, context, writes, handle };
}

/** Update the layer's props as deck would, and wait for the splat it starts. */
async function update(m: Awaited<ReturnType<typeof mount>>, props: object, updateTriggersChanged: object | false = false) {
  const oldProps = m.layer.props;
  const next = new DensityLayer({ ...oldProps, ...props });
  Object.assign(m.layer, { props: next.props });
  m.writes.length = 0;
  m.layer.updateState({
    props: m.layer.props,
    oldProps,
    context: m.context,
    changeFlags: { somethingChanged: true, updateTriggersChanged },
  } as never);
  await settled(m.layer);
}

/** The point uploads: the layer's weights, and the positions registry's upload of the coordinates
 *  (labelled by its key). The kernels' uniform writes are not of interest here. */
const uploads = (writes: string[]) =>
  writes
    .filter((l) => l.endsWith(":weights") || l.startsWith("positions:columns"))
    .map((l) => (l.startsWith("positions:") ? "positions" : l));

async function settled(layer: Layer) {
  for (let i = 0; i < 500 && (layer.state.busy || !layer.state.shown); i++) await new Promise((r) => setTimeout(r, 2));
  expect(layer.state.busy).toBe(false);
  expect(layer.state.shown).not.toBeNull();
}

async function fieldOf(device: GPUDevice, layer: Layer): Promise<Float32Array> {
  const { width, height } = layer.state.shown!;
  return new Float32Array(await readBackBytes(device, "densityLayer:test", layer.state.field!, 0, width * height * 4));
}

/** The old path: every update repacked [x, y, w] through packPoints and splatted it at stride 3. */
async function fullRepack(device: GPUDevice, layer: Layer, x: Float32Array, y: Float32Array, w: Float32Array, accumulate?: "atomic") {
  const plan = layer.state.shown!;
  const { xyw, n, maxWeight } = packPoints(x, y, w);
  const points = device.createBuffer({ size: xyw.byteLength, usage: GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_DST });
  device.queue.writeBuffer(points, 0, xyw);
  const dst = device.createBuffer({ size: plan.width * plan.height * 4, usage: GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_SRC });
  await splatDensityResident(points, n, dst, {
    width: plan.width,
    height: plan.height,
    sigma: layer.state.shownSigma,
    radiusSigma: 4,
    bbox: plan.bbox,
    stride: 3,
    device,
    accumulate,
    maxWeight,
  });
  return new Float32Array(await readBackBytes(device, "densityLayer:reference", dst, 0, plan.width * plan.height * 4));
}

const N = 20_000;

describe("DensityLayer: a weights-only update", () => {
  it("gives the field a full repack gives, uploading only the weights", async () => {
    const device = await getDevice();
    const { x, y, filter } = cloud(N);
    const m = await mount(device, { id: "golden", x, y, weights: filter(0), bandwidth: 0.02 });
    const w1 = filter(1);
    await update(m, { weights: w1 });
    expect(uploads(m.writes)).toEqual(["golden:weights"]);
    const got = await fieldOf(device, m.layer);
    const want = await fullRepack(device, m.layer, x, y, w1);
    expect(got.some((v) => v > 0)).toBe(true);
    expect(got).toEqual(want);
  });

  it("binds a GPUBuffer of weights as it is: no upload, the same field", async () => {
    const device = await getDevice();
    const { x, y, filter } = cloud(N);
    const w1 = filter(2);
    const buffer = device.createBuffer({ label: "host:weights", size: N * 4, usage: GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_DST });
    const m = await mount(device, { id: "gpu", x, y, weights: filter(0), bandwidth: 0.02 });
    device.queue.writeBuffer(buffer, 0, w1);
    await update(m, { weights: buffer, device: m.handle });
    expect(uploads(m.writes)).toEqual([]);
    expect(await fieldOf(device, m.layer)).toEqual(await fullRepack(device, m.layer, x, y, w1));

    // Rewritten in place, and announced through updateTriggers.
    const w2 = filter(3);
    device.queue.writeBuffer(buffer, 0, w2);
    await update(m, {}, { weights: true });
    expect(await fieldOf(device, m.layer)).toEqual(await fullRepack(device, m.layer, x, y, w2));
  });

  it("uploads the positions again when x or y change", async () => {
    const device = await getDevice();
    const { x, y, filter } = cloud(N);
    const w = filter(0);
    const m = await mount(device, { id: "xy", x, y, weights: w, bandwidth: 0.02 });
    const x2 = x.map((v) => v * 0.5 + 0.25);
    await update(m, { x: x2 });
    expect(uploads(m.writes)).toEqual(["positions", "positions", "xy:weights"]); // x, then y
    expect(await fieldOf(device, m.layer)).toEqual(await fullRepack(device, m.layer, x2, y, w));
  });
});

describe("splatDensityResident with a separate weights buffer", () => {
  it("matches stride-3 [x, y, w] exactly on the atomic path too", async () => {
    // The layer takes the atomic path on devices without float32-blendable; forced here.
    const device = await getDevice();
    const { x, y, filter } = cloud(N);
    const w = filter(1);
    const plan = { width: 96, height: 80, bbox: [0, 0, 1, 1] as [number, number, number, number] };
    const xy = new Float32Array(N * 2);
    for (let i = 0; i < N; i++) {
      xy[2 * i] = x[i]!;
      xy[2 * i + 1] = y[i]!;
    }
    const make = (data: Float32Array) => {
      const b = device.createBuffer({ size: data.byteLength, usage: GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_DST });
      device.queue.writeBuffer(b, 0, data);
      return b;
    };
    const dst = () => device.createBuffer({ size: plan.width * plan.height * 4, usage: GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_SRC });
    const { xyw, maxWeight } = packPoints(x, y, w);
    const opts = { ...plan, sigma: 0.03, device, accumulate: "atomic" as const, maxWeight };
    const separate = dst();
    const packed = dst();
    await splatDensityResident(make(xy), N, separate, { ...opts, stride: 2, weights: make(w) });
    await splatDensityResident(make(xyw), N, packed, { ...opts, stride: 3 });
    const read = async (b: GPUBuffer) => new Float32Array(await readBackBytes(device, "atomic:test", b, 0, plan.width * plan.height * 4));
    const a = await read(separate);
    expect(a.some((v) => v > 0)).toBe(true);
    expect(a).toEqual(await read(packed));
  });
});
