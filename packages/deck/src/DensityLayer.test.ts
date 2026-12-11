// Teardown while a splat is in flight. deck finalizes a layer whenever a host replaces it, and the
// splat keeps running after that: it awaits (pipeline compiles, per-device state) before each submit.
// A buffer destroyed in that window fails the submit with "used in submit while destroyed". These
// tests drive the layer against a fake device that records any use of a destroyed buffer, with the
// two kernels stubbed to wait on the test before they touch their buffers.

import { OrthographicViewport } from "@deck.gl/core";
import { afterEach, beforeEach, describe, expect, it, vi } from "vite-plus/test";

type FakeBuffer = { label?: string; size: number; destroyed: boolean; destroy(): void };

const gpu = vi.hoisted(() => {
  const errors: string[] = [];
  /** What a submit or writeBuffer does to a buffer: fail if it was destroyed. */
  const use = (b: FakeBuffer, how: string) => {
    if (b.destroyed) errors.push(`[Buffer "${b.label ?? "unlabeled"}"] used in ${how} while destroyed`);
  };
  /** Kernel calls parked at their internal await, released by the test. */
  const parked: { kernel: string; release: () => void }[] = [];
  const park = (kernel: string) => new Promise<void>((release) => parked.push({ kernel, release }));
  /** σ of each splat started, in order. */
  const sigmas: number[] = [];
  return { errors, use, parked, park, sigmas };
});

vi.mock("@luma.gl/engine", () => ({
  Model: class {
    shaderInputs = { setProps() {} };
    setBindings() {}
    draw() {}
    destroy() {}
  },
}));

vi.mock("intraspatial/gpu/spatial/splatDensity", () => ({
  async splatDensityResident(points: { x: { buffer: FakeBuffer } }, _n: number, dst: FakeBuffer, opts: { sigma: number }) {
    gpu.sigmas.push(opts.sigma);
    await gpu.park("splat"); // the real one awaits its per-device state before encoding
    gpu.use(points.x.buffer, "submit");
    gpu.use(dst, "submit");
  },
}));

// The registry: leases of the same x array share one fake buffer, destroyed when the last is
// released. Its extent resolves when the test says, as the GPU reduction would.
const shared = vi.hoisted(() => new Map<object, { buffer: { destroy(): void }; users: number }>());
vi.mock("intraspatial/gpu/spatial/positions", () => ({
  invalidatePositions() {},
  leasePositions(device: { createBuffer(p: { size: number; label: string }): FakeBuffer }, source: { x: ArrayLike<number> }) {
    if ("bad" in source) throw new Error("leasePositions: bad positions");
    let entry = shared.get(source.x);
    if (!entry) {
      entry = { buffer: device.createBuffer({ size: source.x.length * 8, label: "positions" }), users: 0 };
      shared.set(source.x, entry);
    }
    entry.users++;
    const { buffer } = entry;
    let released = false;
    const release = () => {
      if (released) return;
      released = true;
      if (--entry.users === 0) {
        shared.delete(source.x);
        buffer.destroy();
      }
    };
    return {
      x: { buffer, offset: 0, stride: 1 },
      y: { buffer, offset: source.x.length, stride: 1 },
      n: source.x.length,
      // Lazy, as the registry's is: only a layer without host bounds asks.
      get extent2() {
        return gpu.park("extent").then(() => ({ min: [0, 0], max: [0.9, 0.9] }));
      },
      release,
    };
  },
}));

vi.mock("intraspatial/gpu/spatial/fieldMax", () => ({
  async fieldMaxResident(src: FakeBuffer, _n: number, dst: FakeBuffer) {
    await gpu.park("fieldMax"); // getCtx
    gpu.use(dst, "writeBuffer");
    gpu.use(src, "submit");
    gpu.use(dst, "submit");
  },
}));

const { DensityLayer } = await import("./DensityLayer");

class FakeGPUDevice {
  buffers: FakeBuffer[] = [];
  features = new Set<string>();
  queue = { writeBuffer: (b: FakeBuffer) => gpu.use(b, "writeBuffer") };
  createBuffer({ size, label }: { size: number; label?: string }): FakeBuffer {
    const b: FakeBuffer = {
      label,
      size,
      destroyed: false,
      destroy() {
        b.destroyed = true;
      },
    };
    this.buffers.push(b);
    return b;
  }
}

beforeEach(() => {
  vi.stubGlobal("GPUDevice", FakeGPUDevice);
  vi.stubGlobal("GPUBufferUsage", { STORAGE: 0x80, COPY_DST: 0x8, COPY_SRC: 0x4, UNIFORM: 0x40 });
  gpu.errors.length = 0;
  gpu.parked.length = 0;
  gpu.sigmas.length = 0;
  shared.clear();
});

afterEach(() => {
  vi.unstubAllGlobals();
});

/** A layer as deck's LayerManager would have it after its first update: a splat in flight. The
 *  host gives the bounds, so the splat need not wait for the registry's extent. */
function mountLayer(props: object = { bounds: [0, 0, 0.9, 0.9] }) {
  const handle = new FakeGPUDevice();
  const layerErrors: Error[] = [];
  const context = {
    device: {
      type: "webgpu",
      handle,
      createBuffer: (props: { id?: string }) => ({ id: props.id, destroy() {} }),
    },
    viewport: new OrthographicViewport({ width: 200, height: 200, target: [0.5, 0.5, 0], zoom: 8 }),
    shaderAssembler: {},
    defaultShaderModules: [],
    resourceManager: { unsubscribe() {} },
    onError: (e: Error) => layerErrors.push(e),
  };
  const n = 100;
  const layer = new DensityLayer({
    id: "density-7",
    x: Float32Array.from({ length: n }, (_, i) => (i % 10) / 10),
    y: Float32Array.from({ length: n }, (_, i) => Math.floor(i / 10) / 10),
    bandwidth: 0.05,
    ...props,
  });
  const internalState = { needsRedraw: false, uniformTransitions: { clear() {} }, finalize() {} };
  Object.assign(layer, { context, internalState });
  layer.initializeState();
  layer.updateState({
    props: layer.props,
    oldProps: {},
    context,
    changeFlags: { somethingChanged: true },
  } as never);
  return { layer, context, handle, layerErrors };
}

/** Let every settled promise run its continuations. */
const flush = () => new Promise<void>((r) => setTimeout(r, 0));

async function release(kernel: string) {
  const i = gpu.parked.findIndex((p) => p.kernel === kernel);
  expect(i, `${kernel} is parked`).toBeGreaterThanOrEqual(0);
  gpu.parked.splice(i, 1)[0]!.release();
  await flush();
}

describe("DensityLayer teardown", () => {
  it("finalized before the splat submits: no destroyed buffer is used, and all are freed after", async () => {
    const { layer, context, handle, layerErrors } = mountLayer();
    expect(layer.state.busy).toBe(true);
    layer.finalizeState(context as never);
    await release("splat");
    await flush();
    expect(gpu.errors).toEqual([]);
    expect(layerErrors).toEqual([]);
    // A finalized layer submits no further work…
    expect(gpu.parked).toEqual([]);
    // …and once its splat has settled, nothing it created is left alive.
    expect(handle.buffers.filter((b) => !b.destroyed).map((b) => b.label)).toEqual([]);
  });

  it("finalized between the splat and the max: no destroyed buffer is used, and all are freed after", async () => {
    const { layer, context, handle } = mountLayer();
    await release("splat");
    expect(layer.state.busy).toBe(true);
    layer.finalizeState(context as never);
    await release("fieldMax");
    expect(gpu.errors).toEqual([]);
    expect(layer.state.shown).toBeNull();
    expect(handle.buffers.filter((b) => !b.destroyed).map((b) => b.label)).toEqual([]);
  });

  it("finalized while idle frees everything at once", async () => {
    const { layer, context, handle } = mountLayer();
    await release("splat");
    await release("fieldMax");
    expect(layer.state.busy).toBe(false);
    expect(layer.state.shown).not.toBeNull();
    layer.finalizeState(context as never);
    expect(handle.buffers.filter((b) => !b.destroyed).map((b) => b.label)).toEqual([]);
    expect(gpu.errors).toEqual([]);
  });

  it("labels every buffer with the layer id, so a device error names its layer", async () => {
    const { handle } = mountLayer();
    expect(handle.buffers.map((b) => b.label ?? "").sort()).toEqual(
      ["density-7:field", "density-7:max", "density-7:ramp", "positions"].sort(),
    );
  });
});

/** deck's prop update: a new layer instance that takes over the state. */
function replace(m: ReturnType<typeof mountLayer>, props: object) {
  const oldProps = m.layer.props;
  const next = new DensityLayer({ ...oldProps, ...props });
  Object.assign(next, {
    context: m.context,
    internalState: (m.layer as unknown as { internalState: unknown }).internalState,
    state: m.layer.state,
  });
  next.updateState({ props: next.props, oldProps, context: m.context, changeFlags: { somethingChanged: true } } as never);
  m.layer = next;
}

describe("DensityLayer positions", () => {
  it("without host bounds, splats once the registry's extent arrives", async () => {
    const { layer } = mountLayer({});
    expect(layer.state.busy).toBe(false); // nothing to plan without bounds
    await release("extent");
    expect(layer.state.dataBounds).toEqual([0, 0, 0.9, 0.9]);
    expect(layer.state.busy).toBe(true);
    await release("splat");
    await release("fieldMax");
    expect(layer.state.shown).not.toBeNull();
  });

  it("a new object describing the same points changes nothing", async () => {
    const m = mountLayer({});
    await release("extent");
    await release("splat");
    await release("fieldMax");
    const version = m.layer.state.version;
    const oldProps = m.layer.props;
    const next = new DensityLayer({ ...oldProps, positions: { x: oldProps.x, y: oldProps.y } });
    Object.assign(m.layer, { props: next.props });
    m.layer.updateState({ props: m.layer.props, oldProps, context: m.context, changeFlags: { somethingChanged: true } } as never);
    await flush();
    expect(m.layer.state.version).toBe(version);
    expect(gpu.parked).toEqual([]); // no extent asked for, no splat started
  });

  it("a new object for the same points before the extent arrives still gets the extent", async () => {
    const m = mountLayer({});
    replace(m, { positions: { x: m.layer.props.x, y: m.layer.props.y } });
    await release("extent");
    expect(m.layer.state.dataBounds).toEqual([0, 0, 0.9, 0.9]);
    expect(m.layer.state.busy).toBe(true);
  });

  it("an extent that arrives after a prop change splats with the new props", async () => {
    const m = mountLayer({});
    replace(m, { bandwidth: 0.2 }); // a new instance; the extent's callback began on the old one
    await release("extent");
    expect(gpu.sigmas).toHaveLength(1);
    expect(gpu.sigmas[0]).toBeGreaterThan(0.05);
  });

  it("releases a replaced lease only once the splat holding it has settled", async () => {
    const m = mountLayer();
    const first = m.layer.state.lease!.x.buffer as unknown as FakeBuffer;
    const oldProps = m.layer.props;
    const next = new DensityLayer({ ...oldProps, x: Float32Array.from(oldProps.x), y: Float32Array.from(oldProps.y) });
    Object.assign(m.layer, { props: next.props });
    m.layer.updateState({ props: m.layer.props, oldProps, context: m.context, changeFlags: { somethingChanged: true } } as never);
    expect(first.destroyed).toBe(false); // the splat in flight still reads it
    await release("splat");
    await release("fieldMax");
    expect(first.destroyed).toBe(true);
    expect(gpu.errors).toEqual([]);
  });
});

describe("DensityLayer rejected weights", () => {
  class FakeGPUBuffer {
    constructor(public size: number) {}
  }

  /** Update `layer` as deck would, with `props` merged into its current ones. */
  function update(m: ReturnType<typeof mountLayer>, props: object) {
    const oldProps = m.layer.props;
    const next = new DensityLayer({ ...oldProps, ...props });
    Object.assign(m.layer, { props: next.props });
    m.layer.updateState({ props: m.layer.props, oldProps, context: m.context, changeFlags: { somethingChanged: true } } as never);
  }

  /** A view change: deck calls updateState with the same props. */
  function viewChange(m: ReturnType<typeof mountLayer>) {
    const props = m.layer.props;
    m.layer.updateState({ props, oldProps: props, context: m.context, changeFlags: { somethingChanged: true } } as never);
  }

  it("shows nothing — not every point at weight 1 — until valid weights arrive, even from a splat in flight", async () => {
    vi.stubGlobal("GPUBuffer", FakeGPUBuffer);
    const m = mountLayer(); // a splat in flight
    update(m, { weights: new FakeGPUBuffer(8) }); // 100 points need 400 bytes
    expect(m.layerErrors.map((e) => e.message).join()).toMatch(/400/);
    await release("splat");
    await release("fieldMax");
    expect(m.layer.state.shown).toBeNull(); // the in-flight splat did not publish
    viewChange(m);
    await flush();
    expect(gpu.parked).toEqual([]); // and a view change starts no splat
    expect(m.layer.state.shown).toBeNull();

    update(m, { weights: new FakeGPUBuffer(400) });
    await release("splat");
    await release("fieldMax");
    expect(m.layer.state.shown).not.toBeNull();
  });

  it("a colour change in the same update as rejected positions is not lost", () => {
    const m = mountLayer();
    const write = vi.spyOn(m.handle.queue, "writeBuffer");
    update(m, {
      positions: { bad: true, x: m.layer.props.x, y: m.layer.props.y },
      colorRange: [
        [0, 0, 0],
        [9, 9, 9],
      ],
    });
    expect(write.mock.calls.some(([b]) => b.label === m.layer.state.ramp?.label)).toBe(true);
  });

  it("weights given while positions were rejected apply when the same points come back", () => {
    const m = mountLayer({ bounds: [0, 0, 0.9, 0.9], weights: new Float32Array(100).fill(1) });
    const { x, y } = m.layer.props;
    const w1 = new Float32Array(100).fill(1);
    w1[7] = 5;
    update(m, { positions: { bad: true, x, y }, weights: w1 });
    update(m, { positions: { x, y } }); // the same points as before the rejection; weights unchanged since
    expect(m.layer.state.maxWeight).toBe(5);
  });

  it("shows nothing after positions are rejected, even from a splat in flight, until valid ones arrive", async () => {
    const m = mountLayer(); // a splat in flight
    const good = m.layer.props.x;
    update(m, { positions: { bad: true, x: good, y: good } });
    expect(m.layerErrors.map((e) => e.message).join()).toMatch(/bad positions/);
    expect(m.layer.state.shown).toBeNull();
    await release("splat");
    await release("fieldMax");
    expect(m.layer.state.shown).toBeNull(); // the in-flight splat did not publish
    viewChange(m);
    await flush();
    expect(gpu.parked).toEqual([]);
    update(m, { positions: { x: good, y: m.layer.props.y } });
    await release("splat");
    await release("fieldMax");
    expect(m.layer.state.shown).not.toBeNull();
  });
});
