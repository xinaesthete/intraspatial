// TcmLayer's lifecycle against a fake device: what it hands the renderer, when it renders, and that
// teardown and data replacement never leave a destroyed buffer for a submit to use. The renderer is
// stubbed: it "submits" synchronously, as the real one does, recording any use of a destroyed buffer.
// (The render itself is pinned on a real device in intraspatial's `tcmRenderer.gpu.test.ts`.)

import { OrthographicViewport } from "@deck.gl/core";
import { afterEach, beforeEach, describe, expect, it, vi } from "vite-plus/test";

type FakeBuffer = { label?: string; size: number; destroyed: boolean; destroy(): void };

const gpu = vi.hoisted(() => {
  const errors: string[] = [];
  const use = (b: FakeBuffer, how: string) => {
    if (b.destroyed) errors.push(`[Buffer "${b.label ?? "unlabeled"}"] used in ${how} while destroyed`);
  };
  type Call = { input: { a: Record<string, unknown>; b: Record<string, unknown>; rhoB: number }; o: Record<string, unknown> };
  const renders: Call[] = [];
  const renderers: { label: string; destroyed: boolean }[] = [];
  return { errors, use, renders, renderers };
});

vi.mock("@luma.gl/engine", () => ({
  Model: class {
    shaderInputs = { setProps() {} };
    setBindings() {}
    draw() {}
    destroy() {}
  },
}));

vi.mock("intraspatial/gpu/spatial/tcmRender", () => ({
  tcmRowFloats: (w: number) => Math.ceil((w * 4) / 256) * 64,
  TcmRenderer: class {
    destroyed = false;
    constructor(
      device: { features: Set<string> },
      readonly label: string,
    ) {
      if (!device.features.has("float32-blendable")) throw new Error(`${label}: this device lacks 'float32-blendable'`);
      gpu.renderers.push(this);
    }
    renderResident(input: never, o: never) {
      type Pts = { points: { x: { buffer: FakeBuffer } }; weights: FakeBuffer };
      const { a, b } = input as { a: Pts; b: Pts };
      const { out } = o as { out: { buffer: FakeBuffer; max: FakeBuffer } };
      if (this.destroyed) throw new Error("used after destroy()");
      for (const buf of [a.points.x.buffer, a.weights, b.points.x.buffer, b.weights, out.buffer, out.max]) gpu.use(buf, "submit");
      gpu.renders.push({ input, o });
      return {};
    }
    destroy() {
      this.destroyed = true;
    }
  },
}));

// The registry: leases of the same x array share one fake buffer, destroyed when the last is
// released. An extent is asked for only for points not given as host columns.
const shared = vi.hoisted(() => new Map<object, { buffer: { destroy(): void }; users: number }>());
const extents = vi.hoisted(() => ({ asked: 0 }));
vi.mock("intraspatial/gpu/spatial/positions", () => ({
  invalidatePositions() {},
  leasePositions(
    device: { createBuffer(p: { size: number; label: string }): FakeBuffer },
    source: { x: ArrayLike<number> | { buffer: FakeBuffer }; y: unknown; n?: number },
  ) {
    if ("bad" in source) throw new Error("leasePositions: bad positions");
    // Axes on the GPU are keyed by their buffer and used as they are; host arrays get an upload.
    const gpuAxes = "stride" in source.x ? (source.x as { buffer: FakeBuffer }) : undefined;
    const n = source.n ?? (source.x as ArrayLike<number>).length;
    const k = gpuAxes ? gpuAxes.buffer : source.x;
    let entry = shared.get(k);
    if (!entry) {
      entry = { buffer: gpuAxes ? { destroy() {} } : device.createBuffer({ size: n * 8, label: "positions" }), users: 0 };
      shared.set(k, entry);
    }
    entry.users++;
    const { buffer } = entry;
    let released = false;
    return {
      x: gpuAxes ? { ...source.x } : { buffer, offset: 0, stride: 1 },
      y: gpuAxes ? { ...(source.y as object) } : { buffer, offset: n, stride: 1 },
      n,
      get extent2() {
        extents.asked++;
        return Promise.resolve({ min: [0, 0], max: [0.9, 0.9] });
      },
      release() {
        if (released) return;
        released = true;
        if (--entry.users === 0) {
          shared.delete(k);
          buffer.destroy();
        }
      },
    };
  },
}));

// Mocked like every intraspatial import in this package's CPU tests: the CPU suite resolves
// `intraspatial` to its build output, which a test run does not have.
vi.mock("intraspatial/spatial/kernels", () => ({ TOPHAT: { kind: "poly", order: 0 } }));

const { TcmLayer } = await import("./TcmLayer");

class FakeGPUDevice {
  buffers: FakeBuffer[] = [];
  features = new Set<string>(["float32-blendable"]);
  limits = { maxTextureDimension2D: 8192 };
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
  gpu.renders.length = 0;
  gpu.renderers.length = 0;
  shared.clear();
  extents.asked = 0;
});

afterEach(() => {
  vi.unstubAllGlobals();
});

const N = 100;
/** A 10×10 lattice on [0, 0.9]²: even indices are type A, multiples of 3 type B. */
const X = Float32Array.from({ length: N }, (_, i) => (i % 10) / 10);
const Y = Float32Array.from({ length: N }, (_, i) => Math.floor(i / 10) / 10);
const WA = Float32Array.from({ length: N }, (_, i) => (i % 2 === 0 ? 1 : 0));
const WB = Float32Array.from({ length: N }, (_, i) => (i % 3 === 0 ? 1 : 0));

type Props = ConstructorParameters<typeof TcmLayer>[0];

function mountLayer(props: Partial<Props> = {}, handle = new FakeGPUDevice(), type = "webgpu") {
  const layerErrors: Error[] = [];
  const context = {
    device: { type, handle, createBuffer: (p: { id?: string }) => ({ id: p.id, destroy() {} }) },
    viewport: new OrthographicViewport({ width: 200, height: 200, target: [0.5, 0.5, 0], zoom: 8 }),
    shaderAssembler: {},
    defaultShaderModules: [],
    resourceManager: { unsubscribe() {} },
    onError: (e: Error) => layerErrors.push(e),
  };
  const layer = new TcmLayer({ id: "tcm-3", x: X, y: Y, weightsA: WA, weightsB: WB, radius: 0.15, sigma: 0.05, ...props });
  const internalState = { needsRedraw: false, uniformTransitions: { clear() {} }, finalize() {} };
  Object.assign(layer, { context, internalState });
  layer.initializeState();
  const update = (next: InstanceType<typeof TcmLayer>, oldProps: object) =>
    next.updateState({ props: next.props, oldProps, context, changeFlags: { somethingChanged: true } } as never);
  update(layer, {});
  /** deck's prop update: a new layer instance with the same state. */
  const setProps = (more: Partial<Props>) => {
    const next = new TcmLayer({ ...layer.props, ...more } as Props);
    Object.assign(next, { context, internalState, state: layer.state });
    update(next, layer.props);
    return next;
  };
  return { layer, context, handle, layerErrors, setProps };
}

/** Successive prop updates, each from the last (`setProps` starts every update from the mount). */
function updates(m: ReturnType<typeof mountLayer>) {
  let cur = m.layer;
  return (more: Partial<Props>) => {
    const next = new TcmLayer({ ...cur.props, ...more } as Props);
    Object.assign(next, { context: m.context, internalState: Reflect.get(cur, "internalState"), state: cur.state });
    next.updateState({ props: next.props, oldProps: cur.props, context: m.context, changeFlags: { somethingChanged: true } } as never);
    cur = next;
  };
}

const alive = (handle: FakeGPUDevice) => handle.buffers.filter((b) => !b.destroyed).map((b) => b.label);

describe("TcmLayer", () => {
  it("renders synchronously on mount, A and B sharing one point buffer", () => {
    const { layer, layerErrors } = mountLayer();
    expect(layerErrors).toEqual([]);
    expect(gpu.renders).toHaveLength(1);
    expect(layer.state.shown).not.toBeNull();
    const { input, o } = gpu.renders[0]!;
    expect(input.a.points).toBe(input.b.points);
    expect(input.a.weights).not.toBe(input.b.weights);
    expect(input.a.count).toBe(N);
    // ρ_B = 34 B cells over the bounds of every point, [0, 0.9]² (0.9 as an f32).
    expect(input.rhoB).toBeCloseTo(34 / 0.81, 4);
    expect(o).toMatchObject({ radius: 0.15, sigma: 0.05, alpha: 5, radiusSigma: 4 });
  });

  it("takes ρ_B over `region` when given", () => {
    mountLayer({ region: [0, 0, 2, 2] });
    expect(gpu.renders[0]!.input.rhoB).toBeCloseTo(34 / 4, 6);
  });

  it("does not render again while the field still serves, and does when a parameter of Γ changes", () => {
    const { setProps } = mountLayer();
    setProps({ fillOpacity: 0.5 });
    expect(gpu.renders).toHaveLength(1);
    setProps({ sigma: 0.08 });
    expect(gpu.renders).toHaveLength(2);
  });

  it("draws nothing, and renders nothing, when no point is of type A", () => {
    const { layer } = mountLayer({ weightsA: new Float32Array(N) });
    expect(gpu.renders).toHaveLength(0);
    expect(layer.state.shown).toBeNull();
  });

  it("finalize frees every buffer and the renderer at once, with no use after destroy", () => {
    const { layer, context, handle } = mountLayer();
    layer.finalizeState(context as never);
    expect(alive(handle)).toEqual([]);
    expect(gpu.renderers.every((r) => r.destroyed)).toBe(true);
    expect(gpu.errors).toEqual([]);
  });

  it("replacing the data with more points frees the old buffers and never submits them again", () => {
    const { handle, setProps } = mountLayer();
    const big = 1000;
    const next = setProps({
      x: Float32Array.from({ length: big }, (_, i) => (i % 40) / 40),
      y: Float32Array.from({ length: big }, (_, i) => Math.floor(i / 40) / 40),
      weightsA: new Float32Array(big).fill(1),
      weightsB: new Float32Array(big).fill(1),
    });
    expect(gpu.renders).toHaveLength(2);
    expect(gpu.errors).toEqual([]);
    expect(next.state.pointCount).toBe(big);
    // The first points/weights buffers were too small: they are gone, the new ones live.
    expect(handle.buffers.filter((b) => b.destroyed).map((b) => b.label)).toEqual(["positions", "tcm-3:weightsA", "tcm-3:weightsB"]);
  });

  it("labels every buffer with the layer id, so a device error names its layer", () => {
    const { handle } = mountLayer();
    expect(handle.buffers.map((b) => b.label ?? "").sort()).toEqual(
      ["tcm-3:field", "tcm-3:max", "tcm-3:ramp", "tcm-3:weightsA", "tcm-3:weightsB", "positions"].sort(),
    );
    expect(gpu.renderers.map((r) => r.label)).toEqual(["tcm-3:tcm"]);
  });

  it("reports a device without float32-blendable once and stays inert", () => {
    const handle = new FakeGPUDevice();
    handle.features.clear();
    const { layer, layerErrors } = mountLayer({}, handle);
    expect(layerErrors.map((e) => e.message)).toEqual([expect.stringMatching(/float32-blendable/)]);
    expect(layer.state.ready).toBe(false);
    expect(gpu.renders).toHaveLength(0);
  });

  it("reports a WebGL deck and stays inert", () => {
    const { layer, layerErrors } = mountLayer({}, new FakeGPUDevice(), "webgl");
    expect(layerErrors.map((e) => e.message)).toEqual([expect.stringMatching(/needs deck on WebGPU/)]);
    expect(layer.state.ready).toBe(false);
  });
});

describe("TcmLayer positions", () => {
  const flush = () => new Promise<void>((r) => setTimeout(r, 0));

  it("the same axes given first from the host, then as GPU axes, re-sum ρ_B's total for the new form", () => {
    const x = [0, 1, Number.NaN];
    const y = [0, 1, 5];
    const m = mountLayer({ positions: { x, y }, weightsA: null, weightsB: null });
    expect(m.layer.state.totalB).toBe(2); // the host leaves out the unplaced point
    const { x: vx, y: vy } = m.layer.state.lease!;
    m.setProps({ positions: { x: { ...vx }, y: { ...vy }, n: 3 } as never }); // the same upload, as GPU axes
    expect(m.layer.state.totalB).toBe(3); // the GPU form cannot read them, so counts every point
  });

  it("weights given while positions were rejected apply when the same points come back", () => {
    const m = mountLayer({ positions: { x: X, y: Y } });
    const set = updates(m);
    set({ positions: { bad: true, x: X, y: Y } as never, weightsB: WA });
    expect(m.layerErrors.map((e) => e.message).join()).toMatch(/bad positions/);
    expect(m.layer.state.shown).toBeNull();
    set({ positions: { x: X, y: Y } }); // the same points as before the rejection; weights unchanged since
    expect(m.layer.state.totalB).toBe(50); // WA's total, not WB's (34)
    expect(m.layer.state.shown).not.toBeNull();
  });

  it("host columns as `positions` read on the host: no extent asked, and a new object for them changes nothing", () => {
    const { setProps } = mountLayer({ positions: { x: X, y: Y } });
    expect(gpu.renders).toHaveLength(1);
    setProps({ positions: { x: X, y: Y } });
    expect(gpu.renders).toHaveLength(1);
    expect(extents.asked).toBe(0);
  });

  it("points only on the GPU: renders once the registry's extent arrives, with ρ_B over it", async () => {
    const handle = new FakeGPUDevice();
    const buffer = handle.createBuffer({ size: N * 8, label: "host:xy" });
    const m = mountLayer(
      { positions: { x: { buffer, offset: 0, stride: 2 }, y: { buffer, offset: 1, stride: 2 }, n: N } as never },
      handle,
    );
    expect(gpu.renders).toHaveLength(0); // no bounds yet
    await flush();
    expect(extents.asked).toBe(1);
    expect(gpu.renders).toHaveLength(1);
    // Every B weight counts, over the extent [0, 0.9]².
    expect(gpu.renders[0]!.input.rhoB).toBeCloseTo(34 / 0.81, 4);
    expect(m.layer.state.boundsA).toEqual([0, 0, 0.9, 0.9]);
  });

  it("a new object for the same GPU axes before the extent arrives still renders, and with the latest props", async () => {
    const handle = new FakeGPUDevice();
    const buffer = handle.createBuffer({ size: N * 8, label: "host:xy" });
    const axes = () => ({ x: { buffer, offset: 0, stride: 2 }, y: { buffer, offset: 1, stride: 2 }, n: N }) as never;
    const m = mountLayer({ positions: axes() }, handle);
    m.setProps({ positions: axes(), radius: 0.3 });
    await flush();
    expect(gpu.renders).toHaveLength(1);
    expect(gpu.renders[0]!.o).toMatchObject({ radius: 0.3 });
  });
});
