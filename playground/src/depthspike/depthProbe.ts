// SPIKE (throwaway): can a pass after deck read the depth deck's layers wrote? Raw WebGPU on the
// page's one device. Two full-screen pipelines:
// - `probe`: loads the depth texture, counts covered pixels and their depth range into a storage
//   buffer, and tints the left half of the picture by depth (warm near, cool far), so the tint
//   lining up with the spheres shows the depth is the layers' own.
// - `blit`: copies a colour texture to the canvas, for the routes where deck drew elsewhere.

const VS = /* wgsl */ `
@vertex fn vs(@builtin(vertex_index) i: u32) -> @builtin(position) vec4f {
  let p = vec2f(f32((i << 1u) & 2u), f32(i & 2u));
  return vec4f(p * 2.0 - 1.0, 0.0, 1.0);
}`;

const PROBE_WGSL = /* wgsl */ `
${VS}
struct Probe { near: f32, far: f32, split: f32, pad: f32 }
@group(0) @binding(0) var depthTex: texture_depth_2d;
@group(0) @binding(1) var<storage, read_write> stats: array<atomic<u32>, 3>;
@group(0) @binding(2) var<uniform> probe: Probe;

@fragment fn fs(@builtin(position) pos: vec4f) -> @location(0) vec4f {
  let d = textureLoad(depthTex, vec2i(pos.xy), 0);
  var out = vec4f(0.0);
  if (d < 1.0) {
    atomicAdd(&stats[0], 1u);
    // Non-negative floats order the same as their bits.
    atomicMin(&stats[1], bitcast<u32>(d));
    atomicMax(&stats[2], bitcast<u32>(d));
    if (pos.x < probe.split) {
      let t = clamp((d - probe.near) / max(probe.far - probe.near, 1e-7), 0.0, 1.0);
      out = vec4f(mix(vec3f(1.0, 0.8, 0.1), vec3f(0.1, 0.3, 1.0), t) * 0.85, 0.85);
    }
  }
  return out;
}`;

const BLIT_WGSL = /* wgsl */ `
${VS}
@group(0) @binding(0) var src: texture_2d<f32>;
@fragment fn fs(@builtin(position) pos: vec4f) -> @location(0) vec4f {
  return textureLoad(src, vec2i(pos.xy), 0);
}`;

const BLEND: GPUBlendState = {
  color: { srcFactor: "one", dstFactor: "one-minus-src-alpha", operation: "add" },
  alpha: { srcFactor: "one", dstFactor: "one-minus-src-alpha", operation: "add" },
};

export interface ProbeResult {
  /** Pixels with depth < 1 (something drawn there). */
  readonly covered: number;
  readonly near: number;
  readonly far: number;
}

export interface DepthProbe {
  /** Copies `src` onto `target` (replacing it). */
  readonly blit: (src: GPUTexture, target: GPUTexture) => void;
  /** Reads `depth`, tints `target`'s left half by it, and starts a readback of the coverage. */
  readonly run: (depth: GPUTexture, target: GPUTexture) => void;
  /** The latest coverage read back, or null before the first. */
  readonly result: () => ProbeResult | null;
  readonly destroy: () => void;
}

export function createDepthProbe(device: GPUDevice, format: GPUTextureFormat): DepthProbe {
  const probeModule = device.createShaderModule({ label: "spike:probe", code: PROBE_WGSL });
  const probe = device.createRenderPipeline({
    label: "spike:probe",
    layout: "auto",
    vertex: { module: probeModule, entryPoint: "vs" },
    fragment: { module: probeModule, entryPoint: "fs", targets: [{ format, blend: BLEND }] },
  });
  const blitModule = device.createShaderModule({ label: "spike:blit", code: BLIT_WGSL });
  const blitPipeline = device.createRenderPipeline({
    label: "spike:blit",
    layout: "auto",
    vertex: { module: blitModule, entryPoint: "vs" },
    fragment: { module: blitModule, entryPoint: "fs", targets: [{ format }] },
  });
  const stats = device.createBuffer({ size: 16, usage: GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_SRC | GPUBufferUsage.COPY_DST });
  const readback = device.createBuffer({ size: 16, usage: GPUBufferUsage.MAP_READ | GPUBufferUsage.COPY_DST });
  const uniforms = device.createBuffer({ size: 16, usage: GPUBufferUsage.UNIFORM | GPUBufferUsage.COPY_DST });
  let reading = false;
  let range = { near: 0, far: 1 };
  let result: ProbeResult | null = null;

  const blit = (src: GPUTexture, target: GPUTexture): void => {
    const encoder = device.createCommandEncoder({ label: "spike:blit" });
    const pass = encoder.beginRenderPass({
      colorAttachments: [{ view: target.createView(), loadOp: "clear", clearValue: [0, 0, 0, 0], storeOp: "store" }],
    });
    pass.setPipeline(blitPipeline);
    pass.setBindGroup(
      0,
      device.createBindGroup({ layout: blitPipeline.getBindGroupLayout(0), entries: [{ binding: 0, resource: src.createView() }] }),
    );
    pass.draw(3);
    pass.end();
    device.queue.submit([encoder.finish()]);
  };

  const read = (): void => {
    reading = true;
    void readback.mapAsync(GPUMapMode.READ).then(
      () => {
        const words = new Uint32Array(readback.getMappedRange().slice(0));
        readback.unmap();
        reading = false;
        const f = new Float32Array(words.buffer);
        const covered = words[0] ?? 0;
        result = { covered, near: covered ? (f[1] ?? 0) : 0, far: covered ? (f[2] ?? 0) : 0 };
        if (covered) range = { near: result.near, far: result.far };
      },
      () => {
        // Destroyed while a read was pending (the route changed).
      },
    );
  };

  const run = (depth: GPUTexture, target: GPUTexture): void => {
    device.queue.writeBuffer(stats, 0, new Uint32Array([0, 0x7f7fffff, 0, 0]));
    device.queue.writeBuffer(uniforms, 0, new Float32Array([range.near, range.far, target.width / 2, 0]));
    const encoder = device.createCommandEncoder({ label: "spike:probe" });
    const pass = encoder.beginRenderPass({ colorAttachments: [{ view: target.createView(), loadOp: "load", storeOp: "store" }] });
    pass.setPipeline(probe);
    pass.setBindGroup(
      0,
      device.createBindGroup({
        layout: probe.getBindGroupLayout(0),
        entries: [
          { binding: 0, resource: depth.createView({ aspect: "depth-only" }) },
          { binding: 1, resource: { buffer: stats } },
          { binding: 2, resource: { buffer: uniforms } },
        ],
      }),
    );
    pass.draw(3);
    pass.end();
    const startRead = !reading;
    if (startRead) encoder.copyBufferToBuffer(stats, 0, readback, 0, 16);
    device.queue.submit([encoder.finish()]);
    if (startRead) read();
  };

  const destroy = (): void => {
    stats.destroy();
    readback.destroy();
    uniforms.destroy();
  };

  return { blit, run, result: () => result, destroy };
}
