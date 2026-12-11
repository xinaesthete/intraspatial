// Translucent volumes over what deck drew: the volume compositor (ADR-0025),
// phase 1. A pass of our own, run after deck's frame on the same device. It reads the depth deck's
// opaque layers wrote, and marches every field through each pixel up to that depth. Shells of
// several fields and several levels are laid front to back over deck's picture. Not a deck layer:
// a layer cannot read the depth its own pass is writing.
//
// With deck: call `compositeAfterDeck` from the Deck's `onAfterRender`. It finds the canvas's
// colour and depth and deck's viewports. Without deck (a test, another renderer), `draw` takes the
// two textures and the views directly.
//
// Raw WebGPU, so it runs on the device the fields were computed on, with no luma wrapper.

import type { Viewport } from "@deck.gl/core";
import type { Device, Framebuffer } from "@luma.gl/core";
import { COMPOSITOR_MAX_LEVELS, COMPOSITOR_MAX_SOURCES, COMPOSITOR_UNIFORM_BYTES, COMPOSITOR_WGSL } from "./compositorWgsl";
import type { Color } from "./DensityLayer";
import { type BufferSource, resolveBuffer } from "./handles";

export interface CompositorLevel {
  /** The surface is where the field equals this. */
  readonly value: number;
  /** 0–255; alpha is the shell's opacity. */
  readonly color: Color;
}

/** A dense field, laid out as `splatVolume` writes it (see `compositorWgsl.ts`). */
export interface DenseFieldSource {
  /** One f32 per voxel, x fastest. A function is asked again at every draw. */
  readonly field: BufferSource;
  readonly dims: readonly [number, number, number];
  /** The low corner, in the coordinates the view projects from. */
  readonly origin: readonly [number, number, number];
  readonly voxel: number;
  readonly levels: readonly CompositorLevel[];
}

export interface CompositorView {
  /** deck's `viewport.viewProjectionMatrix`: column-major, WebGL clip space. */
  readonly viewProjectionMatrix: ArrayLike<number>;
  /** x, y, width, height in framebuffer pixels. */
  readonly rect: readonly [number, number, number, number];
}

export interface CompositorTarget {
  /** Drawn over (blended), not replaced. */
  readonly color: GPUTexture;
  /** What ends each line of sight: deck's depth, 0–1, 1 where nothing was drawn. */
  readonly depth: GPUTexture;
}

export interface CompositorOptions {
  /** 0: flat colour. 1: lit from the viewer. */
  readonly shading?: number;
  /** The most steps a pixel may take. */
  readonly maxSteps?: number;
  /** Below 1, a preview: the march runs on fewer pixels (0.5: a quarter of them) and is stretched
   *  over the framebuffer. Cheaper by about the square; soft, and shells bleed about a pixel of
   *  the preview over the edges of opaque surfaces. For while the view is moving. Default 1. */
  readonly resolution?: number;
}

/** The lowest `resolution` taken. */
const MIN_RESOLUTION = 0.125;
/** What a preview is marched into: premultiplied, filterable. */
const PREVIEW_FORMAT: GPUTextureFormat = "rgba16float";

/** Bytes between one view's uniforms and the next (WebGPU's offset alignment). */
const STRIDE = Math.ceil(COMPOSITOR_UNIFORM_BYTES / 256) * 256;

export class VolumeCompositor {
  /** By target format and fragment entry point. */
  private readonly pipelines = new Map<string, GPURenderPipeline>();
  private readonly module: GPUShaderModule;
  /** Bound in the field slots no source fills. */
  private readonly empty: GPUBuffer;
  private uniforms: GPUBuffer | null = null;
  private previewTexture: GPUTexture | null = null;
  private readonly sampler: GPUSampler;

  constructor(private readonly device: GPUDevice) {
    this.module = device.createShaderModule({ label: "intraspatial:volume-compositor", code: COMPOSITOR_WGSL });
    this.empty = device.createBuffer({ label: "intraspatial:volume-compositor:empty", size: 16, usage: GPUBufferUsage.STORAGE });
    this.sampler = device.createSampler({ label: "intraspatial:volume-compositor:preview", magFilter: "linear", minFilter: "linear" });
  }

  /** Lays the sources' shells over `target.color`, each line of sight ended by `target.depth`.
   *  Fields past the first four, and levels past the first eight, are left out. */
  draw(
    target: CompositorTarget,
    views: readonly CompositorView[],
    sources: readonly DenseFieldSource[],
    options: CompositorOptions = {},
  ): void {
    const { device } = this;
    const usable = usableSources(sources);
    const levels = usable.flatMap((s, i) => s.levels.map((level) => ({ level, source: i }))).slice(0, COMPOSITOR_MAX_LEVELS);
    if (levels.length === 0 || views.length === 0) return;
    const resolution = Math.min(1, Math.max(MIN_RESOLUTION, options.resolution ?? 1));
    // Full resolution marches straight onto the target; a preview into a smaller texture first.
    const marched = resolution < 1 ? this.preview(target.color, resolution) : target.color;
    const scale: [number, number] = [target.color.width / marched.width, target.color.height / marched.height];
    const pipeline = this.pipeline(marched.format);
    const uniforms = this.uniformBuffer(views.length);
    const block = new ArrayBuffer(STRIDE * views.length);
    views.forEach((view, i) =>
      packUniforms(new Float32Array(block, i * STRIDE, COMPOSITOR_UNIFORM_BYTES / 4), view, scale, usable, levels, options),
    );
    device.queue.writeBuffer(uniforms, 0, block);

    const fields = Array.from({ length: COMPOSITOR_MAX_SOURCES }, (_, i) => usable[i]?.buffer ?? this.empty);
    const depth = target.depth.createView({ aspect: "depth-only" });
    const encoder = device.createCommandEncoder({ label: "intraspatial:volume-compositor" });
    const pass = encoder.beginRenderPass({
      label: "intraspatial:volume-compositor",
      colorAttachments: [
        marched === target.color
          ? { view: marched.createView(), loadOp: "load", storeOp: "store" }
          : { view: marched.createView(), loadOp: "clear", clearValue: [0, 0, 0, 0], storeOp: "store" },
      ],
    });
    pass.setPipeline(pipeline);
    views.forEach((view, i) => {
      const [x, y, w, h] = view.rect;
      const scissor = clampRect([x / scale[0], y / scale[1], w / scale[0], h / scale[1]], marched);
      if (!scissor) return;
      pass.setScissorRect(...scissor);
      pass.setBindGroup(
        0,
        device.createBindGroup({
          label: "intraspatial:volume-compositor",
          layout: pipeline.getBindGroupLayout(0),
          entries: [
            { binding: 0, resource: { buffer: uniforms, offset: i * STRIDE, size: COMPOSITOR_UNIFORM_BYTES } },
            { binding: 1, resource: depth },
            ...fields.map((buffer, j) => ({ binding: 2 + j, resource: { buffer } })),
          ],
        }),
      );
      pass.draw(3);
    });
    pass.end();
    if (marched !== target.color) this.upsample(encoder, marched, target.color, uniforms);
    device.queue.submit([encoder.finish()]);
  }

  destroy(): void {
    this.uniforms?.destroy();
    this.previewTexture?.destroy();
    this.empty.destroy();
  }

  private pipeline(format: GPUTextureFormat, entryPoint: "fragmentMain" | "upsampleMain" = "fragmentMain"): GPURenderPipeline {
    const key = `${format}:${entryPoint}`;
    let pipeline = this.pipelines.get(key);
    if (!pipeline) {
      pipeline = this.device.createRenderPipeline({
        label: `intraspatial:volume-compositor:${key}`,
        layout: "auto",
        vertex: { module: this.module, entryPoint: "vertexMain" },
        fragment: {
          module: this.module,
          entryPoint,
          // Premultiplied, laid over what is there.
          targets: [
            {
              format,
              blend: {
                color: { srcFactor: "one", dstFactor: "one-minus-src-alpha", operation: "add" },
                alpha: { srcFactor: "one", dstFactor: "one-minus-src-alpha", operation: "add" },
              },
            },
          ],
        },
      });
      this.pipelines.set(key, pipeline);
    }
    return pipeline;
  }

  /** The texture a preview is marched into, kept while the target's size and the resolution hold. */
  private preview(color: GPUTexture, resolution: number): GPUTexture {
    const width = Math.max(1, Math.ceil(color.width * resolution));
    const height = Math.max(1, Math.ceil(color.height * resolution));
    const held = this.previewTexture;
    if (held && held.width === width && held.height === height) return held;
    held?.destroy();
    this.previewTexture = this.device.createTexture({
      label: "intraspatial:volume-compositor:preview",
      size: [width, height],
      format: PREVIEW_FORMAT,
      usage: GPUTextureUsage.RENDER_ATTACHMENT | GPUTextureUsage.TEXTURE_BINDING,
    });
    return this.previewTexture;
  }

  /** Stretches the preview over the target, laid over what is there. Outside the views the preview
   *  was cleared to nothing, so one draw over everything is enough. */
  private upsample(encoder: GPUCommandEncoder, preview: GPUTexture, color: GPUTexture, uniforms: GPUBuffer): void {
    const pipeline = this.pipeline(color.format, "upsampleMain");
    const pass = encoder.beginRenderPass({
      label: "intraspatial:volume-compositor:upsample",
      colorAttachments: [{ view: color.createView(), loadOp: "load", storeOp: "store" }],
    });
    pass.setPipeline(pipeline);
    pass.setBindGroup(
      0,
      this.device.createBindGroup({
        label: "intraspatial:volume-compositor:upsample",
        layout: pipeline.getBindGroupLayout(0),
        entries: [
          { binding: 0, resource: { buffer: uniforms, offset: 0, size: COMPOSITOR_UNIFORM_BYTES } },
          { binding: 6, resource: preview.createView() },
          { binding: 7, resource: this.sampler },
        ],
      }),
    );
    pass.draw(3);
    pass.end();
  }

  private uniformBuffer(views: number): GPUBuffer {
    const size = STRIDE * views;
    if (!this.uniforms || this.uniforms.size < size) {
      this.uniforms?.destroy();
      this.uniforms = this.device.createBuffer({
        label: "intraspatial:volume-compositor:uniforms",
        size,
        usage: GPUBufferUsage.UNIFORM | GPUBufferUsage.COPY_DST,
      });
    }
    return this.uniforms;
  }
}

type Usable = DenseFieldSource & { readonly buffer: GPUBuffer };

/** The sources that can be read: a field at least as long as its dimensions say, a positive voxel. */
function usableSources(sources: readonly DenseFieldSource[]): Usable[] {
  const out: Usable[] = [];
  for (const source of sources) {
    const buffer = resolveBuffer(source.field);
    const [nx, ny, nz] = source.dims.map((v) => Math.floor(v)) as [number, number, number];
    if (!buffer || nx < 1 || ny < 1 || nz < 1 || buffer.size < nx * ny * nz * 4 || !(source.voxel > 0)) continue;
    out.push({ ...source, buffer });
    if (out.length === COMPOSITOR_MAX_SOURCES) break;
  }
  return out;
}

function packUniforms(
  out: Float32Array,
  view: CompositorView,
  scale: readonly [number, number],
  sources: readonly Usable[],
  levels: readonly { level: CompositorLevel; source: number }[],
  options: CompositorOptions,
): void {
  out.set(invert4(view.viewProjectionMatrix), 0);
  out.set(view.rect, 16);
  out.set([options.maxSteps ?? 1024, options.shading ?? 1, sources.length, levels.length], 20);
  out.set([scale[0], scale[1], 0, 0], 24);
  sources.forEach((s, i) => {
    out.set(
      [s.origin[0], s.origin[1], s.origin[2], s.voxel, Math.floor(s.dims[0]), Math.floor(s.dims[1]), Math.floor(s.dims[2]), 0],
      28 + i * 8,
    );
  });
  const levelsAt = 28 + COMPOSITOR_MAX_SOURCES * 8;
  levels.forEach(({ level, source }, i) => {
    const [r, g, b, a = 255] = level.color;
    out.set([r / 255, g / 255, b / 255, a / 255, level.value, source, 0, 0], levelsAt + i * 8);
  });
}

function clampRect(rect: readonly [number, number, number, number], texture: GPUTexture): [number, number, number, number] | null {
  const x0 = Math.max(0, Math.floor(rect[0]));
  const y0 = Math.max(0, Math.floor(rect[1]));
  const x1 = Math.min(texture.width, Math.ceil(rect[0] + rect[2]));
  const y1 = Math.min(texture.height, Math.ceil(rect[1] + rect[3]));
  return x1 > x0 && y1 > y0 ? [x0, y0, x1 - x0, y1 - y0] : null;
}

/** The inverse of a column-major 4×4 matrix, in doubles; zeros when it has none. */
function invert4(m: ArrayLike<number>): Float64Array {
  const at = (i: number): number => m[i] ?? 0;
  const a00 = at(0);
  const a01 = at(1);
  const a02 = at(2);
  const a03 = at(3);
  const a10 = at(4);
  const a11 = at(5);
  const a12 = at(6);
  const a13 = at(7);
  const a20 = at(8);
  const a21 = at(9);
  const a22 = at(10);
  const a23 = at(11);
  const a30 = at(12);
  const a31 = at(13);
  const a32 = at(14);
  const a33 = at(15);
  const b00 = a00 * a11 - a01 * a10;
  const b01 = a00 * a12 - a02 * a10;
  const b02 = a00 * a13 - a03 * a10;
  const b03 = a01 * a12 - a02 * a11;
  const b04 = a01 * a13 - a03 * a11;
  const b05 = a02 * a13 - a03 * a12;
  const b06 = a20 * a31 - a21 * a30;
  const b07 = a20 * a32 - a22 * a30;
  const b08 = a20 * a33 - a23 * a30;
  const b09 = a21 * a32 - a22 * a31;
  const b10 = a21 * a33 - a23 * a31;
  const b11 = a22 * a33 - a23 * a32;
  const det = b00 * b11 - b01 * b10 + b02 * b09 + b03 * b08 - b04 * b07 + b05 * b06;
  const out = new Float64Array(16);
  if (!det) return out;
  const k = 1 / det;
  out.set([
    (a11 * b11 - a12 * b10 + a13 * b09) * k,
    (a02 * b10 - a01 * b11 - a03 * b09) * k,
    (a31 * b05 - a32 * b04 + a33 * b03) * k,
    (a22 * b04 - a21 * b05 - a23 * b03) * k,
    (a12 * b08 - a10 * b11 - a13 * b07) * k,
    (a00 * b11 - a02 * b08 + a03 * b07) * k,
    (a32 * b02 - a30 * b05 - a33 * b01) * k,
    (a20 * b05 - a22 * b02 + a23 * b01) * k,
    (a10 * b10 - a11 * b08 + a13 * b06) * k,
    (a01 * b08 - a00 * b10 - a03 * b06) * k,
    (a30 * b04 - a31 * b02 + a33 * b00) * k,
    (a21 * b02 - a20 * b04 - a23 * b00) * k,
    (a11 * b07 - a10 * b09 - a12 * b06) * k,
    (a00 * b09 - a01 * b07 + a02 * b06) * k,
    (a31 * b01 - a30 * b03 - a32 * b00) * k,
    (a20 * b03 - a21 * b01 + a22 * b00) * k,
  ]);
  return out;
}

const gpuTexture = (view: Framebuffer["depthStencilAttachment"] | undefined): GPUTexture | null => {
  const handle: unknown = view?.texture.handle;
  return typeof GPUTexture !== "undefined" && handle instanceof GPUTexture ? handle : null;
};

/** For a Deck's `onAfterRender`: lays the sources over the canvas deck just drew, in every viewport.
 *  `device` is the luma device `onAfterRender` is given and `viewports` the Deck's
 *  (`deck.getViewports()`). Does nothing until deck has a depth texture. */
export function compositeAfterDeck(
  compositor: VolumeCompositor,
  device: Device,
  viewports: readonly Viewport[],
  sources: readonly DenseFieldSource[],
  options?: CompositorOptions,
): void {
  const context = device.getDefaultCanvasContext();
  const framebuffer = context.getCurrentFramebuffer();
  const color = gpuTexture(framebuffer.colorAttachments[0]);
  const depth = gpuTexture(framebuffer.depthStencilAttachment);
  if (!color || !depth) return;
  const ratio = context.cssToDeviceRatio();
  const views = viewports.map((v): CompositorView => ({
    viewProjectionMatrix: v.viewProjectionMatrix,
    rect: deckRect(v, ratio, color.height),
  }));
  compositor.draw({ color, depth }, views, sources, options);
}

/** The rectangle deck draws a viewport into, worked out as deck does (`layers-pass.js`,
 *  `getGLViewport`): bottom-up, as for WebGL, and handed to WebGPU unchanged. With a fractional CSS
 *  size it is off the canvas by a pixel; matching it keeps the shells on deck's surfaces. */
function deckRect(v: Viewport, ratio: number, height: number): [number, number, number, number] {
  return [v.x * ratio, height - (v.y + v.height) * ratio, v.width * ratio, v.height * ratio];
}
