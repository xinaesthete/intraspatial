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
import type { BrickAtlas } from "./BrickAtlas";
import {
  COMPOSITOR_BRICK,
  COMPOSITOR_CLOUD,
  COMPOSITOR_BRICK_FORMAT,
  COMPOSITOR_FIELD_FORMAT,
  COMPOSITOR_MAX_LEVELS,
  COMPOSITOR_MAX_SOURCES,
  COMPOSITOR_PREPARE_WGSL,
  COMPOSITOR_UNIFORM_BYTES,
  COMPOSITOR_WGSL,
} from "./compositorWgsl";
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
  /** One f32 per voxel, x fastest, in a buffer made with `STORAGE` usage (else the field is left
   *  out). A function is asked again at every draw. */
  readonly field: BufferSource;
  readonly dims: readonly [number, number, number];
  /** The low corner, in the coordinates the view projects from. */
  readonly origin: readonly [number, number, number];
  readonly voxel: number;
  readonly levels: readonly CompositorLevel[];
}

/** One channel of an image: how it glows. */
export interface ImageChannel {
  /** Below the first value the channel does not glow; at the second and above, fully. */
  readonly window: readonly [number, number];
  /** 0–255; alpha is not used. */
  readonly color: Color;
  /** How opaque a unit length of full glow is: its share of light absorbed is 1 - exp(-opacity). */
  readonly opacity: number;
}

/** A multiscale image held as bricks (`BrickAtlas`), drawn as glowing, absorbing matter. */
export interface ImageVolumeSource {
  readonly atlas: BrickAtlas;
  /** Level 0's low corner, in the coordinates the view projects from. */
  readonly origin: readonly [number, number, number];
  /** Level 0's voxel edge along x, y, z. */
  readonly voxel: readonly [number, number, number];
  /** One per channel of the atlas; past those, left out. */
  readonly channels: readonly ImageChannel[];
}

/** What the last draw left out: see `VolumeCompositor.leftOut`. */
export interface CompositorLeftOut {
  /** Fields that cannot be read (no `STORAGE` usage, too short a buffer, no voxel), or past the first four. */
  readonly fields: number;
  /** Levels past the first eight, over the fields drawn. */
  readonly levels: number;
  /** Images past the first: one is drawn per draw. */
  readonly images: number;
}

/** What the compositor draws: dense fields as shells, and at most one image as glow. */
export type VolumeSource = DenseFieldSource | ImageVolumeSource;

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
  /** Light through the shells, as if they were wax: how far light travels inside a level before
   *  falling to 1/e, in the field's voxels. Thin parts glow, thick cores and what lies behind other
   *  lobes darken. 0 or unset: off. Costs eight samples per shell met. */
  readonly scatter?: number;
  /** Toward the light, in view space (x right, y up, z toward the viewer), for `scatter`. Default
   *  upper left and behind the scene, so light shows through: [-0.4, 0.6, -0.7]. */
  readonly light?: readonly [number, number, number];
}

/** What is under a pixel of the last draw (`readPoint`). */
export interface CompositorPoint {
  /** In the coordinates the view projects from. */
  readonly position: readonly [number, number, number];
  /** The shell met first: its source (index into the sources drawn) and which of its levels. */
  readonly shell?: { readonly source: number; readonly level: number };
  /** The image's glow, met before any shell: where it first makes the pixel half opaque, or for a
   *  fainter glow (at least 0.05 opaque), where its light comes from. Its source. */
  readonly cloud?: { readonly source: number };
  // Neither: the point is on a surface deck drew.
}

/** The lowest `resolution` taken. */
const MIN_RESOLUTION = 0.125;
/** What a preview is marched into: premultiplied, filterable. */
const PREVIEW_FORMAT: GPUTextureFormat = "rgba16float";
/** Each marched pixel's point (see `Out` in `compositorWgsl.ts`). */
const POINT_FORMAT: GPUTextureFormat = "rgba32float";

/** The last draw's points, and how to read them. */
interface Points {
  readonly texture: GPUTexture;
  /** Target pixels per marched pixel. */
  readonly scale: readonly [number, number];
  /** Per level drawn (`w - 1`), its source and level. */
  readonly shells: readonly { readonly source: number; readonly level: number }[];
  /** The image's source, if one was drawn. */
  readonly cloud: number | null;
}

/** What the march reads for one field: the field as a filtered texture, and its bricks' ranges. */
interface Prepared {
  readonly dims: readonly [number, number, number];
  readonly field: GPUTexture;
  readonly bricks: GPUTexture;
  readonly size: GPUBuffer;
}

/** Bytes between one view's uniforms and the next (WebGPU's offset alignment). */
const STRIDE = Math.ceil(COMPOSITOR_UNIFORM_BYTES / 256) * 256;

export class VolumeCompositor {
  /** By target format and fragment entry point. */
  private readonly pipelines = new Map<string, GPURenderPipeline>();
  private readonly module: GPUShaderModule;
  private readonly toTexture: GPUComputePipeline;
  private readonly brickRange: GPUComputePipeline;
  /** Per field slot, kept while its dimensions hold. */
  private readonly prepared: (Prepared | null)[] = Array.from({ length: COMPOSITOR_MAX_SOURCES }, () => null);
  /** Bound in the slots no source fills. */
  private readonly emptyField: GPUTexture;
  private readonly emptyBricks: GPUTexture;
  private readonly emptyPage: GPUTexture;
  private uniforms: GPUBuffer | null = null;
  private previewTexture: GPUTexture | null = null;
  /** Point textures by size: one for full frames, one for previews. */
  private readonly pointTextures = new Map<string, GPUTexture>();
  private points: Points | null = null;
  private dropped: CompositorLeftOut = { fields: 0, levels: 0, images: 0 };

  /** What the last `draw` left out, for a host to tell its user: the march has room for four
   *  fields, eight levels and one image. All zero when everything given was drawn. */
  get leftOut(): CompositorLeftOut {
    return this.dropped;
  }
  /** Linear and clamped to the edge, for the fields and for stretching a preview. */
  private readonly sampler: GPUSampler;

  constructor(private readonly device: GPUDevice) {
    this.module = device.createShaderModule({ label: "intraspatial:volume-compositor", code: COMPOSITOR_WGSL });
    const prepare = device.createShaderModule({ label: "intraspatial:volume-compositor:prepare", code: COMPOSITOR_PREPARE_WGSL });
    this.toTexture = device.createComputePipeline({
      label: "intraspatial:volume-compositor:to-texture",
      layout: "auto",
      compute: { module: prepare, entryPoint: "toTexture" },
    });
    this.brickRange = device.createComputePipeline({
      label: "intraspatial:volume-compositor:brick-range",
      layout: "auto",
      compute: { module: prepare, entryPoint: "brickRange" },
    });
    const empty = (label: string, format: GPUTextureFormat) =>
      device.createTexture({ label, size: [1, 1, 1], dimension: "3d", format, usage: GPUTextureUsage.TEXTURE_BINDING });
    this.emptyField = empty("intraspatial:volume-compositor:empty-field", COMPOSITOR_FIELD_FORMAT);
    this.emptyBricks = empty("intraspatial:volume-compositor:empty-bricks", COMPOSITOR_BRICK_FORMAT);
    this.emptyPage = empty("intraspatial:volume-compositor:empty-page", "rgba8uint");
    this.sampler = device.createSampler({ label: "intraspatial:volume-compositor", magFilter: "linear", minFilter: "linear" });
  }

  /** Lays the sources' shells and glow over `target.color`, each line of sight ended by
   *  `target.depth`. Fields past the first four, levels past the first eight, and images past the
   *  first are left out; `leftOut` counts them. */
  draw(
    target: CompositorTarget,
    views: readonly CompositorView[],
    sources: readonly VolumeSource[],
    options: CompositorOptions = {},
  ): void {
    const { device } = this;
    const usable = usableSources(sources);
    const boxes = shareBoxes(usable);
    // In the sources' order, whichever box (and channel of it) each field shares: which levels the
    // limit leaves out does not depend on how the fields are packed.
    const every = usable.flatMap((field) => {
      const box = boxes.findIndex((b) => b.fields.includes(field));
      const channel = boxes[box]!.fields.indexOf(field);
      return field.levels.map((level) => ({ level, box, channel }));
    });
    const levels = every.slice(0, COMPOSITOR_MAX_LEVELS);
    const images = sources.filter((s): s is ImageVolumeSource => "atlas" in s && s.channels.length > 0);
    const image = images[0] ?? null;
    this.dropped = {
      fields: sources.filter((s) => "field" in s).length - usable.length,
      levels: every.length - levels.length,
      images: Math.max(0, images.length - 1),
    };
    this.points = null;
    if ((levels.length === 0 && !image) || views.length === 0) return;
    const imageTextures = image?.atlas.texturesForDraw();
    const resolution = Math.min(1, Math.max(MIN_RESOLUTION, options.resolution ?? 1));
    // Full resolution marches straight onto the target; a preview into a smaller texture first.
    const marched = resolution < 1 ? this.preview(target.color, resolution) : target.color;
    const scale: [number, number] = [target.color.width / marched.width, target.color.height / marched.height];
    const pipeline = this.pipeline(marched.format);
    const points = this.pointTexture(marched.width, marched.height);
    const uniforms = this.uniformBuffer(views.length);
    const block = new ArrayBuffer(STRIDE * views.length);
    views.forEach((view, i) =>
      packUniforms(new Float32Array(block, i * STRIDE, COMPOSITOR_UNIFORM_BYTES / 4), view, scale, boxes, levels, image, options),
    );
    device.queue.writeBuffer(uniforms, 0, block);

    const depth = target.depth.createView({ aspect: "depth-only" });
    const encoder = device.createCommandEncoder({ label: "intraspatial:volume-compositor" });
    const prepared = this.prepare(encoder, boxes);
    const fieldEntries = [
      ...prepared.flatMap((p, j): GPUBindGroupEntry[] => [
        { binding: 2 + j, resource: (p?.field ?? this.emptyField).createView() },
        { binding: 8 + j, resource: (p?.bricks ?? this.emptyBricks).createView() },
      ]),
      { binding: 13, resource: (imageTextures?.atlas ?? this.emptyField).createView() },
      { binding: 14, resource: (imageTextures?.page ?? this.emptyPage).createView() },
      { binding: 15, resource: (imageTextures?.ranges ?? this.emptyBricks).createView() },
    ];
    const pass = encoder.beginRenderPass({
      label: "intraspatial:volume-compositor",
      colorAttachments: [
        marched === target.color
          ? { view: marched.createView(), loadOp: "load", storeOp: "store" }
          : { view: marched.createView(), loadOp: "clear", clearValue: [0, 0, 0, 0], storeOp: "store" },
        { view: points.createView(), loadOp: "clear", clearValue: [0, 0, 0, 0], storeOp: "store" },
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
            ...fieldEntries,
            { binding: 12, resource: this.sampler },
          ],
        }),
      );
      pass.draw(3);
    });
    pass.end();
    if (marched !== target.color) this.upsample(encoder, marched, target.color, uniforms);
    device.queue.submit([encoder.finish()]);
    this.points = {
      texture: points,
      scale,
      shells: levels.map(({ box, channel, level }) => {
        const field = boxes[box]!.fields[channel]!;
        return { source: field.index, level: field.levels.indexOf(level) };
      }),
      cloud: image ? sources.indexOf(image) : null,
    };
  }

  /** What the last draw met at target pixel (x, y), from the top left: the first shell along the
   *  line of sight, else the opaque surface the line ended on. Null where neither, outside the
   *  views, or when the last draw drew nothing. Asynchronous: the GPU is asked for one texel. */
  async readPoint(x: number, y: number): Promise<CompositorPoint | null> {
    const points = this.points;
    if (!points) return null;
    const { texture, scale, shells, cloud } = points;
    const px = Math.floor(x / scale[0]);
    const py = Math.floor(y / scale[1]);
    if (!(px >= 0 && py >= 0 && px < texture.width && py < texture.height)) return null;
    const buffer = this.device.createBuffer({
      label: "intraspatial:volume-compositor:point",
      size: 16,
      usage: GPUBufferUsage.COPY_DST | GPUBufferUsage.MAP_READ,
    });
    const encoder = this.device.createCommandEncoder({ label: "intraspatial:volume-compositor:point" });
    encoder.copyTextureToBuffer({ texture, origin: [px, py] }, { buffer, bytesPerRow: 256 }, [1, 1]);
    this.device.queue.submit([encoder.finish()]);
    try {
      await buffer.mapAsync(GPUMapMode.READ);
      const [px3, py3, pz3, w] = new Float32Array(buffer.getMappedRange().slice(0));
      if (!w) return null;
      const position = [px3!, py3!, pz3!] as const;
      if (Math.round(w) === COMPOSITOR_CLOUD && cloud !== null) return { position, cloud: { source: cloud } };
      const shell = w > 0 ? shells[Math.round(w) - 1] : undefined;
      return shell ? { position, shell } : { position };
    } finally {
      buffer.destroy();
    }
  }

  destroy(): void {
    this.uniforms?.destroy();
    this.previewTexture?.destroy();
    for (const texture of this.pointTextures.values()) texture.destroy();
    for (const p of this.prepared) destroyPrepared(p);
    this.emptyField.destroy();
    this.emptyBricks.destroy();
    this.emptyPage.destroy();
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
            // The march also writes each pixel's point, unblended.
            ...(entryPoint === "fragmentMain" ? [{ format: POINT_FORMAT }] : []),
          ],
        },
      });
      this.pipelines.set(key, pipeline);
    }
    return pipeline;
  }

  /** Copies each box's fields into the channels of its texture and records its bricks' ranges, in
   *  `encoder` before the march. Done at every draw: a source's buffer may have been rewritten since
   *  the last. */
  private prepare(encoder: GPUCommandEncoder, boxes: readonly SharedBox[]): (Prepared | null)[] {
    const { device } = this;
    const pass = encoder.beginComputePass({ label: "intraspatial:volume-compositor:prepare" });
    const out = this.prepared.map((held, slot) => {
      const box = boxes[slot];
      if (!box) return null;
      const { dims } = box;
      let p = held;
      if (!p || p.dims.some((v, i) => v !== dims[i])) {
        destroyPrepared(p);
        const texture = (label: string, size: [number, number, number], format: GPUTextureFormat) =>
          device.createTexture({
            label: `intraspatial:volume-compositor:${label}`,
            size,
            dimension: "3d",
            format,
            usage: GPUTextureUsage.TEXTURE_BINDING | GPUTextureUsage.STORAGE_BINDING,
          });
        const [bx, by, bz] = bricksOf(dims);
        p = {
          dims,
          field: texture("box", [...dims], COMPOSITOR_FIELD_FORMAT),
          bricks: texture("bricks", [bx * 2, by, bz], COMPOSITOR_BRICK_FORMAT),
          size: device.createBuffer({
            label: "intraspatial:volume-compositor:box-size",
            size: 16,
            usage: GPUBufferUsage.UNIFORM | GPUBufferUsage.COPY_DST,
          }),
        };
        this.prepared[slot] = p;
      }
      device.queue.writeBuffer(p.size, 0, new Uint32Array([...dims, box.fields.length]));
      // Channels past the box's fields read the first field's buffer, and are not stored.
      const sourcesEntries = Array.from({ length: COMPOSITOR_MAX_SOURCES }, (_, i) => ({
        binding: i,
        resource: { buffer: (box.fields[i] ?? box.fields[0]!).buffer },
      }));
      const run = (pipeline: GPUComputePipeline, output: GPUBindGroupEntry, over: readonly number[]) => {
        pass.setPipeline(pipeline);
        pass.setBindGroup(
          0,
          device.createBindGroup({
            label: "intraspatial:volume-compositor:prepare",
            layout: pipeline.getBindGroupLayout(0),
            entries: [...sourcesEntries, output, { binding: 6, resource: { buffer: p.size } }],
          }),
        );
        pass.dispatchWorkgroups(...(over.map((v) => Math.ceil(v / 4)) as [number, number, number]));
      };
      run(this.toTexture, { binding: 4, resource: p.field.createView() }, dims);
      run(this.brickRange, { binding: 5, resource: p.bricks.createView() }, bricksOf(dims));
      return p;
    });
    pass.end();
    return out;
  }

  private pointTexture(width: number, height: number): GPUTexture {
    const key = `${width}x${height}`;
    let texture = this.pointTextures.get(key);
    if (!texture) {
      // Two sizes are in use at a time (full and preview); a third means the target was resized.
      if (this.pointTextures.size >= 2) {
        for (const old of this.pointTextures.values()) old.destroy();
        this.pointTextures.clear();
      }
      texture = this.device.createTexture({
        label: "intraspatial:volume-compositor:points",
        size: [width, height],
        format: POINT_FORMAT,
        usage: GPUTextureUsage.RENDER_ATTACHMENT | GPUTextureUsage.COPY_SRC,
      });
      this.pointTextures.set(key, texture);
    }
    return texture;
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

/** A source that can be read, and its index in the sources given. */
type Usable = DenseFieldSource & { readonly buffer: GPUBuffer; readonly index: number };

/** Fields with the same box, one per channel of the box's texture. */
interface SharedBox {
  readonly dims: readonly [number, number, number];
  readonly origin: readonly [number, number, number];
  readonly voxel: number;
  readonly fields: Usable[];
}

/** Groups fields by box (dimensions, origin and voxel all equal), in the order they come. */
function shareBoxes(fields: readonly Usable[]): SharedBox[] {
  const boxes: SharedBox[] = [];
  for (const field of fields) {
    const dims = field.dims.map((v) => Math.floor(v)) as [number, number, number];
    const same = boxes.find(
      (b) => b.voxel === field.voxel && b.dims.every((v, i) => v === dims[i]) && b.origin.every((v, i) => v === field.origin[i]),
    );
    if (same && same.fields.length < COMPOSITOR_MAX_SOURCES) same.fields.push(field);
    else boxes.push({ dims, origin: field.origin, voxel: field.voxel, fields: [field] });
  }
  return boxes;
}

/** The sources that can be read: a field at least as long as its dimensions say, a positive voxel. */
function usableSources(sources: readonly VolumeSource[]): Usable[] {
  const out: Usable[] = [];
  for (const [index, source] of sources.entries()) {
    if (!("field" in source)) continue;
    const buffer = resolveBuffer(source.field);
    const [nx, ny, nz] = source.dims.map((v) => Math.floor(v)) as [number, number, number];
    if (!buffer || !(buffer.usage & GPUBufferUsage.STORAGE)) continue;
    if (nx < 1 || ny < 1 || nz < 1 || buffer.size < nx * ny * nz * 4 || !(source.voxel > 0)) continue;
    out.push({ ...source, buffer, index });
    if (out.length === COMPOSITOR_MAX_SOURCES) break;
  }
  return out;
}

function packUniforms(
  out: Float32Array,
  view: CompositorView,
  scale: readonly [number, number],
  boxes: readonly SharedBox[],
  levels: readonly { level: CompositorLevel; box: number; channel: number }[],
  image: ImageVolumeSource | null,
  options: CompositorOptions,
): void {
  out.set(invert4(view.viewProjectionMatrix), 0);
  out.set(view.rect, 16);
  out.set([options.maxSteps ?? 1024, options.shading ?? 1, boxes.length, levels.length], 20);
  out.set([scale[0], scale[1], 0, 0], 24);
  out.set([...lightInFields(view.viewProjectionMatrix, options.light ?? DEFAULT_LIGHT), Math.max(0, options.scatter ?? 0)], 28);
  boxes.forEach((b, i) => {
    out.set([b.origin[0], b.origin[1], b.origin[2], b.voxel, b.dims[0], b.dims[1], b.dims[2], b.fields.length], 32 + i * 8);
  });
  const levelsAt = 32 + COMPOSITOR_MAX_SOURCES * 8;
  levels.forEach(({ level, box, channel }, i) => {
    const [r, g, b, a = 255] = level.color;
    out.set([r / 255, g / 255, b / 255, a / 255, level.value, box, channel, 0], levelsAt + i * 8);
  });
  if (image) packImage(out.subarray(levelsAt + COMPOSITOR_MAX_LEVELS * 8), image);
}

const DEFAULT_LIGHT: readonly [number, number, number] = [-0.4, 0.6, -0.7];

/** A view-space direction (x right, y up, z toward the viewer) in the fields' coordinates, unit
 *  length. The view-projection's first two rows are the screen's right and up; which way their cross
 *  product points (toward or away from the viewer) is settled by which way depth goes along it. */
function lightInFields(m: ArrayLike<number>, light: readonly [number, number, number]): [number, number, number] {
  const unit = (v: number[]) => {
    const n = Math.hypot(...v) || 1;
    return v.map((x) => x / n);
  };
  const at = (i: number) => m[i] ?? 0;
  const right = unit([at(0), at(4), at(8)]);
  const up = unit([at(1), at(5), at(9)]);
  const across = [
    right[1]! * up[2]! - right[2]! * up[1]!,
    right[2]! * up[0]! - right[0]! * up[2]!,
    right[0]! * up[1]! - right[1]! * up[0]!,
  ];
  const depth = (v: number[]) =>
    (at(2) * v[0]! + at(6) * v[1]! + at(10) * v[2]! + at(14)) / (at(3) * v[0]! + at(7) * v[1]! + at(11) * v[2]! + at(15));
  const toward = depth(across) < depth([0, 0, 0]) ? across : across.map((x) => -x);
  const [x, y, z] = light;
  return unit([0, 1, 2].map((i) => x * right[i]! + y * up[i]! + z * toward[i]!)) as [number, number, number];
}

/** The image's part of the uniforms (`Image` in `compositorWgsl.ts`). Channels past the atlas's, or
 *  past four, have no opacity and so do not glow. */
function packImage(out: Float32Array, image: ImageVolumeSource): void {
  const { dims, brick, slots, channels: held } = image.atlas.layout;
  const channels = image.channels.slice(0, held);
  out.set([...image.origin, channels.length], 0);
  // Steps of half a voxel of the finest level drawn.
  out.set([...image.voxel, 0.5 * Math.min(...image.voxel) * 2 ** (image.atlas.finestDrawn ?? 0)], 4);
  out.set([...dims, 0], 8);
  out.set([...brick, 0], 12);
  out.set([slots[0] * brick[0], slots[1] * brick[1], slots[2] * brick[2], 0], 16);
  channels.forEach((c, i) => {
    const [lo, hi] = c.window;
    out[20 + i] = lo;
    out[24 + i] = hi > lo ? hi : lo + 1e-6;
    out[28 + i] = Math.max(0, c.opacity);
    const [r, g, b] = c.color;
    out.set([r / 255, g / 255, b / 255, 1], 32 + i * 4);
  });
}

function bricksOf(dims: readonly [number, number, number]): [number, number, number] {
  return dims.map((v) => Math.ceil(v / COMPOSITOR_BRICK)) as [number, number, number];
}

function destroyPrepared(p: Prepared | null): void {
  p?.field.destroy();
  p?.bricks.destroy();
  p?.size.destroy();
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
  sources: readonly VolumeSource[],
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
  lastCanvas.set(compositor, { ratio, height: color.height });
}

/** The canvas each compositor last drew after deck on: its device pixels per CSS pixel and height. */
const lastCanvas = new WeakMap<VolumeCompositor, { ratio: number; height: number }>();

/** What is under `pos` (CSS pixels from the viewport's top left, as deck's controllers give it) in the
 *  last frame `compositeAfterDeck` drew: the first translucent shell, else deck's opaque surface. */
export function readPointAfterDeck(
  compositor: VolumeCompositor,
  viewport: Pick<Viewport, "x" | "y" | "width" | "height">,
  pos: readonly [number, number],
): Promise<CompositorPoint | null> {
  const canvas = lastCanvas.get(compositor);
  if (!canvas) return Promise.resolve(null);
  const [x, y, w, h] = deckRect(viewport, canvas.ratio, canvas.height);
  // deck's rectangle is laid top-down, so the viewport's top row is at its y.
  return compositor.readPoint(x + (pos[0] / viewport.width) * w, y + (pos[1] / viewport.height) * h);
}

/** The rectangle deck draws a viewport into, worked out as deck does (`layers-pass.js`,
 *  `getGLViewport`): bottom-up, as for WebGL, and handed to WebGPU unchanged. With a fractional CSS
 *  size it is off the canvas by a pixel; matching it keeps the shells on deck's surfaces. */
function deckRect(v: Pick<Viewport, "x" | "y" | "width" | "height">, ratio: number, height: number): [number, number, number, number] {
  return [v.x * ratio, height - (v.y + v.height) * ratio, v.width * ratio, v.height * ratio];
}
