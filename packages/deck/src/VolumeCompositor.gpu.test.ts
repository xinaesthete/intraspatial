// The volume compositor's march, drawn on Dawn into a small target over a depth texture cleared to a
// chosen depth. The view is orthographic, so a pixel's line of sight is a straight line along z and
// what it should meet is known exactly: a radial field around the origin, whose levels are spheres.
import { getDevice, readBackBytes } from "../../../src/gpu/device";
import { describe, expect, it } from "vite-plus/test";
import { type CompositorPoint, type CompositorView, type DenseFieldSource, VolumeCompositor } from "./VolumeCompositor";

const SIZE = 64;
const N = 32;
/** World x, y in [-1, 1] fill the target; world z = +2 is the near plane and -2 the far one. */
const ORTHO = [1, 0, 0, 0, 0, 1, 0, 0, 0, 0, -0.5, 0, 0, 0, 0, 1];
const WHOLE: CompositorView = { viewProjectionMatrix: ORTHO, rect: [0, 0, SIZE, SIZE] };
/** deck's depth for world z: WebGL clip z (here -z / 2) mapped to 0..1. */
const depthAt = (z: number) => (-z / 2 + 1) / 2;

/** 1 − r / 0.9 at each voxel centre of an n³ grid over [-1, 1]³, 0 beyond: level v is a sphere of
 *  radius 0.9 (1 − v). */
async function radialField(device: GPUDevice, n = N): Promise<GPUBuffer> {
  const data = new Float32Array(n * n * n);
  const voxel = 2 / n;
  for (let z = 0; z < n; z++)
    for (let y = 0; y < n; y++)
      for (let x = 0; x < n; x++) {
        const c = (i: number) => -1 + (i + 0.5) * voxel;
        data[x + n * (y + n * z)] = Math.max(0, 1 - Math.hypot(c(x), c(y), c(z)) / 0.9);
      }
  return upload(device, data);
}

/** 1 at each of the voxels, 0 elsewhere. */
function hotVoxels(device: GPUDevice, at: [number, number, number][]): GPUBuffer {
  const data = new Float32Array(N * N * N);
  for (const [x, y, z] of at) data[x + N * (y + N * z)] = 1;
  return upload(device, data);
}

function upload(device: GPUDevice, data: Float32Array): GPUBuffer {
  const buffer = device.createBuffer({
    label: "test:compositor:field",
    size: data.byteLength,
    usage: GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_DST,
  });
  device.queue.writeBuffer(buffer, 0, data);
  return buffer;
}

const source = (field: GPUBuffer, levels: DenseFieldSource["levels"]): DenseFieldSource => ({
  field,
  dims: [N, N, N],
  origin: [-1, -1, -1],
  voxel: 2 / N,
  levels,
});

/** Draws the sources over a cleared target, with deck's depth cleared to `depth`; RGBA bytes back. */
async function composite(
  sources: DenseFieldSource[],
  depth = 1,
  views: CompositorView[] = [WHOLE],
  resolution = 1,
  /** Asked after the draw, before the compositor is destroyed. */
  read?: (compositor: VolumeCompositor) => Promise<void>,
): Promise<Uint8Array> {
  const device = await getDevice();
  const color = device.createTexture({
    label: "test:compositor:color",
    size: [SIZE, SIZE],
    format: "rgba8unorm",
    usage: GPUTextureUsage.RENDER_ATTACHMENT | GPUTextureUsage.COPY_SRC,
  });
  const depthTexture = device.createTexture({
    label: "test:compositor:depth",
    size: [SIZE, SIZE],
    format: "depth24plus",
    usage: GPUTextureUsage.RENDER_ATTACHMENT | GPUTextureUsage.TEXTURE_BINDING,
  });
  const clear = device.createCommandEncoder();
  clear
    .beginRenderPass({
      colorAttachments: [{ view: color.createView(), loadOp: "clear", clearValue: [0, 0, 0, 0], storeOp: "store" }],
      depthStencilAttachment: { view: depthTexture.createView(), depthLoadOp: "clear", depthClearValue: depth, depthStoreOp: "store" },
    })
    .end();
  device.queue.submit([clear.finish()]);

  const compositor = new VolumeCompositor(device);
  compositor.draw({ color, depth: depthTexture }, views, sources, { shading: 0, resolution });
  await read?.(compositor);

  const bytesPerRow = SIZE * 4;
  const out = device.createBuffer({
    label: "test:compositor:out",
    size: bytesPerRow * SIZE,
    usage: GPUBufferUsage.COPY_DST | GPUBufferUsage.COPY_SRC,
  });
  const copy = device.createCommandEncoder();
  copy.copyTextureToBuffer({ texture: color }, { buffer: out, bytesPerRow }, [SIZE, SIZE]);
  device.queue.submit([copy.finish()]);
  const bytes = new Uint8Array(await readBackBytes(device, "test:compositor", out, 0, bytesPerRow * SIZE));
  compositor.destroy();
  color.destroy();
  depthTexture.destroy();
  out.destroy();
  return bytes;
}

const pixel = (bytes: Uint8Array, x: number, y: number) => Array.from(bytes.subarray((y * SIZE + x) * 4, (y * SIZE + x) * 4 + 4));
/** Opacity after `n` shells of opacity `a`. */
const shells = (n: number, a = 0.5) => Math.round((1 - (1 - a) ** n) * 255);
const RED = [255, 0, 0, 128] as const;
const BLUE = [0, 0, 255, 128] as const;

describe("VolumeCompositor", () => {
  it("lays both walls of a shell over the centre, and nothing past the field", async () => {
    const device = await getDevice();
    const field = await radialField(device);
    const bytes = await composite([source(field, [{ value: 0.5, color: RED }])]);
    const centre = pixel(bytes, SIZE / 2, SIZE / 2);
    // Two shells of opacity 128/255, premultiplied red.
    expect(Math.abs(centre[3]! - shells(2, 128 / 255))).toBeLessThanOrEqual(2);
    expect(Math.abs(centre[0]! - centre[3]!)).toBeLessThanOrEqual(2);
    expect(pixel(bytes, 2, 2)).toEqual([0, 0, 0, 0]);
    field.destroy();
  });

  it("ends each line of sight at deck's depth", async () => {
    const device = await getDevice();
    const field = await radialField(device);
    const levels = [{ value: 0.5, color: RED }];
    // The shell's walls are at z = ±0.45 on the centre line.
    const [between, behind, before] = await Promise.all([
      composite([source(field, levels)], depthAt(0)),
      composite([source(field, levels)], depthAt(-0.6)),
      composite([source(field, levels)], depthAt(0.6)),
    ]);
    const alpha = (bytes: Uint8Array) => pixel(bytes, SIZE / 2, SIZE / 2)[3]!;
    expect(Math.abs(alpha(between) - shells(1, 128 / 255))).toBeLessThanOrEqual(2);
    expect(Math.abs(alpha(behind) - shells(2, 128 / 255))).toBeLessThanOrEqual(2);
    expect(alpha(before)).toBe(0);
    field.destroy();
  });

  it("nests several levels and several fields in one march", async () => {
    const device = await getDevice();
    const field = await radialField(device);
    const nested = await composite([
      source(field, [
        { value: 0.25, color: RED },
        { value: 0.75, color: RED },
      ]),
    ]);
    expect(Math.abs(pixel(nested, SIZE / 2, SIZE / 2)[3]! - shells(4, 128 / 255))).toBeLessThanOrEqual(3);
    // At x = 0.5 the inner sphere (radius 0.225) is missed and the outer one (0.675) is not.
    const atHalf = pixel(nested, (SIZE * 3) / 4, SIZE / 2)[3]!;
    expect(Math.abs(atHalf - shells(2, 128 / 255))).toBeLessThanOrEqual(3);

    // Red's inner shell inside blue's outer one: blue is met first, on both sides of the centre.
    const two = await composite([source(field, [{ value: 0.75, color: RED }]), source(field, [{ value: 0.25, color: BLUE }])]);
    const [r, , b, a] = pixel(two, SIZE / 2, SIZE / 2);
    expect(Math.abs(a! - shells(4, 128 / 255))).toBeLessThanOrEqual(3);
    expect(b!).toBeGreaterThan(r!);
    field.destroy();
  });

  it("draws each view inside its own rectangle", async () => {
    const device = await getDevice();
    const field = await radialField(device);
    const left: CompositorView = { viewProjectionMatrix: ORTHO, rect: [0, 0, SIZE / 2, SIZE] };
    const bytes = await composite([source(field, [{ value: 0.5, color: RED }])], 1, [left]);
    // The left half's centre sees the sphere's centre; the right half is untouched.
    expect(Math.abs(pixel(bytes, SIZE / 4, SIZE / 2)[3]! - shells(2, 128 / 255))).toBeLessThanOrEqual(2);
    expect(pixel(bytes, (SIZE * 3) / 4, SIZE / 2)).toEqual([0, 0, 0, 0]);
    field.destroy();
  });

  it("previews at a lower resolution, stretched over the target", async () => {
    const device = await getDevice();
    const field = await radialField(device);
    const levels = [{ value: 0.5, color: RED }];
    const [full, half, halfCut] = await Promise.all([
      composite([source(field, levels)]),
      composite([source(field, levels)], 1, [WHOLE], 0.5),
      composite([source(field, levels)], depthAt(0), [WHOLE], 0.5),
    ]);
    const alpha = (bytes: Uint8Array, x: number, y: number) => pixel(bytes, x, y)[3]!;
    // The same shells where the field is smooth, nothing past it, and the depth still ends the line.
    expect(Math.abs(alpha(half, SIZE / 2, SIZE / 2) - alpha(full, SIZE / 2, SIZE / 2))).toBeLessThanOrEqual(3);
    expect(pixel(half, 2, 2)).toEqual([0, 0, 0, 0]);
    expect(Math.abs(alpha(halfCut, SIZE / 2, SIZE / 2) - shells(1, 128 / 255))).toBeLessThanOrEqual(3);
    // Covering the same disc: total opacity within 5% of the full-resolution draw.
    const total = (bytes: Uint8Array) => bytes.reduce((sum, v, i) => (i % 4 === 3 ? sum + v : sum), 0);
    expect(Math.abs(total(half) / total(full) - 1)).toBeLessThan(0.05);

    // A view's preview stays in its own rectangle.
    const left: CompositorView = { viewProjectionMatrix: ORTHO, rect: [0, 0, SIZE / 2, SIZE] };
    const halfLeft = await composite([source(field, levels)], 1, [left], 0.5);
    expect(Math.abs(alpha(halfLeft, SIZE / 4, SIZE / 2) - shells(2, 128 / 255))).toBeLessThanOrEqual(3);
    expect(pixel(halfLeft, (SIZE * 3) / 4, SIZE / 2)).toEqual([0, 0, 0, 0]);
    field.destroy();
  });

  it("skips empty bricks without losing a shell that leans into one", async () => {
    const device = await getDevice();
    // Bricks are 8 voxels. Voxel x = 7 ends brick 0 and its shell at 0.15 reaches into brick 1;
    // voxel x = 24 starts brick 3 and its shell reaches back into brick 2. Both sit mid-brick in z.
    // Columns 16 and 47 look down grid x = 8.25 and 23.75, inside the neighbouring bricks, whose own
    // voxels are all 0; row 48 looks down grid y = 7.75. There each field rises to 0.19: two walls.
    const field = hotVoxels(device, [
      [7, 7, 4],
      [24, 7, 4],
    ]);
    const bytes = await composite([source(field, [{ value: 0.15, color: RED }])]);
    expect(Math.abs(pixel(bytes, 16, 48)[3]! - shells(2, 128 / 255))).toBeLessThanOrEqual(3);
    expect(Math.abs(pixel(bytes, 47, 48)[3]! - shells(2, 128 / 255))).toBeLessThanOrEqual(3);
    expect(pixel(bytes, 32, 20)).toEqual([0, 0, 0, 0]);
    field.destroy();
  });

  it("finds the face of a box the line enters after a jump", async () => {
    const device = await getDevice();
    // An empty box over everything, and a box over z < 0 that is 1 throughout: its level 0.5 is its
    // faces. The line crosses the empty box's bricks, jumps to the second box, and meets two walls.
    const empty = upload(device, new Float32Array(N * N * N));
    const ones = upload(device, new Float32Array(N * N * (N / 2)).fill(1));
    const bytes = await composite([
      source(empty, [{ value: 0.5, color: BLUE }]),
      { ...source(ones, [{ value: 0.5, color: RED }]), dims: [N, N, N / 2] },
    ]);
    expect(Math.abs(pixel(bytes, SIZE / 2, SIZE / 2)[3]! - shells(2, 128 / 255))).toBeLessThanOrEqual(2);
    empty.destroy();
    ones.destroy();
  });

  it("packs fields that share a box, and marches boxes that differ", async () => {
    const device = await getDevice();
    const field = await radialField(device);
    const empty = upload(device, new Float32Array(N * N * N));
    const coarse = await radialField(device, 16);
    const red = [{ value: 0.5, color: RED }];
    // The third field of a shared box: its brick ranges are in the second texel.
    const third = await composite([source(empty, [{ value: 0.5, color: BLUE }]), source(empty, []), source(field, red)]);
    const [r, , b, a] = pixel(third, SIZE / 2, SIZE / 2);
    expect(Math.abs(a! - shells(2, 128 / 255))).toBeLessThanOrEqual(2);
    expect(b!).toBe(0);
    expect(Math.abs(r! - a!)).toBeLessThanOrEqual(2);
    // A second box, coarser, around the same sphere: four walls on the centre line.
    const two = await composite([source(field, red), { ...source(coarse, red), dims: [16, 16, 16], voxel: 2 / 16 }]);
    expect(Math.abs(pixel(two, SIZE / 2, SIZE / 2)[3]! - shells(4, 128 / 255))).toBeLessThanOrEqual(3);
    for (const buffer of [field, empty, coarse]) buffer.destroy();
  });

  it("reads back the first shell under a pixel, else the opaque surface", async () => {
    const device = await getDevice();
    const field = await radialField(device);
    // Red's inner sphere (radius 0.225) inside blue's outer one (0.675), one field each.
    const sources = [source(field, [{ value: 0.75, color: RED }]), source(field, [{ value: 0.25, color: BLUE }])];
    const read = async (depth: number, resolution: number, pixels: [number, number][]) => {
      let points: (CompositorPoint | null)[] = [];
      await composite(sources, depth, [WHOLE], resolution, async (c) => {
        points = await Promise.all(pixels.map(([x, y]) => c.readPoint(x + 0.5, y + 0.5)));
      });
      return points;
    };
    const [centre, corner] = await read(1, 1, [
      [32, 32],
      [2, 2],
    ]);
    // Looking down -z from the near plane: blue's sphere is met first, at z = +0.675.
    expect(centre?.shell).toEqual({ source: 1, level: 0 });
    expect(Math.abs(centre!.position[2] - 0.675)).toBeLessThan(0.04);
    expect(Math.abs(centre!.position[0] - 0.0156)).toBeLessThan(0.001);
    expect(Math.abs(centre!.position[1] + 0.0156)).toBeLessThan(0.001);
    expect(corner).toBeNull();
    // Something opaque in front of both spheres: its surface, no shell.
    const [front] = await read(depthAt(0.8), 1, [[32, 32]]);
    expect(front?.shell).toBeUndefined();
    expect(Math.abs(front!.position[2] - 0.8)).toBeLessThan(1e-3);
    // A preview reads its own (coarser) pixels.
    const [preview] = await read(1, 0.5, [[32, 32]]);
    expect(preview?.shell).toEqual({ source: 1, level: 0 });
    expect(Math.abs(preview!.position[2] - 0.675)).toBeLessThan(0.04);
    field.destroy();
  });
});
