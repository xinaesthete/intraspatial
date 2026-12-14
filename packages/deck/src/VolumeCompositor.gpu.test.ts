// The volume compositor's march, drawn on Dawn into a small target over a depth texture cleared to a
// chosen depth. The view is orthographic, so a pixel's line of sight is a straight line along z and
// what it should meet is known exactly: a radial field around the origin, whose levels are spheres.
import { getDevice, readBackBytes } from "../../../src/gpu/device";
import { describe, expect, it } from "vite-plus/test";
import { BrickAtlas, type BrickId } from "./BrickAtlas";
import {
  type CompositorLeftOut,
  type CompositorOptions,
  type CompositorPoint,
  type CompositorView,
  type DenseFieldSource,
  type ImageChannel,
  type ImageVolumeSource,
  VolumeCompositor,
  type VolumeSource,
} from "./VolumeCompositor";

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
  sources: VolumeSource[],
  depth = 1,
  views: CompositorView[] = [WHOLE],
  resolution = 1,
  /** Asked after the draw, before the compositor is destroyed. */
  read?: (compositor: VolumeCompositor) => Promise<void>,
  options: CompositorOptions = {},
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
  compositor.draw({ color, depth: depthTexture }, views, sources, { shading: 0, resolution, ...options });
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

/** An image over the same [-1, 1]³ as the fields: level 0 is N³ voxels in 8³ bricks (4³ of them), level
 *  1 is half as fine (2³ bricks). Each brick filled with one value per channel, or one per voxel of
 *  its level along x. */
function imageAtlas(device: GPUDevice, channels: number, bricks: [BrickId, number[] | ((x: number) => number)][]): BrickAtlas {
  const atlas = new BrickAtlas(device, { dims: [N, N, N], levels: 2, brick: [8, 8, 8], channels, slots: [4, 4, 5] });
  for (const [id, values] of bricks) {
    const data = new Float32Array(512 * channels);
    for (let i = 0; i < data.length; i++)
      data[i] = typeof values === "function" ? values(id.x * 8 + ((i / channels) % 8)) : values[i % channels]!;
    expect(atlas.put(id, data, [8, 8, 8])).toBe(true);
  }
  return atlas;
}

/** Every brick of a level: 4³ at level 0, 2³ at level 1. */
function everyBrick(level: number): BrickId[] {
  const n = 4 >> level;
  const ids: BrickId[] = [];
  for (let z = 0; z < n; z++) for (let y = 0; y < n; y++) for (let x = 0; x < n; x++) ids.push({ level, x, y, z });
  return ids;
}

const image = (atlas: BrickAtlas, channels: ImageChannel[]): ImageVolumeSource => ({
  atlas,
  origin: [-1, -1, -1],
  voxel: [2 / N, 2 / N, 2 / N],
  channels,
});

/** Opacity of a length of full glow. */
const glow = (opacityTimesLength: number) => Math.round((1 - Math.exp(-opacityTimesLength)) * 255);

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

  it("draws nothing beyond the view's far plane", async () => {
    const device = await getDevice();
    const field = await radialField(device);
    const at = (z: number): DenseFieldSource => ({ ...source(field, [{ value: 0.5, color: RED }]), origin: [-1, -1, z] });
    // ORTHO's far plane is at z = -2: a box over z -5..-3 is past it, one over -1..1 inside.
    expect(pixel(await composite([at(-5)]), SIZE / 2, SIZE / 2)).toEqual([0, 0, 0, 0]);
    expect(pixel(await composite([at(-1)]), SIZE / 2, SIZE / 2)[3]).toBeGreaterThan(0);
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
    // A shell that does not show is not picked: red's, inside it, is.
    let behind: CompositorPoint | null = null;
    await composite([sources[0]!, source(field, [{ value: 0.25, color: [0, 0, 255, 0] }])], 1, [WHOLE], 1, async (c) => {
      behind = await c.readPoint(32.5, 32.5);
    });
    expect((behind as CompositorPoint | null)?.shell).toEqual({ source: 0, level: 0 });
    field.destroy();
  });

  it("glows and absorbs through an image, each channel in its colour, up to deck's depth", async () => {
    const device = await getDevice();
    // Channel 0 at 1 and channel 1 at 0.5 everywhere, both windowed 0..1.
    const atlas = imageAtlas(
      device,
      2,
      everyBrick(1).map((id) => [id, [1, 0.5]]),
    );
    atlas.show(everyBrick(1));
    const channels: ImageChannel[] = [
      { window: [0, 1], color: [255, 0, 0], opacity: 0.5 },
      { window: [0, 1], color: [0, 0, 255], opacity: 0.5 },
    ];
    // Through all 2 units: opacity 0.5 + 0.25 per unit, red twice as strong as blue.
    const [whole, half] = await Promise.all([composite([image(atlas, channels)]), composite([image(atlas, channels)], depthAt(0))]);
    const centre = pixel(whole, 32, 32);
    expect(Math.abs(centre[3]! - glow(1.5))).toBeLessThanOrEqual(2);
    expect(Math.abs(centre[0]! - Math.round((glow(1.5) * 2) / 3))).toBeLessThanOrEqual(2);
    expect(Math.abs(centre[2]! - Math.round(glow(1.5) / 3))).toBeLessThanOrEqual(2);
    expect(Math.abs(pixel(half, 32, 32)[3]! - glow(0.75))).toBeLessThanOrEqual(2);
    atlas.destroy();
  });

  it("draws each brick from its own slot, and a held ancestor where the brick is not yet held", async () => {
    const device = await getDevice();
    // Level 1 rising along x, from 1/32 at its first voxel to 31/32 at its last (16 of them); the
    // column of level-0 bricks (1, 1, z) at 0.5, and (2, 1, z) at 1.
    const column = (x: number, value: number): [BrickId, number[]][] => [0, 1, 2, 3].map((z) => [{ level: 0, x, y: 1, z }, [value]]);
    const atlas = imageAtlas(device, 1, [
      ...everyBrick(1).map((id): [BrickId, (x: number) => number] => [id, (x) => (Math.floor(x) + 0.5) / 16]),
      ...column(1, 0.5),
      ...column(2, 1),
    ]);
    atlas.show(everyBrick(0));
    const bytes = await composite([image(atlas, [{ window: [0, 1], color: [255, 255, 255], opacity: 1 }])]);
    // Brick x = 1 spans pixels 16–31 and y = 1 (world y -0.5..0) pixels 32–47.
    expect(Math.abs(pixel(bytes, 24, 40)[3]! - glow(1))).toBeLessThanOrEqual(2);
    expect(Math.abs(pixel(bytes, 40, 40)[3]! - glow(2))).toBeLessThanOrEqual(2);
    // Elsewhere level 1 stands in: pixel 8 is at world x -0.73, level 1's voxel 2.125, value 2.125/16.
    expect(Math.abs(pixel(bytes, 8, 8)[3]! - glow((2 * 2.125) / 16))).toBeLessThanOrEqual(2);
    atlas.destroy();
  });

  it("lets a stand-in go for a brick asked for, when a coarser one can stand in instead", async () => {
    const device = await getDevice();
    // Three slots: the coarsest brick, one at level 1 and one of its children.
    const atlas = new BrickAtlas(device, { dims: [N, N, N], levels: 3, brick: [8, 8, 8], channels: 1, slots: [3, 1, 1] });
    const brick = new Float32Array(512).fill(1);
    for (const id of [
      { level: 2, x: 0, y: 0, z: 0 },
      { level: 1, x: 0, y: 0, z: 0 },
      { level: 0, x: 0, y: 0, z: 0 },
    ])
      expect(atlas.put(id, brick, [8, 8, 8])).toBe(true);
    // Its sibling is asked for too: level 1 stands in for it, and is the only slot that can go.
    atlas.show([
      { level: 0, x: 0, y: 0, z: 0 },
      { level: 0, x: 1, y: 0, z: 0 },
    ]);
    expect(atlas.put({ level: 0, x: 1, y: 0, z: 0 }, brick, [8, 8, 8])).toBe(true);
    expect(atlas.has({ level: 1, x: 0, y: 0, z: 0 })).toBe(false);
    atlas.destroy();
  });

  it("skips dark bricks without losing the one that glows", async () => {
    const device = await getDevice();
    // One bright level-0 brick at (1, 1, 2) among dark ones, windowed so the dark ones do not glow.
    const atlas = imageAtlas(
      device,
      1,
      everyBrick(0).map((id): [BrickId, number[]] => [id, [id.x === 1 && id.y === 1 && id.z === 2 ? 1 : 0.05]]),
    );
    atlas.show(everyBrick(0));
    const bytes = await composite([image(atlas, [{ window: [0.1, 1], color: [255, 255, 255], opacity: 2 }])]);
    // The bright brick is half a unit deep.
    expect(Math.abs(pixel(bytes, 24, 40)[3]! - glow(1))).toBeLessThanOrEqual(2);
    expect(pixel(bytes, 8, 40)[3]).toBe(0);
    atlas.destroy();
  });

  it("jumps a region whole only where the brick asked for is the one drawn", async () => {
    const device = await getDevice();
    // Level 1 dark; of level 0, only (1, 1, 2) is held, and bright. The view asks for every level-0
    // brick, so the dark level-1 brick over (1, 1, 2) stands in for its other seven: its whole region
    // is not one entry, and a line from the near side must not jump it.
    const atlas = imageAtlas(device, 1, [
      ...everyBrick(1).map((id): [BrickId, number[]] => [id, [0.05]]),
      [{ level: 0, x: 1, y: 1, z: 2 }, [1]],
    ]);
    atlas.show(everyBrick(0));
    const bytes = await composite([image(atlas, [{ window: [0.1, 1], color: [255, 255, 255], opacity: 2 }])]);
    expect(Math.abs(pixel(bytes, 24, 40)[3]! - glow(1))).toBeLessThanOrEqual(2);
    expect(pixel(bytes, 8, 40)[3]).toBe(0);
    atlas.destroy();
  });

  it("mixes an image's glow with a field's shells, and reads back whichever is met first", async () => {
    const device = await getDevice();
    const field = await radialField(device);
    const read = async (opacity: number) => {
      const atlas = imageAtlas(
        device,
        1,
        everyBrick(1).map((id) => [id, [1]]),
      );
      atlas.show(everyBrick(1));
      let point: CompositorPoint | null = null;
      const sources: VolumeSource[] = [
        image(atlas, [{ window: [0, 1], color: [0, 255, 0], opacity }]),
        source(field, [{ value: 0.5, color: RED }]),
      ];
      const bytes = await composite(sources, 1, [WHOLE], 1, async (c) => {
        point = await c.readPoint(32.5, 32.5);
      });
      atlas.destroy();
      return { alpha: pixel(bytes, 32, 32)[3]!, point: point as CompositorPoint | null };
    };
    // Faint glow: the shell at z = 0.45 is met before the pixel is half opaque.
    const faint = await read(0.5);
    expect(Math.abs(faint.alpha - Math.round((1 - (1 - 128 / 255) ** 2 * Math.exp(-1)) * 255))).toBeLessThanOrEqual(3);
    expect(faint.point?.shell).toEqual({ source: 1, level: 0 });
    // Strong glow: half opaque after ln 2 / 4 of the line, at z = 1 - 0.173, before the shell.
    const strong = await read(4);
    expect(strong.point?.cloud).toEqual({ source: 0 });
    // Found within its step (here 0.0625 long), not at the step's end.
    expect(Math.abs(strong.point!.position[2] - (1 - Math.LN2 / 4))).toBeLessThan(0.005);
    field.destroy();
  });

  it("lets light through a thin slab and not a thick one, when light goes through shells", async () => {
    const device = await getDevice();
    // A slab with its face toward the viewer at z = 27: 4 voxels deep on the left half, 20 on the
    // right. Lit from straight behind, so light reaching the face has come through the slab.
    const data = new Float32Array(N * N * N);
    for (let z = 0; z < N; z++)
      for (let y = 0; y < N; y++) for (let x = 0; x < N; x++) if (z <= 27 && z >= (x < N / 2 ? 24 : 8)) data[x + N * (y + N * z)] = 1;
    const field = upload(device, data);
    const sources = [source(field, [{ value: 0.5, color: RED }])];
    const red = async (options: CompositorOptions) => {
      const bytes = await composite(sources, 1, [WHOLE], 1, undefined, options);
      return { thin: pixel(bytes, 16, 32)[0]!, thick: pixel(bytes, 48, 32)[0]! };
    };
    const off = await red({});
    expect(Math.abs(off.thin - off.thick)).toBeLessThanOrEqual(2);
    const lit = await red({ scatter: 4, light: [0, 0, -1] });
    expect(lit.thin).toBeGreaterThan(lit.thick + 20);
    // Lit from the viewer's side instead, the near face of the thick slab is in full light (its far
    // face, seen through it, is the one the slab now darkens).
    const front = await red({ scatter: 4, light: [0, 0, 1] });
    expect(front.thick).toBeGreaterThan(lit.thick + 20);
    field.destroy();
  });

  it("takes a fine field's step inside a coarse glowing image, so a narrow shell is not stepped over", async () => {
    const device = await getDevice();
    // A field twice as fine as the image's level 1, with one hot voxel: above 0.5 only within a
    // quarter of the image's step of it, on the line through the middle pixel.
    const n = 2 * N;
    const data = new Float32Array(n * n * n);
    // (Screen y runs down: the middle pixel's line is through voxel row n/2 - 1.)
    // Its depth is one the image's steps pass over, without the fix (checked).
    data[n / 2 + n * (n / 2 - 1 + n * (n / 2 + 2))] = 1;
    const field = upload(device, data);
    const hot: DenseFieldSource = { field, dims: [n, n, n], origin: [-1, -1, -1], voxel: 2 / n, levels: [{ value: 0.5, color: RED }] };
    const atlas = imageAtlas(
      device,
      1,
      everyBrick(1).map((id) => [id, [1]]),
    );
    atlas.show(everyBrick(1));
    const faint = image(atlas, [{ window: [0, 1], color: [0, 255, 0], opacity: 0.05 }]);
    const shellUnder = async (sources: VolumeSource[]) => {
      let point: CompositorPoint | null = null;
      await composite(sources, 1, [WHOLE], 1, async (c) => {
        point = await c.readPoint(SIZE / 2 + 0.5, SIZE / 2 + 0.5);
      });
      return (point as CompositorPoint | null)?.shell;
    };
    expect(await shellUnder([hot])).toEqual({ source: 0, level: 0 });
    expect(await shellUnder([faint, hot])).toEqual({ source: 1, level: 0 });
    atlas.destroy();
    field.destroy();
  });

  it("counts what a draw leaves out: fields past four, levels past eight, images past one", async () => {
    const device = await getDevice();
    const field = await radialField(device);
    const atlas = imageAtlas(
      device,
      1,
      everyBrick(1).map((id) => [id, [1]]),
    );
    atlas.show(everyBrick(1));
    const glow = image(atlas, [{ window: [0, 1], color: [0, 255, 0], opacity: 1 }]);
    const shells = (n: number) =>
      source(
        field,
        Array.from({ length: n }, (_, i) => ({ value: 0.1 + 0.1 * i, color: RED })),
      );
    let leftOut: CompositorLeftOut | null = null;
    await composite([glow, shells(3), shells(3), shells(3), shells(3), shells(1), glow], 1, [WHOLE], 1, async (c) => {
      leftOut = c.leftOut;
    });
    expect(leftOut).toEqual({ fields: 1, levels: 4, images: 1 });
    await composite([shells(2)], 1, [WHOLE], 1, async (c) => {
      leftOut = c.leftOut;
    });
    expect(leftOut).toEqual({ fields: 0, levels: 0, images: 0 });
    atlas.destroy();
    field.destroy();
  });

  it("gives a glow that never passes half opaque the point its light comes from", async () => {
    const device = await getDevice();
    const atlas = imageAtlas(
      device,
      1,
      everyBrick(1).map((id) => [id, [1]]),
    );
    atlas.show(everyBrick(1));
    let point: CompositorPoint | null = null;
    // Even glow, sigma 0.25, along the line from z = 1 to -1: 1 - e^-0.5 = 0.39 opaque, its light
    // from s = ((1 - e^-0.5) / sigma - 2 e^-0.5) / (1 - e^-0.5) = 0.917 in.
    const bytes = await composite([image(atlas, [{ window: [0, 1], color: [0, 255, 0], opacity: 0.25 }])], 1, [WHOLE], 1, async (c) => {
      point = await c.readPoint(32.5, 32.5);
    });
    atlas.destroy();
    expect(Math.abs(pixel(bytes, 32, 32)[3]! - Math.round((1 - Math.exp(-0.5)) * 255))).toBeLessThanOrEqual(3);
    const got = point as CompositorPoint | null;
    expect(got?.cloud).toEqual({ source: 0 });
    expect(Math.abs(got!.position[2] - (1 - 0.917))).toBeLessThan(0.01);
  });
});
