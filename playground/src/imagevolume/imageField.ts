// A dense field made from one channel of an image, for the compositor's shells: the image's coarsest
// level, resampled on the GPU onto cubes (the image's voxels are taller than they are wide) and
// softened by averaging eight samples around each cube's centre. A prototype's pass, in raw WGSL.

import type { DenseFieldSource } from "@intraspatial/deck";
import { chunkCounts, hostSamples } from "../../../src/datasource";
import type { SpatialDataVolume } from "../datasource/spatialDataVolume";

const RESAMPLE = /* wgsl */ `
@group(0) @binding(0) var<storage, read> src: array<f32>;
@group(0) @binding(1) var<storage, read_write> dst: array<f32>;
struct Params {
  srcDims: vec4<u32>,
  dstDims: vec4<u32>,
  /** A cube's edge in the source's voxels, along x, y, z. */
  scale: vec4<f32>,
};
@group(0) @binding(2) var<uniform> params: Params;

fn at(i: vec3<i32>) -> f32 {
  let c = clamp(i, vec3<i32>(0), vec3<i32>(params.srcDims.xyz) - vec3<i32>(1));
  return src[u32(c.x) + params.srcDims.x * (u32(c.y) + params.srcDims.y * u32(c.z))];
}

/** Between voxel centres, as a texture would filter. */
fn trilinear(g: vec3<f32>) -> f32 {
  let q = g - vec3<f32>(0.5);
  let i = vec3<i32>(floor(q));
  let f = q - floor(q);
  let x00 = mix(at(i), at(i + vec3<i32>(1, 0, 0)), f.x);
  let x10 = mix(at(i + vec3<i32>(0, 1, 0)), at(i + vec3<i32>(1, 1, 0)), f.x);
  let x01 = mix(at(i + vec3<i32>(0, 0, 1)), at(i + vec3<i32>(1, 0, 1)), f.x);
  let x11 = mix(at(i + vec3<i32>(0, 1, 1)), at(i + vec3<i32>(1, 1, 1)), f.x);
  return mix(mix(x00, x10, f.y), mix(x01, x11, f.y), f.z);
}

@compute @workgroup_size(4, 4, 4)
fn main(@builtin(global_invocation_id) id: vec3<u32>) {
  if (any(id >= params.dstDims.xyz)) {
    return;
  }
  let centre = (vec3<f32>(id) + vec3<f32>(0.5)) * params.scale.xyz;
  var sum = 0.0;
  for (var k = 0u; k < 8u; k = k + 1u) {
    let corner = vec3<f32>(f32(k & 1u), f32((k >> 1u) & 1u), f32((k >> 2u) & 1u)) - vec3<f32>(0.5);
    sum = sum + trilinear(centre + corner * params.scale.xyz);
  }
  dst[id.x + params.dstDims.x * (id.y + params.dstDims.y * id.z)] = sum / 8.0;
}
`;

export interface ImageField {
  readonly source: Omit<DenseFieldSource, "levels">;
  /** The coarsest level's values, sorted, for choosing levels. */
  readonly sorted: Float32Array;
}

/** The field of `volume`'s coarsest level. `voxel` is level 0's voxel edge along x, y, z. */
export async function imageField(
  device: GPUDevice,
  volume: SpatialDataVolume,
  origin: readonly [number, number, number],
  voxel: readonly [number, number, number],
): Promise<ImageField> {
  const level = volume.ms.levelCount - 1;
  const dims = volume.levelDims[level]!;
  const [nx, ny, nz] = chunkCounts(volume.ms, level);
  const [cx, cy, cz] = volume.ms.chunkShape;
  const host = new Float32Array(dims[0] * dims[1] * dims[2]);
  const reads = [];
  for (let z = 0; z < nz; z++) for (let y = 0; y < ny; y++) for (let x = 0; x < nx; x++) reads.push({ level, x, y, z });
  for (const tile of await Promise.all(reads.map((id) => volume.loader.getChunk(id)))) {
    const s = hostSamples(tile);
    const [tx, ty, tz] = tile.dims;
    const [ox, oy, oz] = [tile.id.x * cx, tile.id.y * cy, tile.id.z * cz];
    for (let z = 0; z < tz; z++)
      for (let y = 0; y < ty; y++)
        host.set(s.subarray((z * ty + y) * tx, (z * ty + y + 1) * tx), ((oz + z) * dims[1] + oy + y) * dims[0] + ox);
  }

  // Cubes as wide as the level's narrowest voxel, over the same extent. The level's voxel from its
  // real size (a pyramid's level need not be exactly half the one before).
  const levelVoxel = voxel.map((v, i) => (v * volume.ms.voxelDims0[i]!) / dims[i]!);
  const edge = Math.min(...levelVoxel);
  const out = dims.map((d, i) => Math.ceil((d * levelVoxel[i]!) / edge)) as [number, number, number];
  const buffer = (label: string, size: number, usage: number) => device.createBuffer({ label: `imagevolume:${label}`, size, usage });
  const src = buffer("source", host.byteLength, GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_DST);
  device.queue.writeBuffer(src, 0, host);
  const dst = buffer("field", out[0] * out[1] * out[2] * 4, GPUBufferUsage.STORAGE);
  const params = buffer("params", 48, GPUBufferUsage.UNIFORM | GPUBufferUsage.COPY_DST);
  const block = new ArrayBuffer(48);
  new Uint32Array(block, 0, 8).set([...dims, 0, ...out, 0]);
  new Float32Array(block, 32, 4).set([...levelVoxel.map((v) => edge / v), 0]);
  device.queue.writeBuffer(params, 0, block);
  const pipeline = device.createComputePipeline({
    label: "imagevolume:resample",
    layout: "auto",
    compute: { module: device.createShaderModule({ label: "imagevolume:resample", code: RESAMPLE }), entryPoint: "main" },
  });
  const encoder = device.createCommandEncoder({ label: "imagevolume:resample" });
  const pass = encoder.beginComputePass();
  pass.setPipeline(pipeline);
  pass.setBindGroup(
    0,
    device.createBindGroup({
      layout: pipeline.getBindGroupLayout(0),
      entries: [src, dst, params].map((b, binding) => ({ binding, resource: { buffer: b } })),
    }),
  );
  pass.dispatchWorkgroups(...(out.map((v) => Math.ceil(v / 4)) as [number, number, number]));
  pass.end();
  device.queue.submit([encoder.finish()]);
  src.destroy();
  params.destroy();
  return { source: { field: dst, dims: out, origin, voxel: edge }, sorted: host.sort() };
}

/** The value below which a share `p` (0–1) of `sorted` lies. */
export const quantile = (sorted: Float32Array, p: number): number =>
  sorted[Math.min(sorted.length - 1, Math.max(0, Math.round(p * (sorted.length - 1))))] ?? 0;
