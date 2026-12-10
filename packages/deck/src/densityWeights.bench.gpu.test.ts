// What a DensityLayer filter step costs at 1M and 10M points: the host work and upload of the old
// path (packPoints repacks [x, y, w] for every row and scans the weighted bounds, then uploads all of
// it) against a weights-only update (upload the weights alone, or nothing for a host GPUBuffer), and
// the splat each then runs, timed to `onSubmittedWorkDone`. Same shape as `bench-grid-index.ts`.
//
// The filter keeps a quarter of the rows (weight 1), the rest 0 — MDV's brushed-filter case.
//
// A vitest file rather than a tsx script because the splat's de-pad kernel is TGSL ("use gpu"), which
// only the vite plugin transpiles. Skipped unless asked for:
//
//   pnpm bench:density-weights

import { it } from "vite-plus/test";
import { getDevice } from "../../../src/gpu/device";
import { splatDensityResident } from "../../../src/gpu/spatial/splatDensity";
import { packPoints } from "./packPoints";

const SIZES = [1_000_000, 10_000_000];
const GRID = 1024;

function median(xs: number[]): number {
  const sorted = [...xs].sort((a, b) => a - b);
  return sorted[Math.floor(sorted.length / 2)] ?? Number.NaN;
}

async function timeIt(reps: number, warm: number, fn: () => Promise<unknown>) {
  for (let i = 0; i < warm; i++) await fn();
  const ts: number[] = [];
  for (let i = 0; i < reps; i++) {
    const t0 = performance.now();
    await fn();
    ts.push(performance.now() - t0);
  }
  return median(ts);
}

async function main() {
  const device = await getDevice();
  const ms = (t: number) => `${t.toFixed(1)} ms`.padStart(10);
  console.log(`Medians of 5 after 1 warm-up. ${GRID}² grid, σ = 2 cells, a quarter of the rows weighted 1.`);
  console.log("n           old: pack+upload  new: upload w  old splat  new splat");
  for (const n of SIZES) {
    const x = new Float32Array(n);
    const y = new Float32Array(n);
    const w = new Float32Array(n);
    for (let i = 0; i < n; i++) {
      x[i] = Math.random();
      y[i] = Math.random();
      w[i] = i % 4 === 0 ? 1 : 0;
    }
    const usage = GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_DST;
    const xywBuf = device.createBuffer({ size: n * 12, usage });
    const xyBuf = device.createBuffer({ size: n * 8, usage });
    const wBuf = device.createBuffer({ size: n * 4, usage });
    const xy = new Float32Array(n * 2);
    for (let i = 0; i < n; i++) {
      xy[2 * i] = x[i]!;
      xy[2 * i + 1] = y[i]!;
    }
    device.queue.writeBuffer(xyBuf, 0, xy);
    const field = device.createBuffer({ size: GRID * GRID * 4, usage: GPUBufferUsage.STORAGE });
    const plan = { width: GRID, height: GRID, sigma: 2 / GRID, bbox: [0, 0, 1, 1] as [number, number, number, number], device };

    const oldHost = await timeIt(5, 1, async () => {
      const { xyw } = packPoints(x, y, w);
      device.queue.writeBuffer(xywBuf, 0, xyw);
      await device.queue.onSubmittedWorkDone();
    });
    const newHost = await timeIt(5, 1, async () => {
      device.queue.writeBuffer(wBuf, 0, w);
      await device.queue.onSubmittedWorkDone();
    });
    const oldSplat = await timeIt(5, 1, async () => {
      await splatDensityResident(xywBuf, n, field, { ...plan, stride: 3 });
      await device.queue.onSubmittedWorkDone();
    });
    const newSplat = await timeIt(5, 1, async () => {
      await splatDensityResident(xyBuf, n, field, { ...plan, stride: 2, weights: wBuf });
      await device.queue.onSubmittedWorkDone();
    });
    console.log(`${String(n).padEnd(12)}${ms(oldHost).padEnd(18)}${ms(newHost).padEnd(15)}${ms(oldSplat)} ${ms(newSplat)}`);
    for (const b of [xywBuf, xyBuf, wBuf, field]) b.destroy();
  }
}

it.runIf(process.env.BENCH_DENSITY_WEIGHTS)("DensityLayer filter-step cost", main, 600_000);
