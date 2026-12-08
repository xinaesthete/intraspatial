// Times the shift-null envelope for a whole type matrix on the GPU against the CPU runner per pair.
// `pnpm tsx scripts/bench-pcf-envelope.ts [cells] [types] [simulations]`
import { crossPCFMatrixEnvelopeGpu } from "../src/gpu/spatial/crossPcfEnvelope";
import { mulberry32 } from "../src/spatial/kernelAnalysis";
import { crossPCFEnvelope } from "../src/spatial/pcfEnvelope";

const n = Number(process.argv[2] ?? 20000);
const N = Number(process.argv[3] ?? 10);
const S = Number(process.argv[4] ?? 99);
const rnd = mulberry32(1);
const side = 2000;
const xs = new Float64Array(n);
const ys = new Float64Array(n);
const typeId = new Int32Array(n);
for (let i = 0; i < n; i++) {
  xs[i] = rnd() * side;
  ys[i] = rnd() * side;
  typeId[i] = Math.floor(rnd() * N);
}
const p = { bbox: [0, 0, side, side] as const, rMax: 100, nBins: 20, edgeCorrected: true, simulations: S };

for (const shift of [{ edge: "torus" } as const, { edge: "erode", maxShift: 200 } as const]) {
  const t0 = performance.now();
  const gpu = await crossPCFMatrixEnvelopeGpu({ xs, ys, typeId }, { ...p, shift });
  const gpuMs = performance.now() - t0;
  // CPU: one pair, scaled to the N(N−1) ordered pairs the GPU did.
  const a = { xs: [] as number[], ys: [] as number[] };
  const b = { xs: [] as number[], ys: [] as number[] };
  for (let i = 0; i < n; i++) {
    const into = typeId[i] === 0 ? a : typeId[i] === 1 ? b : undefined;
    into?.xs.push(xs[i]!);
    into?.ys.push(ys[i]!);
  }
  const t1 = performance.now();
  crossPCFEnvelope(a, b, { ...p, shift });
  const cpuPair = performance.now() - t1;
  console.log(
    `${shift.edge}: ${n} cells, ${N} types, ${S} sims — GPU whole matrix ${gpuMs.toFixed(0)} ms (kernel+readback ${gpu.gpuMs.toFixed(0)} ms); ` +
      `CPU one pair ${cpuPair.toFixed(0)} ms, ×${N * (N - 1)} pairs ≈ ${((cpuPair * N * (N - 1)) / 1000).toFixed(1)} s`,
  );
}
process.exit(0);
