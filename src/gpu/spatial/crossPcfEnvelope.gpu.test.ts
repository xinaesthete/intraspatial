import { describe, expect, it } from "vite-plus/test";
import { polygonDomain } from "#src/spatial/domain";
import { mulberry32 } from "#src/spatial/kernelAnalysis";
import { crossPCFEnvelopeRunner, type PcfEnvelopeParams } from "#src/spatial/pcfEnvelope";
import type { CellCloud } from "#src/spatial/tcm";
import { crossPCFEnvelopeGpu, crossPCFMatrixEnvelopeGpu } from "./crossPcfEnvelope";

// The GPU computes the same null curves as the CPU runner, given the same shifts. The only
// differences allowed are f32 positions (a pair within an ulp of a bin edge or of the window edge
// can classify differently, as in crossPcf.gpu.test.ts) and the 16.16 weight quantisation (≤ 2^-17
// relative). Small point counts, aggregated assertions: see the note in crossPcf.gpu.test.ts.

function clusters(
  nParents: number,
  per: number,
  spread: number,
  extent: number,
  rnd: () => number,
  parents?: number[],
): { cloud: CellCloud; parents: number[] } {
  // Parents kept a spread away from the edge so every cell is inside the window: a stray outside a
  // bare bbox is folded onto the torus for both roles here, but only for B by the CPU runner.
  const ps = parents ?? Array.from({ length: 2 * nParents }, () => spread + rnd() * (extent - 2 * spread));
  const xs: number[] = [];
  const ys: number[] = [];
  for (let p = 0; p < ps.length / 2; p++) {
    for (let k = 0; k < per; k++) {
      xs.push(ps[2 * p]! + (rnd() - 0.5) * 2 * spread);
      ys.push(ps[2 * p + 1]! + (rnd() - 0.5) * 2 * spread);
    }
  }
  return { cloud: { xs, ys }, parents: ps };
}

/** Largest |Δ| relative to the largest |value|, over every curve. */
function relDiff(a: readonly Float64Array[], b: readonly Float64Array[]): number {
  let worst = 0;
  let peak = 1e-12;
  for (let s = 0; s < a.length; s++) {
    for (let k = 0; k < a[s]!.length; k++) {
      worst = Math.max(worst, Math.abs(a[s]![k]! - b[s]![k]!));
      peak = Math.max(peak, Math.abs(a[s]![k]!));
    }
  }
  return worst / peak;
}

function cpuCurves(a: CellCloud, b: CellCloud, p: PcfEnvelopeParams) {
  const run = crossPCFEnvelopeRunner(a, b, p);
  run.step(run.total);
  return { observed: run.observed, simulated: [...run.simulated], result: run.finish() };
}

const L_RING: [number, number][] = [
  [0, 0],
  [300, 0],
  [300, 120],
  [120, 120],
  [120, 300],
  [0, 300],
];

describe("crossPCFEnvelopeGpu — parity with the CPU runner", () => {
  it("torus shift, edge-corrected, on a rect", async () => {
    const rnd = mulberry32(3);
    const a = clusters(15, 8, 6, 200, rnd).cloud;
    const b = clusters(15, 8, 6, 200, rnd).cloud;
    const shifts: [number, number][] = Array.from({ length: 19 }, () => [rnd() * 200, rnd() * 200]);
    const p: PcfEnvelopeParams = { bbox: [0, 0, 200, 200], rMax: 30, nBins: 6, edgeCorrected: true, shifts };
    const cpu = cpuCurves(a, b, p);
    const gpu = await crossPCFEnvelopeGpu(a, b, p);
    expect(relDiff([cpu.observed], [gpu.observed])).toBeLessThan(1e-3);
    // The GPU wrapper's envelope is ranked from its own curves; the bands must agree.
    expect(relDiff([cpu.result.envelope.lo, cpu.result.envelope.hi], [gpu.envelope.lo, gpu.envelope.hi])).toBeLessThan(1e-3);
    expect(gpu.envelope.p).toBeCloseTo(cpu.result.envelope.p, 9);
    expect(gpu.window.edge).toBe("torus");
  });

  it("eroded-window shift on a concave polygon", async () => {
    const rnd = mulberry32(4);
    const a = clusters(30, 6, 5, 300, rnd).cloud;
    const b = clusters(30, 6, 5, 300, rnd).cloud;
    const shifts: [number, number][] = Array.from({ length: 19 }, () => {
      const r = 25 * Math.sqrt(rnd());
      const t = 2 * Math.PI * rnd();
      return [r * Math.cos(t), r * Math.sin(t)];
    });
    const p: PcfEnvelopeParams = {
      domain: polygonDomain(L_RING),
      rMax: 15,
      nBins: 5,
      shift: { edge: "erode", maxShift: 25, pixel: 2 },
      shifts,
    };
    const cpu = cpuCurves(a, b, p);
    const gpu = await crossPCFEnvelopeGpu(a, b, p);
    expect(gpu.nA).toBe(cpu.result.nA);
    expect(gpu.nB).toBe(cpu.result.nB);
    expect(relDiff([cpu.observed], [gpu.observed])).toBeLessThan(1e-3);
    expect(relDiff([cpu.result.envelope.lo, cpu.result.envelope.hi], [gpu.envelope.lo, gpu.envelope.hi])).toBeLessThan(1e-3);
    expect(gpu.window.caveat).toMatch(/Eroded-window/);
  });
});

describe("crossPCFMatrixEnvelopeGpu", () => {
  it("each ordered pair is the single-pair null with the partner's shifts, and runs reproduce exactly", async () => {
    const rnd = mulberry32(9);
    const shared = clusters(12, 6, 6, 200, rnd);
    const parts = [shared.cloud, clusters(12, 6, 6, 200, rnd, shared.parents).cloud, clusters(12, 6, 6, 200, rnd).cloud];
    const xs: number[] = [];
    const ys: number[] = [];
    const typeId: number[] = [];
    parts.forEach((c, t) => {
      xs.push(...c.xs);
      ys.push(...c.ys);
      for (let i = 0; i < c.xs.length; i++) typeId.push(t * 10); // ids need not be dense
    });
    const N = 3;
    const S = 59;
    const shifts = Float64Array.from({ length: S * N * 2 }, () => rnd() * 200);
    const p = { bbox: [0, 0, 200, 200] as const, rMax: 25, nBins: 5, edgeCorrected: true, shifts, keepCurves: true, simsPerBatch: 7 };
    const one = await crossPCFMatrixEnvelopeGpu({ xs, ys, typeId }, p);
    expect(one.types).toEqual([0, 10, 20]);

    // Pair (2 → 1): type 2 anchors fixed, type 1 shifted by its own column of shifts.
    const cpu = cpuCurves(parts[2]!, parts[1]!, {
      bbox: [0, 0, 200, 200],
      rMax: 25,
      nBins: 5,
      edgeCorrected: true,
      shifts: Array.from({ length: S }, (_, s) => [shifts[(s * N + 1) * 2]!, shifts[(s * N + 1) * 2 + 1]!] as [number, number]),
    });
    const total = S + 1;
    const base = (2 * N + 1) * total * 5;
    const gpuCurves = Array.from({ length: total }, (_, s) => one.curves!.subarray(base + s * 5, base + (s + 1) * 5));
    expect(relDiff([cpu.observed, ...cpu.simulated], gpuCurves)).toBeLessThan(1e-3);

    // Shared parents for types 0 and 1: their association is real and caught; the diagonal is not a test.
    expect(one.exits[0 * N + 1]).toBe(1);
    expect(Number.isNaN(one.p[0])).toBe(true);
    expect(one.q.filter((v) => !Number.isNaN(v)).length).toBe(N * (N - 1));

    const two = await crossPCFMatrixEnvelopeGpu({ xs, ys, typeId }, { ...p, simsPerBatch: 20 });
    expect([...two.curves!]).toEqual([...one.curves!]);
  });

  it("refuses the torus on a polygon", async () => {
    await expect(
      crossPCFMatrixEnvelopeGpu(
        { xs: [1, 2], ys: [1, 2], typeId: [0, 1] },
        { domain: polygonDomain(L_RING), rMax: 10, nBins: 2, simulations: 19 },
      ),
    ).rejects.toThrow(/rectangular/);
  });
});
