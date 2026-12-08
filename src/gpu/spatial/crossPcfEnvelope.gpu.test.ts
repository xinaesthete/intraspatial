import { describe, expect, it } from "vite-plus/test";
import { polygonDomain, rectDomain as rectDomainOf } from "#src/spatial/domain";
import { mulberry32 } from "#src/spatial/kernelAnalysis";
import { crossPCFEnvelope, crossPCFEnvelopeRunner, type PcfEnvelopeParams } from "#src/spatial/pcfEnvelope";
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

describe("crossPCFEnvelopeGpu — edge cases the CPU runner defines", () => {
  it("keeps an anchor on the closed max edge where it is under the torus", async () => {
    const a: CellCloud = { xs: [100, 30], ys: [50, 30] };
    const b: CellCloud = { xs: [99, 70], ys: [50, 70] };
    const p: PcfEnvelopeParams = {
      bbox: [0, 0, 100, 100],
      rMax: 2,
      nBins: 2,
      shifts: Array.from({ length: 19 }, (_, s) => [s * 5 + 1, s * 3 + 2] as [number, number]),
    };
    const cpu = cpuCurves(a, b, p);
    const gpu = await crossPCFEnvelopeGpu(a, b, p);
    expect(cpu.observed[0]! + cpu.observed[1]!).toBeGreaterThan(0);
    expect(relDiff([cpu.observed], [gpu.observed])).toBeLessThan(1e-6);
  });

  it("does not saturate a huge edge-correction weight", async () => {
    // Eroded to a 1×1 square, one bin of radius 200: the clipped area is 1, a ratio of ~125,664.
    const a: CellCloud = { xs: [1.2], ys: [1.5] };
    const b: CellCloud = { xs: [1.8], ys: [1.5] };
    const p: PcfEnvelopeParams = {
      domain: rectDomainOf([0, 0, 3, 3]),
      rMax: 200,
      nBins: 1,
      shift: { edge: "erode", maxShift: 1 },
      shifts: Array.from({ length: 19 }, () => [0, 0] as [number, number]),
    };
    const cpu = cpuCurves(a, b, p);
    const gpu = await crossPCFEnvelopeGpu(a, b, p);
    expect(cpu.observed[0]!).toBeCloseTo(1, 6);
    expect(gpu.observed[0]!).toBeCloseTo(1, 3);
  });

  it("keeps full precision on ordinary weights when another bin's weight is huge", async () => {
    // The outer bin's annulus is clipped to a sliver (ratio near 2^32 under a shared scale); the
    // pair sits in the inner bin, whose weight must not lose precision for it.
    const a: CellCloud = { xs: [0.5], ys: [0.133929596215561] };
    const b: CellCloud = { xs: [0.5], ys: [0.5] };
    const p: PcfEnvelopeParams = {
      bbox: [0, 0, 1, 1],
      rMax: 2,
      nBins: 2,
      edgeCorrected: true,
      shifts: Array.from({ length: 19 }, () => [0, 0] as [number, number]),
    };
    const cpu = cpuCurves(a, b, p);
    const gpu = await crossPCFEnvelopeGpu(a, b, p);
    expect(Math.abs(gpu.observed[0]! - cpu.observed[0]!) / cpu.observed[0]!).toBeLessThan(1e-4);
  });

  it("promotes a weight whose rounded payload overflows its tier", async () => {
    // Clipped area 1 and π·rMax² just under 2^14: ratio·2^16 rounds up to 2^30.
    const a: CellCloud = { xs: [0.5], ys: [0.5] };
    const b: CellCloud = { xs: [0.6], ys: [0.5] };
    const p: PcfEnvelopeParams = {
      bbox: [0, 0, 1, 1],
      rMax: 72.21626669190894,
      nBins: 1,
      edgeCorrected: true,
      shifts: Array.from({ length: 19 }, () => [0, 0] as [number, number]),
    };
    const cpu = cpuCurves(a, b, p);
    const gpu = await crossPCFEnvelopeGpu(a, b, p);
    expect(cpu.observed[0]!).toBeCloseTo(1, 6);
    expect(gpu.observed[0]!).toBeCloseTo(1, 3);
  });

  it("decides observed membership on world coordinates, with a non-zero origin", async () => {
    // Eroded window starts at x = 10; the stray B sits one ulp below it. (x + 100) − 100 rounds to 10.
    const justOutside = 9.999999999999998;
    const a: CellCloud = { xs: [10.5], ys: [50] };
    const b: CellCloud = { xs: [justOutside, 80], ys: [50, 50] };
    const p: PcfEnvelopeParams = {
      domain: rectDomainOf([-100, -100, 300, 300]),
      rMax: 4,
      nBins: 2,
      shift: { edge: "erode", maxShift: 110 },
      shifts: Array.from({ length: 19 }, () => [0, 0] as [number, number]),
    };
    const cpu = cpuCurves(a, b, p);
    const gpu = await crossPCFEnvelopeGpu(a, b, p);
    expect(cpu.result.nB).toBe(1);
    expect(gpu.nB).toBe(1);
    expect(gpu.observed[0]).toBe(0);
  });

  it("forwards roiArea, refuses a self-pair, an empty eroded A and a fractional batch", async () => {
    const rnd = mulberry32(21);
    const a = clusters(10, 5, 5, 100, rnd).cloud;
    const b = clusters(10, 5, 5, 100, rnd).cloud;
    const p: PcfEnvelopeParams = {
      bbox: [0, 0, 100, 100],
      roiArea: 20000,
      rMax: 10,
      nBins: 2,
      shifts: Array.from({ length: 19 }, () => [rnd() * 100, rnd() * 100] as [number, number]),
    };
    expect(relDiff([cpuCurves(a, b, p).observed], [(await crossPCFEnvelopeGpu(a, b, p)).observed])).toBeLessThan(1e-3);
    await expect(crossPCFEnvelopeGpu(a, a, p)).rejects.toThrow(/same population/);
    await expect(
      crossPCFEnvelopeGpu({ xs: [1], ys: [50] }, b, {
        bbox: [0, 0, 100, 100],
        rMax: 10,
        nBins: 2,
        shift: { edge: "erode", maxShift: 20 },
        simulations: 19,
      }),
    ).rejects.toThrow(/no A cells/);
    const noB: PcfEnvelopeParams = { bbox: [0, 0, 100, 100], rMax: 10, nBins: 2, shift: { edge: "erode", maxShift: 20 }, simulations: 19 };
    await expect(crossPCFEnvelopeGpu({ xs: [50], ys: [50] }, { xs: [1], ys: [50] }, noB)).rejects.toThrow(/no B cells/);
    expect(() => crossPCFEnvelope({ xs: [50], ys: [50] }, { xs: [1], ys: [50] }, noB)).toThrow(/no B cells/);
    await expect(
      crossPCFMatrixEnvelopeGpu(
        { xs: [1, 2], ys: [1, 2], typeId: [0, 1] },
        { bbox: [0, 0, 10, 10], rMax: 2, nBins: 2, simulations: 19, simsPerBatch: 1.5 },
      ),
    ).rejects.toThrow(/positive integer/);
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
