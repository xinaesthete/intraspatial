// Shift-null envelopes for the cross-PCF on the GPU — every ordered type pair, every simulation, in
// one kernel. The statistics live in `src/spatial/pcfEnvelope.ts` (which nulls, why, and what the
// eroded window gives up) and `src/spatial/envelope.ts` (the global rank envelope); this file only
// makes the null curves fast enough to compute for the whole matrix while a user waits.
//
// ## One dispatch gives every pair's null
//
// In simulation s every TYPE b gets its own shift `v[s, b]`. The curve for the ordered pair (a, b)
// holds a's cells where they are and moves b's by `v[s, b]` — which is exactly one draw of the
// single-pair shift null for (a, b), and holds for every pair at once because a pair only ever
// moves its second member. So S simulations of the whole N×N matrix cost S matrix passes, not
// S·N² single-pair passes. The diagonal is skipped: moving a type against itself has no content
// for either null (the CPU runner refuses the self-pair for the same reason).
//
// Row s = 0 is the zero shift, so the observed curve comes out of the same kernel, the same
// window and the same weights as the null curves — the property the CPU header insists on.
//
// ## Thread layout
//
// One thread per (anchor, simulation). For each partner type b the thread looks up the 3×3
// neighbourhood of `a − v[s, b]` in b's slice of a (type, cell)-keyed CSR grid built once over the
// UNSHIFTED cells, shifts each candidate by `v[s, b]`, and applies the exact Euclidean test on the
// shifted coordinates (and, for the eroded window, the containment test). Under the torus the
// lookup wraps and the shifted coordinate wraps, but the distance is plain Euclidean on the
// shifted pattern — never a toroidal metric, which would be a different estimator from the
// observed one.
//
// ## The sums are integers, so the result is reproducible bit-for-bit
//
// Edge-corrected weights `1/A_k(x_a)` are per anchor and per bin, and core WGSL has no float
// atomics. Each weight is stored as the RATIO to the full annulus, `A_full / A_k(x_a) ≥ 1`, in
// 16.16 fixed point — or, for the rare large ratio (an annulus clipped to a sliver), on a coarser
// scale into a separate sum, so no weight is saturated or costs another precision — and accumulated into a 64-bit integer (two u32 words, carry propagated from
// the returned old value). Integer addition is associative, so the total does not depend on thread
// order: two runs give identical curves, which float atomics would not. The quantisation is at most
// 2^-15 relative per weight — well below the f32 bin-classification tolerance the parity
// tests already state for `crossPcf.ts`. Without edge correction every ratio is exactly 1 and the
// sums are exact pair counts.
//
// Normalisation, ρ_B per simulated pattern, and the ranking stay on the host in f64.
//
// ## Dimension
//
// The kernel is 2D (xy pairs, a 3×3 neighbourhood, annuli). The host side is laid out so a z
// coordinate is a stride and a 3×3×3 walk away — see `gridIndex.ts`, which already takes `dims: 3`.

import { type Domain, domainContains } from "#src/spatial/domain";
import { globalRankEnvelope } from "#src/spatial/envelope";
import { mulberry32 } from "#src/spatial/kernelAnalysis";
import type { LabelledCells } from "#src/spatial/pcf";
import {
  anchorWeights,
  discShift,
  type PcfEnvelopeParams,
  type PcfEnvelopeResult,
  type PcfEnvelopeWindow,
  type PcfShiftEdge,
  resolveEnvelopeWindow,
} from "#src/spatial/pcfEnvelope";
import { benjaminiHochberg } from "#src/spatial/quadratCorrelation";
import type { CellCloud } from "#src/spatial/tcm";
import { checkBindingSize, compileShader, deviceScoped, getDevice, MAX_WORKGROUPS_PER_DIM } from "../device";

const WG = 64;
/** Bins a thread can histogram in registers. */
export const MAX_ENVELOPE_BINS = 64;
const UNI_WORDS = 32;
const FIXED_ONE = 65536;

/**
 * Encodes an edge-correction weight ratio as a 2-bit tier and a 30-bit payload: tier 0 is
 * 16.16 fixed point, tier 1 whole units, tier 2 units of 2^16. The tier is chosen by the
 * *rounded* payload, so a ratio just under a boundary that rounds up to 2^30 moves to the next
 * tier instead of spilling into the tier bits. Throws past what tier 2 can hold (about 2^46).
 * @internal Exported for tests.
 */
export function encodeWeightRatio(ratio: number): number {
  const q0 = Math.round(ratio * FIXED_ONE);
  if (q0 < PAYLOAD_LIMIT) return q0;
  const q1 = Math.round(ratio);
  if (q1 < PAYLOAD_LIMIT) return (0x40000000 | q1) >>> 0;
  const q2 = Math.round(ratio / FIXED_ONE);
  if (q2 < PAYLOAD_LIMIT) return (0x80000000 | q2) >>> 0;
  throw new Error(`crossPCFMatrixEnvelopeGpu: an edge-correction weight ratio of ${ratio} is past 2^46; lower rMax`);
}
const PAYLOAD_LIMIT = 2 ** 30;

const SHADER = /* wgsl */ `
struct Uni {
  nAnch: u32, nTypes: u32, nBins: u32, simFirst: u32,
  batch: u32, cols: u32, rows: u32, torus: u32,
  maskW: u32, maskH: u32, nPts: u32, M: u32,
  oType: u32, oAnch: u32, oW: u32, oStart: u32,
  oItems: u32, oMask: u32, oObs: u32, pad1: u32,
  cellW: f32, cellH: f32, rMax2: f32, invDr: f32,
  W: f32, H: f32, mMinX: f32, mMaxY: f32,
  mPw: f32, mPh: f32, mMaxX: f32, mMinY: f32,
};
@group(0) @binding(0) var<uniform> U: Uni;
@group(0) @binding(1) var<storage, read> pts: array<f32>;          // [x, y] per cell, local frame
// Every read-only u32 table in one buffer, at the offsets in U — the default device allows only 8
// storage buffers per stage. Sections: type per cell, cell index per anchor, 16.16 weight ratios
// (anchor-major), (type, cell) CSR offsets and items, the measured window's mask (row 0 = top).
@group(0) @binding(2) var<storage, read> ints: array<u32>;
@group(0) @binding(3) var<storage, read> shifts: array<f32>;       // [(s * N + b) * 2]
@group(0) @binding(4) var<storage, read_write> acc: array<atomic<u32>>;    // 64-bit sums, lo/hi
@group(0) @binding(5) var<storage, read_write> landed: array<atomic<u32>>; // [sLocal * N + b]
// Anchors' own positions. Under the torus they are NOT folded (a cell on the closed max edge stays
// there), matching the CPU runner, which folds only the moving pattern.
@group(0) @binding(6) var<storage, read> anchorPts: array<f32>;

const MAXB = ${MAX_ENVELOPE_BINS}u;

// Mirrors domainContains: closed max edges, the pixel holding the point decides.
fn inMeasured(x: f32, y: f32) -> bool {
  if (U.torus == 1u) { return true; }
  if (x < U.mMinX || x > U.mMaxX || y < U.mMinY || y > U.mMaxY) { return false; }
  let i = min(U.maskW - 1u, u32(floor((x - U.mMinX) / U.mPw)));
  let j = min(U.maskH - 1u, u32(floor((U.mMaxY - y) / U.mPh)));
  return ints[U.oMask + j * U.maskW + i] != 0u;
}

fn wrapf(v: f32, L: f32) -> f32 {
  var w = v - L * floor(v / L);
  if (w >= L) { w = w - L; }
  return w;
}

// Whether partner j, at (x, y) after shift s, is scored. The observed row uses the host's f64
// membership test, so the observed curve and its counts agree with the returned window exactly;
// the null rows test the shifted position here, in f32.
fn partnerIn(j: u32, x: f32, y: f32, s: u32) -> bool {
  if (U.torus == 1u) { return true; }
  if (s == 0u) { return ints[U.oObs + j] != 0u; }
  return inMeasured(x, y);
}

// a * b as a 64-bit (lo, hi) pair, from 16-bit halves so no partial product overflows.
fn mul64(a: u32, b: u32) -> vec2u {
  let a0 = a & 0xffffu; let a1 = a >> 16u;
  let b0 = b & 0xffffu; let b1 = b >> 16u;
  let p00 = a0 * b0; let p01 = a0 * b1; let p10 = a1 * b0; let p11 = a1 * b1;
  let mid = (p00 >> 16u) + (p01 & 0xffffu) + (p10 & 0xffffu);
  return vec2u((p00 & 0xffffu) | (mid << 16u), p11 + (p01 >> 16u) + (p10 >> 16u) + (mid >> 16u));
}

// 64-bit atomic add from two u32 atomics: the low word's returned old value says whether it carried.
// Each (pair, bin) has three 64-bit sums, one per weight scale (see addWeighted).
fn add64(word: u32, v: vec2u) {
  let old = atomicAdd(&acc[word], v.x);
  let carry = select(0u, 1u, old > 0xffffffffu - v.x);
  let h = v.y + carry;
  if (h != 0u) { atomicAdd(&acc[word + 1u], h); }
}

// A weight word's top two bits pick its scale: 0 = ratio·2^16, 1 = ratio, 2 = ratio·2^-16, each
// into its own sum, so every ratio below 2^46 keeps a relative rounding error of at most 2^-15.
fn addWeighted(slot: u32, count: u32, w: u32) {
  let tier = w >> 30u;
  add64(6u * slot + 2u * tier, mul64(count, w & 0x3fffffffu));
}

@compute @workgroup_size(${WG})
fn pairs(@builtin(global_invocation_id) gid: vec3u) {
  let t = gid.x;
  let sl = gid.y;
  if (t >= U.nAnch || sl >= U.batch) { return; }
  let i = ints[U.oAnch + t];
  let a = ints[U.oType + i];
  let ax = anchorPts[2u * t];
  let ay = anchorPts[2u * t + 1u];
  let s = U.simFirst + sl;
  let N = U.nTypes;
  let cols = i32(U.cols);
  let rows = i32(U.rows);
  // Under the torus a grid narrower than 3 cells must not visit a cell twice.
  var c1 = 1; var r1 = 1;
  if (U.torus == 1u) { c1 = min(3, cols) - 2; r1 = min(3, rows) - 2; }
  var hist: array<u32, MAXB>;
  for (var b = 0u; b < N; b = b + 1u) {
    if (b == a) { continue; }
    let vx = shifts[2u * (s * N + b)];
    let vy = shifts[2u * (s * N + b) + 1u];
    var qx = ax - vx;
    var qy = ay - vy;
    if (U.torus == 1u) { qx = wrapf(qx, U.W); qy = wrapf(qy, U.H); }
    var c0 = i32(floor(qx / U.cellW));
    var r0 = i32(floor(qy / U.cellH));
    if (U.torus == 1u) { c0 = clamp(c0, 0, cols - 1); r0 = clamp(r0, 0, rows - 1); }
    for (var k = 0u; k < U.nBins; k = k + 1u) { hist[k] = 0u; }
    for (var dr = -1; dr <= r1; dr = dr + 1) {
      var rr = r0 + dr;
      if (U.torus == 1u) { rr = (rr + rows) % rows; } else if (rr < 0 || rr >= rows) { continue; }
      for (var dc = -1; dc <= c1; dc = dc + 1) {
        var cc = c0 + dc;
        if (U.torus == 1u) { cc = (cc + cols) % cols; } else if (cc < 0 || cc >= cols) { continue; }
        let key = b * U.M + u32(rr * cols + cc);
        let hi = ints[U.oStart + key + 1u];
        for (var e = ints[U.oStart + key]; e < hi; e = e + 1u) {
          let j = ints[U.oItems + e];
          var px = pts[2u * j] + vx;
          var py = pts[2u * j + 1u] + vy;
          if (U.torus == 1u) {
            if (px >= U.W) { px = px - U.W; }
            if (py >= U.H) { py = py - U.H; }
          } else if (!partnerIn(j, px, py, s)) {
            continue;
          }
          let dx = px - ax;
          let dy = py - ay;
          let d2 = dx * dx + dy * dy;
          if (d2 < U.rMax2) {
            let bin = min(U.nBins - 1u, u32(sqrt(d2) * U.invDr));
            hist[bin] = hist[bin] + 1u;
          }
        }
      }
    }
    let base = ((sl * N + a) * N + b) * U.nBins;
    for (var k = 0u; k < U.nBins; k = k + 1u) {
      if (hist[k] != 0u) { addWeighted(base + k, hist[k], ints[U.oW + t * U.nBins + k]); }
    }
  }
}

@compute @workgroup_size(${WG})
fn land(@builtin(global_invocation_id) gid: vec3u) {
  let j = gid.x;
  let sl = gid.y;
  if (j >= U.nPts || sl >= U.batch) { return; }
  let b = ints[U.oType + j];
  let s = U.simFirst + sl;
  let vx = shifts[2u * (s * U.nTypes + b)];
  let vy = shifts[2u * (s * U.nTypes + b) + 1u];
  if (partnerIn(j, pts[2u * j] + vx, pts[2u * j + 1u] + vy, s)) { atomicAdd(&landed[sl * U.nTypes + b], 1u); }
}
`;

const getCtx = deviceScoped(async (device: GPUDevice) => {
  const module = await compileShader(device, SHADER, "crossPcfEnvelope");
  // An invalid pipeline is silence (zeros back, no exception), so ask for the validation error here.
  device.pushErrorScope("validation");
  const mk = (entryPoint: string) =>
    device.createComputePipeline({ label: `crossPcfEnvelope:${entryPoint}`, layout: "auto", compute: { module, entryPoint } });
  const made = { pairs: mk("pairs"), land: mk("land") };
  const err = await device.popErrorScope();
  if (err) throw new Error(`crossPcfEnvelope: pipeline creation failed: ${err.message}`);
  return made;
});

export interface PcfMatrixEnvelopeParams {
  /** Rect window. Required unless `domain` is given. */
  readonly bbox?: readonly [number, number, number, number];
  /** Any window; cells outside it are dropped. A non-rect domain needs the eroded-window shift. */
  readonly domain?: Domain;
  readonly rMax: number;
  /** At most `MAX_ENVELOPE_BINS`. */
  readonly nBins: number;
  /** Default: on with a `domain`, off for a bare `bbox` (as in `pcf.ts`). */
  readonly edgeCorrected?: boolean;
  /** Area for ρ_B. Defaults to the window's area; ignored by the eroded-window shift. */
  readonly roiArea?: number;
  /** Default `{ edge: "torus" }` (rect windows only). See `pcfEnvelope.ts` for what `"erode"` gives up. */
  readonly shift?: PcfShiftEdge;
  /** Default 199. */
  readonly simulations?: number;
  readonly alpha?: number;
  readonly seed?: number;
  /** Explicit shifts in place of random draws: `simulations × nTypes × 2`, `[(s·N + b)·2]` the shift
   *  of type b (by its index in `types`) in simulation s. */
  readonly shifts?: Float64Array;
  /** Simulations per submit. Smaller keeps each submit short on a UI device. Default: as many as
   *  fit a 64 MiB accumulator, at most 64. */
  readonly simsPerBatch?: number;
  readonly device?: GPUDevice;
  /** Also return every curve (`curves`, `landed`): for parity checks and for drawing a fan of null
   *  curves. Costs N²·(S+1)·nBins doubles. */
  readonly keepCurves?: boolean;
}

export interface PcfMatrixEnvelopeResult {
  /** Type ids, ascending; matrix index i is `types[i]`. */
  readonly types: number[];
  /** Bin centres. */
  readonly r: number[];
  readonly nBins: number;
  /** Anchors of each type inside the measured window. */
  readonly anchors: number[];
  /** Observed g, `[(a·N + b)·nBins + k]`. NaN on the diagonal and where a has no anchors. */
  readonly observed: Float64Array;
  /** The 100(1−α)% global envelope per ordered pair, same layout. NaN where `p` is NaN. */
  readonly lo: Float64Array;
  readonly hi: Float64Array;
  /** Global rank envelope p per ordered pair, `[a·N + b]`. NaN on the diagonal and untestable pairs. */
  readonly p: Float64Array;
  /** Benjamini–Hochberg q-values over every tested ordered pair: an envelope per pair at α means
   *  about α·N(N−1) pairs exit by chance alone. */
  readonly q: Float64Array;
  /** Whether the observed curve leaves its band, `[a·N + b]` (0/1). */
  readonly exits: Uint8Array;
  readonly alpha: number;
  readonly simulations: number;
  readonly nullModel: "shift";
  readonly window: PcfEnvelopeWindow;
  /** Milliseconds from upload to the last readback. */
  readonly gpuMs: number;
  /** With `keepCurves`: g per ordered pair and simulation, `[((a·N + b)·(S+1) + s)·nBins + k]`, row
   *  s = 0 the observed curve. */
  readonly curves?: Float64Array;
  /** With `keepCurves`: partner cells of each type in the measured window per simulation,
   *  `[s·N + b]`, row 0 observed. */
  readonly landed?: Uint32Array;
}

function hostGrid(keys: Uint32Array, nKeys: number): { start: Uint32Array; items: Uint32Array } {
  const start = new Uint32Array(nKeys + 1);
  for (let i = 0; i < keys.length; i++) start[keys[i]! + 1]!++;
  for (let k = 0; k < nKeys; k++) start[k + 1]! += start[k]!;
  const cursor = start.slice(0, nKeys);
  const items = new Uint32Array(Math.max(keys.length, 1));
  for (let i = 0; i < keys.length; i++) items[cursor[keys[i]!]!++] = i;
  return { start, items };
}

/**
 * Global-envelope shift-null tests for every ordered pair of types, on the GPU.
 *
 * Same null, window, weights and estimator as `crossPCFEnvelopeRunner` per pair (checked by the
 * parity test); see `src/spatial/pcfEnvelope.ts` for what the torus and eroded-window shifts each
 * test, and carry `window.caveat` to wherever the band is shown.
 */
export async function crossPCFMatrixEnvelopeGpu(cells: LabelledCells, p: PcfMatrixEnvelopeParams): Promise<PcfMatrixEnvelopeResult> {
  const t0 = performance.now();
  const nBins = p.nBins;
  if (!(Number.isInteger(nBins) && nBins >= 1 && nBins <= MAX_ENVELOPE_BINS)) {
    throw new Error(`crossPCFMatrixEnvelopeGpu: nBins=${nBins} must be an integer in 1..${MAX_ENVELOPE_BINS}`);
  }
  const win = resolveEnvelopeWindow(p, "shift", "crossPCFMatrixEnvelopeGpu");
  const torus = win.edge.edge === "torus";
  const [minX, minY, maxX, maxY] = win.domain.bbox;
  const W = maxX - minX;
  const H = maxY - minY;
  const alpha = p.alpha ?? 0.05;

  // ---- cells: types, window membership, local frame -------------------------------------------
  const types = [...new Set(Array.from(cells.typeId as ArrayLike<number>))].sort((x, y) => x - y);
  const N = types.length;
  if (N < 2) throw new Error("crossPCFMatrixEnvelopeGpu: needs at least two types");
  const tIdx = new Map(types.map((t, i) => [t, i]));
  const sims = p.shifts ? p.shifts.length / (2 * N) : (p.simulations ?? 199);
  if (!Number.isInteger(sims) || sims < 1) throw new Error("crossPCFMatrixEnvelopeGpu: `shifts` must be simulations × nTypes × 2");

  if (p.simsPerBatch !== undefined && !(Number.isInteger(p.simsPerBatch) && p.simsPerBatch >= 1)) {
    throw new Error(`crossPCFMatrixEnvelopeGpu: simsPerBatch=${p.simsPerBatch} must be a positive integer`);
  }
  // keepX/Y: partner positions (folded onto the torus); rawX/Y: where the cell is, in the local frame.
  const keepX: number[] = [];
  const keepY: number[] = [];
  const rawX: number[] = [];
  const rawY: number[] = [];
  // World coordinates, kept so every host-side membership test and weight uses exactly the values
  // the CPU runner sees (x − minX + minX need not round-trip).
  const worldX: number[] = [];
  const worldY: number[] = [];
  const keepT: number[] = [];
  const wrap = (v: number, L: number) => ((v % L) + L) % L;
  for (let i = 0; i < cells.xs.length; i++) {
    const x = cells.xs[i]!;
    const y = cells.ys[i]!;
    if (p.domain && !domainContains(win.domain, x, y)) continue;
    // The torus folds strays in (as the CPU runner folds B); the eroded window keeps world offsets.
    keepX.push(torus ? wrap(x - minX, W) : x - minX);
    keepY.push(torus ? wrap(y - minY, H) : y - minY);
    rawX.push(x - minX);
    rawY.push(y - minY);
    worldX.push(x);
    worldY.push(y);
    keepT.push(tIdx.get(cells.typeId[i]!)!);
  }
  const n = keepX.length;
  const pts = new Float32Array(2 * Math.max(n, 1));
  const ptType = new Uint32Array(Math.max(n, 1));
  const typeCounts = new Array<number>(N).fill(0);
  // Observed membership of the measured window, decided once in f64 (see `partnerIn`).
  const obsIn = new Uint32Array(Math.max(n, 1));
  for (let i = 0; i < n; i++) {
    pts[2 * i] = keepX[i]!;
    pts[2 * i + 1] = keepY[i]!;
    ptType[i] = keepT[i]!;
    typeCounts[keepT[i]!]!++;
    obsIn[i] = torus || domainContains(win.measured, worldX[i]!, worldY[i]!) ? 1 : 0;
  }

  // ---- anchors and their weights, against the measured window ---------------------------------
  const anchorIdx: number[] = [];
  const anchorsPer = new Array<number>(N).fill(0);
  for (let i = 0; i < n; i++) {
    if (obsIn[i] === 1) {
      anchorIdx.push(i);
      anchorsPer[keepT[i]!]!++;
    }
  }
  const nAnch = anchorIdx.length;
  if (nAnch === 0) throw new Error("crossPCFMatrixEnvelopeGpu: no cells inside the measured window");
  const ax = new Float64Array(nAnch);
  const ay = new Float64Array(nAnch);
  const anchorPts = new Float32Array(2 * nAnch);
  for (let t = 0; t < nAnch; t++) {
    ax[t] = worldX[anchorIdx[t]!]!;
    ay[t] = worldY[anchorIdx[t]!]!;
    anchorPts[2 * t] = rawX[anchorIdx[t]!]!;
    anchorPts[2 * t + 1] = rawY[anchorIdx[t]!]!;
  }
  const inv = anchorWeights(ax, ay, nAnch, win.measured, p.rMax, nBins, win.edgeCorrected);
  const dr = p.rMax / nBins;
  const invFull = new Float64Array(nBins);
  for (let k = 0; k < nBins; k++) invFull[k] = 1 / (Math.PI * ((k + 1) * (k + 1) - k * k) * dr * dr);
  // Fixed point with as many fractional bits (up to 16) as the largest ratio leaves room for: a
  // sliver of an annulus can have a ratio in the tens of thousands, and saturating it would bias g.
  // Each weight is encoded on its own scale (see `addWeighted`), into its own sum, so one
  // sliver-of-an-annulus weight never costs the others precision and none is saturated.
  const weights = new Uint32Array(nAnch * nBins);
  for (let i = 0; i < weights.length; i++) {
    const ratio = inv[i]! / invFull[i % nBins]!;
    weights[i] = encodeWeightRatio(ratio);
  }

  // ---- (type, cell) grid over the unshifted cells ---------------------------------------------
  let cols: number;
  let rows: number;
  let cellW: number;
  let cellH: number;
  if (torus) {
    cols = Math.max(1, Math.floor(W / p.rMax));
    rows = Math.max(1, Math.floor(H / p.rMax));
    cellW = W / cols;
    cellH = H / rows;
  } else {
    cellW = cellH = p.rMax;
    cols = Math.max(1, Math.ceil(W / p.rMax) + 1);
    rows = Math.max(1, Math.ceil(H / p.rMax) + 1);
  }
  const M = cols * rows;
  const keys = new Uint32Array(n);
  for (let i = 0; i < n; i++) {
    const c = Math.min(cols - 1, Math.max(0, Math.floor(keepX[i]! / cellW)));
    const r = Math.min(rows - 1, Math.max(0, Math.floor(keepY[i]! / cellH)));
    keys[i] = keepT[i]! * M + r * cols + c;
  }
  const grid = hostGrid(keys, N * M);

  // ---- shifts: row 0 is the observed (zero) shift ----------------------------------------------
  const shifts = new Float32Array((sims + 1) * N * 2);
  const rnd = mulberry32(p.seed ?? 0x5eed);
  const maxShift = win.edge.edge === "erode" ? win.edge.maxShift : 0;
  for (let s = 0; s < sims; s++) {
    for (let b = 0; b < N; b++) {
      let v: readonly [number, number];
      if (p.shifts) v = [p.shifts[(s * N + b) * 2]!, p.shifts[(s * N + b) * 2 + 1]!];
      else v = torus ? [rnd() * W, rnd() * H] : discShift(maxShift, rnd);
      if (torus) v = [wrap(v[0], W), wrap(v[1], H)];
      else if (v[0] * v[0] + v[1] * v[1] > maxShift * maxShift * (1 + 1e-9)) {
        throw new Error(`crossPCFMatrixEnvelopeGpu: shift (${v[0]}, ${v[1]}) is longer than maxShift=${maxShift}`);
      }
      shifts[((s + 1) * N + b) * 2] = v[0];
      shifts[((s + 1) * N + b) * 2 + 1] = v[1];
    }
  }

  // ---- measured window as a mask in the local frame ---------------------------------------------
  const m = win.measured;
  const mask = torus || m.kind !== "mask" ? new Uint32Array([1]) : Uint32Array.from(m.data, (v) => (v !== 0 ? 1 : 0));
  const maskW = torus || m.kind !== "mask" ? 1 : m.width;
  const maskH = torus || m.kind !== "mask" ? 1 : m.height;
  const [mx0, my0, mx1, my1] = m.bbox;

  // ---- dispatch, in batches of simulations -----------------------------------------------------
  const total = sims + 1;
  const perSimWords = N * N * nBins * 6;
  const batchCap = Math.max(
    1,
    Math.min(p.simsPerBatch ?? 64, Math.floor((64 * 1024 * 1024) / (4 * perSimWords)), total, MAX_WORKGROUPS_PER_DIM),
  );
  if (Math.ceil(Math.max(nAnch, n) / WG) > MAX_WORKGROUPS_PER_DIM) {
    throw new Error(`crossPCFMatrixEnvelopeGpu: ${Math.max(nAnch, n)} cells is past the dispatch limit`);
  }
  const device = p.device ?? (await getDevice());
  const ctx = await getCtx(device);
  const accWords = batchCap * perSimWords;
  checkBindingSize(device, `crossPCFMatrixEnvelopeGpu: ${batchCap} simulations × ${N}² pairs × ${nBins} bins`, accWords * 4);

  // g curves per ordered pair and simulation, [((a·N + b)·total + s)·nBins + k].
  const curves = new Float64Array(N * N * total * nBins);
  const landedAll = new Uint32Array(total * N);
  const area = Math.max(win.measuredArea, 1e-12);

  const made: GPUBuffer[] = [];
  const buffer = (label: string, size: number, usage: number) => {
    const b = device.createBuffer({ label: `crossPcfEnvelope:${label}`, size: Math.max(16, Math.ceil(size / 4) * 4), usage });
    made.push(b);
    return b;
  };
  const upload = (label: string, data: ArrayBufferView & { byteLength: number }) => {
    const b = buffer(label, data.byteLength, GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_DST);
    device.queue.writeBuffer(b, 0, data.buffer, data.byteOffset, data.byteLength);
    return [b, data.byteLength] as [GPUBuffer, number];
  };
  try {
    const uni = buffer("uni", UNI_WORDS * 4, GPUBufferUsage.UNIFORM | GPUBufferUsage.COPY_DST);
    const sections = [ptType, Uint32Array.from(anchorIdx), weights, grid.start, grid.items, mask, obsIn];
    const offsets: number[] = [];
    let intWords = 0;
    for (const sec of sections) {
      offsets.push(intWords);
      intWords += sec.length;
    }
    const ints = new Uint32Array(intWords);
    sections.forEach((sec, i) => ints.set(sec, offsets[i]!));
    checkBindingSize(device, `crossPCFMatrixEnvelopeGpu: ${intWords} index words`, ints.byteLength);
    const bound: [GPUBuffer, number][] = [[uni, UNI_WORDS * 4], upload("pts", pts), upload("ints", ints), upload("shifts", shifts)];
    const anchorBound = upload("anchorPts", anchorPts);
    const accBuf = buffer("acc", accWords * 4, GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_SRC | GPUBufferUsage.COPY_DST);
    const landBuf = buffer("landed", batchCap * N * 4, GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_SRC | GPUBufferUsage.COPY_DST);
    const rbAcc = buffer("acc:read", accWords * 4, GPUBufferUsage.MAP_READ | GPUBufferUsage.COPY_DST);
    const rbLand = buffer("landed:read", batchCap * N * 4, GPUBufferUsage.MAP_READ | GPUBufferUsage.COPY_DST);
    bound.push([accBuf, accWords * 4], [landBuf, batchCap * N * 4], anchorBound);
    const bindFor = (pipeline: GPUComputePipeline, used: number[]) =>
      device.createBindGroup({
        label: "crossPcfEnvelope",
        layout: pipeline.getBindGroupLayout(0),
        entries: used.map((binding) => ({ binding, resource: { buffer: bound[binding]![0], size: bound[binding]![1] } })),
      });
    // `layout: "auto"` keeps only the bindings an entry point uses.
    const pairsBind = bindFor(ctx.pairs, [0, 1, 2, 3, 4, 6]);
    const landBind = torus ? undefined : bindFor(ctx.land, [0, 1, 2, 3, 5]);

    const uniData = new ArrayBuffer(UNI_WORDS * 4);
    const u32 = new Uint32Array(uniData);
    const f32 = new Float32Array(uniData);
    for (let first = 0; first < total; first += batchCap) {
      const batch = Math.min(batchCap, total - first);
      u32.set([nAnch, N, nBins, first, batch, cols, rows, torus ? 1 : 0, maskW, maskH, n, M, ...offsets, 0]);
      f32.set(
        [
          cellW,
          cellH,
          p.rMax * p.rMax,
          1 / dr,
          W,
          H,
          mx0 - minX,
          my1 - minY,
          (mx1 - mx0) / maskW,
          (my1 - my0) / maskH,
          mx1 - minX,
          my0 - minY,
        ],
        20,
      );
      device.queue.writeBuffer(uni, 0, uniData);
      device.queue.writeBuffer(accBuf, 0, new Uint32Array(batch * perSimWords));
      device.queue.writeBuffer(landBuf, 0, new Uint32Array(batch * N));
      const enc = device.createCommandEncoder({ label: "crossPcfEnvelope" });
      const pass = enc.beginComputePass({ label: "crossPcfEnvelope" });
      pass.setPipeline(ctx.pairs);
      pass.setBindGroup(0, pairsBind);
      pass.dispatchWorkgroups(Math.ceil(nAnch / WG), batch);
      if (landBind) {
        pass.setPipeline(ctx.land);
        pass.setBindGroup(0, landBind);
        pass.dispatchWorkgroups(Math.ceil(n / WG), batch);
      }
      pass.end();
      enc.copyBufferToBuffer(accBuf, 0, rbAcc, 0, batch * perSimWords * 4);
      enc.copyBufferToBuffer(landBuf, 0, rbLand, 0, batch * N * 4);
      device.queue.submit([enc.finish()]);
      await Promise.all([rbAcc.mapAsync(GPUMapMode.READ, 0, batch * perSimWords * 4), rbLand.mapAsync(GPUMapMode.READ, 0, batch * N * 4)]);
      const acc = new Uint32Array(rbAcc.getMappedRange(0, batch * perSimWords * 4).slice(0));
      const land = new Uint32Array(rbLand.getMappedRange(0, batch * N * 4).slice(0));
      rbAcc.unmap();
      rbLand.unmap();

      for (let sl = 0; sl < batch; sl++) {
        const s = first + sl;
        for (let b = 0; b < N; b++) {
          // Under the torus every cell is in the window whatever the shift.
          landedAll[s * N + b] = torus ? typeCounts[b]! : land[sl * N + b]!;
        }
        for (let a = 0; a < N; a++) {
          for (let b = 0; b < N; b++) {
            if (a === b) continue;
            const den = anchorsPer[a]! * (landedAll[s * N + b]! / area);
            const src = ((sl * N + a) * N + b) * nBins;
            const dst = ((a * N + b) * total + s) * nBins;
            for (let k = 0; k < nBins; k++) {
              const w = 6 * (src + k);
              const sum =
                (acc[w + 1]! * 4294967296 + acc[w]!) / FIXED_ONE +
                (acc[w + 3]! * 4294967296 + acc[w + 2]!) +
                (acc[w + 5]! * 4294967296 + acc[w + 4]!) * FIXED_ONE;
              curves[dst + k] = den > 0 ? (sum * invFull[k]!) / den : 0;
            }
          }
        }
      }
    }
  } finally {
    for (const b of made) b.destroy();
  }
  const gpuMs = performance.now() - t0;

  // ---- envelopes per ordered pair, then BH across them ------------------------------------------
  const observed = new Float64Array(N * N * nBins).fill(Number.NaN);
  const lo = new Float64Array(N * N * nBins).fill(Number.NaN);
  const hi = new Float64Array(N * N * nBins).fill(Number.NaN);
  const pv = new Float64Array(N * N).fill(Number.NaN);
  const exits = new Uint8Array(N * N);
  for (let a = 0; a < N; a++) {
    for (let b = 0; b < N; b++) {
      if (a === b || anchorsPer[a] === 0) continue;
      const base = (a * N + b) * total * nBins;
      const obs = curves.subarray(base, base + nBins);
      observed.set(obs, (a * N + b) * nBins);
      if (landedAll[b] === 0) continue; // no partner cells in the window: nothing to test
      const sim: Float64Array[] = [];
      for (let s = 1; s < total; s++) sim.push(curves.subarray(base + s * nBins, base + (s + 1) * nBins));
      const env = globalRankEnvelope(obs, sim, { alpha });
      lo.set(env.lo, (a * N + b) * nBins);
      hi.set(env.hi, (a * N + b) * nBins);
      pv[a * N + b] = env.p;
      exits[a * N + b] = env.exits ? 1 : 0;
    }
  }
  const q = benjaminiHochberg(pv);

  const r: number[] = [];
  for (let k = 0; k < nBins; k++) r.push((k + 0.5) * dr);
  return {
    types,
    r,
    nBins,
    anchors: anchorsPer,
    observed,
    lo,
    hi,
    p: pv,
    q,
    exits,
    alpha,
    simulations: sims,
    nullModel: "shift",
    window: win.info,
    gpuMs,
    ...(p.keepCurves ? { curves, landed: landedAll } : {}),
  };
}

/**
 * `crossPCFEnvelope` (shift null) on the GPU: the same parameters and result shape for one A/B
 * pair. A goes in as type 0 and B as type 1 of a two-type matrix. With `p.shifts`, each is B's
 * shift in that simulation, exactly as the CPU runner takes them, so the two can be compared
 * curve for curve.
 */
export async function crossPCFEnvelopeGpu(
  a: CellCloud,
  b: CellCloud,
  p: PcfEnvelopeParams & { readonly device?: GPUDevice },
): Promise<PcfEnvelopeResult> {
  if ((p.nullModel ?? "shift") !== "shift")
    throw new Error("crossPCFEnvelopeGpu: only the shift null runs on the GPU; use crossPCFEnvelope for the label null");
  const nA = a.xs.length;
  const nB = b.xs.length;
  if (nA === 0 || nB === 0) throw new Error("crossPCFEnvelopeGpu: both populations must be non-empty");
  if (a.xs === b.xs && a.ys === b.ys) {
    throw new Error("crossPCFEnvelopeGpu: A and B are the same population — neither null has content for a self-pair");
  }
  const xs = new Float64Array(nA + nB);
  const ys = new Float64Array(nA + nB);
  const typeId = new Int32Array(nA + nB);
  for (let i = 0; i < nA; i++) {
    xs[i] = a.xs[i]!;
    ys[i] = a.ys[i]!;
  }
  for (let j = 0; j < nB; j++) {
    xs[nA + j] = b.xs[j]!;
    ys[nA + j] = b.ys[j]!;
    typeId[nA + j] = 1;
  }
  let shifts: Float64Array | undefined;
  if (p.shifts) {
    shifts = new Float64Array(p.shifts.length * 4);
    p.shifts.forEach(([vx, vy], s) => {
      shifts![(s * 2 + 1) * 2] = vx;
      shifts![(s * 2 + 1) * 2 + 1] = vy;
    });
  }
  const res = await crossPCFMatrixEnvelopeGpu(
    { xs, ys, typeId },
    {
      bbox: p.bbox,
      domain: p.domain,
      rMax: p.rMax,
      nBins: p.nBins,
      edgeCorrected: p.edgeCorrected,
      roiArea: p.roiArea,
      shift: p.shift,
      simulations: p.simulations,
      alpha: p.alpha,
      seed: p.seed,
      shifts,
      device: p.device,
      keepCurves: true,
    },
  );
  // As the CPU runner: no anchors in the measured window is an error, not a p of 1.
  if (res.anchors[0] === 0) throw new Error("crossPCFEnvelopeGpu: no A cells inside the measured window");
  // Likewise no observed B: the matrix marks the pair untestable (p NaN), so do not rank it.
  if (res.landed![1] === 0) throw new Error("crossPCFEnvelopeGpu: no B cells inside the measured window");
  const B = res.nBins;
  const total = res.simulations + 1;
  const curves = res.curves!;
  const base = (0 * 2 + 1) * total * B; // ordered pair (A, B) = (0, 1)
  const observed = Float64Array.from(curves.subarray(base, base + B));
  const simulated: Float64Array[] = [];
  for (let s = 1; s < total; s++) simulated.push(curves.subarray(base + s * B, base + (s + 1) * B));
  return {
    r: res.r,
    observed,
    envelope: globalRankEnvelope(observed, simulated, { alpha: res.alpha }),
    nullModel: "shift",
    // Pairs are not counted on the GPU; the weighted sums are all that come back.
    pairs: Number.NaN,
    nA: res.anchors[0]!,
    nB: res.landed![1]!,
    window: res.window,
    simulateMs: res.gpuMs,
  };
}
