// A global rank envelope for the cross-PCF — the piece that turns g_AB(r) from a picture into a test.
//
// `envelope.ts` builds the envelope from a set of null curves and `permute.ts` argues for simulating
// rather than assuming; this supplies the curves. The published form of this statistic is a static
// chart with pointwise bootstrap CIs, and pointwise bands do not have the coverage they appear to
// (measured in `envelope.ts`: 29% rejection at a nominal 5%). Doing it properly means simulating,
// which is what a precomputed chart cannot afford to redo when you move a slider.
//
// ## Which null — and the one that looks right and is not
//
// The first version of this file offered only **random labelling within A ∪ B**: hold every position
// fixed, shuffle the A/B labels between them keeping `n_A` and `n_B`. That is the textbook
// random-labelling test and it is genuinely the right null for *some* questions, but it is the wrong
// one for "is A associated with B", and the failure is not subtle once measured. Two point patterns
// that are each strongly self-clustered but generated INDEPENDENTLY of one another — no association
// whatsoever, by construction — were rejected **20 times out of 20**, with the observed curve at
// 0.755 in the first bin against a null band of [3.16, 3.31].
//
// The mechanism is worth stating because it is invisible from the picture. A ∪ B at short range is
// dominated by A–A and B–B pairs, because each type clusters with itself. Shuffling labels
// redistributes those self-pairs into A–B pairs, so the null expects far MORE A–B contact than
// independence does, and any two self-clustered types fail it. What the test actually asks is "are A
// and B one interleaved homogeneous population?", and for two distinct cell types the answer is
// trivially no. On real data it rejected 89 of the top 90 ordered pairs, and the band never touched
// the curve — which is what a null being trivially false looks like from the outside.
//
// So the default is the **random toroidal shift** (Lotwick & Silverman, *Methods for analysing
// spatial processes of several types of points*, JRSS-B 44(3):406–413, 1982). A stays where it is; B
// is translated by a uniform random vector and wrapped around the ROI. Each pattern keeps its own
// internal clustering exactly — the shift is a rigid motion — and only their relative positioning is
// destroyed. That is the null that isolates *association*, which is the question g_AB(r) is asked.
//
// Its known cost is the wrap: a cluster split across the boundary becomes two partial clusters, and
// pairs are created across edges that are not neighbours in the tissue. That bias is toward the null
// (it decorrelates), it is the standard accepted price of the construction, and it shrinks as the
// ROI grows relative to `rMax`.
//
// **Random labelling is kept, because it is the right null when A and B are nested or exchangeable
// subsets of one population** — `Fibroblast` vs `Prolif fibroblast`, or a marker-high vs marker-low
// split. There the question really is "given these cells, is the split spatially arranged?", the
// self-clustering is shared rather than a confound, and the labelling null is exactly right. Pick it
// deliberately; it is not the default because the common case is two distinct types.
//
// ## Why the shift null is affordable
//
// A never moves, so its edge-corrected weights `1/A_{r_k}(x_a)` are computed once and reused by
// every simulation — the correction depends only on the anchor. B moves rigidly, so each simulation
// is one ordinary cross-PCF pass against a rebuilt bucket grid, and the estimator applied to the
// shifted pattern is the SAME estimator applied to the observed one. No metric changes between
// observed and null, which is the trap in implementing this via toroidal distances instead.
//
// ## Non-rectangular windows: the eroded-window shift, and what it gives up
//
// The torus needs a rectangle. On a drawn region, a tissue mask or anything with concavity, wrapping
// B round the bounding box drops chunks of it into ground that was never tissue and throws away
// whatever lands in the concavity, so each null pattern is a patchwork whose B count varies from
// shift to shift — a different kind of pattern from the observed B, biased in a direction nobody can
// state in advance. Clipping a torus shift to the domain is therefore NOT offered.
//
// For those windows the shift is the **eroded-window** form (spatstat `rshift(edge = "erode")`):
// shifts are uniform in a disc of radius `maxShift = R`, nothing wraps, and BOTH the observed and
// the null curves are measured only on `W ⊖ R`, the part of W at least R from its edge
// (`domainMorphology.ts`). Every B cell that can be shifted into `W ⊖ R` came from inside W, so no
// cell is invented and none is lost, and observed and null use one window and one set of edge
// weights. That makes it a valid test of association — **of the cells in the eroded window**. The
// compromise, and it is a real one, must travel with every number this produces:
//
//   - **The edge band is not analysed.** Anchors and partners within R of the boundary are dropped
//     from the observed curve too, not only from the null. When the biology is AT the boundary — a
//     tumour margin, an invasive front — this answers a question about the interior instead.
//   - **R has to beat the association scale.** A shift shorter than the range over which A and B
//     are associated leaves part of the association in every null pattern, and the test loses
//     power (it does not gain false positives: the band widens toward the observed). R ≳ 2·rMax is a
//     sensible floor; it is not chosen for you, because it trades directly against the band.
//   - **Thin or very concave tissue may leave too little.** `window.area / window.domainArea`
//     reports what survived; a window that is mostly edge says so rather than producing a band.
//   - The raster erosion of a polygon or mask is conservative by up to one pixel diagonal.
//
// A result carries `window` so a caller can show which construction produced the band, what it
// covered, and the caveat in words.

import { type Domain, domainArea, domainContains, inverseAnnulusAreas, rectDomain } from "./domain";
import { erodeDomain } from "./domainMorphology";
import type { GlobalEnvelope } from "./envelope";
import { globalRankEnvelope } from "./envelope";
import { mulberry32 } from "./kernelAnalysis";
import type { CellCloud } from "./tcm";

/** Which null the envelope is drawn against. See the header — this choice decides what is tested. */
export type PcfNullModel =
  /** Random toroidal shift of B. Preserves each pattern's own clustering; tests ASSOCIATION. */
  | "shift"
  /** Random labelling within A ∪ B. Tests whether the A/B split of one population is arranged;
   *  correct for nested or exchangeable subsets, wrong for two distinct self-clustered types. */
  | "label";

/** How the shift null treats the window's edge. See the header. */
export type PcfShiftEdge =
  /** Wrap B round the rectangle. Rect windows only; analyses the whole window. */
  | { readonly edge: "torus" }
  /** Shift by at most `maxShift`, no wrap, measure only on `W ⊖ maxShift`. Any window; drops the
   *  edge band. `pixel` is the raster size the erosion of a polygon uses (`domainMorphology.ts`). */
  | { readonly edge: "erode"; readonly maxShift: number; readonly pixel?: number };

/** What the curves were measured over, so the band can be shown with the construction behind it. */
export interface PcfEnvelopeWindow {
  /** `"none"` for the label null, which moves nothing. */
  readonly edge: "torus" | "erode" | "none";
  readonly maxShift?: number;
  /** The window the observed and null curves were both measured on: `W`, or `W ⊖ maxShift`. */
  readonly window: Domain;
  /** Its geometric area, the area of the full domain, and their ratio is how much of the tissue was
   *  tested. (A `roiArea` override changes ρ_B only, not these.) */
  readonly area: number;
  readonly domainArea: number;
  /** Plain-language statement of the compromise, for display beside the band. Absent when there is
   *  none to state (torus on a rectangle, label null). */
  readonly caveat?: string;
}

export interface PcfEnvelopeParams {
  /** ROI `[minX, minY, maxX, maxY]`. The clipping rectangle when `edgeCorrected`, and the torus the
   *  shift null wraps around. Required unless `domain` is given. */
  readonly bbox?: readonly [number, number, number, number];
  /** A non-rectangular window (polygon, mask). Cells outside it are dropped. A non-rect domain
   *  needs `shift: { edge: "erode", maxShift }` for the shift null — the choice is not made for you,
   *  because it decides what is analysed (see the header). */
  readonly domain?: Domain;
  readonly rMax: number;
  readonly nBins: number;
  /** Area for ρ_B. Defaults to the window's area. Ignored by the eroded-window shift, which must
   *  use the eroded window's own area. */
  readonly roiArea?: number;
  /** Clip each anchor's annulus to the window (eq 8). Matches `crossPCFMatrixBinned`. Default: on
   *  when a `domain` is given, off for a bare `bbox` (as in `pcf.ts`). */
  readonly edgeCorrected?: boolean;
  /** Default `"shift"`. */
  readonly nullModel?: PcfNullModel;
  /** Default `{ edge: "torus" }`, which needs a rectangular window. */
  readonly shift?: PcfShiftEdge;
  /** Explicit shift vectors, one per simulation, in place of random draws — for reproducing a run
   *  exactly and for checking another implementation against this one. Under the torus each is
   *  taken modulo the window; under erode it must lie within `maxShift`. */
  readonly shifts?: readonly (readonly [number, number])[];
  /** Null curves to simulate. 199 gives a smallest attainable p of 0.005 at α=0.05. */
  readonly simulations?: number;
  readonly alpha?: number;
  readonly seed?: number;
  /** `"label"` only: refuse rather than hang when the neighbour structure would be this large. */
  readonly maxPairs?: number;
}

export interface PcfEnvelopeResult {
  /** Bin centres. */
  readonly r: number[];
  /** The observed g_AB(r) — identical to what `crossPCF` / `crossPCFMatrixBinned` produce for the
   *  same inputs, so the curve the band is drawn around is the curve the rest of the UI shows. */
  readonly observed: Float64Array;
  readonly envelope: GlobalEnvelope;
  readonly nullModel: PcfNullModel;
  /** `"label"`: unordered pairs in A ∪ B rescanned per simulation. `"shift"`: A–B pairs found in the
   *  observed pass, as an indication of the per-simulation cost. */
  readonly pairs: number;
  /** Cells the observed curve was measured on: inside the window, and for the eroded-window shift
   *  inside `W ⊖ maxShift`. */
  readonly nA: number;
  readonly nB: number;
  readonly window: PcfEnvelopeWindow;
  /** Milliseconds spent simulating. */
  readonly simulateMs: number;
}

/** The caveat an eroded-window result carries, worded for a reader of the chart. */
export function erodedWindowCaveat(maxShift: number, area: number, fullArea: number): string {
  const pct = fullArea > 0 ? Math.round((100 * area) / fullArea) : 0;
  return (
    `Eroded-window shift null: tested only on the ${pct}% of the region at least ${maxShift} from its edge, ` +
    `for both the observed curve and the band. Association at the boundary itself is not tested, and ` +
    `association over distances beyond ${maxShift} weakens the test.`
  );
}

/** A simulation in progress. Built once (the expensive part is the neighbour structure), then driven
 *  in batches so a caller on a UI thread can yield between them.
 *
 *  199 shift simulations over a 300 µm range on the largest covid ROI is a couple of seconds of
 *  straight-line work, and doing that synchronously freezes the page. Nothing here is asynchronous —
 *  the runner just lets the caller decide how much to do before handing control back. */
export interface PcfEnvelopeRunner {
  readonly r: number[];
  readonly observed: Float64Array;
  readonly nullModel: PcfNullModel;
  /** Simulations requested. */
  readonly total: number;
  readonly pairs: number;
  readonly nA: number;
  readonly nB: number;
  /** Simulations completed so far. */
  readonly done: number;
  /** The null curves simulated so far, in order. For drawing a fan of them, and for checking
   *  another implementation curve for curve. */
  readonly simulated: readonly Float64Array[];
  /** Run up to `n` more simulations; returns the new `done`. */
  step(n: number): number;
  /** Envelope over the simulations run so far. Throws if too few for `alpha`. */
  finish(): PcfEnvelopeResult;
}

/** What each null needs to expose: the observed curve, a cost figure, and one draw from the null. */
interface Prepared {
  observed: Float64Array;
  pairs: number;
  /** Cells the observed curve was measured on. */
  nA: number;
  nB: number;
  simulate(out: Float64Array): void;
}

const DEFAULT_MAX_PAIRS = 40_000_000;

/** Reciprocal clipped annulus areas for every anchor, `[i*nBins + k]`, against `window` — or the
 *  full annulus everywhere when not edge-corrected. The anchor never moves under either null, so
 *  this is computed once and shared by every simulation. */
export function anchorWeights(
  xs: ArrayLike<number>,
  ys: ArrayLike<number>,
  n: number,
  window: Domain,
  rMax: number,
  nBins: number,
  edgeCorrected: boolean,
): Float64Array {
  const B = nBins;
  const dr = rMax / B;
  const inv = new Float64Array(n * B);
  if (!edgeCorrected) {
    for (let k = 0; k < B; k++) {
      const r0 = k * dr;
      const r1 = r0 + dr;
      const w = 1 / (Math.PI * (r1 * r1 - r0 * r0));
      for (let i = 0; i < n; i++) inv[i * B + k] = w;
    }
    return inv;
  }
  const weights = inverseAnnulusAreas(window, rMax, B);
  for (let i = 0; i < n; i++) inv.set(weights(xs[i]!, ys[i]!), i * B);
  return inv;
}

/** A point uniform in the disc of radius `r`. */
export function discShift(r: number, rnd: () => number): [number, number] {
  const rho = r * Math.sqrt(rnd());
  const th = 2 * Math.PI * rnd();
  return [rho * Math.cos(th), rho * Math.sin(th)];
}

/** The window an envelope is measured over and how its shift treats the edge — shared by the CPU
 *  runner and the GPU path so the two cannot disagree on what was tested. */
export interface ResolvedEnvelopeWindow {
  /** The full window: cells outside it are dropped. */
  readonly domain: Domain;
  readonly isRect: boolean;
  readonly edge: PcfShiftEdge;
  /** Where observed and null are measured: `domain`, or its erosion. */
  readonly measured: Domain;
  readonly measuredArea: number;
  readonly domainArea: number;
  readonly edgeCorrected: boolean;
  readonly info: PcfEnvelopeWindow;
}

export function resolveEnvelopeWindow(
  p: Pick<PcfEnvelopeParams, "bbox" | "domain" | "shift" | "edgeCorrected" | "roiArea">,
  nullModel: PcfNullModel,
  who: string,
): ResolvedEnvelopeWindow {
  const domain = p.domain ?? (p.bbox ? rectDomain(p.bbox) : undefined);
  if (!domain) throw new Error(`${who}: give a \`bbox\` or a \`domain\``);
  const isRect = domain.kind === "rect";
  const edgeCorrected = p.edgeCorrected ?? p.domain !== undefined;
  const edge = p.shift ?? { edge: "torus" as const };
  const fullArea = domainArea(domain);
  if (nullModel === "label") {
    const area = p.roiArea ?? fullArea;
    return {
      domain,
      isRect,
      edge,
      measured: domain,
      measuredArea: area,
      domainArea: fullArea,
      edgeCorrected,
      info: { edge: "none", window: domain, area: fullArea, domainArea: fullArea },
    };
  }
  if (edge.edge === "torus") {
    if (!isRect) {
      throw new Error(
        `${who}: the torus shift needs a rectangular window; for a ${domain.kind} pass shift: { edge: "erode", maxShift } ` +
          "(it tests only the part of the region at least maxShift from its edge)",
      );
    }
    const area = p.roiArea ?? fullArea;
    return {
      domain,
      isRect,
      edge,
      measured: domain,
      measuredArea: area,
      domainArea: fullArea,
      edgeCorrected,
      info: { edge: "torus", window: domain, area: fullArea, domainArea: fullArea },
    };
  }
  if (!(edge.maxShift > 0)) throw new Error(`${who}: maxShift must be positive`);
  const measured = erodeDomain(domain, edge.maxShift, { pixel: edge.pixel });
  const area = domainArea(measured);
  return {
    domain,
    isRect,
    edge,
    measured,
    measuredArea: area,
    domainArea: fullArea,
    edgeCorrected,
    info: {
      edge: "erode",
      maxShift: edge.maxShift,
      window: measured,
      area,
      domainArea: fullArea,
      caveat: erodedWindowCaveat(edge.maxShift, area, fullArea),
    },
  };
}

/** The cells of `c` inside `d`, as typed arrays. */
function inside(c: CellCloud, d: Domain): { xs: Float64Array; ys: Float64Array } {
  const xs: number[] = [];
  const ys: number[] = [];
  for (let i = 0; i < c.xs.length; i++) {
    if (domainContains(d, c.xs[i]!, c.ys[i]!)) {
      xs.push(c.xs[i]!);
      ys.push(c.ys[i]!);
    }
  }
  return { xs: Float64Array.from(xs), ys: Float64Array.from(ys) };
}

/** A flat CSR bucket grid, rebuilt in place each simulation. Array-of-arrays would allocate `cols*rows`
 *  arrays per simulation and dominate the cost; this reuses three typed arrays. */
class BucketGrid {
  readonly start: Int32Array;
  readonly items: Int32Array;
  private readonly counts: Int32Array;
  constructor(
    readonly cols: number,
    readonly rows: number,
    n: number,
  ) {
    this.start = new Int32Array(cols * rows + 1);
    this.counts = new Int32Array(cols * rows);
    this.items = new Int32Array(n);
  }
  build(cellOf: (i: number) => number, n: number): void {
    this.counts.fill(0);
    for (let i = 0; i < n; i++) this.counts[cellOf(i)]!++;
    let acc = 0;
    for (let c = 0; c < this.counts.length; c++) {
      this.start[c] = acc;
      acc += this.counts[c]!;
    }
    this.start[this.counts.length] = acc;
    const cursor = Int32Array.from(this.start.subarray(0, this.counts.length));
    for (let i = 0; i < n; i++) this.items[cursor[cellOf(i)]!++] = i;
  }
}

export function crossPCFEnvelopeRunner(a0: CellCloud, b0: CellCloud, p: PcfEnvelopeParams): PcfEnvelopeRunner {
  if (a0.xs.length === 0 || b0.xs.length === 0) throw new Error("crossPCFEnvelope: both populations must be non-empty");
  const nullModel = p.nullModel ?? "shift";
  if (a0.xs === b0.xs && a0.ys === b0.ys) {
    throw new Error("crossPCFEnvelope: A and B are the same population — neither null has content for a self-pair");
  }
  const win = resolveEnvelopeWindow(p, nullModel, "crossPCFEnvelope");
  // As in `pcf.ts`: an explicit domain drops the cells outside it; a bare bbox drops nothing.
  const a = p.domain ? inside(a0, win.domain) : a0;
  const b = p.domain ? inside(b0, win.domain) : b0;
  const b0In = b;
  const nA = a.xs.length;
  const nB = b.xs.length;
  if (nA === 0 || nB === 0) throw new Error("crossPCFEnvelope: no cells of A or B inside the domain");

  const [minX, minY, maxX, maxY] = win.domain.bbox;
  const roiArea = Math.max(win.measuredArea, 1e-12);
  const B = p.nBins;
  if (B > 256) throw new Error(`crossPCFEnvelope: nBins=${B} exceeds the 256 a byte bin index holds`);
  const dr = p.rMax / B;
  const denom = nA * (nB / roiArea);
  const rnd = mulberry32(p.seed ?? 0x5eed);
  const alpha = p.alpha ?? 0.05;
  if (p.shifts && nullModel === "label") throw new Error("crossPCFEnvelope: `shifts` apply to the shift null only");
  // Explicit shifts are checked and copied up front, so a bad vector fails before any curve is
  // committed and the caller's array can change afterwards without effect.
  const explicit = p.shifts?.map(([vx, vy]) => [vx, vy] as const);
  if (explicit && win.edge.edge === "erode") {
    const R = win.edge.maxShift;
    for (const [vx, vy] of explicit) {
      if (vx * vx + vy * vy > R * R * (1 + 1e-9)) throw new Error(`crossPCFEnvelope: shift (${vx}, ${vy}) is longer than maxShift=${R}`);
    }
  }
  const s = explicit ? explicit.length : (p.simulations ?? 199);
  let shiftIndex = 0;
  /** The next shift: the caller's, else a draw from `draw`. */
  const nextShift = (draw: () => [number, number]): readonly [number, number] => (explicit ? explicit[shiftIndex++]! : draw());

  const r: number[] = [];
  for (let k = 0; k < B; k++) r.push((k + 0.5) * dr);

  const prepared: Prepared =
    nullModel === "label" ? prepareLabel() : win.edge.edge === "erode" ? prepareErode(win.edge.maxShift) : prepareShift();
  const simulated: Float64Array[] = [];
  let simulateMs = 0;

  return {
    r,
    observed: prepared.observed,
    nullModel,
    total: s,
    pairs: prepared.pairs,
    nA: prepared.nA,
    nB: prepared.nB,
    get done() {
      return simulated.length;
    },
    simulated,
    step(n: number): number {
      const t0 = performance.now();
      for (let i = 0; i < n && simulated.length < s; i++) {
        const out = new Float64Array(B);
        prepared.simulate(out);
        simulated.push(out);
      }
      simulateMs += performance.now() - t0;
      return simulated.length;
    },
    finish(): PcfEnvelopeResult {
      return {
        r,
        observed: prepared.observed,
        envelope: globalRankEnvelope(prepared.observed, simulated, { alpha }),
        nullModel,
        pairs: prepared.pairs,
        nA: prepared.nA,
        nB: prepared.nB,
        window: win.info,
        simulateMs,
      };
    },
  };

  // ---- shift null: A fixed, B rigidly translated with wraparound ---------------------------------
  function prepareShift(): Prepared {
    const W = maxX - minX;
    const H = maxY - minY;
    if (!(W > 0 && H > 0)) throw new Error("crossPCFEnvelope: the shift null needs a bbox with positive extent");
    const invA = anchorWeights(a.xs, a.ys, nA, win.domain, p.rMax, B, win.edgeCorrected);

    // B in ROI-local coordinates, so wrapping is a modulo. Points outside the declared ROI are
    // folded in rather than dropped: the bbox is the torus, and a stray point would otherwise shift
    // into a region the grid does not cover.
    const b0x = new Float64Array(nB);
    const b0y = new Float64Array(nB);
    for (let j = 0; j < nB; j++) {
      b0x[j] = (((b.xs[j]! - minX) % W) + W) % W;
      b0y[j] = (((b.ys[j]! - minY) % H) + H) % H;
    }
    const bx = new Float64Array(nB);
    const by = new Float64Array(nB);

    // Finer than one cell per rMax. A 3×3 neighbourhood of rMax-sized cells covers 9·rMax² to find
    // the π·rMax² that can actually be in range — 2.9× wasted distance tests. Halving the cell makes
    // it a 5×5 of rMax/2, covering 6.25·rMax², so ~30% fewer candidates for the same answer. Finer
    // still keeps helping in theory (the limit is 4·rMax²) but the per-bucket loop overhead grows,
    // and this is the pass that runs `simulations` times.
    const CELLS_PER_RMAX = 2;
    const cols = Math.max(1, Math.ceil((W / p.rMax) * CELLS_PER_RMAX));
    const rows = Math.max(1, Math.ceil((H / p.rMax) * CELLS_PER_RMAX));
    const cw = W / cols;
    const ch = H / rows;
    const grid = new BucketGrid(cols, rows, nB);
    const cellOf = (j: number) => {
      const c = Math.min(cols - 1, Math.floor(bx[j]! / cw));
      const rr = Math.min(rows - 1, Math.floor(by[j]! / ch));
      return rr * cols + c;
    };
    // Rings needed to cover rMax at this cell size, and whether the grid is small enough that a ring
    // wraps onto itself (then every bucket is a candidate and wrapping would double-count).
    const ringC = Math.min(Math.floor(cols / 2), Math.ceil(p.rMax / cw));
    const ringR = Math.min(Math.floor(rows / 2), Math.ceil(p.rMax / ch));
    const rMax2 = p.rMax * p.rMax;

    const pass = (vx: number, vy: number, out: Float64Array): number => {
      out.fill(0);
      for (let j = 0; j < nB; j++) {
        bx[j] = b0x[j]! + vx >= W ? b0x[j]! + vx - W : b0x[j]! + vx;
        by[j] = b0y[j]! + vy >= H ? b0y[j]! + vy - H : b0y[j]! + vy;
      }
      grid.build(cellOf, nB);
      let found = 0;
      for (let i = 0; i < nA; i++) {
        const ax = a.xs[i]! - minX;
        const ay = a.ys[i]! - minY;
        const c0 = Math.min(cols - 1, Math.max(0, Math.floor(ax / cw)));
        const r0 = Math.min(rows - 1, Math.max(0, Math.floor(ay / ch)));
        const base = i * B;
        for (let dRow = -ringR; dRow <= ringR; dRow++) {
          const rr = (((r0 + dRow) % rows) + rows) % rows;
          for (let dCol = -ringC; dCol <= ringC; dCol++) {
            const cc = (((c0 + dCol) % cols) + cols) % cols;
            const cellIdx = rr * cols + cc;
            const end = grid.start[cellIdx + 1]!;
            for (let e = grid.start[cellIdx]!; e < end; e++) {
              const j = grid.items[e]!;
              // Plain Euclidean distance on the SHIFTED pattern — B' is an ordinary point pattern in
              // the ROI, so the observed estimator applies to it unchanged. (A toroidal metric here
              // instead would silently make the null use a different estimator from the observed.)
              const ddx = bx[j]! - ax;
              const ddy = by[j]! - ay;
              const d2 = ddx * ddx + ddy * ddy;
              if (d2 >= rMax2) continue;
              const k = Math.min(B - 1, (Math.sqrt(d2) / dr) | 0);
              out[k] = out[k]! + invA[base + k]!;
              found++;
            }
          }
        }
      }
      for (let k = 0; k < B; k++) out[k] = denom > 0 ? out[k]! / denom : 0;
      return found;
    };

    const observed = new Float64Array(B);
    const pairs = pass(0, 0, observed);
    const wrap = (v: number, L: number) => ((v % L) + L) % L;
    return {
      observed,
      pairs,
      nA,
      nB,
      simulate: (out) => {
        const [vx, vy] = nextShift(() => [rnd() * W, rnd() * H]);
        pass(wrap(vx, W), wrap(vy, H), out);
      },
    };
  }

  // ---- eroded-window shift: B translated by at most R, no wrap, measured on W ⊖ R -----------------
  function prepareErode(maxShift: number): Prepared {
    const measured = win.measured;
    // Indexed and scored from one snapshot, so the caller changing B between steps cannot make the
    // grid and the positions disagree.
    const b = { xs: Float64Array.from(b0In.xs), ys: Float64Array.from(b0In.ys) };
    const area = Math.max(win.measuredArea, 1e-12);
    // Anchors: A inside the eroded window. They never move, so their weights (clipped to the
    // ERODED window, the one both curves are measured on) are computed once.
    const ae = inside(a, measured);
    const nAe = ae.xs.length;
    if (nAe === 0) throw new Error(`crossPCFEnvelope: no A cells lie at least maxShift=${maxShift} inside the domain`);
    const invA = anchorWeights(ae.xs, ae.ys, nAe, measured, p.rMax, B, win.edgeCorrected);

    // B is indexed where it actually is, over the full window; a shift by v is a query at a − v.
    const cell = Math.max(p.rMax, 1e-9);
    const cols = Math.max(1, Math.ceil((maxX - minX) / cell) + 1);
    const rows = Math.max(1, Math.ceil((maxY - minY) / cell) + 1);
    const grid = new BucketGrid(cols, rows, nB);
    const colOf = (x: number) => Math.floor((x - minX) / cell);
    const rowOf = (y: number) => Math.floor((y - minY) / cell);
    grid.build((j) => Math.min(rows - 1, Math.max(0, rowOf(b.ys[j]!))) * cols + Math.min(cols - 1, Math.max(0, colOf(b.xs[j]!))), nB);
    const inMeasured = new Uint8Array(nB);
    const rMax2 = p.rMax * p.rMax;
    let lastLanded = 0;

    /** One curve for B shifted by (vx, vy); returns the pairs found. */
    const pass = (vx: number, vy: number, out: Float64Array): number => {
      out.fill(0);
      // ρ_B of THIS pattern: the shifted cells that land in the measured window, over its area —
      // the same estimator the observed curve uses on its own cells.
      let landed = 0;
      for (let j = 0; j < nB; j++) {
        const hit = domainContains(measured, b.xs[j]! + vx, b.ys[j]! + vy);
        inMeasured[j] = hit ? 1 : 0;
        if (hit) landed++;
      }
      let found = 0;
      for (let i = 0; i < nAe; i++) {
        const ax = ae.xs[i]!;
        const ay = ae.ys[i]!;
        const c0 = colOf(ax - vx);
        const r0 = rowOf(ay - vy);
        const base = i * B;
        for (let rr = r0 - 1; rr <= r0 + 1; rr++) {
          if (rr < 0 || rr >= rows) continue;
          for (let cc = c0 - 1; cc <= c0 + 1; cc++) {
            if (cc < 0 || cc >= cols) continue;
            const idx = rr * cols + cc;
            const end = grid.start[idx + 1]!;
            for (let e = grid.start[idx]!; e < end; e++) {
              const j = grid.items[e]!;
              if (!inMeasured[j]) continue;
              const ddx = b.xs[j]! + vx - ax;
              const ddy = b.ys[j]! + vy - ay;
              const d2 = ddx * ddx + ddy * ddy;
              if (d2 >= rMax2) continue;
              const k = Math.min(B - 1, (Math.sqrt(d2) / dr) | 0);
              out[k] = out[k]! + invA[base + k]!;
              found++;
            }
          }
        }
      }
      const den = nAe * (landed / area);
      for (let k = 0; k < B; k++) out[k] = den > 0 ? out[k]! / den : 0;
      lastLanded = landed;
      return found;
    };

    const observed = new Float64Array(B);
    const pairs = pass(0, 0, observed);
    const nBe = lastLanded;
    if (nBe === 0) throw new Error(`crossPCFEnvelope: no B cells lie at least maxShift=${maxShift} inside the domain`);
    return {
      observed,
      pairs,
      nA: nAe,
      nB: nBe,
      simulate: (out) => {
        const [vx, vy] = nextShift(() => discShift(maxShift, rnd));
        pass(vx, vy, out);
      },
    };
  }

  // ---- label null: positions fixed, A/B shuffled within the union --------------------------------
  function prepareLabel(): Prepared {
    const m = nA + nB;
    const xs = new Float64Array(m);
    const ys = new Float64Array(m);
    for (let i = 0; i < nA; i++) {
      xs[i] = a.xs[i]!;
      ys[i] = a.ys[i]!;
    }
    for (let j = 0; j < nB; j++) {
      xs[nA + j] = b.xs[j]!;
      ys[nA + j] = b.ys[j]!;
    }
    // Any union point can become the anchor under a relabelling, so weights cover the union.
    const invU = anchorWeights(xs, ys, m, win.domain, p.rMax, B, win.edgeCorrected);

    let gMinX = Infinity;
    let gMinY = Infinity;
    let gMaxX = -Infinity;
    let gMaxY = -Infinity;
    for (let i = 0; i < m; i++) {
      if (xs[i]! < gMinX) gMinX = xs[i]!;
      if (xs[i]! > gMaxX) gMaxX = xs[i]!;
      if (ys[i]! < gMinY) gMinY = ys[i]!;
      if (ys[i]! > gMaxY) gMaxY = ys[i]!;
    }
    const cell = Math.max(p.rMax, 1e-9);
    const cols = Math.max(1, Math.ceil((gMaxX - gMinX) / cell) + 1);
    const rows = Math.max(1, Math.ceil((gMaxY - gMinY) / cell) + 1);
    const colOf = (x: number) => Math.min(cols - 1, Math.max(0, Math.floor((x - gMinX) / cell)));
    const rowOf = (y: number) => Math.min(rows - 1, Math.max(0, Math.floor((y - gMinY) / cell)));
    const grid = new BucketGrid(cols, rows, m);
    grid.build((i) => rowOf(ys[i]!) * cols + colOf(xs[i]!), m);
    const rMax2 = p.rMax * p.rMax;

    // Under this null the positions never move, so which pairs are within r — and in which bin — is
    // the same for every simulation. Built once; each relabelling is a linear scan of it.
    let nPairs = 0;
    const walk = (visit: (i: number, j: number, bin: number) => void) => {
      for (let i = 0; i < m; i++) {
        const x = xs[i]!;
        const y = ys[i]!;
        const c0 = colOf(x);
        const r0 = rowOf(y);
        for (let dRow = -1; dRow <= 1; dRow++) {
          const rr = r0 + dRow;
          if (rr < 0 || rr >= rows) continue;
          for (let dCol = -1; dCol <= 1; dCol++) {
            const cc = c0 + dCol;
            if (cc < 0 || cc >= cols) continue;
            const idx = rr * cols + cc;
            const end = grid.start[idx + 1]!;
            for (let e = grid.start[idx]!; e < end; e++) {
              const j = grid.items[e]!;
              if (j <= i) continue; // unordered, each pair once
              const ddx = xs[j]! - x;
              const ddy = ys[j]! - y;
              const d2 = ddx * ddx + ddy * ddy;
              if (d2 >= rMax2) continue;
              visit(i, j, Math.min(B - 1, (Math.sqrt(d2) / dr) | 0));
            }
          }
        }
      }
    };
    walk(() => {
      nPairs++;
    });
    const maxPairs = p.maxPairs ?? DEFAULT_MAX_PAIRS;
    if (nPairs > maxPairs) {
      throw new Error(`crossPCFEnvelope: ${nPairs} pairs within rMax=${p.rMax} exceeds maxPairs=${maxPairs} — lower rMax or raise the cap`);
    }
    const pi = new Int32Array(nPairs);
    const pj = new Int32Array(nPairs);
    const pb = new Uint8Array(nPairs);
    let w = 0;
    walk((i, j, bin) => {
      pi[w] = i;
      pj[w] = j;
      pb[w] = bin;
      w++;
    });

    const curve = (label: Uint8Array, out: Float64Array): Float64Array => {
      out.fill(0);
      for (let e = 0; e < nPairs; e++) {
        const i = pi[e]!;
        const j = pj[e]!;
        const li = label[i]!;
        const lj = label[j]!;
        // Labels are binary over the union (1 = A, 0 = B), so a pair contributes exactly when the
        // two differ, and whichever endpoint is A is the anchor whose weight applies. Both
        // directions are covered without storing the pair twice.
        if (li === lj) continue;
        const k = pb[e]!;
        const anchor = li === 1 ? i : j;
        out[k] = out[k]! + invU[anchor * B + k]!;
      }
      for (let k = 0; k < B; k++) out[k] = denom > 0 ? out[k]! / denom : 0;
      return out;
    };

    const observedLabel = new Uint8Array(m);
    observedLabel.fill(1, 0, nA); // A first, B after — matches how the union was built
    const observed = curve(observedLabel, new Float64Array(B));

    const perm = new Uint8Array(m);
    return {
      observed,
      pairs: nPairs,
      nA,
      nB,
      simulate: (out) => {
        perm.set(observedLabel);
        for (let i = m - 1; i > 0; i--) {
          const j = Math.floor(rnd() * (i + 1));
          const t = perm[i]!;
          perm[i] = perm[j]!;
          perm[j] = t;
        }
        curve(perm, out);
      },
    };
  }
}

/** Run every simulation and build the envelope, in one blocking call. The convenient form for tests
 *  and offline work; a UI should drive `crossPCFEnvelopeRunner` in batches instead. */
export function crossPCFEnvelope(a: CellCloud, b: CellCloud, p: PcfEnvelopeParams): PcfEnvelopeResult {
  const run = crossPCFEnvelopeRunner(a, b, p);
  run.step(run.total);
  return run.finish();
}
