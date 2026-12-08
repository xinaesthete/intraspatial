// Erosion and dilation of a `Domain` by a disc — "every point at least r inside W" and "every point
// within r of W" — the window operations a spatial statistic needs when it has to stay away from,
// or reach past, the edge of what was observed.
//
// The first consumer is the eroded-window shift null of `pcfEnvelope.ts`: shift B by at most R, and
// measure only inside `W ⊖ R`, so that every shifted cell scored there came from inside W. The same
// operations are what a "core vs margin" split of a tissue region, a buffer around an annotation, or
// a guard band against a ragged mask edge are built from, so they live here rather than in the PCF.
//
// ## What is exact and what is not
//
// A **rect** erodes to a rect, exactly. Everything else goes through a raster: a polygon is
// rasterised at `pixel` (pixel centres, even–odd), and the raster is thresholded on an exact
// Euclidean distance transform measured in WORLD units (pixels need not be square).
//
// A raster cannot represent the eroded set exactly — the boundary of `P ⊖ R` has circular arcs — so
// the raster answer has to err to one side, and the side is chosen by the consumer:
//
//   - **Erosion is conservative.** A pixel is kept only when its whole square is at least R from
//     every outside pixel's whole square. With centre distance `d` to the nearest outside pixel
//     centre, the closest any two points of those squares can be is `d − diag`, so the test is
//     `d − diag ≥ R`. A polygon is first rasterised with every pixel its boundary passes through
//     counted as outside, so a hole or notch thinner than a pixel — which centre sampling alone
//     would miss — still pushes the eroded window away from it. The eroded raster is therefore inside the true `W ⊖ R` by up to one pixel
//     diagonal, and never outside it. That is the direction the shift null needs: a cell scored in
//     the eroded window must not be able to have come from outside W.
//   - **Dilation is by pixel centre**: a pixel is in when its centre is within R of an inside
//     pixel's centre. Off by up to a pixel either way; it is a buffer, not a guarantee.
//
// ## Dimension
//
// `edtWorld` is written over an n-dimensional raster (`shape`, `spacing`) because the
// Felzenszwalb–Huttenlocher transform is one pass per axis; a 3D domain needs nothing new here
// beyond a 3D `Domain` kind to call it with. Only the `Domain` plumbing below is 2D.

import { type Domain, domainContains, type MaskDomain, maskDomain, rectDomain } from "./domain";

type Box = readonly [number, number, number, number];

/** 1-D squared distance transform (Felzenszwalb & Huttenlocher's lower envelope of parabolas) over
 *  unit spacing: `d[q] = min_p (q − p)² + f[p]`. */
function edt1(f: Float64Array, n: number, d: Float64Array, v: Int32Array, z: Float64Array): void {
  let k = 0;
  v[0] = 0;
  z[0] = -Infinity;
  z[1] = Infinity;
  for (let q = 1; q < n; q++) {
    let s = (f[q]! + q * q - (f[v[k]!]! + v[k]! * v[k]!)) / (2 * q - 2 * v[k]!);
    while (s <= z[k]!) {
      k--;
      s = (f[q]! + q * q - (f[v[k]!]! + v[k]! * v[k]!)) / (2 * q - 2 * v[k]!);
    }
    k++;
    v[k] = q;
    z[k] = s;
    z[k + 1] = Infinity;
  }
  k = 0;
  for (let q = 0; q < n; q++) {
    while (z[k + 1]! < q) k++;
    d[q] = (q - v[k]!) * (q - v[k]!) + f[v[k]!]!;
  }
}

/**
 * Exact Euclidean distance, in world units, from each cell of an n-dimensional raster to the nearest
 * cell where `target` is non-zero, between cell centres. `shape` and `spacing` are per axis with the
 * LAST axis fastest in memory (row-major: `[height, width]` for a 2D image). `Infinity` everywhere
 * when no cell is a target.
 */
export function edtWorld(target: Uint8Array, shape: readonly number[], spacing: readonly number[]): Float64Array {
  const total = shape.reduce((a, b) => a * b, 1);
  if (target.length !== total) throw new Error(`edtWorld: ${target.length} cells for shape [${shape.join(", ")}]`);
  if (spacing.length !== shape.length || spacing.some((s) => !(s > 0))) throw new Error("edtWorld: one positive spacing per axis");
  // Squared world distance. "Far" must be finite for the parabola algebra; anything beyond the
  // raster's own diagonal squared is effectively infinite.
  let diag2 = 0;
  for (let a = 0; a < shape.length; a++) diag2 += (shape[a]! * spacing[a]!) ** 2;
  const FAR = 4 * diag2 + 1;
  const g = new Float64Array(total);
  let any = false;
  for (let i = 0; i < total; i++) {
    if (target[i] !== 0) any = true;
    g[i] = target[i] !== 0 ? 0 : FAR;
  }
  if (!any) return g.fill(Infinity);
  const nMax = Math.max(...shape);
  const f = new Float64Array(nMax);
  const d = new Float64Array(nMax);
  const v = new Int32Array(nMax);
  const z = new Float64Array(nMax + 1);
  // Along axis a with spacing s: min_p s²(q−p)² + g[p] = s² · min_p (q−p)² + g[p]/s².
  let stride = total;
  for (let a = 0; a < shape.length; a++) {
    const n = shape[a]!;
    stride /= n;
    const s2 = spacing[a]! ** 2;
    const outer = total / (n * stride);
    for (let o = 0; o < outer; o++) {
      for (let inner = 0; inner < stride; inner++) {
        const base = o * n * stride + inner;
        for (let q = 0; q < n; q++) f[q] = g[base + q * stride]! / s2;
        edt1(f, n, d, v, z);
        for (let q = 0; q < n; q++) g[base + q * stride] = d[q]! * s2;
      }
    }
  }
  for (let i = 0; i < total; i++) g[i] = g[i]! >= FAR ? Infinity : Math.sqrt(g[i]!);
  return g;
}

export interface DomainMorphologyOptions {
  /** Pixel size, in world units, for rasterising a polygon (a mask keeps its own). Default: the
   *  larger of `r / 16` and the long side of the bbox / 2048. */
  readonly pixel?: number;
}

/** A polygon or rect as a mask at `pixel` (pixel-centre containment), padded by `pad` pixels on
 *  every side so a dilation has room to grow. A mask comes back as it is. */
const MAX_PIXELS = 64e6;

function checkRaster(w: number, h: number, who: string): void {
  if (w * h > MAX_PIXELS) throw new Error(`${who}: a ${w}×${h} raster is past the ${MAX_PIXELS} pixel limit — raise the pixel size`);
}

export function domainToMask(d: Domain, pixel: number, pad: number | readonly [number, number] = 0): MaskDomain {
  const [padX, padY] = typeof pad === "number" ? [pad, pad] : pad;
  if (d.kind === "mask" && padX === 0 && padY === 0) return d;
  if (!(pixel > 0)) throw new Error("domainToMask: pixel must be positive");
  const [minX, minY, maxX, maxY] = d.bbox;
  if (d.kind === "mask") {
    const pw = (maxX - minX) / d.width;
    const ph = (maxY - minY) / d.height;
    const w = d.width + 2 * padX;
    const h = d.height + 2 * padY;
    checkRaster(w, h, "domainToMask");
    const data = new Uint8Array(w * h);
    for (let j = 0; j < d.height; j++) data.set(d.data.subarray(j * d.width, (j + 1) * d.width), (j + padY) * w + padX);
    const bbox: Box = [minX - padX * pw, minY - padY * ph, maxX + padX * pw, maxY + padY * ph];
    return maskDomain(bbox, w, h, data, d.derivedFrom);
  }
  const w = Math.max(1, Math.ceil((maxX - minX) / pixel)) + 2 * padX;
  const h = Math.max(1, Math.ceil((maxY - minY) / pixel)) + 2 * padY;
  checkRaster(w, h, "domainToMask");
  const x0 = minX - padX * pixel;
  const yTop = minY - padY * pixel + h * pixel;
  const data = new Uint8Array(w * h);
  for (let j = 0; j < h; j++) {
    const y = yTop - (j + 0.5) * pixel;
    for (let i = 0; i < w; i++) data[j * w + i] = domainContains(d, x0 + (i + 0.5) * pixel, y) ? 1 : 0;
  }
  return maskDomain([x0, minY - padY * pixel, x0 + w * pixel, yTop], w, h, data);
}

function defaultPixel(d: Domain, r: number): number {
  const [minX, minY, maxX, maxY] = d.bbox;
  return Math.max(r / 16, Math.max(maxX - minX, maxY - minY) / 2048);
}

/**
 * `W ⊖ r`: the points of `d` whose disc of radius `r` lies wholly inside it. A rect stays a rect and
 * is exact; a polygon or mask becomes a mask that is CONSERVATIVE by up to one pixel diagonal (never
 * keeps a point closer than `r` to the outside — see the header). Throws when nothing is left, since
 * an empty window is an error in whatever asked for it, not an answer.
 */
export function erodeDomain(d: Domain, r: number, opts: DomainMorphologyOptions = {}): Domain {
  if (!(r >= 0)) throw new Error(`erodeDomain: r=${r} must be non-negative`);
  if (r === 0) return d;
  if (d.kind === "rect") {
    const [minX, minY, maxX, maxY] = d.bbox;
    if (!(maxX - minX > 2 * r && maxY - minY > 2 * r)) {
      throw new Error(`erodeDomain: eroding by ${r} leaves nothing of a ${maxX - minX} × ${maxY - minY} rect`);
    }
    return rectDomain([minX + r, minY + r, maxX - r, maxY - r]);
  }
  const m = domainToMask(d, opts.pixel ?? defaultPixel(d, r));
  const [minX, minY, maxX, maxY] = m.bbox;
  const pw = (maxX - minX) / m.width;
  const ph = (maxY - minY) / m.height;
  // A polygon's boundary pixels count as outside (see the header). Samples every half pixel along
  // each edge, so any boundary point is within a quarter pixel of a marked pixel; `slack` covers it.
  let inside = m.data;
  let slack = 0;
  if (d.kind === "polygon") {
    inside = Uint8Array.from(m.data);
    const step = Math.min(pw, ph) / 2;
    for (const ring of d.rings) {
      const nv = ring.length / 2;
      for (let e = 0; e < nv; e++) {
        const x0 = ring[2 * e]!;
        const y0 = ring[2 * e + 1]!;
        const x1 = ring[(2 * e + 2) % ring.length]!;
        const y1 = ring[(2 * e + 3) % ring.length]!;
        const nSteps = Math.max(1, Math.ceil(Math.hypot(x1 - x0, y1 - y0) / step));
        for (let t = 0; t <= nSteps; t++) {
          const x = x0 + ((x1 - x0) * t) / nSteps;
          const y = y0 + ((y1 - y0) * t) / nSteps;
          const i = Math.floor((x - minX) / pw);
          const j = Math.floor((maxY - y) / ph);
          if (i >= 0 && j >= 0 && i < m.width && j < m.height) inside[j * m.width + i] = 0;
        }
      }
    }
    slack = Math.max(pw, ph) / 2;
  }
  // Distance to OUTSIDE, with the ring just past the raster counted as outside: pad by one.
  const W = m.width + 2;
  const H = m.height + 2;
  const outside = new Uint8Array(W * H).fill(1);
  for (let j = 0; j < m.height; j++) {
    for (let i = 0; i < m.width; i++) outside[(j + 1) * W + i + 1] = inside[j * m.width + i] === 0 ? 1 : 0;
  }
  const dist = edtWorld(outside, [H, W], [ph, pw]);
  const reach = r + Math.hypot(pw, ph) + slack;
  const data = new Uint8Array(m.width * m.height);
  let kept = 0;
  for (let j = 0; j < m.height; j++) {
    for (let i = 0; i < m.width; i++) {
      if (dist[(j + 1) * W + i + 1]! >= reach) {
        data[j * m.width + i] = 1;
        kept++;
      }
    }
  }
  if (kept === 0) throw new Error(`erodeDomain: eroding by ${r} leaves nothing of the domain`);
  return maskDomain(m.bbox, m.width, m.height, data, m.derivedFrom);
}

/**
 * `W ⊕ r`: the points within `r` of `d`, as a mask grown by enough pixels to hold it. By pixel
 * centre, so off by up to a pixel either way (see the header). A rect is rasterised too: its
 * dilation has rounded corners.
 */
export function dilateDomain(d: Domain, r: number, opts: DomainMorphologyOptions = {}): MaskDomain {
  if (!(r >= 0)) throw new Error(`dilateDomain: r=${r} must be non-negative`);
  const pixel = opts.pixel ?? defaultPixel(d, r);
  const [minX, minY, maxX, maxY] = d.bbox;
  const pw0 = d.kind === "mask" ? (maxX - minX) / d.width : pixel;
  const ph0 = d.kind === "mask" ? (maxY - minY) / d.height : pixel;
  const m = domainToMask(d, pixel, [Math.ceil(r / pw0) + 1, Math.ceil(r / ph0) + 1]);
  const [mx0, my0, mx1, my1] = m.bbox;
  const dist = edtWorld(m.data, [m.height, m.width], [(my1 - my0) / m.height, (mx1 - mx0) / m.width]);
  const data = new Uint8Array(m.width * m.height);
  for (let i = 0; i < data.length; i++) data[i] = dist[i]! <= r ? 1 : 0;
  return maskDomain(m.bbox, m.width, m.height, data, m.derivedFrom);
}
