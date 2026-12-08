import { describe, expect, it } from "vite-plus/test";
import { domainArea, domainContains, polygonDomain, rectDomain } from "./domain";
import { dilateDomain, domainToMask, edtWorld, erodeDomain } from "./domainMorphology";
import { mulberry32 } from "./kernelAnalysis";

/** Brute-force distance from every cell centre to the nearest target centre, n-D, world units. */
function bruteEdt(target: Uint8Array, shape: number[], spacing: number[]): Float64Array {
  const total = target.length;
  const coord = (i: number) => {
    const c: number[] = [];
    for (let a = shape.length - 1; a >= 0; a--) {
      c[a] = i % shape[a]!;
      i = Math.floor(i / shape[a]!);
    }
    return c;
  };
  const out = new Float64Array(total).fill(Infinity);
  for (let i = 0; i < total; i++) {
    const ci = coord(i);
    for (let j = 0; j < total; j++) {
      if (!target[j]) continue;
      const cj = coord(j);
      let d2 = 0;
      for (let a = 0; a < shape.length; a++) d2 += ((ci[a]! - cj[a]!) * spacing[a]!) ** 2;
      out[i] = Math.min(out[i]!, Math.sqrt(d2));
    }
  }
  return out;
}

/** Distance from (x, y) to the nearest edge of a closed ring. */
function distToRing(ring: [number, number][], x: number, y: number): number {
  let best = Infinity;
  for (let e = 0; e < ring.length; e++) {
    const [x0, y0] = ring[e]!;
    const [x1, y1] = ring[(e + 1) % ring.length]!;
    const dx = x1 - x0;
    const dy = y1 - y0;
    const t = Math.max(0, Math.min(1, ((x - x0) * dx + (y - y0) * dy) / (dx * dx + dy * dy)));
    best = Math.min(best, Math.hypot(x - (x0 + t * dx), y - (y0 + t * dy)));
  }
  return best;
}

const L_RING: [number, number][] = [
  [0, 0],
  [400, 0],
  [400, 150],
  [150, 150],
  [150, 400],
  [0, 400],
];

describe("edtWorld", () => {
  it("matches brute force on an anisotropic 2D raster", () => {
    const rnd = mulberry32(11);
    const shape = [13, 17];
    const target = Uint8Array.from({ length: 13 * 17 }, () => (rnd() < 0.08 ? 1 : 0));
    const got = edtWorld(target, shape, [2.5, 1]);
    const want = bruteEdt(target, shape, [2.5, 1]);
    let worst = 0;
    for (let i = 0; i < got.length; i++) worst = Math.max(worst, Math.abs(got[i]! - want[i]!));
    expect(worst).toBeLessThan(1e-9);
  });

  it("is n-dimensional: matches brute force in 3D", () => {
    const rnd = mulberry32(5);
    const shape = [6, 7, 8];
    const target = Uint8Array.from({ length: 6 * 7 * 8 }, () => (rnd() < 0.05 ? 1 : 0));
    const got = edtWorld(target, shape, [3, 1, 1.5]);
    const want = bruteEdt(target, shape, [3, 1, 1.5]);
    let worst = 0;
    for (let i = 0; i < got.length; i++) worst = Math.max(worst, Math.abs(got[i]! - want[i]!));
    expect(worst).toBeLessThan(1e-9);
  });

  it("is Infinity with no targets", () => {
    expect([...edtWorld(new Uint8Array(4), [2, 2], [1, 1])].every((v) => v === Infinity)).toBe(true);
  });
});

describe("erodeDomain", () => {
  it("erodes a rect exactly", () => {
    const d = erodeDomain(rectDomain([0, 0, 100, 60]), 10);
    expect(d).toEqual({ kind: "rect", bbox: [10, 10, 90, 50] });
    expect(() => erodeDomain(rectDomain([0, 0, 100, 20]), 10)).toThrow(/leaves nothing/);
  });

  it("is conservative on a concave polygon, and loses at most a pixel diagonal", () => {
    const R = 40;
    const pixel = 2;
    const e = erodeDomain(polygonDomain(L_RING), R, { pixel });
    expect(e.kind).toBe("mask");
    if (e.kind !== "mask") return;
    const [minX, , , maxY] = e.bbox;
    const pw = (e.bbox[2] - minX) / e.width;
    const ph = (maxY - e.bbox[1]) / e.height;
    let tooClose = 0;
    let missed = 0;
    for (let j = 0; j < e.height; j++) {
      for (let i = 0; i < e.width; i++) {
        const x = minX + (i + 0.5) * pw;
        const y = maxY - (j + 0.5) * ph;
        const inL = domainContains(polygonDomain(L_RING), x, y);
        const depth = inL ? distToRing(L_RING, x, y) : -1;
        if (e.data[j * e.width + i]) {
          // Every point of a kept pixel is at least R from the outside.
          if (depth - Math.hypot(pw, ph) / 2 < R - 1e-9) tooClose++;
        } else if (depth >= R + 2 * Math.hypot(pw, ph) + pw) {
          missed++;
        }
      }
    }
    expect(tooClose).toBe(0);
    expect(missed).toBe(0);
    // Inner L: two rects (400−2R)×(150−2R) and (150−2R)×(400−2R), overlapping in (150−2R)², plus
    // the R×R square at the re-entrant corner less the quarter disc round its vertex.
    const exact = 2 * (400 - 2 * R) * (150 - 2 * R) - (150 - 2 * R) ** 2 + (1 - Math.PI / 4) * R * R;
    const area = domainArea(e);
    expect(area).toBeLessThanOrEqual(exact);
    // Conservative by at most a pixel diagonal plus the boundary-pixel margin, all round the inner
    // L's perimeter (2 × (320 + 320)).
    const lost = 2 * (320 + 320) * (Math.hypot(pw, ph) + pw);
    expect(area).toBeGreaterThan(exact - lost);
  });

  it("keeps away from a hole thinner than a pixel", () => {
    // Every pixel centre misses the hole, so centre sampling alone would erode as if it were not there.
    const shape: [number, number][][] = [
      [
        [0, 0],
        [100, 0],
        [100, 100],
        [0, 100],
      ],
      [
        [49.1, 20],
        [49.2, 20],
        [49.2, 80],
        [49.1, 80],
      ],
    ];
    const e = erodeDomain(polygonDomain(shape), 5, { pixel: 2 });
    for (const x of [44.5, 49, 49.15, 51, 53.5]) expect(domainContains(e, x, 51)).toBe(false);
    expect(domainContains(e, 30, 51)).toBe(true);
  });

  it("throws when nothing survives", () => {
    expect(() => erodeDomain(polygonDomain(L_RING), 100, { pixel: 4 })).toThrow(/leaves nothing/);
  });
});

describe("dilateDomain", () => {
  it("grows a square by r with rounded corners", () => {
    const r = 20;
    const d = dilateDomain(rectDomain([0, 0, 100, 100]), r, { pixel: 1 });
    const exact = 100 * 100 + 4 * 100 * r + Math.PI * r * r;
    expect(Math.abs(domainArea(d) - exact) / exact).toBeLessThan(0.01);
    expect(domainContains(d, -r + 1, 50)).toBe(true);
    expect(domainContains(d, -r + 1, -r + 1)).toBe(false); // the corner is round
  });

  it("round-trips through a mask at the mask's own resolution", () => {
    const m = domainToMask(polygonDomain(L_RING), 5);
    expect(domainToMask(m, 1)).toBe(m);
    expect(Math.abs(domainArea(m) - (400 * 150 + 150 * 250)) / (400 * 150 + 150 * 250)).toBeLessThan(0.01);
  });
});
