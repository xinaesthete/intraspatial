import { describe, expect, it } from "vite-plus/test";
import { encodeWeightRatio } from "./crossPcfEnvelope";

const tier = (w: number) => w >>> 30;
const payload = (w: number) => w & 0x3fffffff;

describe("encodeWeightRatio", () => {
  it("keeps 16.16 fixed point for ordinary ratios", () => {
    expect(encodeWeightRatio(1)).toBe(65536);
    expect(tier(encodeWeightRatio(2 ** 14 - 1))).toBe(0);
  });

  it("promotes across the 2^14 boundary when rounding fills the payload", () => {
    const w = encodeWeightRatio(2 ** 14 - 1e-6);
    expect(tier(w)).toBe(1);
    expect(payload(w)).toBe(2 ** 14);
  });

  it("promotes across the 2^30 boundary when rounding fills the payload", () => {
    expect(tier(encodeWeightRatio(2 ** 30 - 1))).toBe(1);
    const w = encodeWeightRatio(2 ** 30 - 0.25);
    expect(tier(w)).toBe(2);
    expect(payload(w)).toBe(2 ** 14);
  });

  it("rejects ratios whose rounded tier-2 payload overflows near 2^46", () => {
    expect(tier(encodeWeightRatio(2 ** 46 - 2 ** 16))).toBe(2);
    expect(payload(encodeWeightRatio(2 ** 46 - 2 ** 16))).toBe(2 ** 30 - 1);
    expect(() => encodeWeightRatio(2 ** 46 - 1)).toThrow(/past 2\^46/);
    expect(() => encodeWeightRatio(2 ** 46)).toThrow(/past 2\^46/);
  });
});
