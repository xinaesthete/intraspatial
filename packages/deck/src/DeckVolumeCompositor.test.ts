// Picking from readings taken a little earlier: the nearest within 2 px as it is, within 24 at its
// depth on the line under the asked-for pixel. Checked against deck's own OrbitViewport.
import { OrbitViewport } from "@deck.gl/core";
import { describe, expect, it } from "vite-plus/test";
import { type PointReading, pointFromReadings } from "./DeckVolumeCompositor";

const viewport = new OrbitViewport({
  width: 800,
  height: 600,
  target: [0, 0, 0],
  zoom: 4,
  rotationX: 20,
  rotationOrbit: 30,
  orbitAxis: "Y",
  fovy: 35,
});
/** A reading of the world point under pixel `pos` at depth `z` (0..1). */
const readingAt = (pos: [number, number], z: number): PointReading => {
  const [x, y, w] = viewport.unproject([pos[0], pos[1], z]);
  return { pos, viewport, point: { position: [x!, y!, w!], shell: { source: 0, level: 0 } } };
};

describe("pointFromReadings", () => {
  it("answers with the nearest reading as it is within 2 px", () => {
    const near = readingAt([400, 300], 0.6);
    const got = pointFromReadings([readingAt([380, 300], 0.4), near], [401, 299]);
    expect(got).toBe(near.point);
  });

  it("lends a reading's depth to the pixel asked for, up to 24 px away", () => {
    const got = pointFromReadings([readingAt([400, 300], 0.6)], [410, 290]);
    const [x, y, z] = viewport.project([...got!.position]);
    expect(x).toBeCloseTo(410, 3);
    expect(y).toBeCloseTo(290, 3);
    expect(z).toBeCloseTo(viewport.project([...readingAt([400, 300], 0.6).point!.position])[2]!, 6);
    expect(got!.shell).toEqual({ source: 0, level: 0 });
  });

  it("knows nothing further away, nor where the nearest reading found nothing", () => {
    expect(pointFromReadings([readingAt([400, 300], 0.6)], [430, 300])).toBeNull();
    const empty: PointReading = { pos: [401, 300], viewport, point: null };
    expect(pointFromReadings([readingAt([410, 300], 0.6), empty], [400, 300])).toBeNull();
  });

  it("without a position, gives the newest reading", () => {
    const newest = readingAt([10, 10], 0.5);
    expect(pointFromReadings([readingAt([400, 300], 0.6), newest])).toBe(newest.point);
    expect(pointFromReadings([])).toBeNull();
  });
});
