// The wiring to deck: which changes ask for a frame, and the full frame once the view is still.
import { getDevice } from "../../../src/gpu/device";
import { describe, expect, it, vi } from "vite-plus/test";
import { type CompositorDeck, DeckVolumeCompositor } from "./DeckVolumeCompositor";

function fakeDeck() {
  const reasons: string[] = [];
  const deck: CompositorDeck = { getCanvas: () => null, getViewports: () => [], redraw: (reason) => void reasons.push(String(reason)) };
  return { deck, reasons };
}
const still = { isDragging: false, isPanning: false, isRotating: false, isZooming: false, inTransition: false };

describe("DeckVolumeCompositor", () => {
  it("asks for a frame when the sources or the options' values change, not otherwise", async () => {
    const { deck, reasons } = fakeDeck();
    const composite = new DeckVolumeCompositor(await getDevice(), () => deck);
    const sources: never[] = [];
    composite.set(sources, { shading: 1 });
    composite.set(sources, { shading: 1 });
    expect(reasons).toHaveLength(1);
    composite.set(sources, { shading: 0 });
    composite.set([], { shading: 0 });
    composite.set([], { shading: 0 }, 1);
    expect(reasons).toHaveLength(4);
    composite.destroy();
  });

  it("draws a full frame once the view has been still for a moment", async () => {
    vi.useFakeTimers();
    try {
      const { deck, reasons } = fakeDeck();
      const composite = new DeckVolumeCompositor(await getDevice(), () => deck);
      composite.onInteractionStateChange({ ...still, isRotating: true });
      vi.advanceTimersByTime(1000);
      expect(reasons).toEqual([]);
      composite.onInteractionStateChange(still);
      vi.advanceTimersByTime(100);
      // Moving again before it settles: still no frame.
      composite.onInteractionStateChange({ ...still, isZooming: true });
      composite.onInteractionStateChange(still);
      vi.advanceTimersByTime(199);
      expect(reasons).toEqual([]);
      vi.advanceTimersByTime(1);
      expect(reasons).toEqual(["volume compositor: view settled"]);
      composite.destroy();
    } finally {
      vi.useRealTimers();
    }
  });
});
