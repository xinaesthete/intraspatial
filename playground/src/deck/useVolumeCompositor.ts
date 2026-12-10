// Translucent volumes over a Deck: `VolumeCompositor` (ADR-0025) run after each of
// the Deck's frames, on the page's one device. Give the Deck the returned `ref` and `onAfterRender`.
//
// deck cannot see the sources (they are not layers), so a change to them asks deck for a frame.
// Keep `sources` and `options` stable (useMemo) or deck redraws every render.

import type { DeckGLRef } from "@deck.gl/react";
import { type CompositorOptions, compositeAfterDeck, type DenseFieldSource, VolumeCompositor } from "@intraspatial/deck";
import type { Device } from "@luma.gl/core";
import { type RefObject, useCallback, useEffect, useMemo, useRef } from "react";

export interface VolumeCompositorHandle {
  /** For the Deck's `ref`. */
  readonly ref: RefObject<DeckGLRef | null>;
  /** For the Deck's `onAfterRender`. */
  readonly onAfterRender: (context: { device: Device }) => void;
}

export function useVolumeCompositor(
  device: GPUDevice | null,
  sources: readonly DenseFieldSource[],
  options?: CompositorOptions,
): VolumeCompositorHandle {
  const ref = useRef<DeckGLRef | null>(null);
  const compositor = useMemo(() => (device ? new VolumeCompositor(device) : null), [device]);
  useEffect(() => () => compositor?.destroy(), [compositor]);
  const latest = useRef({ sources, options });
  useEffect(() => {
    latest.current = { sources, options };
    ref.current?.deck?.redraw("volume compositor: sources changed");
  }, [sources, options]);
  const onAfterRender = useCallback(
    ({ device: luma }: { device: Device }) => {
      const deck = ref.current?.deck;
      if (!compositor || !deck) return;
      compositeAfterDeck(compositor, luma, deck.getViewports(), latest.current.sources, latest.current.options);
    },
    [compositor],
  );
  return { ref, onAfterRender };
}
