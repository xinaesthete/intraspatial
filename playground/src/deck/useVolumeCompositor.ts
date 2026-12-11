// Translucent volumes over a Deck: `VolumeCompositor` (ADR-0025) run after each of
// the Deck's frames, on the page's one device. Give the Deck the returned `ref`, `onAfterRender` and
// `onInteractionStateChange`.
//
// deck cannot see the sources (they are not layers), so a change to them asks deck for a frame.
// Keep `sources` and `options` stable (useMemo) or deck redraws every render.
//
// While the view moves (a drag, a zoom, a transition) the march runs at `preview` resolution; once
// it has been still for a moment, one more frame draws it in full.

import type { InteractionState } from "@deck.gl/core";
import type { DeckGLRef } from "@deck.gl/react";
import { type CompositorOptions, compositeAfterDeck, type DenseFieldSource, VolumeCompositor } from "@intraspatial/deck";
import type { Device } from "@luma.gl/core";
import { type RefObject, useCallback, useEffect, useMemo, useRef } from "react";

/** How long the view must be still before the full-resolution frame (a wheel zoom stops and starts). */
const SETTLE_MS = 200;

export interface VolumeCompositorHandle {
  /** For the Deck's `ref`. */
  readonly ref: RefObject<DeckGLRef | null>;
  /** For the Deck's `onAfterRender`. */
  readonly onAfterRender: (context: { device: Device }) => void;
  /** For the Deck's `onInteractionStateChange`. */
  readonly onInteractionStateChange: (state: InteractionState) => void;
}

export function useVolumeCompositor(
  device: GPUDevice | null,
  sources: readonly DenseFieldSource[],
  options?: CompositorOptions,
  /** The resolution while the view moves; 1 turns the preview off. */
  preview = 0.5,
): VolumeCompositorHandle {
  const ref = useRef<DeckGLRef | null>(null);
  const compositor = useMemo(() => (device ? new VolumeCompositor(device) : null), [device]);
  useEffect(() => () => compositor?.destroy(), [compositor]);
  const latest = useRef({ sources, options, preview });
  useEffect(() => {
    latest.current = { sources, options, preview };
    ref.current?.deck?.redraw("volume compositor: sources changed");
  }, [sources, options, preview]);

  const moving = useRef(false);
  const settle = useRef<ReturnType<typeof setTimeout> | undefined>(undefined);
  useEffect(() => () => clearTimeout(settle.current), []);
  const onInteractionStateChange = useCallback((state: InteractionState) => {
    clearTimeout(settle.current);
    if (state.isDragging || state.isPanning || state.isRotating || state.isZooming || state.inTransition) {
      moving.current = true;
      return;
    }
    settle.current = setTimeout(() => {
      moving.current = false;
      ref.current?.deck?.redraw("volume compositor: view settled");
    }, SETTLE_MS);
  }, []);

  const onAfterRender = useCallback(
    ({ device: luma }: { device: Device }) => {
      const deck = ref.current?.deck;
      if (!compositor || !deck) return;
      const { sources, options, preview } = latest.current;
      const resolution = moving.current ? preview : (options?.resolution ?? 1);
      compositeAfterDeck(compositor, luma, deck.getViewports(), sources, { ...options, resolution });
    },
    [compositor],
  );
  return { ref, onAfterRender, onInteractionStateChange };
}
