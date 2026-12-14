// Translucent volumes over a Deck, in React: `DeckVolumeCompositor` (from @intraspatial/deck) made
// on the page's one device and kept for the component's life. Give the Deck the returned `ref`,
// `onAfterRender` and `onInteractionStateChange`, and the element around it `onPointerMove` and
// `onPointerLeave`. Keep `sources` stable (useMemo) or deck redraws every render; `options` are
// compared by value.

import { type CompositorOptions, type CompositorPoint, DeckVolumeCompositor, type VolumeSource } from "@intraspatial/deck";
import type { InteractionState } from "@deck.gl/core";
import type { DeckGLRef } from "@deck.gl/react";
import type { Device } from "@luma.gl/core";
import { type PointerEvent, type RefObject, useCallback, useEffect, useMemo, useRef } from "react";

export interface VolumeCompositorHandle {
  /** For the Deck's `ref`. */
  readonly ref: RefObject<DeckGLRef | null>;
  /** For the Deck's `onAfterRender`. */
  readonly onAfterRender: (context: { device: Device }) => void;
  /** For the Deck's `onInteractionStateChange`. */
  readonly onInteractionStateChange: (state: InteractionState) => void;
  /** For the element around the Deck. */
  readonly onPointerMove: (event: PointerEvent<HTMLElement>) => void;
  readonly onPointerLeave: () => void;
  /** What is under `pos` in `viewport`, or under the pointer: `DeckVolumeCompositor.pointUnder`. */
  readonly pointUnder: (pos?: readonly [number, number], viewport?: { readonly id?: string }) => CompositorPoint | null;
  /** What is under a client position, read now: `DeckVolumeCompositor.readUnder`. */
  readonly readUnder: (clientX: number, clientY: number) => Promise<CompositorPoint | null>;
}

const NOTHING = () => null;
const READ_NOTHING = () => Promise.resolve(null);
const IGNORE = () => {};

export function useVolumeCompositor(
  device: GPUDevice | null,
  sources: readonly VolumeSource[],
  options?: CompositorOptions,
  /** The resolution while the view moves; 1 turns the preview off. */
  preview = 0.5,
): VolumeCompositorHandle {
  const ref = useRef<DeckGLRef | null>(null);
  const getDeck = useCallback(() => ref.current?.deck, []);
  // oxlint-disable-next-line react/refs -- getDeck reads the ref when called (after a frame), not during render
  const composite = useMemo(() => (device ? new DeckVolumeCompositor(device, getDeck) : null), [device, getDeck]);
  useEffect(() => () => composite?.destroy(), [composite]);
  useEffect(() => composite?.set(sources, options, preview), [composite, sources, options, preview]);
  const onPointerMove = useCallback(
    (event: PointerEvent<HTMLElement>) => composite?.pointerMove(event.clientX, event.clientY),
    [composite],
  );
  return {
    ref,
    onAfterRender: composite?.onAfterRender ?? IGNORE,
    onInteractionStateChange: composite?.onInteractionStateChange ?? IGNORE,
    onPointerMove,
    onPointerLeave: composite?.pointerLeave ?? IGNORE,
    pointUnder: composite?.pointUnder ?? NOTHING,
    readUnder: composite?.readUnder ?? READ_NOTHING,
  };
}
