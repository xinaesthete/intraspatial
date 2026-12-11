// Translucent volumes over a Deck: `VolumeCompositor` (ADR-0025) run after each of
// the Deck's frames, on the page's one device. Give the Deck the returned `ref`, `onAfterRender` and
// `onInteractionStateChange`, and the element around it `onPointerMove` and `onPointerLeave`.
//
// deck cannot see the sources (they are not layers), so a change to them asks deck for a frame.
// Keep `sources` stable (useMemo) or deck redraws every render; `options` are compared by value.
//
// While the view moves (a drag, a zoom, a transition) the march runs at `preview` resolution; once
// it has been still for a moment, one more frame draws it in full.
//
// What is under the pointer (the first shell, else deck's opaque surface) is read back from the GPU
// as the pointer moves and after every frame. Reading is asynchronous and deck's controllers ask
// synchronously, so `pointUnder` answers with the latest reading, if it was taken where they ask.

import type { InteractionState, Viewport } from "@deck.gl/core";
import type { DeckGLRef } from "@deck.gl/react";
import {
  type CompositorOptions,
  type CompositorPoint,
  compositeAfterDeck,
  readPointAfterDeck,
  VolumeCompositor,
  type VolumeSource,
} from "@intraspatial/deck";
import type { Device } from "@luma.gl/core";
import { type PointerEvent, type RefObject, useCallback, useEffect, useMemo, useRef } from "react";

/** How long the view must be still before the full-resolution frame (a wheel zoom stops and starts). */
const SETTLE_MS = 200;
/** How far, in CSS pixels, a reading may be from where it is asked for and still answer. */
const NEAR = 2;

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
  /** The latest reading under the pointer. With `pos` (CSS pixels from the viewport's top left, as
   *  deck's controllers give it), only if it was taken there. Null: nothing there, or not known. */
  readonly pointUnder: (pos?: readonly [number, number]) => CompositorPoint | null;
}

export function useVolumeCompositor(
  device: GPUDevice | null,
  sources: readonly VolumeSource[],
  options?: CompositorOptions,
  /** The resolution while the view moves; 1 turns the preview off. */
  preview = 0.5,
): VolumeCompositorHandle {
  const ref = useRef<DeckGLRef | null>(null);
  const compositor = useMemo(() => (device ? new VolumeCompositor(device) : null), [device]);
  useEffect(() => () => compositor?.destroy(), [compositor]);
  // The options by value, so a new object with the same values asks for no frame.
  const { shading, maxSteps, resolution } = options ?? {};
  const stable = useMemo((): CompositorOptions => ({ shading, maxSteps, resolution }), [shading, maxSteps, resolution]);
  const latest = useRef({ sources, options: stable, preview });
  useEffect(() => {
    latest.current = { sources, options: stable, preview };
    ref.current?.deck?.redraw("volume compositor: sources changed");
  }, [sources, stable, preview]);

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

  // The pointer, the latest reading under it, and one reading at a time (the latest asked for next).
  const hover = useRef<{ viewport: Viewport; pos: [number, number] } | null>(null);
  const reading = useRef<{ pos: [number, number]; point: CompositorPoint | null } | null>(null);
  const queue = useRef({ busy: false, again: false });
  const read = useCallback(() => {
    const q = queue.current;
    if (q.busy) {
      q.again = true;
      return;
    }
    if (!compositor) return;
    q.busy = true;
    void (async () => {
      do {
        q.again = false;
        const at = hover.current;
        if (!at) break;
        try {
          const point = await readPointAfterDeck(compositor, at.viewport, at.pos);
          if (hover.current) reading.current = { pos: at.pos, point };
        } catch {
          reading.current = null;
        }
      } while (q.again);
      q.busy = false;
    })();
  }, [compositor]);

  const onPointerMove = useCallback(
    (event: PointerEvent<HTMLElement>) => {
      const deck = ref.current?.deck;
      const canvas = deck?.getCanvas();
      if (!deck || !canvas) return;
      const box = canvas.getBoundingClientRect();
      const x = event.clientX - box.left;
      const y = event.clientY - box.top;
      const viewport = deck.getViewports().find((v) => v.containsPixel({ x, y }));
      hover.current = viewport ? { viewport, pos: [x - viewport.x, y - viewport.y] } : null;
      read();
    },
    [read],
  );
  const onPointerLeave = useCallback(() => {
    hover.current = null;
    reading.current = null;
  }, []);
  const pointUnder = useCallback((pos?: readonly [number, number]) => {
    const r = reading.current;
    if (!r) return null;
    if (pos && (Math.abs(r.pos[0] - pos[0]) > NEAR || Math.abs(r.pos[1] - pos[1]) > NEAR)) return null;
    return r.point;
  }, []);

  const onAfterRender = useCallback(
    ({ device: luma }: { device: Device }) => {
      const deck = ref.current?.deck;
      if (!compositor || !deck) return;
      const { sources, options, preview } = latest.current;
      const resolution = moving.current ? preview : (options?.resolution ?? 1);
      compositeAfterDeck(compositor, luma, deck.getViewports(), sources, { ...options, resolution });
      // The scene under a still pointer may have changed.
      read();
    },
    [compositor, read],
  );
  return { ref, onAfterRender, onInteractionStateChange, onPointerMove, onPointerLeave, pointUnder };
}
