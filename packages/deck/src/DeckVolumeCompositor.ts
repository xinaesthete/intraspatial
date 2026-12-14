// A `VolumeCompositor` (ADR-0025) wired to one Deck, without a UI framework: it composites after
// each of the Deck's frames, runs a cheaper preview while the view moves, and reads back what is
// under the pointer for picking and `PivotOrbitController`.
//
// Give the Deck `onAfterRender` and `onInteractionStateChange`; call `pointerMove` / `pointerLeave`
// from the element around it; hand `set` the sources whenever they change.
//
// deck cannot see the sources (they are not layers), so `set` asks deck for a frame when they or the
// options change: sources by identity, options by value.
//
// Reading is asynchronous and deck's controllers ask synchronously, so `pointUnder` answers from the
// readings taken since the scene last changed (see `pointFromReadings`).

import type { Deck, InteractionState, Viewport } from "@deck.gl/core";
import type { Device } from "@luma.gl/core";
import {
  type CompositorOptions,
  type CompositorPoint,
  compositeAfterDeck,
  readPointAfterDeck,
  VolumeCompositor,
  type VolumeSource,
} from "./VolumeCompositor";

/** How long the view must be still before the full-resolution frame (a wheel zoom stops and starts). */
const SETTLE_MS = 200;
/** How far, in CSS pixels, a reading may be from where it is asked for and answer as it is. */
const NEAR = 2;
/** Further, up to this, a reading lends its depth: the point is on the line under the pointer. */
const REACH = 24;
/** Readings kept since the scene last changed: a drag starts only after the pointer has moved on. */
const KEPT = 32;

/** What of a Deck the compositor uses. */
export type CompositorDeck = Pick<Deck, "getCanvas" | "getViewports" | "redraw">;

/** What was under the pointer at `pos` (CSS pixels from the viewport's top left), in `viewport`. */
export interface PointReading {
  readonly pos: readonly [number, number];
  readonly viewport: Pick<Viewport, "id" | "project" | "unproject">;
  readonly point: CompositorPoint | null;
}

/**
 * The point under `pos` from recent readings: the nearest reading as it is if taken within 2 px;
 * within 24, its depth on the line under `pos` (an estimate); else null. With `viewport`, only
 * readings taken in the view of that id count. Without `pos`, the newest reading.
 */
export function pointFromReadings(
  readings: readonly PointReading[],
  pos?: readonly [number, number],
  viewport?: { readonly id?: string },
): CompositorPoint | null {
  if (!pos) return readings.at(-1)?.point ?? null;
  let best: PointReading | undefined;
  let away = Infinity;
  for (const r of readings) {
    if (viewport?.id !== undefined && r.viewport.id !== viewport.id) continue;
    const d = Math.max(Math.abs(r.pos[0] - pos[0]), Math.abs(r.pos[1] - pos[1]));
    if (d < away) [best, away] = [r, d];
  }
  if (!best?.point || away > REACH) return null;
  if (away <= NEAR) return best.point;
  const z = best.viewport.project([...best.point.position])[2] ?? 0;
  const [x, y, w] = best.viewport.unproject([pos[0], pos[1], z]);
  return { ...best.point, position: [x ?? 0, y ?? 0, w ?? 0] };
}

const sameOptions = (a: CompositorOptions, b: CompositorOptions) =>
  a.shading === b.shading &&
  a.maxSteps === b.maxSteps &&
  a.resolution === b.resolution &&
  a.scatter === b.scatter &&
  (a.light ?? []).join() === (b.light ?? []).join();

export class DeckVolumeCompositor {
  private readonly compositor: VolumeCompositor;
  private sources: readonly VolumeSource[] = [];
  private options: CompositorOptions = {};
  private preview = 0.5;
  private moving = false;
  private settle: ReturnType<typeof setTimeout> | undefined;
  /** The pointer, in client coordinates: resolved against the canvas and views of each frame. */
  private hover: { clientX: number; clientY: number } | null = null;
  /** Newest last. */
  private readings: PointReading[] = [];
  /** Bumped when what was read stops holding (a frame, the pointer leaving): a reading begun
   *  before is dropped. */
  private generation = 0;
  private busy = false;
  private again = false;

  /** `getDeck` is asked each time, as a Deck may be made after this. */
  constructor(
    device: GPUDevice,
    private readonly getDeck: () => CompositorDeck | null | undefined,
  ) {
    this.compositor = new VolumeCompositor(device);
  }

  /** What to draw. `preview` is the resolution while the view moves; 1 turns the preview off. */
  set(sources: readonly VolumeSource[], options: CompositorOptions = {}, preview = 0.5): void {
    if (sources === this.sources && sameOptions(options, this.options) && preview === this.preview) return;
    this.sources = sources;
    this.options = options;
    this.preview = preview;
    this.getDeck()?.redraw("volume compositor: sources changed");
  }

  /** For the Deck's `onAfterRender`. */
  readonly onAfterRender = ({ device }: { device: Device }): void => {
    const deck = this.getDeck();
    if (!deck) return;
    const resolution = this.moving ? this.preview : (this.options.resolution ?? 1);
    compositeAfterDeck(this.compositor, device, deck.getViewports(), this.sources, { ...this.options, resolution });
    // The scene may have changed: what was read no longer holds, and under a still pointer is read again.
    this.generation++;
    this.readings = [];
    this.read();
  };

  /** For the Deck's `onInteractionStateChange`. */
  readonly onInteractionStateChange = (state: InteractionState): void => {
    clearTimeout(this.settle);
    if (state.isDragging || state.isPanning || state.isRotating || state.isZooming || state.inTransition) {
      this.moving = true;
      return;
    }
    this.settle = setTimeout(() => {
      this.moving = false;
      this.getDeck()?.redraw("volume compositor: view settled");
    }, SETTLE_MS);
  };

  /** The pointer moved, in client coordinates. */
  readonly pointerMove = (clientX: number, clientY: number): void => {
    this.hover = { clientX, clientY };
    this.read();
  };

  readonly pointerLeave = (): void => {
    this.hover = null;
    this.generation++;
    this.readings = [];
  };

  /** What is under `pos` (CSS pixels from the viewport's top left, as deck's controllers give it),
   *  in `viewport` if given (as a `PivotPicker` is), or without `pos` under the pointer: see
   *  `pointFromReadings`. Null: nothing, or not known yet. */
  readonly pointUnder = (pos?: readonly [number, number], viewport?: { readonly id?: string }): CompositorPoint | null =>
    pointFromReadings(this.readings, pos, viewport);

  /** What is under a client position in the last frame drawn, read now (for a click, which cannot
   *  wait on the pointer's readings). Null: nothing there, or not over a view. */
  readonly readUnder = async (clientX: number, clientY: number): Promise<CompositorPoint | null> => {
    const at = this.resolve(clientX, clientY);
    return at ? readPointAfterDeck(this.compositor, at.viewport, at.pos) : null;
  };

  destroy(): void {
    clearTimeout(this.settle);
    this.hover = null;
    this.generation++;
    this.compositor.destroy();
  }

  /** A client position as a view and a position in it, in the Deck as it is now. */
  private resolve(clientX: number, clientY: number): { viewport: Viewport; pos: [number, number] } | null {
    const deck = this.getDeck();
    const canvas = deck?.getCanvas();
    if (!deck || !canvas) return null;
    const box = canvas.getBoundingClientRect();
    // Drawn size over laid-out size: 1 unless a CSS transform scales the canvas.
    const sx = canvas.offsetWidth > 0 ? box.width / canvas.offsetWidth || 1 : 1;
    const sy = canvas.offsetHeight > 0 ? box.height / canvas.offsetHeight || 1 : 1;
    const x = (clientX - box.left) / sx;
    const y = (clientY - box.top) / sy;
    const viewport = deck.getViewports().find((v) => v.containsPixel({ x, y }));
    return viewport ? { viewport, pos: [x - viewport.x, y - viewport.y] } : null;
  }

  /** One reading at a time; the latest position asked for is read next. */
  private read(): void {
    if (this.busy) {
      this.again = true;
      return;
    }
    this.busy = true;
    void (async () => {
      do {
        this.again = false;
        const at = this.hover && this.resolve(this.hover.clientX, this.hover.clientY);
        if (!at) {
          // Off every view: what was read there no longer answers for the pointer.
          this.generation++;
          this.readings = [];
          break;
        }
        const generation = this.generation;
        try {
          const point = await readPointAfterDeck(this.compositor, at.viewport, at.pos);
          if (generation === this.generation) this.readings = [...this.readings.slice(1 - KEPT), { ...at, point }];
        } catch {
          if (generation === this.generation) this.readings = [];
        }
      } while (this.again);
      this.busy = false;
    })();
  }
}
