// Prototype: a 3D image and a density field in one march (ADR-0025, phase 3). The image is an
// OME-Zarr volume streamed brick by brick into a `BrickAtlas` and drawn as glowing, absorbing matter;
// the field is made on the GPU from the image's coarsest level of one channel and drawn as shells.
// Both go through one `VolumeCompositor` pass after deck, so shells sit inside the glow in depth
// order. Deck itself draws only the image's outline.

import { type Layer, OrbitView, type OrbitViewState, type Viewport } from "@deck.gl/core";
import { LineLayer } from "@deck.gl/layers";
import DeckGL from "@deck.gl/react";
import {
  type Color,
  type DenseFieldSource,
  type ImageVolumeSource,
  PivotOrbitController,
  type PivotPicker,
  type VolumeSource,
} from "@intraspatial/deck";
import type { Device } from "@luma.gl/core";
import { useCallback, useEffect, useMemo, useRef, useState } from "react";
import { type AutoRange, openSpatialDataVolume } from "../datasource/spatialDataVolume";
import { GLOBAL_DEVICE_PROPS, useGlobalDevice } from "../deck/useGlobalDevice";
import { useVolumeCompositor } from "../deck/useVolumeCompositor";
import { StoreInput } from "../modes/PageControls";
import { type BrickStatus, ImageBricks } from "./imageBricks";
import { type ImageField, imageField, quantile } from "./imageField";

const DEFAULT_STORE = "http://localhost:8080/8090_13_Punch1_fused_htj2k_lossy.zarr/";
const VIEW = new OrbitView({ id: "orbit", orbitAxis: "Z", fovy: 35 });
const CHANNEL_COLORS: Color[] = [
  [80, 200, 255],
  [255, 90, 200],
  [255, 220, 90],
  [140, 255, 140],
];
const SHELL_COLORS: Color[] = [
  [255, 170, 60, 170],
  [120, 140, 255, 70],
];

interface Opened {
  readonly bricks: ImageBricks;
  readonly ranges: readonly AutoRange[];
  readonly field: ImageField;
  readonly label: string;
}

interface ChannelControl {
  readonly on: boolean;
  /** Opacity per unit length when full, as a power of ten. */
  readonly strength: number;
}

/** Module-level: a new object each render would read as new options, and redraw. */
const OPTIONS = { shading: 1 };
/** Keeps the status state as it is when nothing in it changed, so polling does not re-render. */
const sameStatus = (a: BrickStatus | null, b: BrickStatus) =>
  a !== null && a.shown === b.shown && a.finest === b.finest && a.loading === b.loading && a.queued === b.queued && a.over === b.over;

const fmt = (v: number) => (Math.abs(v) >= 100 ? v.toFixed(0) : v.toPrecision(3));

export function ImageVolume() {
  const { device, status } = useGlobalDevice();
  const [store, setStore] = useState(new URLSearchParams(location.search).get("store") ?? DEFAULT_STORE);
  const [opened, setOpened] = useState<Opened | null>(null);
  const [error, setError] = useState<string | null>(null);
  const [loading, setLoading] = useState<string | null>(null);
  const [channels, setChannels] = useState<ChannelControl[]>([]);
  const [shells, setShells] = useState({ on: true, level: 1 });
  const [q, setQ] = useState(1);
  const [bricks, setBricks] = useState<BrickStatus | null>(null);

  // Every brick that arrives asks deck for a frame, at most one per animation frame.
  const deckRef = useRef<{ redraw: (reason: string) => void } | null>(null);
  const frame = useRef(0);
  const redraw = useCallback(() => {
    if (frame.current) return;
    frame.current = requestAnimationFrame(() => {
      frame.current = 0;
      deckRef.current?.redraw("imagevolume: bricks arrived");
    });
  }, []);

  useEffect(() => {
    if (!device) return;
    let live = true;
    let made: ImageBricks | null = null;
    let fieldMade: Promise<ImageField | null> = Promise.resolve(null);
    setOpened(null);
    setError(null);
    setLoading("opening the store…");
    (async () => {
      const handle = await openSpatialDataVolume(store);
      const name = handle.imageNames[0];
      if (!name) throw new Error("no image elements in this store");
      const first = await handle.volume(name, { channel: 0 });
      const all = [first];
      for (let c = 1; c < Math.min(4, first.channelCount); c++) all.push(await handle.volume(name, { channel: c }));
      if (!live) return;
      made = new ImageBricks(device, all, redraw);
      setLoading("sampling each channel's range, and making the field…");
      const ranges = await Promise.all(all.map((v) => v.autoRange()));
      if (!live) return;
      const making = imageField(device, all[all.length - 1]!, made.origin, made.voxel);
      fieldMade = making;
      const field = await making;
      if (!live) return;
      setChannels(all.map((_, c) => ({ on: true, strength: c === 0 ? -1 : -1.3 })));
      setOpened({ bricks: made, ranges, field, label: first.label });
      setLoading(null);
    })().catch((e: unknown) => {
      if (live) {
        setError(e instanceof Error ? e.message : String(e));
        setLoading(null);
      }
    });
    return () => {
      live = false;
      made?.destroy();
      // The field's buffer is this page's (the compositor only reads it).
      void fieldMade.then((f) => {
        const buffer = f?.source.field;
        if (buffer && typeof buffer === "object") buffer.destroy();
      });
    };
  }, [device, store, redraw]);

  const sources = useMemo((): VolumeSource[] => {
    if (!opened) return [];
    const { bricks, ranges, field } = opened;
    const image: ImageVolumeSource = {
      atlas: bricks.atlas,
      origin: bricks.origin,
      voxel: bricks.voxel,
      channels: ranges.map((r, c) => ({
        window: [r.lo, r.hi],
        color: CHANNEL_COLORS[c]!,
        opacity: channels[c]?.on ? 10 ** (channels[c]?.strength ?? -1) : 0,
      })),
    };
    if (!shells.on) return [image];
    // Shells of the last channel's field, at a level relative to its 99.5th percentile.
    const top = quantile(field.sorted, 0.995) * shells.level;
    const levels: DenseFieldSource["levels"] = [
      { value: top, color: SHELL_COLORS[0]! },
      { value: top * 0.5, color: SHELL_COLORS[1]! },
    ];
    return [image, { ...field.source, levels }];
  }, [opened, channels, shells]);

  const volume = useVolumeCompositor(device, sources, OPTIONS);
  const { pointUnder, readUnder } = volume;

  // The bricks the view needs, asked for after each frame whose view changed.
  const last = useRef<{ matrix: number[]; q: number; bricks: ImageBricks | null }>({ matrix: [], q, bricks: null });
  const onAfterRender = useCallback(
    (context: { device: Device }) => {
      volume.onAfterRender(context);
      const deck = volume.ref.current?.deck;
      deckRef.current = deck ?? null;
      const viewport: Viewport | undefined = deck?.getViewports()[0];
      const b: ImageBricks | null = opened?.bricks ?? null;
      if (!viewport || !b) return;
      const matrix = viewport.viewProjectionMatrix as number[];
      const was = last.current;
      if (was.bricks === b && was.q === q && was.matrix.every((v, i) => v === matrix[i])) return;
      last.current = { matrix: [...matrix], q, bricks: b };
      if (b.update(viewport, q)) redraw();
      const status = b.status();
      setBricks((was) => (sameStatus(was, status) ? was : status));
    },
    [volume, opened, q, redraw],
  );
  // The queue drains between frames too: show its counts.
  useEffect(() => {
    if (!opened) return;
    const timer = setInterval(() => {
      const status = opened.bricks.status();
      setBricks((was) => (sameStatus(was, status) ? was : status));
    }, 500);
    return () => clearInterval(timer);
  }, [opened]);

  const getPivot = useCallback<PivotPicker>(
    (pos, viewport) => {
      const under = pointUnder(pos, viewport);
      return under ? [...under.position] : null;
    },
    [pointUnder],
  );
  const controller = useMemo(() => ({ type: PivotOrbitController, getPivot, getAnchor: getPivot }), [getPivot]);

  const [viewState, setViewState] = useState<OrbitViewState>({ target: [0, 0, 0], rotationX: 20, rotationOrbit: -30, zoom: 0.9 });
  const layers = useMemo((): Layer[] => {
    if (!opened) return [];
    const { origin, voxel, atlas } = opened.bricks;
    const hi = origin.map((o, i) => o + atlas.layout.dims[i]! * voxel[i]!);
    const corner = (k: number): [number, number, number] => [
      k & 1 ? hi[0]! : origin[0],
      k & 2 ? hi[1]! : origin[1],
      k & 4 ? hi[2]! : origin[2],
    ];
    const edges: [number, number][] = [];
    for (let k = 0; k < 8; k++) for (const bit of [1, 2, 4]) if (!(k & bit)) edges.push([k, k | bit]);
    return [
      new LineLayer<[number, number]>({
        id: "outline",
        data: edges,
        getSourcePosition: ([a]) => corner(a),
        getTargetPosition: ([, b]) => corner(b),
        getColor: [100, 116, 139],
        getWidth: 1,
      }),
    ];
  }, [opened]);

  const [pressedAt, setPressedAt] = useState<[number, number] | null>(null);
  const [clicked, setClicked] = useState<string | null>(null);
  const onClick = useCallback(
    async (event: { clientX: number; clientY: number }) => {
      if (pressedAt && Math.hypot(event.clientX - pressedAt[0], event.clientY - pressedAt[1]) > 4) return;
      // Read now, from the frame drawn: the pointer's readings may not have caught up.
      const under = await readUnder(event.clientX, event.clientY);
      const at = under ? `(${under.position.map((v) => v.toFixed(1)).join(", ")})` : "";
      setClicked(
        !under
          ? "nothing"
          : under.cloud
            ? `the image's glow at ${at}`
            : under.shell
              ? `shell ${under.shell.level + 1} of the field at ${at}`
              : `the outline at ${at}`,
      );
    },
    [pressedAt, readUnder],
  );

  const setChannel = (c: number, change: Partial<ChannelControl>) =>
    setChannels((all) => all.map((ch, i) => (i === c ? { ...ch, ...change } : ch)));

  return (
    <>
      <h2 className="page">A 3D image and a density field, drawn together</h2>
      <p className="page prototype">
        <strong>Prototype.</strong> The image streams in brick by brick, nearest first, at the detail the view can show; until a brick
        arrives, a coarser one stands in. Each channel glows in its colour and hides what is behind it in proportion. The shells are a
        density made from the coarsest level of the last channel. All of it is one pass after deck, so the shells sit inside the glow in the
        right order.
      </p>
      <div className="layout">
        <div className="controls">
          <StoreInput initial={store} onOpen={setStore} />
          {opened?.ranges.map((r, c) => (
            <div key={c} className="channel">
              <label className="check">
                <input type="checkbox" checked={channels[c]?.on ?? false} onChange={(e) => setChannel(c, { on: e.target.checked })} />
                <span className="swatch" style={{ background: `rgb(${CHANNEL_COLORS[c]!.join(",")})` }} />
                channel {c} glows from {fmt(r.lo)} to {fmt(r.hi)}
              </label>
              <label>
                how strongly
                <input
                  type="range"
                  min={-3}
                  max={0.5}
                  step={0.05}
                  value={channels[c]?.strength ?? -1}
                  onChange={(e) => setChannel(c, { strength: Number(e.target.value) })}
                />
              </label>
            </div>
          ))}
          {opened && (
            <>
              <label className="check">
                <input type="checkbox" checked={shells.on} onChange={(e) => setShells((s) => ({ ...s, on: e.target.checked }))} />
                shells of channel {opened.ranges.length - 1}'s density
              </label>
              <label>
                shell level: {shells.level.toFixed(2)}× its 99.5th percentile (and half that, faint)
                <input
                  type="range"
                  min={0.2}
                  max={3}
                  step={0.05}
                  value={shells.level}
                  onChange={(e) => setShells((s) => ({ ...s, level: Number(e.target.value) }))}
                />
              </label>
              <label>
                detail: {q.toFixed(2)} samples per pixel (higher: finer bricks)
                <input type="range" min={0.25} max={2} step={0.05} value={q} onChange={(e) => setQ(Number(e.target.value))} />
              </label>
              <div className="hint">{opened.label}</div>
            </>
          )}
          {loading && <div className="status">{loading}</div>}
          {error && <div className="status error">{error}</div>}
        </div>
        <div className="views">
          <div
            className="deck-canvas"
            onPointerMove={volume.onPointerMove}
            onPointerLeave={volume.onPointerLeave}
            onPointerDown={(e) => setPressedAt([e.clientX, e.clientY])}
            onClick={onClick}
          >
            <DeckGL
              views={VIEW}
              viewState={viewState}
              onViewStateChange={({ viewState: next }) => setViewState(next as OrbitViewState)}
              controller={controller}
              layers={layers}
              deviceProps={GLOBAL_DEVICE_PROPS}
              ref={volume.ref}
              onAfterRender={onAfterRender}
              onInteractionStateChange={volume.onInteractionStateChange}
            />
            <div className="view-status">
              {device ? "WebGPU" : status}
              {bricks &&
                ` · ${bricks.shown} bricks in view, finest level ${bricks.finest ?? "–"}` +
                  (bricks.loading + bricks.queued ? ` · ${bricks.loading} loading, ${bricks.queued} waiting` : "") +
                  (bricks.over ? " · even the coarsest level overflows the atlas" : "")}
              {opened && ` · field ${opened.field.source.dims.join("×")}`}
              {clicked && ` · clicked: ${clicked}`}
            </div>
          </div>
        </div>
      </div>
    </>
  );
}
