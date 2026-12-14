// A 3D density of measured transcripts, drawn as surfaces: `splatVolume` over a window of a
// SpatialData points element, one field per chosen gene, each drawn by `IsoSurfaceLayer`.
//
// The molecules of the window are put on the device once. Each gene's field is the same points with
// a weight per point (1 for that gene's molecules, 0 for the rest), which is also how a density of
// cell expression would be asked for: cell centres, weighted by a gene's expression.
//
// Surfaces are drawn one of two ways: opaque, one `IsoSurfaceLayer` per gene, or translucent, as
// shells laid over deck's picture by the volume compositor (`useVolumeCompositor`), which can nest
// several levels per gene and see one gene's surfaces through another's.

import { type Layer, OrbitView, type OrbitViewState } from "@deck.gl/core";
import DeckGL from "@deck.gl/react";
import {
  anchorUnder,
  type Color,
  COMPOSITOR_MAX_LEVELS,
  type DenseFieldSource,
  IsoSurfaceLayer,
  nearestPoint,
  ParticleLayer,
  PivotOrbitController,
  type PivotPicker,
} from "@intraspatial/deck";
import { useCallback, useMemo, useState } from "react";
import { type PointsTile, pointFraction, type Rect } from "../../../src/datasource/points";
import { listPointsElements } from "../datasource/pointsTileLoader";
import { GLOBAL_DEVICE_PROPS, useGlobalDevice } from "../deck/useGlobalDevice";
import { useVolumeCompositor } from "../deck/useVolumeCompositor";
import { useSettled } from "../hooks/useAsync";
import { usePointsSource, usePointsTiles, useSpatialData } from "../hooks/useSpatialData";
import { StoreInput } from "../modes/PageControls";
import { Explain } from "../transcript/Explain";
import { slabLevel } from "../../../src/gpu/spatial/splatVolume";
import { type FieldBox, useDensityFields, useGpuBuffer } from "./useVolumeDensity";

const DEFAULT_STORE =
  new URLSearchParams(location.search).get("url")?.trim() || "http://localhost:8080/xenium_2.q0.001.htj2k.index-permutations.zarr/";
const SLOTS = 3;
const SLOT_COLOURS: readonly Color[] = [
  [56, 189, 248, 255],
  [251, 146, 60, 255],
  [163, 230, 53, 255],
];
/** Category of a molecule that belongs to no chosen gene: not drawn. */
const HIDDEN = SLOTS;
const DOT_COLOURS: Color[] = [...SLOT_COLOURS, [0, 0, 0, 0]];
/** Probes that are not genes: left out of the starting choice, though they can still be picked. */
const CONTROL = /^(blank|negcontrol|unassigned|deprecated|intergenic|genomiccontrol)/i;
/** Most points the pointer is tested against when it picks what to turn about. */
const PICK_MAX = 30_000;
/** Depth for the third dimension; quality to filter on, where the element has it. */
const POINTS_OPTIONS = { columns: ["qv"], depth: true };
const VIEW = new OrbitView({ id: "orbit", orbitAxis: "Z", fovy: 35 });
/** Translucent shells per gene: at the level, then denser by these factors, each more opaque. */
const SHELL_FACTORS = [1, 2, 4] as const;
const SHELL_OPACITY = [0.3, 0.45, 0.65] as const;

interface Cloud {
  readonly n: number;
  /** x, y, z, 0 per molecule: centred on the window, y flipped to match the flat views, z stretched. */
  readonly positions: Float32Array;
  readonly codes: Int32Array;
  /** How many molecules each one stands for: 1, or more where a tile was read from a sample. */
  readonly scale: Float32Array;
  readonly window: Rect;
  /** The molecules' depth range, unstretched. 0 when the element has no depth. */
  readonly depth: number;
  readonly hasDepth: boolean;
  /** Molecules per feature code in the window. */
  readonly counts: ReadonlyMap<number, number>;
}

/** The molecules of `tiles` that are inside `window` and pass the quality filter. */
function gather(tiles: readonly PointsTile[], window: Rect, qvMin: number, stretch: number): Cloud {
  const keep = (t: PointsTile, i: number) => {
    const x = t.xs[i]!;
    const y = t.ys[i]!;
    const qv = t.columns.qv;
    return x >= window.minX && x < window.maxX && y >= window.minY && y < window.maxY && (!qv || qv[i]! >= qvMin);
  };
  let n = 0;
  let zLo = Number.POSITIVE_INFINITY;
  let zHi = Number.NEGATIVE_INFINITY;
  // Decided by the molecules kept: an empty tile carries no `z`, and must not flatten the rest.
  let hasDepth = true;
  for (const t of tiles) {
    const zs = t.columns.z;
    for (let i = 0; i < t.count; i++) {
      if (!keep(t, i)) continue;
      n++;
      if (!zs) hasDepth = false;
      const z = zs?.[i] ?? 0;
      zLo = Math.min(zLo, z);
      zHi = Math.max(zHi, z);
    }
  }
  const positions = new Float32Array(n * 4);
  const codes = new Int32Array(n);
  const scale = new Float32Array(n);
  const counts = new Map<number, number>();
  const cx = (window.minX + window.maxX) / 2;
  const cy = (window.minY + window.maxY) / 2;
  const cz = n ? (zLo + zHi) / 2 : 0;
  let at = 0;
  for (const t of tiles) {
    const zs = hasDepth ? t.columns.z : undefined;
    for (let i = 0; i < t.count; i++) {
      if (!keep(t, i)) continue;
      const code = t.codes[i]!;
      const stands = 1 / pointFraction(t, code);
      positions.set([t.xs[i]! - cx, cy - t.ys[i]!, ((zs?.[i] ?? cz) - cz) * stretch, 0], at * 4);
      codes[at] = code;
      scale[at] = stands;
      counts.set(code, (counts.get(code) ?? 0) + stands);
      at++;
    }
  }
  return { n, positions, codes, scale, window, depth: n && hasDepth ? zHi - zLo : 0, hasDepth, counts };
}

/** What one gene's level is measured against: its mean density in the window, and the layer the
 *  molecules fill. Null for an empty slot. */
interface LevelBasis {
  /** The gene these are for. */
  readonly code: number;
  /** Molecules per unit volume (per unit area with no depth), unstretched. */
  readonly mean: number;
  /** The layer's real depth; 1 with no depth, so `mean × depth` is per unit area either way. */
  readonly depth: number;
  /** The layer's depth as drawn, stretched; 0 with no depth. */
  readonly thickness: number;
  readonly radius: number;
}

function levelBasis(cloud: Cloud | null, code: number | null | undefined, stretch: number, radius: number): LevelBasis | null {
  if (!cloud || code === null || code === undefined) return null;
  const area = (cloud.window.maxX - cloud.window.minX) * (cloud.window.maxY - cloud.window.minY);
  const depth = cloud.hasDepth ? Math.max(cloud.depth, 1e-6) : 1;
  return {
    code,
    mean: (cloud.counts.get(code) ?? 0) / (area * depth),
    depth,
    thickness: cloud.hasDepth ? cloud.depth * stretch : 0,
    radius,
  };
}

/** A level as a field value: the value in the middle of an even layer of molecules of the wanted
 *  density, as deep as these are once stretched (`slabLevel`, checked against a splat in its tests).
 *  Stretching leaves the molecules per unit area of the layer unchanged. */
function levelOf(basis: LevelBasis | null, level: { relative: number } | { absolute: number }): number {
  if (!basis) return Number.POSITIVE_INFINITY;
  const wanted = "relative" in level ? level.relative * basis.mean : level.absolute / 1000;
  return slabLevel(wanted * basis.depth, basis.radius, basis.thickness);
}

/** A window `side` across, centred at the fractions `fx`, `fy` of `extent` and kept inside it. */
function windowAt(extent: Rect, side: number, fx: number, fy: number): Rect {
  const w = Math.min(side, extent.maxX - extent.minX);
  const h = Math.min(side, extent.maxY - extent.minY);
  const minX = extent.minX + (extent.maxX - extent.minX - w) * fx;
  const minY = extent.minY + (extent.maxY - extent.minY - h) * fy;
  return { minX, minY, maxX: minX + w, maxY: minY + h };
}

/** Each molecule's weight in one slot's field: what it stands for if it is that slot's gene, else 0.
 *  Null when no molecule is. */
function slotWeights(cloud: Cloud | null, categories: Uint32Array | null, slot: number): Float32Array | null {
  if (!cloud || !categories) return null;
  const w = new Float32Array(cloud.n);
  let any = false;
  for (let i = 0; i < cloud.n; i++) {
    if (categories[i] !== slot) continue;
    w[i] = cloud.scale[i]!;
    any = true;
  }
  return any ? w : null;
}

const css = (c: Color) => `rgb(${c[0]}, ${c[1]}, ${c[2]})`;

function Range(props: {
  label: string;
  value: number;
  min: number;
  max: number;
  step: number;
  /** A log slider: `value` runs from `min` to `max` in equal ratios. */
  log?: boolean;
  disabled?: boolean;
  onChange: (v: number) => void;
}) {
  const to = props.log ? Math.log : (v: number) => v;
  const from = props.log ? Math.exp : (v: number) => v;
  return (
    <label>
      {props.label}
      <input
        type="range"
        min={to(props.min)}
        max={to(props.max)}
        step={props.log ? 0.01 : props.step}
        value={to(props.value)}
        disabled={props.disabled}
        onChange={(e) => props.onChange(from(Number(e.target.value)))}
      />
    </label>
  );
}

export function Density3D() {
  const { device, status } = useGlobalDevice();
  const [storeUrl, setStoreUrl] = useState(DEFAULT_STORE);
  const [pointsName, setPointsName] = useState<string>();
  const [side, setSide] = useState(400);
  const [across, setAcross] = useState(0.5);
  const [down, setDown] = useState(0.5);
  const [qvMin, setQvMin] = useState(20);
  const [stretch, setStretch] = useState(4);
  const [radius, setRadius] = useState(12);
  const [detail, setDetail] = useState(160);
  const [levelMode, setLevelMode] = useState<"relative" | "absolute">("relative");
  const [relative, setRelative] = useState(4);
  const [absolute, setAbsolute] = useState(1);
  const [showDots, setShowDots] = useState(true);
  const [look, setLook] = useState<"translucent" | "opaque">("translucent");
  const [shells, setShells] = useState(2);
  // How far light travels inside a shell, in the field's small cubes; 0: off.
  const [scatter, setScatter] = useState(6);

  const sd = useSpatialData(storeUrl);
  const pointsNames = useMemo(() => (sd.value ? listPointsElements(sd.value) : []), [sd.value]);
  // A name chosen in another store is no choice here.
  const chosen = pointsName && pointsNames.includes(pointsName) ? pointsName : undefined;
  const pointsEl = chosen ?? pointsNames.find((n) => /morton/.test(n) && !/feature_then/.test(n)) ?? pointsNames[0];
  const source = usePointsSource(sd.value, pointsEl, POINTS_OPTIONS);
  const extent = source.value?.grid.bounds;
  // The quality filter needs the element's qv column; without one every molecule is kept.
  const hasQv = source.value?.columns.includes("qv") ?? true;
  const wanted = useMemo(() => (extent ? windowAt(extent, side, across, down) : undefined), [extent, side, across, down]);
  const rect = useSettled(wanted, 250);
  const tiles = usePointsTiles(source.value, rect, 0);

  const loaded = tiles.value;
  const cloud = useMemo(() => (loaded ? gather(loaded.tiles, loaded.window, qvMin, stretch) : null), [loaded, qvMin, stretch]);

  // Genes, most molecules in the window first.
  const names = useMemo(() => new Map((source.value?.features ?? []).map((f) => [f.code, f.name])), [source.value]);
  const ranked = useMemo(
    () =>
      cloud
        ? [...cloud.counts].sort((a, b) => b[1] - a[1]).map(([code, count]) => ({ code, count, name: names.get(code) ?? `#${code}` }))
        : [],
    [cloud, names],
  );
  // The choice belongs to one element. It starts as the three commonest genes of the first window.
  const [choice, setChoice] = useState<{ source: object; slots: readonly (number | null)[] }>();
  // Only from the window asked for: just after a new element opens, the tiles may still be the old window's.
  if (source.value && choice?.source !== source.value && ranked.length > 0 && cloud?.window === wanted) {
    const first = ranked.filter((g) => !CONTROL.test(g.name)).slice(0, SLOTS);
    setChoice({ source: source.value, slots: Array.from({ length: SLOTS }, (_, i) => first[i]?.code ?? null) });
  }
  const slots = useMemo(
    () => (choice && choice.source === source.value ? choice.slots : Array.from({ length: SLOTS }, () => null)),
    [choice, source.value],
  );

  // Per molecule, which slot draws it; and per slot, each molecule's weight in that slot's field.
  const categories = useMemo(() => {
    if (!cloud) return null;
    const slotOf = new Map(slots.flatMap((code, i) => (code === null ? [] : [[code, i] as const])));
    const out = new Uint32Array(cloud.n);
    for (let i = 0; i < cloud.n; i++) out[i] = slotOf.get(cloud.codes[i]!) ?? HIDDEN;
    return out;
  }, [cloud, slots]);
  const weights0 = useMemo(() => slotWeights(cloud, categories, 0), [cloud, categories]);
  const weights1 = useMemo(() => slotWeights(cloud, categories, 1), [cloud, categories]);
  const weights2 = useMemo(() => slotWeights(cloud, categories, 2), [cloud, categories]);

  // The box of voxels: the window and the molecules' depth, with room for a molecule's reach.
  const box = useMemo((): FieldBox | null => {
    if (!cloud || cloud.n === 0) return null;
    const w = cloud.window.maxX - cloud.window.minX;
    const h = cloud.window.maxY - cloud.window.minY;
    const d = cloud.depth * stretch;
    const size = [w + 2 * radius, h + 2 * radius, d + 2 * radius] as const;
    const voxel = Math.max(...size) / detail;
    const cells = (s: number) => Math.max(1, Math.ceil(s / voxel));
    return { dims: [cells(size[0]), cells(size[1]), cells(size[2])], origin: [-size[0] / 2, -size[1] / 2, -size[2] / 2], voxel };
  }, [cloud, stretch, radius, detail]);

  const points = useGpuBuffer(device, cloud?.positions ?? null, "density3d:points");
  const dots = useGpuBuffer(device, categories, "density3d:categories");
  const gpuWeights = [
    useGpuBuffer(device, weights0, "density3d:weights-0"),
    useGpuBuffer(device, weights1, "density3d:weights-1"),
    useGpuBuffer(device, weights2, "density3d:weights-2"),
  ] as const;
  // What each slot's level is measured against, kept with the fields made from it (see `levelOf`).
  const bases = useMemo(() => slots.map((code) => levelBasis(cloud, code, stretch, radius)), [cloud, slots, stretch, radius]);
  const density = useDensityFields({
    device,
    source: source.value ?? null,
    points,
    n: cloud?.n ?? 0,
    weights: gpuWeights,
    box,
    radius,
    tag: bases,
  });

  // The camera: reset for a new window size, otherwise the user's.
  const startView = useMemo(
    (): OrbitViewState => ({ target: [0, 0, 0], rotationX: 40, rotationOrbit: -25, zoom: Math.log2(620 / side) }),
    [side],
  );
  const [view, setView] = useState<{ for: OrbitViewState; now: OrbitViewState }>({ for: startView, now: startView });
  if (view.for !== startView) setView({ for: startView, now: startView });
  const viewState = view.for === startView ? view.now : startView;
  // Turning and zooming hold on to a drawn molecule under the pointer. A thinned copy is tested.
  const pickable = useMemo(() => {
    if (!cloud || !categories) return null;
    let shown = 0;
    for (let i = 0; i < cloud.n; i++) if (categories[i] !== HIDDEN) shown++;
    const every = Math.max(1, Math.ceil(shown / PICK_MAX));
    const out: number[] = [];
    let seen = 0;
    for (let i = 0; i < cloud.n; i++) {
      if (categories[i] === HIDDEN) continue;
      if (seen++ % every === 0) out.push(cloud.positions[i * 4]!, cloud.positions[i * 4 + 1]!, cloud.positions[i * 4 + 2]!, 0);
    }
    return new Float32Array(out);
  }, [cloud, categories]);
  const onViewStateChange = useCallback(({ viewState: next }: { viewState: unknown }) => {
    setView((v) => ({ ...v, now: next as OrbitViewState }));
  }, []);

  const fields = density.value;
  // The shells, and which gene slot each source is.
  const { volumes, volumeSlots } = useMemo((): { volumes: DenseFieldSource[]; volumeSlots: number[] } => {
    if (!fields || look !== "translucent") return { volumes: [], volumeSlots: [] };
    const made = fields.fields.flatMap((field, slot) => {
      if (!field) return [];
      const [r, g, b] = SLOT_COLOURS[slot]!;
      const levels = SHELL_FACTORS.slice(0, shells).flatMap((f, i) => {
        const value = levelOf(fields.tag[slot] ?? null, levelMode === "relative" ? { relative: relative * f } : { absolute: absolute * f });
        return Number.isFinite(value) ? [{ value, color: [r, g, b, Math.round(SHELL_OPACITY[i]! * 255)] as Color }] : [];
      });
      return [{ slot, source: { field, ...fields.box, levels } }];
    });
    return { volumes: made.map((m) => m.source), volumeSlots: made.map((m) => m.slot) };
  }, [fields, look, shells, levelMode, relative, absolute]);
  const {
    ref: deckRef,
    onAfterRender,
    onInteractionStateChange,
    onPointerMove,
    onPointerLeave,
    pointUnder,
    readUnder,
  } = useVolumeCompositor(device, volumes, { scatter });
  // The compositor draws 8 levels at most, over all genes.
  const levelsLeftOut = Math.max(0, volumes.reduce((n, v) => n + v.levels.length, 0) - COMPOSITOR_MAX_LEVELS);
  // Turning is about what is under the pointer: the first translucent shell, else a molecule's
  // sphere (both read back from the compositor). Where there is neither, the molecule nearest the
  // pointer. Zoom and pan hold the point under the pointer itself, at the same depth.
  const getPivot = useCallback<PivotPicker>(
    (pos, viewport) => {
      const under = pointUnder(pos, viewport);
      if (under) return [...under.position];
      return pickable ? (nearestPoint(pickable, pos, viewport, { maxPixels: 40 })?.position ?? null) : null;
    },
    [pickable, pointUnder],
  );
  const getAnchor = useCallback<PivotPicker>(
    (pos, viewport) => {
      const under = pointUnder(pos, viewport);
      if (under) return [...under.position];
      return pickable ? anchorUnder(pickable, pos, viewport, { maxPixels: 40 }) : null;
    },
    [pickable, pointUnder],
  );
  const controller = useMemo(() => ({ type: PivotOrbitController, getPivot, getAnchor }), [getPivot, getAnchor]);
  // A click (not a drag) shows what is under it.
  const [pressedAt, setPressedAt] = useState<[number, number] | null>(null);
  const [clicked, setClicked] = useState<string | null>(null);
  const onClick = useCallback(
    async (event: { clientX: number; clientY: number }) => {
      if (!pressedAt || Math.hypot(event.clientX - pressedAt[0], event.clientY - pressedAt[1]) > 4) return;
      // Read now, from the frame drawn: the pointer's readings may not have caught up.
      const under = await readUnder(event.clientX, event.clientY);
      if (!under) {
        // Opaque surfaces are not marched, so nothing is read there: the molecule nearest the pointer.
        const deck = deckRef.current?.deck;
        const viewport = deck?.getViewports()[0];
        const box = deck?.getCanvas()?.getBoundingClientRect();
        const near =
          showDots && pickable && viewport && box
            ? nearestPoint(pickable, [event.clientX - box.left - viewport.x, event.clientY - box.top - viewport.y], viewport, {
                maxPixels: 40,
              })
            : null;
        return setClicked(near ? `a molecule at (${near.position.map((v) => v.toFixed(1)).join(", ")})` : "nothing under the pointer");
      }
      const at = under.position.map((v) => v.toFixed(1)).join(", ");
      if (!under.shell) return setClicked(`a molecule or surface at (${at})`);
      // The gene of the fields drawn (which may still be the last choice while new ones are made).
      const slot = volumeSlots[under.shell.source];
      const code = slot === undefined ? undefined : fields?.tag[slot]?.code;
      const gene = code === undefined ? "?" : (names.get(code) ?? `#${code}`);
      setClicked(`${gene}'s surface at ${SHELL_FACTORS[under.shell.level]}× the level, at (${at})`);
    },
    [pressedAt, readUnder, volumeSlots, fields, names, deckRef, pickable, showDots],
  );

  const layers: Layer[] = [];
  if (fields && look === "opaque") {
    const maxSteps = Math.ceil(2 * Math.hypot(...fields.box.dims)) + 8;
    fields.fields.forEach((field, slot) => {
      if (!field) return;
      layers.push(
        new IsoSurfaceLayer({
          id: `surface-${slot}`,
          field,
          ...fields.box,
          threshold: levelOf(fields.tag[slot] ?? null, levelMode === "relative" ? { relative } : { absolute }),
          color: SLOT_COLOURS[slot]!,
          maxSteps,
        }),
      );
    });
  }
  if (showDots && points && dots && cloud && cloud.n > 0) {
    layers.push(
      new ParticleLayer({
        id: "molecules",
        positions: points,
        count: cloud.n,
        attributes: dots,
        attributeStride: 1,
        categoryFormat: "u32",
        radius: Math.max(0.35, side / 1200),
        radiusMinPixels: 0.75,
        colors: DOT_COLOURS,
        deadCategory: HIDDEN,
      }),
    );
  }

  const progress = tiles.progress && tiles.progress.total > 0 ? ` (${tiles.progress.done}/${tiles.progress.total} tiles)` : "";
  const error = sd.error ?? source.error ?? tiles.error;
  const busy = sd.loading
    ? "opening the store…"
    : source.loading
      ? "opening the molecules…"
      : tiles.loading
        ? `reading molecules${progress}…`
        : "";
  const thin = box && radius < box.voxel * 1.5;
  const fmt = (v: number) => Math.round(v).toLocaleString();

  return (
    <>
      <h2 className="page">Density in 3D (WebGPU)</h2>
      <p className="page prototype">
        <strong>Prototype.</strong> A first try of the 3D density kernel and the surface drawing on measured molecules. One window of one
        slide, up to three genes. It needs a store whose molecules carry a depth (a "z" column); the page says so when they do not.
      </p>
      <p className="page">
        Where are a gene's molecules crowded together, in three dimensions? Each chosen gene gets a surface wrapped around the places where
        its molecules are denser than the level you set. Drag to turn about the molecule under the pointer, scroll to zoom toward it,
        right-drag to slide.
      </p>
      <div className="layout">
        <div className="controls">
          <StoreInput initial={storeUrl} onOpen={setStoreUrl} />
          <label>
            Molecules
            <select value={pointsEl ?? ""} onChange={(e) => setPointsName(e.target.value)}>
              {pointsNames.map((n) => (
                <option key={n}>{n}</option>
              ))}
            </select>
          </label>
          <label>
            Window
            <select value={side} onChange={(e) => setSide(Number(e.target.value))}>
              {[200, 400, 800, 1600].map((s) => (
                <option key={s} value={s}>
                  {s} units across (µm on Xenium)
                </option>
              ))}
            </select>
          </label>
          <Range
            label={`Window position, across: ${(across * 100).toFixed(0)}%`}
            value={across}
            min={0}
            max={1}
            step={0.01}
            onChange={setAcross}
          />
          <Range label={`Window position, down: ${(down * 100).toFixed(0)}%`} value={down} min={0} max={1} step={0.01} onChange={setDown} />
          {slots.map((code, slot) => (
            <label key={slot}>
              <span>
                <span className="swatch" style={{ background: css(SLOT_COLOURS[slot]!) }} /> Gene {slot + 1}
              </span>
              <select
                value={code ?? ""}
                onChange={(e) => {
                  if (!source.value) return;
                  const next = slots.map((c, i) => (i === slot ? (e.target.value === "" ? null : Number(e.target.value)) : c));
                  setChoice({ source: source.value, slots: next });
                }}
              >
                <option value="">none</option>
                {code !== null && !ranked.some((g) => g.code === code) && <option value={code}>{names.get(code) ?? code} (0)</option>}
                {ranked.map((g) => (
                  // A gene has one slot: its molecules carry one colour and weigh in one field.
                  <option key={g.code} value={g.code} disabled={g.code !== code && slots.includes(g.code)}>
                    {g.name} ({fmt(g.count)})
                  </option>
                ))}
              </select>
            </label>
          ))}
          <label>
            Level
            <select value={levelMode} onChange={(e) => setLevelMode(e.target.value as typeof levelMode)}>
              <option value="relative">times each gene's own average here</option>
              <option value="absolute">molecules per 1000 cubic units, same for all</option>
            </select>
          </label>
          {levelMode === "relative" ? (
            <Range
              label={`Surface at ${relative.toFixed(1)}× the average`}
              value={relative}
              min={0.5}
              max={60}
              step={0}
              log
              onChange={setRelative}
            />
          ) : (
            <Range
              label={`Surface at ${absolute.toPrecision(2)} per 1000 cubic units`}
              value={absolute}
              min={0.01}
              max={100}
              step={0}
              log
              onChange={setAbsolute}
            />
          )}
          <label>
            Surfaces
            <select value={look} onChange={(e) => setLook(e.target.value as typeof look)}>
              <option value="translucent">translucent shells (volume compositor)</option>
              <option value="opaque">opaque, one per gene</option>
            </select>
          </label>
          {look === "translucent" && (
            <Range
              label={scatter > 0 ? `Light through the shells: ${scatter.toFixed(1)} small cubes` : "Light through the shells: off"}
              value={scatter}
              min={0}
              max={24}
              step={0.5}
              onChange={setScatter}
            />
          )}
          {look === "translucent" && (
            <label>
              Shells per gene
              <select value={shells} onChange={(e) => setShells(Number(e.target.value))}>
                {SHELL_FACTORS.map((f, i) => (
                  <option key={f} value={i + 1}>
                    {i === 0 ? "1: at the level" : `${i + 1}: also at ${SHELL_FACTORS.slice(1, i + 1).join("× and ")}× the level`}
                  </option>
                ))}
              </select>
            </label>
          )}
          <Range
            label={`Reach of a molecule: ${radius.toFixed(1)} units`}
            value={radius}
            min={2}
            max={60}
            step={0}
            log
            onChange={setRadius}
          />
          {thin && (
            <div className="hint raised">
              The reach is close to one small cube's width: the surface will look blocky. Raise detail or reach.
            </div>
          )}
          <label>
            Detail
            <select value={detail} onChange={(e) => setDetail(Number(e.target.value))}>
              {[96, 160, 256, 384].map((d) => (
                <option key={d} value={d}>
                  {d} small cubes along the window
                </option>
              ))}
            </select>
          </label>
          <Range label={`Depth stretched ${stretch.toFixed(1)}×`} value={stretch} min={1} max={12} step={0.5} onChange={setStretch} />
          <Range
            label={
              hasQv ? `Leave out molecules of quality below ${qvMin}` : "Quality: this element has no qv column, so every molecule is kept"
            }
            value={qvMin}
            min={0}
            max={40}
            step={1}
            disabled={!hasQv}
            onChange={setQvMin}
          />
          <label className="check">
            <input type="checkbox" checked={showDots} onChange={(e) => setShowDots(e.target.checked)} />
            Show the chosen genes' molecules
          </label>
          <div className="status">
            {busy}
            {error && <span className="error">{error.message}</span>}
            {density.error && <span className="error">{density.error}</span>}
          </div>
          {cloud && !cloud.hasDepth && cloud.n > 0 && (
            <div className="hint raised">
              These molecules have no depth here, so they all sit on one flat sheet and the surfaces are flat too.
            </div>
          )}
        </div>
        <div className="views">
          <div
            className="deck-canvas"
            onPointerMove={onPointerMove}
            onPointerLeave={onPointerLeave}
            onPointerDown={(e) => setPressedAt([e.clientX, e.clientY])}
            onClick={onClick}
          >
            <DeckGL
              views={VIEW}
              viewState={viewState}
              onViewStateChange={onViewStateChange}
              controller={controller}
              layers={layers}
              deviceProps={GLOBAL_DEVICE_PROPS}
              ref={deckRef}
              onAfterRender={onAfterRender}
              onInteractionStateChange={onInteractionStateChange}
            />
            <div className="view-status">
              {device ? "WebGPU" : status}
              {cloud && ` · ${fmt(cloud.n)} molecules in the window, ${cloud.depth.toFixed(1)} units deep`}
              {fields && ` · ${fields.box.dims.join("×")} small cubes · density worked out in ${fields.ms.toFixed(0)} ms`}
              {fields && density.pending && " · working out the new density…"}
              {clicked && ` · clicked: ${clicked}`}
              {levelsLeftOut > 0 && ` · ${levelsLeftOut} shell${levelsLeftOut > 1 ? "s" : ""} not drawn: 8 at most`}
            </div>
          </div>
          <div className="explainers">
            <Explain
              title="What the surfaces are"
              math={String.raw`F(p) = \sum_i w_i \left(1 - \frac{\lVert p - p_i\rVert^2}{R^2}\right)^2 \quad \text{for } \lVert p - p_i\rVert < R`}
            >
              Every molecule spreads a soft influence around itself, strongest where it sits and gone at the distance "reach". The space is
              cut into small cubes, and in each one the influences of the gene's molecules are added up. That total is high where molecules
              are crowded. The surface is the skin where the total equals the level: inside it the gene is denser than the level, outside it
              sparser. Raising the level shrinks the surfaces onto the most crowded places.
            </Explain>
            <Explain title="Light through the shells" math={String.raw`\text{light reaching a point} = e^{-d/\ell}`}>
              The shells are lit as if they were wax, by a lamp above, to the left and a little behind them. From each point of a shell the
              drawing looks toward the lamp and measures d, how far that path runs inside the gene's dense places; ℓ is the slider, how far
              light gets before it is down to about a third. Thin lobes and edges glow, thick cores go dark, and a lobe behind another is in
              its shadow, so thickness and which shell is in front can be read from the light.
            </Explain>
            <Explain title="The two kinds of level">
              "Times each gene's own average" compares a gene with itself: at 4×, the surface encloses places where that gene is four times
              as dense as it is over the whole window on average. Every gene shows its own hot spots however common or rare it is.
              "Molecules per 1000 cubic units" is one number for all genes, so a common gene has large surfaces and a rare one may have
              none; the surfaces can then be compared between genes and between windows.
            </Explain>
            <Explain title="Why depth is stretched">
              A tissue section is far thinner than it is wide: tens of units deep against thousands across. Drawn to scale it is a sheet of
              paper. Stretching depth makes the layering visible. The reach is not stretched with it, so in real units a molecule reaches
              less far in depth than sideways, by the stretch.
            </Explain>
            <Explain title="Cells instead of molecules">
              The same sum works for cells: put a point at each cell's centre and let its weight be how much of a gene the cell expresses.
              This page weights each molecule 1 for its own gene and 0 for the others, through that same weight input. The cell tables in
              this store have no depth, so cells are not shown here.
            </Explain>
          </div>
        </div>
      </div>
    </>
  );
}
