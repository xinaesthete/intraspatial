// The operation abstraction: a named node type with typed input/output ports,
// UI-discoverable params, shape inference, and an execute body. The optional
// `cpuGolden` is the reference oracle tests validate `execute` against, and the
// implementation `mode: "cpu"` runs — not a runtime fallback (resource-sync
// invariant 5, as revised by ADR-0017).
//
// An `OpType` is backend-agnostic: `execute` receives a `GpuBackend` via the
// context and resolved input `FieldValue`s, and returns output `FieldValue`s. The
// registry keys these by name so the React Flow palette can list and instantiate
// them.

import type { z } from "zod";
import type { GpuBackend } from "./backend";
import { opDefaults } from "./defineOp";
import type { OpDescriptor, OpHelp, PortDecl } from "./descriptor";
import type { Basis, ElementType, FieldRole, FieldValue, ResolvedPlacement, Shape, ShapeKind, TensorAxis } from "./handle";
import type { Warp } from "./warp";

export type { OpHelp } from "./descriptor";

/** A port of an `OpType`: a descriptor port over intraspatial's shape kinds, or `"any"` for
 *  pass-through ops. */
export type PortSpec = PortDecl<ShapeKind | "any">;

/** `string` is free text: a name the op looks up (a table, a column). When the choices are known
 *  only once inputs are wired, `OpType.paramsFor` can offer them as an `enum`. */
export type ParamType = "number" | "int" | "enum" | "bool" | "string";

export interface ParamSpec {
  name: string;
  type: ParamType;
  default: unknown;
  min?: number;
  max?: number;
  step?: number;
  /** For `enum`. */
  options?: string[];
  /** Short help shown in the UI. */
  describe?: string;
  /** Free-form tags for grouping/filtering params (orthogonal to the dotted-path `name`
   *  namespace). Used by param-exploration UIs to filter a set and apply operations to it
   *  (freeze/mutate/steer/…). Optional and additive — ops that don't set it are unaffected. */
  tags?: string[];
  /** How a normalised position in [0, 1] (a slider, a MIDI CC, a Mutator trait coord) maps
   *  onto [min, max], by SuperCollider's ControlSpec warp names: "lin"; "exp", evenly in
   *  ratio (frequencies, times; min and max non-zero and of the same sign); "amp"; "db"; or
   *  a number, a curve. Absent ⇒ linear. See `./warp`. A frequency is best declared in Hz
   *  with `warp: "exp"`, rather than as a MIDI-valued parameter. */
  warp?: Warp;
  /** How far one mutation typically moves this param, in its own units (organic's gene
   *  `delta`). The Mutator scales this param's Gaussian step by `delta` expressed in
   *  normalised units (rule in `src/evo/traitSpace.ts`), times its global `rate`. Absent ⇒
   *  the step is `rate` in normalised units, as before this field existed. Number/int params
   *  only: an enum's options have no distance between them. */
  delta?: number;
  /** What the value is measured in (ADR-0018 decision 5, amended). A name no `UnitResolver`
   *  claims is a fixed unit: "Hz", "s", "dB", a label. A relative unit means something only
   *  against a context and converts through a resolver (`./units`): "cells" and "world" against
   *  the field's placement (`spatialUnits`), and others (samples, beats, scale degrees) from
   *  whoever supplies their resolver. `min`, `max`, `default` and `delta` are all in these units.
   *  Absent ⇒ undeclared. */
  units?: string;
}

export type Params = Record<string, unknown>;

export interface ExecCtx {
  backend: GpuBackend;
}

export interface OpType {
  /** Registry key, e.g. "convolveSeparable". */
  name: string;
  /** Bumped when the same params and inputs would give a different result (ADR-0026). Absent ⇒ 1:
   *  every op started there. */
  version?: number;
  /** The zod-schema descriptor this op was made from (`defineOp`), when it was. `descriptorOf`
   *  returns it as it is; an op without one is lifted from `params`. */
  descriptor?: OpDescriptor<z.ZodObject, ShapeKind | "any">;
  /** Display label + one-line description for the palette. */
  label: string;
  describe?: string;
  /** Palette grouping, e.g. "Arithmetic", "Wavelet". Absent ⇒ grouped as "Other". */
  category?: string;
  /** Rich help (prose + display math) for the node tooltip. */
  help?: OpHelp;
  inputs: PortSpec[];
  outputs: PortSpec[];
  params: ParamSpec[];
  /** Params whose choices depend on what is wired in: the tables of the store on the input edge.
   *  Given the node's current params and its input values (positional, `undefined` where nothing
   *  is wired), returns the params to show in place of `params`: same names, with types and
   *  options refined (a `string` offered as an `enum` of the names that exist). Async because
   *  finding the choices may need I/O. A UI calls it; the executor never does, so `execute` must
   *  still reject a name that does not exist. Absent ⇒ `params`. */
  paramsFor?(current: Params, upstream: (FieldValue | undefined)[]): Promise<ParamSpec[]>;
  /** Derive output shapes from input shapes + params, so the graph can validate
   *  connections and size pools before running. */
  inferShapes(inputs: Shape[], params: Params): Shape[];
  /** Derive output element algebras from input elements + params (ADR-0004). Absent
   *  ⇒ every output is `scalar` (the legacy default). Runs at graph-build time, so an
   *  op rejects a wrong element here (e.g. `complexMul` on a vec field) — this is the
   *  build-time element type-check. Positional inputs match `inputs`. */
  inferElements?(inputs: ElementType[], params: Params): ElementType[];
  /** Derive output bases from input bases + params (ADR-0006). Absent ⇒ the output
   *  passes through the first input's basis (or `spatial` for a source). Runs at
   *  graph-build time, so an op rejects a wrong basis here (e.g. `idwt` on a spatial
   *  field). The executor then stamps the inferred basis onto runtime values, so
   *  generic ops carry a wavelet field through to `idwt` without knowing about it. */
  inferBasis?(inputs: Basis[], params: Params): Basis[];
  /** Derive output open-axes from input axes + params (ADR-0004/0015). Absent ⇒ the output
   *  passes through the first input's axes (or none for a source). Runs at graph-build time,
   *  mirroring `inferBasis`, so an axis-aware op can reject or reshape a channel axis here. The
   *  executor stamps the inferred axes onto runtime values, so generic ops carry a channel field
   *  through without knowing about it. Positional inputs match `inputs`; a `undefined` entry means
   *  "that output has no axes". */
  inferAxes?(inputs: (readonly TensorAxis[] | undefined)[], params: Params): (readonly TensorAxis[] | undefined)[];
  /** Derive output polarity (intensity vs label) from input roles + params (ADR-0015). Absent ⇒
   *  the output passes through the first input's role (or `intensity` for a source). Runs at
   *  graph-build time, mirroring `inferBasis`, so an op can reject a label at build time. The
   *  executor stamps the inferred role onto runtime values. Positional inputs match `inputs`; a
   *  `undefined` entry means "that output is intensity (the default)". */
  inferRole?(inputs: (FieldRole | undefined)[], params: Params): (FieldRole | undefined)[];
  /** Derive output world placement from input placements + params (ADR-0018). Absent ⇒ the output
   *  passes through the first input's placement (or none for a source) — the "a convolve does not
   *  move the grid" default, correct for pointwise and neighbourhood ops. Runs at graph-build time,
   *  mirroring `inferBasis`: a binary op asserts `systemsAgree` here (rejecting `add` across
   *  systems), a resample op composes a scale, and a *source* constructs a placement from a
   *  bbox + resolution. The executor stamps the inferred placement onto runtime values, so
   *  placement survives generic ops that know nothing about coordinates. Positional inputs match
   *  `inputs`; a `undefined` entry means "that output is array-space (unplaced)". */
  inferPlacement?(inputs: (ResolvedPlacement | undefined)[], params: Params): (ResolvedPlacement | undefined)[];
  /** Tier-2 opt-in (ADR-0017). When true, `execute` accepts inputs carrying `buffer` instead
   *  of host `data` and is expected to return outputs that do the same — so an edge between two
   *  resident ops never touches the host (invariant 4). Absent ⇒ host-only (Tier-1), today's
   *  behaviour, which is what makes the migration incremental: the executor bridges between the
   *  two representations, so a resident op and a host op can sit next to each other and every
   *  unconverted op keeps working unchanged.
   *
   *  A resident op MUST lease its outputs from `ctx.backend.lease` rather than returning a
   *  module-scoped scratch buffer: the executor owns the returned buffer's lifetime and will
   *  release it once its last consumer has run.
   *
   *  ONE LEASE PER OUTPUT PORT. The executor tracks ownership per `(node, port)`, so a
   *  multi-output resident op works — but each output must carry its *own* lease. Returning the
   *  same `ResidentBuffer` on two ports makes the executor release it twice, which the pool
   *  rejects (a double release means two live values would share one buffer). Alias by copying,
   *  or emit one port and let a downstream op derive the rest. */
  resident?: boolean;
  /** A resident op that binds its inputs by range, so it may be handed a slice (a part of a
   *  packed bundle, `ResidentBuffer.offset`) as it is. Absent ⇒ the executor copies a sliced
   *  input into a buffer of its own first, which is always correct and costs a copy. */
  slices?: boolean;
  /** Run the op. Inputs are positional, matching `inputs`; outputs positional,
   *  matching `outputs`. */
  execute(ctx: ExecCtx, inputs: FieldValue[], params: Params): Promise<FieldValue[]>;
  /** CPU reference implementation. Pure; same positional contract as `execute`.
   *
   *  A **test-time oracle**, not a production fallback (gpu-resource-sync invariant 5, revised
   *  by ADR-0017). It is what makes a kernel trustworthy — tests compare `execute` against it,
   *  where an explicit download is free and correct — and it is what `mode: "cpu"` runs when a
   *  caller deliberately asks for the reference path. The executor never substitutes it for a
   *  failed GPU op: that is a fail-state and the error propagates. */
  cpuGolden?(inputs: FieldValue[], params: Params): FieldValue[];
}

/** Resolve a param with its declared default. */
export function param<T>(params: Params, spec: ParamSpec): T {
  const v = params[spec.name];
  return (v === undefined ? spec.default : v) as T;
}

/** Default params for an op type (all declared defaults). */
export function defaultParams(op: OpType): Params {
  return opDefaults(op);
}

/** True when every host-resident output is all-finite. A **test** helper: the executor no
 *  longer scans outputs (that would force a download on every pull, breaking invariant 4), so
 *  this is for assertions, not the run path. Note it skips values carrying only a GPU `buffer`,
 *  since checking those would mean downloading them. */
export function allFinite(outputs: FieldValue[]): boolean {
  for (const o of outputs) {
    if (!o.data) continue;
    for (let i = 0; i < o.data.length; i++) {
      if (!Number.isFinite(o.data[i]!)) return false;
    }
  }
  return true;
}
