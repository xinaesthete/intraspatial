// The runtime-free op descriptor (ADR-0026): what an op IS, apart from how any runtime runs it.
// Label, category, help, ports (with port groups), params as a zod schema, version, how outputs
// follow from params and inputs, and which controls an inspector shows. `OpType` is descriptor +
// GPU runtime (`./defineOp`); MDV's `ComputedOp` is descriptor + host runtime.
//
// RUNTIME-FREE: this module's only value import is `zod`. Everything else is `import type`, so
// a host can import `intraspatial/graph/descriptor` without pulling TypeGPU, WebGPU or the op
// registry. `descriptor.test.ts` holds that line.
import { z } from "zod";
import type { Dtype } from "./handle";
import type { Warp } from "./warp";

// ---------------------------------------------------------------------------------------------
// Help and categories

/** Rich help for a node, beyond the one-line `describe`. `math` is LaTeX, rendered as display math. */
export interface OpHelp {
  /** Longer prose explanation. */
  detail?: string;
  /** Display-math source (LaTeX), e.g. `z\\,w=(ac-bd)+(ad+bc)i`. */
  math?: string;
}

/** The category an op without one is grouped under. */
export const OTHER_CATEGORY = "Other";

/** Recommended categories, in palette order. `category` is an open string: a host adds its own where
 *  none fits, and those sort after these. */
export const OP_CATEGORIES: readonly string[] = [
  "Sources",
  "Image & grid",
  "Arithmetic",
  "Complex",
  "Linear algebra",
  "Wavelet",
  "Spatial & TDA",
  "Simulation",
  OTHER_CATEGORY,
];

// ---------------------------------------------------------------------------------------------
// Params: a zod object, with typed `.meta()` keys

/** What a param declares beyond its type, through zod's `.meta()`. Every key survives into the
 *  schema's JSON form (`paramsJSONSchema`), which is what a UI reads. Bounds, integer-ness, enum
 *  options and the default come from the schema itself. */
export interface ParamMeta {
  /** Display name. Absent ⇒ the param's key. */
  label?: string;
  /** One-line help. (zod's own `description`, from `.describe()`, is read too.) */
  help?: string;
  /** What the value is measured in (ADR-0018 decision 5): a fixed unit ("Hz", "s") or a relative
   *  one a `UnitResolver` converts ("cells", "world"). Bounds and the default are in these units. */
  units?: string;
  /** How a normalised [0, 1] position maps onto [min, max] (SuperCollider warp names; `./warp`). */
  warp?: Warp;
  /** How far one mutation typically moves the value, in its own units. */
  delta?: number;
  /** UI increment. Absent ⇒ 1 for an integer, continuous otherwise. */
  step?: number;
  /** Free-form tags for grouping and filtering params. */
  tags?: string[];
  /** A hint for which control to draw ("slider", "select", "multiselect", "text", …). Open: a UI
   *  that does not know a hint falls back to the one the type implies. */
  widget?: string;
}

declare module "zod" {
  // Types these keys in `.meta({...})` wherever zod is used: `step: "0.1"` is a type error. (zod's
  // meta keeps an index signature, so an unknown key is still allowed.)
  interface GlobalMeta extends ParamMeta {}
}

/** One property of the params' JSON Schema: the standard keywords a control needs, plus `ParamMeta`. */
export interface ParamJSONSchema extends ParamMeta {
  type?: string | string[];
  description?: string;
  default?: unknown;
  minimum?: number;
  maximum?: number;
  exclusiveMinimum?: number;
  exclusiveMaximum?: number;
  enum?: unknown[];
  items?: ParamJSONSchema;
  [keyword: string]: unknown;
}

/** The params' JSON form, in its input view: a param with a default is not required. A param zod
 *  moved into `$defs` (one with a meta `id`) is resolved in place, so each property is self-contained. */
export function paramsJSONSchema(params: z.ZodObject): { properties: Record<string, ParamJSONSchema>; required: string[] } {
  const json = z.toJSONSchema(params, { io: "input", unrepresentable: "any" }) as {
    properties?: Record<string, ParamJSONSchema>;
    required?: string[];
    $defs?: Record<string, ParamJSONSchema>;
  };
  const defs = json.$defs ?? {};
  const resolve = (p: ParamJSONSchema, depth = 0): ParamJSONSchema => {
    const ref = typeof p.$ref === "string" && p.$ref.startsWith("#/$defs/") ? p.$ref.slice("#/$defs/".length) : undefined;
    if (ref === undefined || !Object.hasOwn(defs, ref) || depth > 8) return p;
    const { $ref: _, ...rest } = p;
    return { ...resolve(defs[ref]!, depth + 1), ...rest };
  };
  const properties: Record<string, ParamJSONSchema> = {};
  for (const [name, p] of Object.entries(json.properties ?? {})) properties[name] = resolve(p);
  return { properties, required: json.required ?? [] };
}

/** Every param's declared default (params without one are left out). */
export function defaultParamsOf(desc: Pick<OpDescriptor, "params">): Record<string, unknown> {
  const out: Record<string, unknown> = {};
  for (const [name, p] of Object.entries(paramsJSONSchema(desc.params).properties)) {
    if (p.default !== undefined) out[name] = p.default;
  }
  return out;
}

// ---------------------------------------------------------------------------------------------
// Ports and port groups

/** One port. `K` is the port-kind vocabulary: intraspatial's `ShapeKind` today; the shared list is
 *  the convergence map's to chart, so it is open here. */
export interface PortDecl<K extends string = string> {
  name: string;
  kind: K;
  label?: string;
  describe?: string;
  /** An input the op runs without. */
  optional?: boolean;
  dtype?: Dtype;
  /** For `kind: "bundle"`: which bundle type, and its parts' names (ADR-0023). */
  bundle?: { readonly name: string; readonly parts: readonly string[] };
  /** The group this port belongs to. An input expanded from a `PortGroupDecl` carries the group's
   *  name; a derived output carries any name that gathers related outputs (a column group), and
   *  an edge's `port` may name it to take them all (`portsNamed`). */
  group?: string;
}

/** A variable number of ports of one kind, each named by the user: "channels: any number of
 *  rasters". The members are the node's SHAPE (`GroupMembers`), not a param: adding one is a shape
 *  change, which an inspector offers apart from value edits. */
export interface PortGroupDecl<K extends string = string> {
  name: string;
  kind: K;
  label?: string;
  describe?: string;
  many: {
    /** Fewest members. Default 0. */
    min?: number;
    max?: number;
    /** What one member is called ("channel"), for "Add channel". */
    member?: string;
  };
}

export type InputDecl<K extends string = string> = PortDecl<K> | PortGroupDecl<K>;

export function isPortGroup<K extends string>(d: InputDecl<K>): d is PortGroupDecl<K> {
  return "many" in d;
}

/** A node's shape: each input group's member names, in order. */
export type GroupMembers = Readonly<Record<string, readonly string[]>>;

/** The key a group member's input is stored under: `channels/collagen`. Plain port names and group
 *  names never contain `/`; a member name may, since only the first `/` separates. */
export function groupPortKey(group: string, member: string): string {
  return `${group}/${member}`;
}

export function parseGroupPortKey(key: string): { group: string; member: string } | undefined {
  const i = key.indexOf("/");
  return i < 0 ? undefined : { group: key.slice(0, i), member: key.slice(i + 1) };
}

/** The node's concrete input ports: plain ports as declared, each group expanded to one port per
 *  member (key `group/member`, labelled by the member). Throws on a shape the descriptor forbids. */
export function expandInputs<K extends string>(
  desc: Pick<OpDescriptor<z.ZodObject, K>, "name" | "inputs">,
  groups: GroupMembers = {},
): PortDecl<K>[] {
  const declared = new Set(desc.inputs.filter(isPortGroup).map((g) => g.name));
  for (const g of Object.keys(groups)) {
    if (!declared.has(g)) throw new Error(`${desc.name}: no input group "${g}"`);
  }
  const out: PortDecl<K>[] = [];
  for (const d of desc.inputs) {
    if (!isPortGroup(d)) {
      out.push(d);
      continue;
    }
    const members = Object.hasOwn(groups, d.name) ? groups[d.name]! : [];
    const { min = 0, max = Infinity } = d.many;
    if (members.length < min || members.length > max) {
      throw new Error(`${desc.name}: group "${d.name}" has ${members.length} members, wants ${min}–${max}`);
    }
    if (new Set(members).size !== members.length) throw new Error(`${desc.name}: group "${d.name}" repeats a member`);
    for (const m of members) {
      if (!m) throw new Error(`${desc.name}: group "${d.name}" has an empty member name`);
      out.push({ name: groupPortKey(d.name, m), kind: d.kind, label: m, describe: d.describe, group: d.name });
    }
  }
  return out;
}

// ---------------------------------------------------------------------------------------------
// Inputs as a node stores them

/** An edge from another node's output. `port` names an output or an output group; absent ⇒ the
 *  producer's only output. */
export interface NodeEdge {
  kind: "node";
  node: string;
  port?: string;
}

/** Anything else a node reads: a stored column, a filter, a raster. intraspatial never interprets
 *  one; it hands it to the resolver the host supplies. */
export interface HostRef {
  kind: string;
  [field: string]: unknown;
}

export type NodeInput = NodeEdge | HostRef;

export function isNodeEdge(input: NodeInput): input is NodeEdge {
  return input.kind === "node";
}

/** What is wrong with a node's `inputs` for its shape: required ports with no input, and keys that
 *  are no port. Empty ⇒ the inputs fit. */
export function inputProblems(
  desc: Pick<OpDescriptor, "name" | "inputs">,
  groups: GroupMembers,
  inputs: Readonly<Record<string, NodeInput>>,
): string[] {
  const ports = expandInputs(desc, groups);
  const keys = new Set(ports.map((p) => p.name));
  const problems: string[] = [];
  for (const p of ports) {
    if (!p.optional && !Object.hasOwn(inputs, p.name)) problems.push(`missing input "${p.name}"`);
  }
  for (const k of Object.keys(inputs)) {
    if (!keys.has(k)) problems.push(`no input port "${k}"`);
  }
  return problems;
}

// ---------------------------------------------------------------------------------------------
// Outputs

/** What output derivation sees. `inputs` is keyed by concrete input port (`expandInputs`); `M` is
 *  whatever the host knows about an input before running (its columns, its shape), `undefined`
 *  where it knows nothing yet. */
export interface OutputContext<P = Record<string, unknown>, M = unknown> {
  params: P;
  groups: GroupMembers;
  inputs: Readonly<Record<string, M | undefined>>;
}

/** The node's outputs: `deriveOutputs` from its parsed params, shape and input metadata, else the
 *  declared `outputs`. Throws when params do not parse, or two outputs share a name or a group's. */
export function outputsOf<P extends z.ZodObject, K extends string, M>(
  desc: OpDescriptor<P, K, M>,
  ctx: { params: unknown; groups?: GroupMembers; inputs?: Readonly<Record<string, M | undefined>> },
): PortDecl<K>[] {
  const outs = desc.deriveOutputs
    ? desc.deriveOutputs({ params: desc.params.parse(ctx.params ?? {}), groups: ctx.groups ?? {}, inputs: ctx.inputs ?? {} })
    : [...desc.outputs];
  const names = new Set<string>();
  for (const o of outs) {
    if (names.has(o.name)) throw new Error(`${desc.name}: two outputs named "${o.name}"`);
    names.add(o.name);
  }
  for (const o of outs) {
    if (o.group !== undefined && o.group !== o.name && names.has(o.group)) {
      throw new Error(`${desc.name}: output group "${o.group}" has an output's name`);
    }
  }
  return outs;
}

/** The outputs an edge's `port` takes: the one so named, or every output of the group so named.
 *  `undefined` ⇒ the only output. Empty ⇒ nothing matches. */
export function portsNamed<K extends string>(outputs: readonly PortDecl<K>[], port: string | undefined): PortDecl<K>[] {
  if (port === undefined) return outputs.length === 1 ? [outputs[0]!] : [];
  const exact = outputs.find((o) => o.name === port);
  return exact ? [exact] : outputs.filter((o) => o.group === port);
}

// ---------------------------------------------------------------------------------------------
// Controls

/** An add-a-reader action: create a downstream node of `op` that reads this one ("Show screen" on
 *  zonal statistics). Names the reader's op by string, so no import couples the two. */
export interface ReaderAction {
  op: string;
  label: string;
  describe?: string;
  /** Reader input (port or group) ← this node's output (port or group), for what the action wires
   *  at once. Anything left out the user wires, or picks, afterwards. */
  wire?: Readonly<Record<string, string>>;
}

/** One value edit. */
export interface ParamControl {
  name: string;
  label: string;
  required: boolean;
  schema: ParamJSONSchema;
}

/** The three kinds of control an inspector offers, kept apart (MDV#784): value edits change params
 *  and keep the node's shape; shape changes add, remove, rename or reorder a group's members; reader
 *  actions create another node. */
export interface OpControls<K extends string = string> {
  values: ParamControl[];
  shape: PortGroupDecl<K>[];
  readers: ReaderAction[];
}

export function controlsOf<K extends string>(desc: OpDescriptor<z.ZodObject, K>): OpControls<K> {
  const { properties, required } = paramsJSONSchema(desc.params);
  return {
    values: Object.entries(properties).map(([name, schema]) => ({
      name,
      label: schema.label ?? name,
      required: required.includes(name),
      schema,
    })),
    shape: desc.inputs.filter(isPortGroup),
    readers: [...(desc.readers ?? [])],
  };
}

// ---------------------------------------------------------------------------------------------
// The descriptor

export interface OpDescriptor<P extends z.ZodObject = z.ZodObject, K extends string = string, M = unknown> {
  /** Registry key: what a node's `op` names. */
  name: string;
  /** An integer from 1, bumped when the same params and inputs would give a different result. */
  version: number;
  label: string;
  /** One line, for the palette. */
  describe?: string;
  /** Absent ⇒ `OTHER_CATEGORY`. `OP_CATEGORIES` lists the recommended ones. */
  category?: string;
  help?: OpHelp;
  inputs: readonly InputDecl<K>[];
  /** The outputs as declared: what a palette shows before any node exists. */
  outputs: readonly PortDecl<K>[];
  params: P;
  /** The outputs of one node, when they follow from its params, shape or inputs (zonal statistics'
   *  columns follow from its channels and chosen statistics). Pure and cheap: a host calls it on
   *  every edit. Absent ⇒ `outputs`. Where the outputs go (a table, its key) is the host's. */
  deriveOutputs?(ctx: OutputContext<z.output<P>, M>): PortDecl<K>[];
  readers?: readonly ReaderAction[];
}

/** Check and return a descriptor. Generic, so `deriveOutputs` sees the params' parsed type. */
export function defineDescriptor<P extends z.ZodObject, K extends string, M = unknown>(desc: OpDescriptor<P, K, M>): OpDescriptor<P, K, M> {
  if (!Number.isInteger(desc.version) || desc.version < 1)
    throw new Error(`${desc.name}: version must be an integer ≥ 1, got ${desc.version}`);
  for (const list of [desc.inputs, desc.outputs] as const) {
    const seen = new Set<string>();
    for (const p of list) {
      if (p.name.includes("/")) throw new Error(`${desc.name}: port name "${p.name}" contains "/"`);
      if (seen.has(p.name)) throw new Error(`${desc.name}: two ports named "${p.name}"`);
      seen.add(p.name);
    }
  }
  return desc;
}
