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
    // A JSON Pointer token: `~1` is `/` and `~0` is `~`, decoded in that order (RFC 6901).
    const ref =
      typeof p.$ref === "string" && p.$ref.startsWith("#/$defs/")
        ? p.$ref.slice("#/$defs/".length).replaceAll("~1", "/").replaceAll("~0", "~")
        : undefined;
    if (ref === undefined || !Object.hasOwn(defs, ref) || depth > 8) return p;
    const { $ref: _, ...rest } = p;
    return { ...resolve(defs[ref]!, depth + 1), ...rest };
  };
  // `Object.fromEntries` here and below defines own keys, so a param or port named `__proto__` is
  // kept as data, where an assignment would set the object's prototype.
  const properties = Object.fromEntries(Object.entries(json.properties ?? {}).map(([name, p]) => [name, resolve(p)]));
  return { properties, required: json.required ?? [] };
}

/** Every param's default, as zod gives it for an absent value: a fresh copy, of its runtime type
 *  (a `Date` stays a `Date`, where the JSON form holds a string). Params without one are left out. */
export function defaultParamsOf(desc: Pick<OpDescriptor, "params">): Record<string, unknown> {
  return Object.fromEntries(
    Object.entries(desc.params.shape).flatMap(([name, t]) => {
      const r = t.safeParse(undefined);
      return r.success && r.data !== undefined ? [[name, r.data]] : [];
    }),
  );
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
  /** An input read from the previous tick, not this one (feedback's `next`). An edge into it may
   *  close a cycle; every other cycle is an error (`validateGraph`). */
  delayed?: boolean;
  dtype?: Dtype;
  /** For `kind: "bundle"`: which bundle type, and its parts' names (ADR-0023). */
  bundle?: { readonly name: string; readonly parts: readonly string[] };
  /** The group this port belongs to. An input expanded from a `PortGroupDecl` carries the group's
   *  name; a derived output carries any name that gathers related outputs (a column group), and
   *  an edge's `port` may name it to take them all (`portsNamed`). */
  group?: string;
}

/** A variable number of ports of one kind, each named by the user: "channels: any number of
 *  rasters". A node stores the members, in order, under the group's name in its `inputs`
 *  (`GroupMember`). They are the node's SHAPE, not a param: adding one is a shape change, which an
 *  inspector offers apart from value edits. */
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

/** One member of a port group, as a node stores it: its name and what feeds it. `null` ⇒ added but
 *  not yet wired. */
export interface GroupMember {
  member: string;
  input: NodeInput | null;
}

/** A node's inputs: a plain port's input under its name, and each port group's members, in order,
 *  under the group's name. A list keeps the order a group is packed in (a channel axis), which
 *  object keys would not: integer-like keys iterate first. */
export type NodeInputs = Readonly<Record<string, NodeInput | readonly GroupMember[]>>;

/** Each input group's member names, in order: the node's SHAPE, read from its `inputs`. */
export type GroupMembers = Readonly<Record<string, readonly string[]>>;

/** A member's concrete port name, for code that wants one flat name per port (a canvas handle id,
 *  `expandInputs`, `flatInputs`): `channels/collagen`. Input and group names never contain `/`; a
 *  member name may, since only the first `/` separates. Never stored. */
export function groupPortKey(group: string, member: string): string {
  return `${group}/${member}`;
}

export function parseGroupPortKey(key: string): { group: string; member: string } | undefined {
  const i = key.indexOf("/");
  return i < 0 ? undefined : { group: key.slice(0, i), member: key.slice(i + 1) };
}

/** One group's member list, checked against its declaration: a list (or absent ⇒ empty), a count
 *  within `min`–`max`, no empty or repeated member name. */
function checkedMembers(op: string, d: PortGroupDecl, v: NodeInputs[string] | undefined): readonly GroupMember[] {
  if (v !== undefined && !Array.isArray(v)) throw new Error(`${op}: input "${d.name}" is a group: give a member list`);
  const members: readonly GroupMember[] = v ?? [];
  const { min = 0, max = Infinity } = d.many;
  if (members.length < min || members.length > max) {
    throw new Error(`${op}: group "${d.name}" has ${members.length} members, wants ${min}–${max}`);
  }
  const names = members.map((m) => m.member);
  if (names.some((m) => !m)) throw new Error(`${op}: group "${d.name}" has an empty member name`);
  if (new Set(names).size !== names.length) throw new Error(`${op}: group "${d.name}" repeats a member`);
  return members;
}

/** Each declared group's member list in `inputs` (empty where absent), checked against the
 *  descriptor. Throws on a list under a plain port, or a group list `checkedMembers` refuses. */
function groupLists<K extends string>(
  desc: Pick<OpDescriptor<z.ZodObject, K>, "name" | "inputs">,
  inputs: NodeInputs,
): Map<string, readonly GroupMember[]> {
  const out = new Map<string, readonly GroupMember[]>();
  for (const d of desc.inputs) {
    const v = Object.hasOwn(inputs, d.name) ? inputs[d.name] : undefined;
    if (isPortGroup(d)) out.set(d.name, checkedMembers(desc.name, d, v));
    else if (Array.isArray(v)) throw new Error(`${desc.name}: input "${d.name}" is a port, not a group`);
  }
  return out;
}

/** Each input group's member names, in order. Throws as `expandInputs` does. */
export function groupMembersOf(desc: Pick<OpDescriptor, "name" | "inputs">, inputs: NodeInputs = {}): GroupMembers {
  return Object.fromEntries([...groupLists(desc, inputs)].map(([g, members]) => [g, members.map((m) => m.member)]));
}

/** The node's concrete input ports: plain ports as declared, each group expanded to one port per
 *  member (named `group/member`, labelled by the member). Throws on a shape the descriptor forbids. */
export function expandInputs<K extends string>(
  desc: Pick<OpDescriptor<z.ZodObject, K>, "name" | "inputs">,
  inputs: NodeInputs = {},
): PortDecl<K>[] {
  const lists = groupLists(desc, inputs);
  const out: PortDecl<K>[] = [];
  for (const d of desc.inputs) {
    if (!isPortGroup(d)) {
      out.push(d);
      continue;
    }
    for (const { member } of lists.get(d.name)!) {
      out.push({ name: groupPortKey(d.name, member), kind: d.kind, label: member, describe: d.describe, group: d.name });
    }
  }
  return out;
}

/** The wired inputs, one per concrete port (`expandInputs`' names): what an executor or a host
 *  resolver reads, one level deep. Unwired members and undeclared keys are left out. */
export function flatInputs(desc: Pick<OpDescriptor, "name" | "inputs">, inputs: NodeInputs): Record<string, NodeInput> {
  const lists = groupLists(desc, inputs);
  const out: [string, NodeInput][] = [];
  for (const d of desc.inputs) {
    if (isPortGroup(d)) {
      for (const m of lists.get(d.name)!) if (m.input) out.push([groupPortKey(d.name, m.member), m.input]);
    } else if (Object.hasOwn(inputs, d.name)) {
      out.push([d.name, inputs[d.name] as NodeInput]);
    }
  }
  return Object.fromEntries(out);
}

/** What is wrong with a node's `inputs`: required ports with no input, members not yet wired, and
 *  keys that are no input. Empty ⇒ the node can run. Throws on a shape the descriptor forbids. */
export function inputProblems(desc: Pick<OpDescriptor, "name" | "inputs">, inputs: NodeInputs): string[] {
  const wired = flatInputs(desc, inputs);
  const problems: string[] = [];
  for (const p of expandInputs(desc, inputs)) {
    if (!p.optional && !Object.hasOwn(wired, p.name)) problems.push(`missing input "${p.name}"`);
  }
  const declared = new Set(desc.inputs.map((d) => d.name));
  for (const k of Object.keys(inputs)) {
    if (!declared.has(k)) problems.push(`no input "${k}"`);
  }
  return problems;
}

// ---------------------------------------------------------------------------------------------
// Outputs

/** What output derivation sees: the parsed params, the node's shape (`groupMembersOf`), and `meta`,
 *  keyed by concrete input port (`expandInputs`). `M` is whatever the host knows about an input
 *  before running (its columns, its shape), `undefined` where it knows nothing yet. */
export interface OutputContext<P = Record<string, unknown>, M = unknown> {
  params: P;
  groups: GroupMembers;
  meta: Readonly<Record<string, M | undefined>>;
}

/** The node's outputs: `deriveOutputs` from its parsed params, its `inputs`' shape and input
 *  metadata, else the declared `outputs`. Throws when params do not parse, the inputs' shape is
 *  one the descriptor forbids, or two outputs share a name or a group's. */
export function outputsOf<P extends z.ZodObject, K extends string, M>(
  desc: OpDescriptor<P, K, M>,
  ctx: { params: unknown; inputs?: NodeInputs; meta?: Readonly<Record<string, M | undefined>> },
): PortDecl<K>[] {
  const outs = desc.deriveOutputs
    ? desc.deriveOutputs({
        params: desc.params.parse(ctx.params ?? {}),
        groups: groupMembersOf(desc, ctx.inputs),
        meta: ctx.meta ?? {},
      })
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

export interface OpDescriptor<
  P extends z.ZodObject = z.ZodObject,
  K extends string = string,
  M = unknown,
  I extends readonly InputDecl<K>[] = readonly InputDecl<K>[],
  O extends readonly PortDecl<K>[] = readonly PortDecl<K>[],
> {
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
  inputs: I;
  /** The outputs as declared: what a palette shows before any node exists. */
  outputs: O;
  params: P;
  /** The outputs of one node, when they follow from its params, shape or inputs (zonal statistics'
   *  columns follow from its channels and chosen statistics). Pure and cheap: a host calls it on
   *  every edit. Absent ⇒ `outputs`. Where the outputs go (a table, its key) is the host's. */
  deriveOutputs?(ctx: OutputContext<z.output<P>, M>): PortDecl<K>[];
  readers?: readonly ReaderAction[];
}

/** The input names (plain ports and groups) of a descriptor made by `defineDescriptor`, as literals. */
export type InputNames<D> = D extends { inputs: readonly (infer T)[] } ? (T extends { name: infer N } ? N : never) : never;

/** The declared output names of a descriptor made by `defineDescriptor`, as literals. */
export type OutputNames<D> = D extends { outputs: readonly (infer T)[] } ? (T extends { name: infer N } ? N : never) : never;

/** Check and return a descriptor. Generic, so `deriveOutputs` sees the params' parsed type, and
 *  `const`, so port names stay literal types (`InputNames`, `OutputNames`) for a typed builder. */
export function defineDescriptor<
  P extends z.ZodObject,
  K extends string,
  M = unknown,
  const I extends readonly InputDecl<K>[] = readonly InputDecl<K>[],
  const O extends readonly PortDecl<K>[] = readonly PortDecl<K>[],
>(
  // The intersection gives `K` an inference site of its own: `I` and `O` take the literals whole.
  desc: OpDescriptor<P, K, M, I, O> & { inputs: readonly InputDecl<K>[]; outputs: readonly PortDecl<K>[] },
): OpDescriptor<P, K, M, I, O> {
  if (!Number.isInteger(desc.version) || desc.version < 1)
    throw new Error(`${desc.name}: version must be an integer ≥ 1, got ${desc.version}`);
  // Inputs keep `/` out because a member's concrete port name (`groupPortKey`) puts it after the
  // group's; outputs only need unique names.
  for (const [list, noSlash] of [
    [desc.inputs, true],
    [desc.outputs, false],
  ] as const) {
    const seen = new Set<string>();
    for (const p of list) {
      if (noSlash && p.name.includes("/")) throw new Error(`${desc.name}: input name "${p.name}" contains "/"`);
      if (seen.has(p.name)) throw new Error(`${desc.name}: two ports named "${p.name}"`);
      seen.add(p.name);
    }
  }
  return desc;
}
