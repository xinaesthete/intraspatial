// `OpType` = descriptor + GPU runtime (ADR-0026), both ways, so ops migrate one at a time:
// - `defineOp` builds an `OpType` from a zod descriptor, deriving the `ParamSpec[]` the executor
//   and composer still read.
// - `descriptorOf` gives every op a descriptor: the one it was made from, or one lifted from its
//   `ParamSpec[]`. A host that lists intraspatial's ops reads descriptors only.
// Runtime-free like `./descriptor`: zod is the only value import.
import { z } from "zod";
import { defaultParamsOf, type OpDescriptor, type ParamJSONSchema, paramsJSONSchema } from "./descriptor";
import type { ShapeKind } from "./handle";
import type { OpType, Params, ParamSpec } from "./op";

type Kind = ShapeKind | "any";

/** What an op adds to its descriptor to run on intraspatial's GPU runtime. */
export type OpRuntime = Omit<
  OpType,
  "name" | "version" | "label" | "describe" | "category" | "help" | "inputs" | "outputs" | "params" | "descriptor"
>;

/** An `OpType` from a descriptor and a runtime. The GPU runtime builds a node from the declared
 *  ports alone, so a descriptor with a port group, an optional input or `deriveOutputs` is refused
 *  until the graph and executor handle them. */
export function defineOp<P extends z.ZodObject>(desc: OpDescriptor<P, Kind>, runtime: OpRuntime): OpType {
  const refuse = (what: string) => new Error(`${desc.name}: the GPU runtime has no ${what} yet`);
  if (desc.deriveOutputs) throw refuse("derived outputs");
  const inputs = desc.inputs.map((p) => {
    if ("many" in p) throw refuse(`port groups ("${p.name}")`);
    if (p.optional) throw refuse(`optional inputs ("${p.name}")`);
    return p;
  });
  return {
    ...runtime,
    name: desc.name,
    version: desc.version,
    label: desc.label,
    describe: desc.describe,
    category: desc.category,
    help: desc.help,
    inputs,
    outputs: [...desc.outputs],
    params: paramSpecsOf(desc),
    descriptor: desc,
  };
}

/** A bound, less the ±`MAX_SAFE_INTEGER` zod writes for every integer schema: not a declared range. */
const bound = (v: number | undefined, int: boolean): number | undefined =>
  int && v !== undefined && Math.abs(v) === Number.MAX_SAFE_INTEGER ? undefined : v;

/** A numeric param's inclusive range. An integer's exclusive bound becomes the nearest integer
 *  inside it; a continuous param with one ⇒ `undefined`, since a `ParamSpec` has no open bound. */
function inclusiveRange(p: ParamJSONSchema, int: boolean): { min?: number; max?: number } | undefined {
  const { exclusiveMinimum: xlo, exclusiveMaximum: xhi } = p;
  if (!int && (xlo !== undefined || xhi !== undefined)) return undefined;
  const lo = bound(p.minimum, int);
  const hi = bound(p.maximum, int);
  return {
    min: xlo === undefined ? lo : Math.max(lo ?? -Infinity, Math.floor(xlo) + 1),
    max: xhi === undefined ? hi : Math.min(hi ?? Infinity, Math.ceil(xhi) - 1),
  };
}

/** The `ParamSpec[]` a descriptor's params imply. A param no `ParamType` holds (a string, an array,
 *  a record, a continuous number with an open bound) is left out: a UI reads it from
 *  `paramsJSONSchema` instead. */
export function paramSpecsOf(desc: Pick<OpDescriptor, "params">): ParamSpec[] {
  const out: ParamSpec[] = [];
  for (const [name, p] of Object.entries(paramsJSONSchema(desc.params).properties)) {
    const common = {
      name,
      default: p.default,
      describe: p.help ?? p.description,
      tags: p.tags,
      warp: p.warp,
      delta: p.delta,
      units: p.units,
    };
    let spec: ParamSpec;
    if (p.type === "number" || p.type === "integer") {
      const int = p.type === "integer";
      const range = inclusiveRange(p, int);
      if (!range) continue;
      spec = { ...common, type: int ? "int" : "number", ...range, step: p.step };
    } else if (p.type === "boolean") {
      spec = { ...common, type: "bool" };
    } else if (p.type === "string" && Array.isArray(p.enum)) {
      spec = { ...common, type: "enum", options: p.enum.map(String) };
    } else {
      continue;
    }
    out.push(dropUndefined(spec));
  }
  return out;
}

function dropUndefined<T extends object>(o: T): T {
  for (const k of Object.keys(o) as (keyof T)[]) if (o[k] === undefined) delete o[k];
  return o;
}

/** The zod type a `ParamSpec`'s type and bounds declare. */
function zodTypeOfSpec(s: ParamSpec): z.ZodType {
  if (s.type === "bool") return z.boolean();
  if (s.type === "enum") return s.options && s.options.length > 0 ? z.enum(s.options as [string, ...string[]]) : z.string();
  let n = s.type === "int" ? z.number().int() : z.number();
  if (s.min !== undefined) n = n.min(s.min);
  if (s.max !== undefined) n = n.max(s.max);
  return n;
}

/** The zod schema a `ParamSpec` declares: its type, bounds, default and meta. Loose, because ops
 *  read params the palette does not surface (an explicit `bbox`). */
function schemaOfSpecs(specs: readonly ParamSpec[]): z.ZodObject {
  const shape = specs.map((s): [string, z.ZodType] => {
    const t = zodTypeOfSpec(s);
    const meta = dropUndefined({ help: s.describe, units: s.units, warp: s.warp, delta: s.delta, step: s.step, tags: s.tags });
    return [s.name, (s.default === undefined ? t.optional() : t.default(s.default as never)).meta(meta)];
  });
  // Own keys, so a param named `__proto__` is kept (as in `./descriptor`).
  return z.looseObject(Object.fromEntries(shape));
}

const lifted = new WeakMap<OpType, OpDescriptor<z.ZodObject, Kind>>();

/** The descriptor of any op: the one `defineOp` made it from, else one lifted from its fields. */
export function descriptorOf(op: OpType): OpDescriptor<z.ZodObject, Kind> {
  if (op.descriptor) return op.descriptor;
  let d = lifted.get(op);
  if (!d) {
    d = descriptorFromSpecs(op);
    lifted.set(op, d);
  }
  return d;
}

/** What `descriptorFromSpecs` reads: an op's fields with its params as `ParamSpec`s. */
export type SpecFields = Pick<OpType, "name" | "label" | "describe" | "category" | "help" | "inputs" | "outputs" | "params"> & {
  version?: number;
};

/** A descriptor from fields declared the older way, params as `ParamSpec`s: how a host lifts a node
 *  kind of its own (the playground's generated sources) without writing a zod schema. */
export function descriptorFromSpecs(f: SpecFields): OpDescriptor<z.ZodObject, Kind> {
  return {
    name: f.name,
    version: f.version ?? 1,
    label: f.label,
    describe: f.describe,
    category: f.category,
    help: f.help,
    inputs: f.inputs,
    outputs: f.outputs,
    params: schemaOfSpecs(f.params),
  };
}

const defaults = new WeakMap<OpType, Params>();

/** Every declared default of an op, a fresh copy each call. An op made by `defineOp` takes them from
 *  its schema, so a param no `ParamSpec` holds (an array, a record) still gets its default. */
export function opDefaults(op: OpType): Params {
  let d = defaults.get(op);
  if (!d) {
    d = op.descriptor ? defaultParamsOf(op.descriptor) : Object.fromEntries(op.params.map((p) => [p.name, p.default]));
    defaults.set(op, d);
  }
  return structuredClone(d);
}
