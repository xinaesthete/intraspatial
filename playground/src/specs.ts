// Unified node metadata for both source generators and registry ops, so the
// palette, the custom node, and the inspector treat them the same way.

import type { OpHelp, OpType, ParamSpec } from "../../src/gpu/graph";
import { controlsOf, descriptorOf, getOp, listOps, OTHER_CATEGORY } from "../../src/gpu/graph";
import { OP_CATEGORY, OP_HELP } from "./opMeta";
import { getSource, isSource, SOURCES } from "./sources";

export interface PortMeta {
  name: string;
  kind: string;
  /** For a `bundle` port: the type name and its member names (ADR-0023), so the palette and the
   *  hover tooltip can say what is inside before the graph has run. */
  bundle?: { readonly name: string; readonly parts: readonly string[] };
}

export interface NodeSpec {
  name: string;
  label: string;
  describe?: string;
  /** Palette grouping (resolved from the op's own `category` or the OP_CATEGORY map). */
  category: string;
  /** Rich help (prose + display math) for the tooltip, if any. */
  help?: OpHelp;
  isSource: boolean;
  inputs: PortMeta[];
  outputs: PortMeta[];
  params: ParamSpec[];
  /** Free-text params: in the op's schema but not its `ParamSpec`s, which have no string type
   *  (ADR-0026: the schema is the source of truth). Read from `controlsOf`. */
  textParams: TextParam[];
  /** The op's `paramsFor`: controls refined by what is wired in (a store's table names). */
  paramsFor?: OpType["paramsFor"];
}

/** A free-text param, as the inspector renders it. */
export interface TextParam {
  name: string;
  type: "text";
  default: string;
  describe?: string;
}

// `getSpec` runs per node per render, and deriving the JSON schema is not free.
const textParamCache = new WeakMap<OpType, TextParam[]>();

function textParamsOf(op: OpType): TextParam[] {
  let cached = textParamCache.get(op);
  if (!cached) {
    cached = readTextParams(op);
    textParamCache.set(op, cached);
  }
  return cached;
}

function readTextParams(op: OpType): TextParam[] {
  return controlsOf(descriptorOf(op))
    .values.filter((v) => v.schema.type === "string" && !Array.isArray(v.schema.enum))
    .map((v) => ({
      name: v.name,
      type: "text",
      default: typeof v.schema.default === "string" ? v.schema.default : "",
      describe: v.schema.help,
    }));
}

const categoryOf = (name: string, own?: string): string => own ?? OP_CATEGORY[name] ?? OTHER_CATEGORY;

export function getSpec(name: string): NodeSpec {
  if (isSource(name)) {
    const s = getSource(name);
    if (!s) throw new Error(`unexpected error getting source '${name}'`);
    return {
      name,
      label: s.label,
      describe: s.describe,
      category: categoryOf(name),
      help: OP_HELP[name],
      isSource: true,
      inputs: [],
      outputs: s.outputs,
      params: s.params,
      textParams: [],
    };
  }
  const op = getOp(name);
  return {
    name,
    label: op.label,
    describe: op.describe,
    category: categoryOf(name, op.category),
    help: op.help ?? OP_HELP[name],
    isSource: false,
    inputs: op.inputs.map((p) => ({ name: p.name, kind: String(p.kind), bundle: p.bundle })),
    outputs: op.outputs.map((p) => ({ name: p.name, kind: String(p.kind), bundle: p.bundle })),
    params: op.params,
    textParams: textParamsOf(op),
    paramsFor: op.paramsFor,
  };
}

export function listSourceSpecs(): NodeSpec[] {
  return SOURCES.map((s) => getSpec(s.name));
}
export function listOpSpecs(): NodeSpec[] {
  return listOps().map((o) => getSpec(o.name));
}

export function defaultParamsFor(spec: NodeSpec): Record<string, unknown> {
  const out: Record<string, unknown> = {};
  for (const p of spec.params) out[p.name] = p.default;
  return out;
}
