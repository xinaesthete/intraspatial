// `SpatialData table`: an element node over a SpatialData source (docs/spatialdata-source.md).
//
// An OP, not a source, because opening a store is async and only `OpType.execute` may await. It
// reads one sample's table: centroids plus the two columns its params name, and nothing else.
// The executor memoises its outputs by (params, the source's refs), so a re-pull with the same
// choices reads nothing, and the store itself stays open in `openSpatialData`'s cache.
//
// Ports are FIXED and match the synthetic `cellTable` source's. Naming them after the store's
// columns would read better and would drop every edge the moment another table was chosen, since an
// edge names its port. The choice of column is a param instead: free text in the schema, offered
// as the store's real names by `paramsFor` once the store is open.
import { z } from "zod";
import type { FieldValue, ParamSpec, Params } from "../../../src/gpu/graph";
import { defineDescriptor, defineOp } from "../../../src/gpu/graph";
import {
  describeOpenTables,
  NO_TYPE_COLUMN,
  type OpenTableInfo,
  openedSpatialData,
  openSpatialData,
  readCellTable,
  readObsColumn,
} from "./cellTable";
import { pickName, pickSample, SOURCE_VALUE_NAME, sourcePayloadOf, storeKey } from "./spatialDataSource";

const OUTPUTS = ["points", "type", "marker", "x", "y"] as const;

const descriptor = defineDescriptor({
  name: "spatialDataTable",
  version: 1,
  label: "SpatialData table",
  describe: "Cell centroids and two obs columns from one table of a SpatialData source.",
  category: "Sources",
  inputs: [{ name: "source", kind: "opaque", describe: `a ${SOURCE_VALUE_NAME} edge` }],
  outputs: OUTPUTS.map((name) => ({ name, kind: "points" as const, dtype: "f32" as const })),
  params: z.object({
    sample: z.string().default("").meta({ help: "which of the source's stores; empty for the first" }),
    table: z.string().default("").meta({ help: "a table with obsm/spatial centroids; empty for the first" }),
    typeColumn: z.string().default("").meta({ help: "categorical obs column → `type`; empty for the first" }),
    markerColumn: z.string().default("").meta({ help: "numeric obs column → `marker`; empty for the first" }),
  }),
});

const withCentroids = (tables: OpenTableInfo[]) => tables.filter((t) => t.hasCentroids);

const column = (n: number, data: Float32Array): FieldValue => ({ shape: { kind: "points", n }, dtype: "f32", data });

async function readTable(source: FieldValue | undefined, params: Params): Promise<FieldValue[]> {
  const sample = pickSample(sourcePayloadOf(source), params.sample);
  const where = `in ${sample.id}`;
  const sdata = await openSpatialData(storeKey(sample.store));
  const tables = withCentroids(describeOpenTables(sdata));
  const table = pickName(
    tables.map((t) => t.name),
    params.table,
    "table with centroids",
    where,
  );
  if (!table) throw new Error(`no table ${where} has obsm/spatial centroids`);
  const info = tables.find((t) => t.name === table)!;
  const typeColumn = pickName(info.categorical, params.typeColumn, "categorical column", `in ${table}`);
  const markerColumn = pickName(info.numeric, params.markerColumn, "numeric column", `in ${table}`);

  // NO_TYPE_COLUMN: this wants the ROW ORDER, not the per-type split; the columns below are read
  // separately and stay aligned to the same rows.
  const order = (await readCellTable(sdata, { table, typeColumn: NO_TYPE_COLUMN })).rowOrder;
  if (!order) throw new Error(`table '${table}' produced no row order`);
  const n = order.xs.length;
  const read = async (name: string | undefined): Promise<Float32Array> => {
    // A table with no column of that kind gives zeros, so `points` is still usable on its own.
    if (name === undefined) return new Float32Array(n);
    const { values } = await readObsColumn(sdata, table, name);
    if (values.length !== n) throw new Error(`column '${name}' has ${values.length} values for ${n} rows in ${table}`);
    return values;
  };
  const [type, marker] = await Promise.all([read(typeColumn), read(markerColumn)]);

  const xy = new Float32Array(n * 2);
  for (let i = 0; i < n; i++) {
    xy[i * 2] = order.xs[i]!;
    xy[i * 2 + 1] = order.ys[i]!;
  }
  return [
    { shape: { kind: "points", n }, dtype: "f32", data: xy },
    column(n, type),
    column(n, marker),
    column(n, Float32Array.from(order.xs)),
    column(n, Float32Array.from(order.ys)),
  ];
}

/** An enum of the names that exist, after `""` (the first, which is also how a column kind the
 *  table lacks reads as zeros). A held name the store lacks stays in the list, so the inspector
 *  shows what the node holds and the run error says why it fails. */
function choice(name: string, help: string, names: readonly string[], current: unknown): ParamSpec {
  const held = typeof current === "string" && current !== "" && !names.includes(current) ? [current] : [];
  return { name, type: "enum", options: ["", ...held, ...names], default: "", describe: help };
}

/** The held name if it exists, else the first: what `execute` would read. */
const chosen = (names: readonly string[], current: unknown) =>
  typeof current === "string" && names.includes(current) ? current : names[0];

/** The store's samples, tables and columns, for a store that is already open. Nothing otherwise:
 *  the free-text controls stay, and the source node is where an open is started and reported. */
function paramsFor(current: Params, upstream: (FieldValue | undefined)[]): ParamSpec[] {
  const source = upstream[0];
  if (!source || source.shape.kind !== "opaque" || source.shape.name !== SOURCE_VALUE_NAME) return [];
  const { samples } = sourcePayloadOf(source);
  const ids = samples.map((s) => s.id);
  const out = ids.length > 0 ? [choice("sample", "which of the source's stores", ids, current.sample)] : [];
  const sample = samples.find((s) => s.id === chosen(ids, current.sample));
  const sdata = sample && openedSpatialData(storeKey(sample.store));
  if (!sdata) return out;

  const tables = withCentroids(describeOpenTables(sdata));
  const names = tables.map((t) => t.name);
  const table = tables.find((t) => t.name === chosen(names, current.table));
  out.push(choice("table", "a table with obsm/spatial centroids", names, current.table));
  out.push(choice("typeColumn", "categorical obs column → `type`", table?.categorical ?? [], current.typeColumn));
  out.push(choice("markerColumn", "numeric obs column → `marker`", table?.numeric ?? [], current.markerColumn));
  return out;
}

export const spatialDataTableOp = defineOp(descriptor, {
  paramsFor,
  // The row count is in the store, not knowable until the read; the executor stamps the real shape
  // (as `umapLayout` does).
  inferShapes: () => OUTPUTS.map(() => ({ kind: "points" as const, n: 0 })),
  execute: async (_ctx, inputs, params) => readTable(inputs[0], params),
});
