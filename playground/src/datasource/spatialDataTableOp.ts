// `SpatialData table`: an element node over a SpatialData source (docs/spatialdata-source.md).
//
// An OP, not a source, because opening a store is async and only `OpType.execute` may await. It
// reads one sample's table: centroids plus the two columns its params name, and nothing else.
// The executor memoises its outputs by (params, the source's refs), so a re-pull with the same
// choices reads nothing, and the store itself stays open in `openSpatialData`'s cache.
//
// Ports are FIXED and match the synthetic `cellTable` source's. Naming them after the store's
// columns would read better and would drop every edge the moment another table was chosen, since an
// edge names its port. The choice of column is a param instead.
import type { FieldValue, OpType, ParamSpec, Params } from "../../../src/gpu/graph";
import { listCellTables, NO_TYPE_COLUMN, openSpatialData, readCellTable, readObsColumn, type TableInfo } from "./cellTable";
import { pickName, pickSample, type SampleRef, SOURCE_VALUE_NAME, sourcePayloadOf, storeKey } from "./spatialDataSource";

const OUTPUTS = ["points", "type", "marker", "x", "y"] as const;

const PARAMS: ParamSpec[] = [
  { name: "sample", type: "string", default: "", describe: "which of the source's stores; empty for the first" },
  { name: "table", type: "string", default: "", describe: "a table with obsm/spatial centroids; empty for the first" },
  { name: "typeColumn", type: "string", default: "", describe: "categorical obs column → `type`; empty for the first" },
  { name: "markerColumn", type: "string", default: "", describe: "numeric obs column → `marker`; empty for the first" },
];

/** What a sample's store offers: its tables with centroids, and each table's columns by kind. */
async function tablesOf(sample: SampleRef): Promise<TableInfo[]> {
  const tables = await listCellTables(await openSpatialData(storeKey(sample.store)));
  return tables.filter((t) => t.hasCentroids);
}

function columnsOf(info: TableInfo | undefined): { categorical: string[]; numeric: string[] } {
  const cols = (info?.columns ?? []).filter((c) => c.name !== "_index");
  return {
    categorical: cols.filter((c) => c.kind === "categorical").map((c) => c.name),
    numeric: cols.filter((c) => c.kind === "numeric").map((c) => c.name),
  };
}

const column = (n: number, data: Float32Array): FieldValue => ({ shape: { kind: "points", n }, dtype: "f32", data });

async function readTable(source: FieldValue | undefined, params: Params): Promise<FieldValue[]> {
  const sample = pickSample(sourcePayloadOf(source), params.sample);
  const where = `in ${sample.id}`;
  const tables = await tablesOf(sample);
  const table = pickName(
    tables.map((t) => t.name),
    params.table,
    "table with centroids",
    where,
  );
  if (!table) throw new Error(`no table ${where} has obsm/spatial centroids`);
  const { categorical, numeric } = columnsOf(tables.find((t) => t.name === table));
  const typeColumn = pickName(categorical, params.typeColumn, "categorical column", `in ${table}`);
  const markerColumn = pickName(numeric, params.markerColumn, "numeric column", `in ${table}`);

  const sdata = await openSpatialData(storeKey(sample.store));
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

/** Offer the names that exist as enums. A current value the store lacks stays in the list, so the
 *  inspector shows what the node holds and the run error says why it fails. */
function choice(spec: ParamSpec, names: readonly string[], current: unknown): ParamSpec {
  const held = typeof current === "string" && current !== "" && !names.includes(current) ? [current] : [];
  const options = [...held, ...names];
  return options.length > 0 ? { ...spec, type: "enum", options, default: names[0] ?? "" } : spec;
}

async function paramsFor(current: Params, upstream: (FieldValue | undefined)[]): Promise<ParamSpec[]> {
  const payload = sourcePayloadOf(upstream[0]);
  const [sampleSpec, tableSpec, typeSpec, markerSpec] = PARAMS as [ParamSpec, ParamSpec, ParamSpec, ParamSpec];
  const sampleIds = payload.samples.map((s) => s.id);
  const samples = choice(sampleSpec, sampleIds, current.sample);
  const sampleId = sampleIds.includes(current.sample as string) ? (current.sample as string) : sampleIds[0];
  const sample = payload.samples.find((s) => s.id === sampleId);
  if (!sample) return [samples, tableSpec, typeSpec, markerSpec];

  const tables = await tablesOf(sample);
  const tableNames = tables.map((t) => t.name);
  const tableName = tableNames.includes(current.table as string) ? (current.table as string) : tableNames[0];
  const { categorical, numeric } = columnsOf(tables.find((t) => t.name === tableName));
  return [
    samples,
    choice(tableSpec, tableNames, current.table),
    choice(typeSpec, categorical, current.typeColumn),
    choice(markerSpec, numeric, current.markerColumn),
  ];
}

export const spatialDataTableOp: OpType = {
  name: "spatialDataTable",
  label: "SpatialData table",
  describe: "Cell centroids and two obs columns from one table of a SpatialData source.",
  category: "Sources",
  inputs: [{ name: "source", kind: "opaque", describe: `a ${SOURCE_VALUE_NAME} edge` }],
  outputs: OUTPUTS.map((name) => ({ name, kind: "points" as const, dtype: "f32" as const })),
  params: PARAMS,
  paramsFor,
  // The row count is in the store, not knowable until the read; the executor stamps the real shape
  // (as `umapLayout` does).
  inferShapes: () => OUTPUTS.map(() => ({ kind: "points" as const, n: 0 })),
  execute: async (_ctx, inputs, params) => readTable(inputs[0], params),
};
