// The SpatialData source's controls, on the node itself: one row per store, plus a URL box and
// Open folder / Open .zip to add one. Each row says whether its store opened, so a bad URL or a
// `local:` key from before a reload shows up here, on the node that holds it.
import { useContext, useEffect, useState } from "react";
import { describeOpenTables, openSpatialData } from "./datasource/cellTable";
import { type SampleRef, sampleFor, samplesOf, type StoreRef, storeKey } from "./datasource/spatialDataSource";
import { LocalStorePicker } from "./LocalStorePicker";
import { NodeParamsContext } from "./NodeParams";

/** A convenience default, not a dependency: the local store `cellStatsMain` opens. */
const DEFAULT_STORE = "http://localhost:5055/project/289/spatial/leap034_layers.zarr/";

type Status = { state: "opening" } | { state: "ready"; tables: number } | { state: "error"; message: string };

/** Open each store and count its tables with centroids. `openSpatialData` caches per key, so the
 *  element nodes' reads, and their inspector choices, reuse these opens. */
function useStoreStatus(samples: readonly SampleRef[]): Map<string, Status> {
  const [status, setStatus] = useState(() => new Map<string, Status>());
  const keys = samples.map((s) => storeKey(s.store));
  const keyList = keys.join("\n");
  useEffect(() => {
    let live = true;
    const set = (key: string, s: Status) => live && setStatus((m) => new Map(m).set(key, s));
    for (const key of keyList ? keyList.split("\n") : []) {
      set(key, { state: "opening" });
      openSpatialData(key).then(
        (sdata) => set(key, { state: "ready", tables: describeOpenTables(sdata).filter((t) => t.hasCentroids).length }),
        (err: unknown) => set(key, { state: "error", message: err instanceof Error ? err.message : String(err) }),
      );
    }
    return () => {
      live = false;
    };
  }, [keyList]);
  return status;
}

function statusText(s: Status | undefined): string {
  if (!s || s.state === "opening") return "opening…";
  if (s.state === "error") return s.message;
  return `${s.tables} table${s.tables === 1 ? "" : "s"} with centroids`;
}

export function SpatialDataSourceBody({ id, params }: { id: string; params: Record<string, unknown> }) {
  const api = useContext(NodeParamsContext);
  const samples = samplesOf(params);
  const status = useStoreStatus(samples);
  const [url, setUrl] = useState(DEFAULT_STORE);

  const setSamples = (next: SampleRef[]) => api?.setParam(id, "samples", next);
  const add = (store: StoreRef) => setSamples([...samples, sampleFor(store, samples)]);
  const addUrl = () => {
    const u = url.trim();
    if (u) add({ kind: "url", url: u });
  };

  return (
    // nodrag/nowheel: typing and clicking here must not drag or zoom the canvas.
    <div className="sd-source nodrag nowheel">
      {samples.map((s, i) => {
        const st = status.get(storeKey(s.store));
        return (
          <div key={s.id} className="sd-sample">
            <span className="sd-sample-id" title={storeKey(s.store)}>
              {s.id}
            </span>
            <button className="sd-remove" title="Remove this store" onClick={() => setSamples(samples.filter((_, j) => j !== i))}>
              ×
            </button>
            <span className={`sd-sample-status ${st?.state === "error" ? "error" : "muted"}`}>{statusText(st)}</span>
          </div>
        );
      })}
      {samples.length === 0 && <p className="muted sd-sample-status">no stores yet</p>}
      <div className="sd-add">
        <input
          placeholder="store URL (zarr)"
          value={url}
          spellCheck={false}
          onChange={(e) => setUrl(e.target.value)}
          onKeyDown={(e) => {
            if (e.key === "Enter") addUrl();
          }}
        />
        <button onClick={addUrl}>Add</button>
      </div>
      <LocalStorePicker onPick={(key) => add({ kind: "local", key })} />
    </div>
  );
}
