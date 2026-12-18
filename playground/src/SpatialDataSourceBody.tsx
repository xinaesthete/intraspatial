// The SpatialData source's controls, on the node itself: one row per store, plus a URL box and
// Open folder / Open .zip to add one. Each row says whether its store opened, so a bad URL or a
// `local:` key from before a reload shows up here, on the node that holds it.
import { useContext, useEffect, useState, useSyncExternalStore } from "react";
import { describeOpenTables, openedSpatialData, openSpatialData } from "./datasource/cellTable";
import { opensSettled, subscribeOpens } from "./datasource/spatialDataStore";
import { type SampleRef, sampleFor, samplesOf, type StoreRef, storeKey } from "./datasource/spatialDataSource";
import { LocalStorePicker } from "./LocalStorePicker";
import { NodeParamsContext } from "./NodeParams";

/** A convenience default, not a dependency: the local store `cellStatsMain` opens. */
const DEFAULT_STORE = "http://localhost:5055/project/289/spatial/leap034_layers.zarr/";

type Status = { state: "opening" } | { state: "ready"; tables: number } | { state: "error"; message: string };

/**
 * Open each store and say how it went. `openSpatialData` caches per key, so the element nodes'
 * reads, and their inspector choices, reuse these opens.
 *
 * An open store is read from the shared cache on every render rather than remembered here, so a
 * store that failed and was later opened by a table run shows as open. Only the failures are kept
 * locally, since the cache forgets those so that they can be retried.
 */
function useStoreStatus(samples: readonly SampleRef[]): (key: string) => Status {
  useSyncExternalStore(subscribeOpens, opensSettled);
  const [failed, setFailed] = useState(() => new Map<string, string>());
  const keyList = samples.map((s) => storeKey(s.store)).join("\n");
  useEffect(() => {
    let live = true;
    for (const key of keyList ? keyList.split("\n") : []) {
      openSpatialData(key).catch((err: unknown) => {
        if (live) setFailed((m) => new Map(m).set(key, err instanceof Error ? err.message : String(err)));
      });
    }
    return () => {
      live = false;
    };
  }, [keyList]);
  return (key) => {
    const sdata = openedSpatialData(key);
    if (sdata) return { state: "ready", tables: describeOpenTables(sdata).filter((t) => t.hasCentroids).length };
    const message = failed.get(key);
    return message === undefined ? { state: "opening" } : { state: "error", message };
  };
}

function statusText(s: Status): string {
  if (s.state === "opening") return "opening…";
  if (s.state === "error") return s.message;
  return `${s.tables} table${s.tables === 1 ? "" : "s"} with centroids`;
}

export function SpatialDataSourceBody({ id, params }: { id: string; params: Record<string, unknown> }) {
  const api = useContext(NodeParamsContext);
  const samples = samplesOf(params);
  const status = useStoreStatus(samples);
  const [url, setUrl] = useState(DEFAULT_STORE);

  // From the CURRENT samples, not this render's: a local pick can land after other edits.
  const updateSamples = (update: (current: SampleRef[]) => SampleRef[]) =>
    api?.updateParam(id, "samples", (current) => update(samplesOf({ samples: current })));
  const add = (store: StoreRef) => updateSamples((current) => [...current, sampleFor(store, current)]);
  const addUrl = () => {
    const u = url.trim();
    if (u) add({ kind: "url", url: u });
  };

  return (
    // nodrag/nowheel: typing and clicking here must not drag or zoom the canvas.
    <div className="sd-source nodrag nowheel">
      {samples.map((s) => {
        const st = status(storeKey(s.store));
        return (
          <div key={s.id} className="sd-sample">
            <span className="sd-sample-id" title={`${s.id}\n${storeKey(s.store)}`}>
              {s.id}
            </span>
            <button
              className="sd-remove"
              title="Remove this store"
              onClick={() => updateSamples((current) => current.filter((c) => c.id !== s.id))}
            >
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
