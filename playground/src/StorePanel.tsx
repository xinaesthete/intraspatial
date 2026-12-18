import { useState, useSyncExternalStore } from "react";
import { LocalStorePicker } from "./LocalStorePicker";
import { getRegistry, loadStore, loadTable, registryVersion, subscribeRegistry } from "./datasource/tableRegistry";

/** A convenience default, not a dependency — the same local store `cellStatsMain` opens. */
const DEFAULT_STORE = "http://localhost:5055/project/289/spatial/leap034_layers.zarr/";

/**
 * Opening a SpatialData store, in the composer's sidebar rather than on a node.
 *
 * The URL lives here and not in a node param because `ParamType` is
 * `number | int | enum | bool` — there is no string param, and adding one means a new control in
 * the inspector for the sake of a single source. The table choice lives here too, because picking
 * it is what triggers the read; everything AFTER the read (which column feeds `type`, which feeds
 * `marker`) is a node param, since those are choices about the graph rather than about loading.
 *
 * The load is async and `SourceSpec.make` is not, so nothing here hands data to the graph
 * directly: it fills `datasource/tableRegistry.ts`, and the `spatialDataTable` source reads
 * whatever is resident when it next runs. That is also why this subscribes to the registry's
 * version — a load changes what the source's enum params offer, and the inspector only re-reads
 * them on a render.
 */
export function StorePanel() {
  const [url, setUrl] = useState(DEFAULT_STORE);
  // The registry is a plain module singleton; this is the supported way to read one in React
  // without mirroring its state into a second copy that can drift.
  useSyncExternalStore(subscribeRegistry, registryVersion);
  const reg = getRegistry();
  const busy = reg.status === "loading";

  return (
    <div className="store-panel">
      <h2>SpatialData store</h2>
      <input
        className="palette-filter"
        placeholder="store URL (zarr)"
        value={url}
        spellCheck={false}
        onChange={(e) => setUrl(e.target.value)}
        onKeyDown={(e) => {
          if (e.key === "Enter" && !busy) void loadStore(url.trim());
        }}
      />
      <button className="palette-btn" disabled={busy} onClick={() => void loadStore(url.trim())}>
        {busy ? "Loading…" : "Open store"}
      </button>
      {/* A pick is a `local:` key the readers treat exactly like a URL, so it goes through the same path. */}
      <LocalStorePicker
        disabled={busy}
        onPick={(key) => {
          setUrl(key);
          void loadStore(key);
        }}
      />

      {reg.tables.length > 0 && (
        <label className="row">
          <span title="Tables in this store that carry obsm/spatial centroids">table</span>
          <select value={reg.resident?.table ?? ""} disabled={busy} onChange={(e) => void loadTable(reg.url, e.target.value)}>
            <option value="" disabled>
              choose…
            </option>
            {reg.tables.map((t) => (
              <option key={t.name} value={t.name}>
                {t.name} ({t.nRows.toLocaleString()})
              </option>
            ))}
          </select>
        </label>
      )}

      {reg.message && <p className={reg.status === "error" ? "store-msg error" : "store-msg muted"}>{reg.message}</p>}
      {reg.resident && (
        // Says what the graph will actually see. Without it a stale `Run` looks like a broken
        // filter rather than an un-pulled graph.
        <p className="muted store-msg">
          Add a <strong>SpatialData table</strong> source, pick its columns, then press Run.
        </p>
      )}
    </div>
  );
}
