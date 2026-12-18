// Lets a node's own body (a source that edits structured params on the canvas) set a param through
// App, which owns the nodes, so the edit marks the preview stale exactly as an inspector edit does.
import { createContext } from "react";

export interface NodeParamsApi {
  /** Set `key` from its current value. A function, not a value, so an edit that lands late (a
   *  local store that took a while to open) builds on the latest params, not the ones it started
   *  from. */
  updateParam(nodeId: string, key: string, update: (current: unknown) => unknown): void;
}

export const NodeParamsContext = createContext<NodeParamsApi | null>(null);
