// Lets a node's own body (a source that edits structured params on the canvas) set a param through
// App, which owns the nodes, so the edit marks the preview stale exactly as an inspector edit does.
import { createContext } from "react";

export interface NodeParamsApi {
  setParam(nodeId: string, key: string, value: unknown): void;
}

export const NodeParamsContext = createContext<NodeParamsApi | null>(null);
