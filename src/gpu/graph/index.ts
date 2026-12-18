// Public entry point for the in-GPU operation graph runtime. Importing this
// registers the built-in ops and re-exports the core API: build a `Graph`, wire
// ops into it, and `pull` a sink to execute the minimal required subgraph.
//
// See docs/gpu-resource-sync.md for the model this implements.

export type { GpuBackend, Root } from "./backend";
export { nodeBackend } from "./backend.node";
export type { AdvanceOptions, PullOptions, SimState } from "./executor";
export {
  advance,
  createSimState,
  disposeSimState,
  downloadValue,
  payloadsNotHeld,
  pull,
  pullData,
  pullResident,
  simStateBytes,
  simStateValue,
} from "./executor";
export type { OpRuntime, SpecFields } from "./defineOp";
export { defineOp, descriptorFromSpecs, descriptorOf, paramSpecsOf } from "./defineOp";
export type {
  GroupMember,
  GroupMembers,
  HostRef,
  InputDecl,
  InputNames,
  NodeEdge,
  NodeInput,
  NodeInputs,
  OpControls,
  OpDescriptor,
  OutputContext,
  OutputNames,
  ParamControl,
  ParamJSONSchema,
  ParamMeta,
  PortDecl,
  PortGroupDecl,
  ReaderAction,
} from "./descriptor";
export {
  controlsOf,
  defaultParamsOf,
  defineDescriptor,
  expandInputs,
  flatInputs,
  groupMembersOf,
  groupPortKey,
  inputProblems,
  isNodeEdge,
  isPortGroup,
  OP_CATEGORIES,
  OTHER_CATEGORY,
  outputsOf,
  paramsJSONSchema,
  parseGroupPortKey,
  portsNamed,
} from "./descriptor";
export type { DelayHandle, EdgeRef, FeedbackHandle, GraphNode } from "./graph";
export type { BuildOptions, BuiltGraph, HostOp } from "./buildDoc";
export { buildGraph, GraphDocError, lookupWith } from "./buildDoc";
export type { DescriptorLookup, GraphDoc, GraphProblem, NodeDoc, ParseGraphDocResult, ValidateOptions } from "./document";
export { GRAPH_DOC_SCHEMA_VERSION, graphDocSchema, parseGraphDoc, tickDependencies, validateGraph } from "./document";
export { Graph } from "./graph";
export type { Basis, Dtype, ElementType, FieldValue, GpuField, LeaseToken, NodeId, ResidentBuffer, Shape, ShapeKind } from "./handle";
export {
  basisLabel,
  basisOf,
  elementLabel,
  elementLanes,
  elementOf,
  elementsEqual,
  numCells,
  SCALAR,
  SPATIAL,
  shapesEqual,
} from "./handle";
export { pointsPositions } from "./pointsPositions";
export type { GraphMemo } from "./memo";
export { createMemo } from "./memo";
export type { MemoryReporting } from "./memory";
export { dtypeBytes, fieldBytes, fieldValueBytes, formatBytes, memoryBytes } from "./memory";
export { FieldOnePole, OnePole, type OnePoleOptions } from "./onePole";
export type { ExecCtx, OpHelp, OpType, ParamSpec, Params, ParamType, PortSpec } from "./op";
export { allFinite, defaultParams, param } from "./op";
export type { RasterPlanePayload } from "./ops/histogram";
export { RASTER_PLANE, rasterPlaneValue } from "./ops/histogram";
export { polygonRingSources } from "./ops/zonal";
export { registerBuiltinOps, registerElementOps, registerWaveletOps } from "./ops/index";
export type { PoolStats } from "./pool";
export { BufferPool, residentUsage } from "./pool";
export { getOp, hasOp, listOps, registerOp } from "./registry";
export { FieldRing, RingBuffer } from "./ringBuffer";
export type { ResolvedUnit, SpatialUnitContext, UnitResolver } from "./units";
export { convertUnit, fixedUnit, resolveUnit, spatialUnits } from "./units";
export type { Warp, WarpSpec } from "./warp";
export { warpIsLinear, warpMap, warpUnmap, warpValid } from "./warp";

// Side-effect import: ensure built-in ops are registered when this entry is used.
import "./ops/index";
