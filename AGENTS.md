# AGENTS.md — index for AI agents

A small map. Follow the links for detail; don't duplicate it here.

- **Runtime, toolchain and CI gates:** [`CLAUDE.md`](CLAUDE.md) (Node + pnpm + vitest)
- **Datasource/rendering vocabulary:** [`CONTEXT.md`](CONTEXT.md)
- **Design decisions:** [`docs/decisions/`](docs/decisions/)

## Three standing priorities

1. **Share one GPUDevice — no readback.** Run compute on the host renderer's device so buffers/
   textures pass without a CPU roundtrip. Seam: [`src/gpu/interop/adoptDevice.ts`](src/gpu/interop/adoptDevice.ts); direction: [ADR-0009](docs/decisions/0009-rendering-as-ops.md).

2. **Prefer our op library over throwaway host shaders.** Reach for (or add, with a CPU golden) a
   TypeGPU op in [`src/gpu/graph/ops/`](src/gpu/graph/ops/) rather than one-off three.js TSL / per-host
   WGSL. Pattern: `ops/threshold.ts`; rationale: [ADR-0003](docs/decisions/0003-use-gpu-tgsl-kernels.md).

3. **Ops stay host-agnostic.** An op's inputs are node edges or host refs, and intraspatial never
   interprets a host ref: the host's resolver does. What an op is lives in its runtime-free
   descriptor ([ADR-0026](docs/decisions/0026-runtime-free-op-descriptor.md)); new ops start from
   `defineOp`, as `ops/threshold.ts` does.
