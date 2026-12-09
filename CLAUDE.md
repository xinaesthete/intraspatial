# CLAUDE.md

Read [`AGENTS.md`](AGENTS.md) first for priorities and links.

## Runtime and toolchain

This project runs on **Node + pnpm + vitest**, not Bun: WebGPU (via the Dawn `webgpu` binding)
segfaults under Bun on the compute path. See
[ADR-0002](docs/decisions/0002-runtime-node-not-bun.md). Use `pnpm install` / `pnpm test`.

Vite+ (`vite-plus`, the `vp` CLI) supplies Vite, Vitest, Oxlint and Oxfmt. Import test APIs from
`vite-plus/test`, not `vitest`. Configuration lives in three places: `vite.config.ts` (lint, format,
CPU tests), `vitest.gpu.config.ts` (the GPU suite) and `vite.lib.config.ts` (the library build).

Before finishing a change, run the gates `.github/workflows/ci.yml` runs:

- `pnpm check` (format + lint)
- `pnpm lint:types`
- `pnpm typecheck`
- `pnpm test` (CPU and GPU suites)

For code or packaging changes, CI also runs:

- `pnpm build:lib`, `pnpm --filter @intraspatial/deck build` and `pnpm check:publish`
- `pnpm lint:fallow`, which fails on dead code the change introduces. CI compares against the PR
  base; locally the script compares against `main`.
