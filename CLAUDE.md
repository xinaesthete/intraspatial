# CLAUDE.md

Read [`AGENTS.md`](AGENTS.md) first for priorities and links.

## Runtime and toolchain

This project runs on **Node + pnpm + vitest**, not Bun: WebGPU (via the Dawn `webgpu` binding)
segfaults under Bun on the compute path. See
[ADR-0002](docs/decisions/0002-runtime-node-not-bun.md). Use `pnpm install` / `pnpm test`.

Vite+ (`vite-plus`, the `vp` CLI) supplies Vite, Vitest, Oxlint and Oxfmt, all configured in the
root `vite.config.ts`. Import test APIs from `vite-plus/test`, not `vitest`.

Before finishing a change, run the gates `.github/workflows/ci.yml` runs:

- `pnpm check` (format + lint)
- `pnpm lint:types`
- `pnpm typecheck`
- `pnpm test`
