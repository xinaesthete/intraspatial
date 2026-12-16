# IntraSpatial

An **in-GPU operation-graph runtime** for spatial data, with domain catalogues of ops and
sources built on it — spatial statistics, geometry, simulation, evolutionary form, colour,
and tiled/multiscale datasources — all on [TypeGPU](https://typegpu.com) / WebGPU.

"Intra-spatial": one substrate that lives *inside* many disciplines (spatial biology, GIS
and terrain, generative art) rather than a bridge between two. The engine's job is to make
crossings between those domains cheap and expressive; the catalogues are where each domain's
primitives live.

> **Status: experimental, 0.x.** The API is not stable. Any `0.x` minor release may rename,
> move or remove exports; patch releases aim not to, without promising it. Deep imports through
> the `intraspatial/<src path>` wildcard are the least stable surface of all — they exist so
> everything is reachable while the package is young, not as a commitment. Pin with `~` (e.g.
> `"intraspatial": "~0.1.0"`) and read the changelog before upgrading: `CHANGELOG.md` at the repo
> root for `intraspatial`, and in `packages/deck/` for `@intraspatial/deck`.

Docs, maths and interactive demos: **<https://xinaesthete.github.io/intraspatial/>**.

## Using it as a package

```sh
pnpm add intraspatial typegpu        # browser: that's all
pnpm add webgpu                      # headless Node only (Dawn; optional peer)
```

```ts
import { nearestNeighborDistancesGpu } from "intraspatial/gpu/spatial";
import { Graph, pullData } from "intraspatial/graph";
import { getDevice } from "intraspatial/device";
```

Subpaths: `intraspatial` (engine), `/graph`, `/device`, `/datasource`, `/geometry`, `/evo`,
`/spatial` (CPU goldens), `/color`, `/gpu/spatial`, `/gpu/sim`, `/gpu/interop`, and any module by
its `src/` path (`intraspatial/gpu/spatial/anni`). The `"use gpu"` kernels ship **pre-transformed**,
so no bundler plugin is needed — see
[ADR-0019](docs/decisions/0019-package-surface-and-prebuilt-kernels.md). The browser needs WebGPU
(`navigator.gpu`); under Node, `getDevice` loads Dawn from the optional `webgpu` peer.

deck.gl layers over the same compute — currently a WebGPU kernel density layer — are
[`@intraspatial/deck`](packages/deck/).

## FAIR by design

This is research tooling, and it is built to serve the
[FAIR principles](https://www.go-fair.org/fair-principles/) — **F**indable,
**A**ccessible, **I**nteroperable, **R**eusable — rather than treat them as an
afterthought:

- **Findable** — every op and source is a self-describing entry (name, description,
  category, rendered maths) in a discoverable catalogue; the executor is content-addressed
  so intermediate results have stable identities.
- **Accessible** — runs in any WebGPU browser over standard `navigator.gpu`, no
  proprietary runtime or install; imagery comes in through open formats (OME-Zarr /
  SpatialData, GeoTIFF, HTJ2K via the external `openjph-wasm`), and composed graphs
  serialise to plain JSON.
- **Interoperable** — primitives take and return plain typed arrays with an explicit
  shape/element/basis schema, so kernels port to deck.gl / MDV / SpatialData.js instead of
  locking analysis in.
- **Reusable** — a declarative operation graph *is* its own provenance; runs are
  reproducible (seeded RNG, CPU goldens with bit-exact/bounded-error GPU tests), and named
  subgraphs make reuse first-class. Code is MIT-licensed.

See [FAIR by design](docs-site/src/content/docs/concepts/fair.md) for the full treatment.

## Developing

Everything below is for working on this repository rather than using the packages.

> **Runtime: Node + pnpm + vitest, not Bun.** The Dawn `webgpu` native binding segfaults
> under Bun on the compute path, so the toolchain matches the sibling `psychogeo` project.
> Use `pnpm`, not `bun`. See [`docs/decisions/0002-runtime-node-not-bun.md`](docs/decisions/0002-runtime-node-not-bun.md).

> **Lineage.** This repo was split out of `tgpu-htj2k` on 2026-08-22 with history preserved.
> The HTJ2K codec (Rust/wasm core + GPU DWT kernels) stays in
> [`tgpu-htj2k`](https://github.com/xinaesthete/tgpu-htj2k) under BSD-2-Clause; this repo is
> pure MIT and has no dependency on it. Older design notes under `docs/` still mention the
> codec where it was historically relevant.

### Layout

| Path | What |
| :--- | :--- |
| [`src/gpu/graph/`](src/gpu/graph/) | The **engine**: lazy-pull operation-graph runtime (executor, memo/pool, resident buffers, placement, browser + Node backends). |
| [`src/gpu/spatial/`](src/gpu/spatial/) | Spatial-statistics catalogue — neighbour distances, KDE splat, Getis-Ord, ANNI, cKNN, fuzzy adjacency, separable convolution, … each with a CPU golden. |
| [`src/gpu/sim/`](src/gpu/sim/) | Simulation catalogue — reaction–diffusion, force/body/spline dynamics, the HsPf figure sim. |
| [`src/gpu/fields/`](src/gpu/fields/), [`src/gpu/interop/`](src/gpu/interop/) | Field types and the three.js / canvas interop seams (no `three` import inside `src/`). |
| [`src/geometry/`](src/geometry/), [`src/evo/`](src/evo/) | Swept/superellipsoid geometry and the Mutator-lineage evolutionary catalogue (ParamSpec, pedigree, trait space with SuperCollider-style warps; glossary in [`src/evo/CONTEXT.md`](src/evo/CONTEXT.md)). |
| [`src/datasource/`](src/datasource/) | Tiled / multiscale sources: view-driven tile-to-field, caches, synthetic and SpatialData-backed loaders. |
| [`src/spatial/`](src/spatial/), [`src/color/`](src/color/), [`src/coords.ts`](src/coords.ts) | CPU-side spatial utilities, colour spaces, coordinate systems (ADR-0015). |
| [`playground/`](playground/) | The **operation-graph composer** and viewer prototypes — React Flow + three.js apps that run the engine in the browser. See [`playground/README.md`](playground/README.md). |
| [`docs-site/`](docs-site/) | The **Astro/Starlight docs site** with interactive React-island demos. See [`docs-site/README.md`](docs-site/README.md). |
| [`docs/`](docs/) | Design notes, the [gap analysis](docs/gap-analysis.md), the [packaging plan](docs/packaging-and-consumers.md), and [Architecture Decision Records](docs/decisions/). |
| [`viz/`](viz/) | A standalone, dependency-free DWT primer (open `viz/index.html`). See [`viz/README.md`](viz/README.md). |
| [`test/`](test/) | GPU integration/bench tests (run under the separate `vitest.gpu` config). |

### Prerequisites

- **Node 24** — the version in `.node-version`, which CI also reads. With
  [mise](https://mise.jdx.dev), enable it once:
  `mise settings add idiomatic_version_file_enable_tools node`. The launch
  configurations in `.claude/launch.json` need mise.
- **pnpm 12** (`packageManager` is pinned). This is a pnpm **workspace** — one
  `pnpm install` at the root installs the root package, `playground`, and `docs-site`.
- A **WebGPU** device: the GPU test suite runs headless through Dawn (`webgpu` npm
  package); the apps need a WebGPU-capable browser.

### Install

```sh
pnpm install
```

`openjph-wasm` (the HTJ2K reference decoder used by `scripts/bench-tile-assembly.ts`) is a
devDependency on the *published* package, as in the playground's volume viewer. To try a local
checkout of it, `pnpm link` it rather than editing `package.json`: a `file:` range would ship in
the published manifest.

### Common tasks

All run from the repo root.

| Command | Action |
| :--- | :--- |
| `pnpm dev` | Run the **playground** composer (alias for `dev:playground`) → http://localhost:5173 |
| `pnpm dev:playground` | Run the operation-graph composer (needs a WebGPU-capable browser) |
| `pnpm dev:docs` | Run the docs site → http://localhost:4321 |
| `pnpm build:playground` | Production build of the composer |
| `pnpm build:docs` | Production build of the docs site |
| `pnpm build:lib` | Build the publishable package to `dist/` (Vite lib build + declaration emit) |
| `pnpm test` | Full test suite — CPU then GPU vitest projects |
| `pnpm test:cpu` | CPU vitest suite only |
| `pnpm test:gpu` | GPU vitest suite only (Dawn `webgpu`; one fork per file) |
| `pnpm test:watch` | Watch-mode CPU tests |
| `pnpm typecheck` | `tsc --noEmit` over core, deck and playground |
| `pnpm check` | `vp check`: Oxfmt format check + Oxlint, one pass (`check:fix` to apply fixes) |
| `pnpm lint` | Oxlint only (`lint:fix` to apply fixes) |
| `pnpm lint:types` | Type-aware Oxlint rules over `src`, `test` and `packages` (not the playground, whose types send the TS 7 checker past 8 GB) |
| `pnpm format` | Format the workspace with Oxfmt |
| `pnpm changeset` | Record a release note + bump type for the packages a change touches |
| `pnpm check:publish` | Pack each publishable package and lint the tarballs (publint, arethetypeswrong) |

The two front-end apps also have their own `pnpm dev` / `pnpm build` if you prefer to run
them from inside `playground/` or `docs-site/`.

The toolchain is [Vite+](https://viteplus.dev) (`vite-plus`, the `vp` CLI): Vite, Vitest, Oxlint and
Oxfmt from one dependency, configured in the root `vite.config.ts`. The scripts above call `vp` through
pnpm, so no global install is needed. CI (`.github/workflows/ci.yml`) runs `check`, `lint:types`,
`typecheck`, both test suites (the GPU one on Mesa's software Vulkan) and the publish build on every PR.

### Releasing

Published packages: `intraspatial` (the root) and `@intraspatial/deck`. The playground and
docs-site are private. Versions and changelogs are managed by [Changesets](https://github.com/changesets/changesets):

1. With a change that consumers would notice, run `pnpm changeset`, pick the packages and the bump
   (patch / minor / major — at 0.x, minor is the breaking one), and commit the generated
   `.changeset/*.md` with the change.
2. Merge it. On every push to `main` with pending changesets, the `Version Packages` workflow
   ([`release.yml`](.github/workflows/release.yml)) opens or updates a "Version packages" PR. That
   PR runs `pnpm version-packages`, which folds the changesets into version bumps and
   `CHANGELOG.md`s (and dependents' ranges, e.g. `@intraspatial/deck` → `intraspatial`). Review it
   and merge it to cut the release. Running `pnpm version-packages` locally does the same; with
   nothing pending, `changeset version` (v3) exits 1.
3. Merging the version PR starts the workflow's `publish` job, which waits for approval on the
   `npm` environment. Once approved, it runs `pnpm release`, which builds both packages, runs
   `check:publish`, and `changeset publish`es every package whose version isn't on npm yet. The job
   then pushes the `name@version` tags and a GitHub Release for each. It authenticates with npm
   trusted publishing (OIDC), so the repo holds no npm token.

`pnpm release` still works locally (after `npm login`) as a fallback; push the tags it creates
(`git push origin --tags`).

One-time setup, outside the repo:

- **GitHub:** Settings → Actions → General → "Allow GitHub Actions to create and approve pull
  requests". Under Settings → Environments, create `npm` with yourself as a required reviewer.
- **npm:** for each of `intraspatial` and `@intraspatial/deck`, Settings → Trusted publishing →
  GitHub Actions: repository `xinaesthete/intraspatial`, workflow `release.yml`, environment `npm`.
  Under "Allowed actions", also allow `npm publish`: configs created after Sep 3, 2026 always
  allow `npm stage publish`, but direct publishing is a separate permission, and without it
  `changeset publish` fails with `E404 ... PUT`. Once a CI publish has worked, set publishing
  access to disallow tokens.

`changesets/action@v2` only runs against `@changesets/cli` v3, so bump the two together.

### Docs & decisions

Start with the toolbox overviews in [`docs/`](docs/) (e.g.
[`gpu-primitives-toolbox.md`](docs/gpu-primitives-toolbox.md),
[`gpu-resource-sync.md`](docs/gpu-resource-sync.md)), the
[gap analysis](docs/gap-analysis.md) for what is planned (the open backlog is triaged in
[#54](https://github.com/xinaesthete/intraspatial/issues/54)), and the ADRs in
[`docs/decisions/`](docs/decisions/) — notably the Node-not-Bun runtime decision (0002),
the `"use gpu"`/TGSL kernel approach (0003), and the field-type / wavelet-domain model
(0004, 0006) that the operation graph is built on. ADRs are written only for work in
flight; speculative directions live as design notes in `docs/*.md`.

## License

[MIT](LICENSE).
