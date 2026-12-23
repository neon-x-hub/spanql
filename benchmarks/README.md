# SpanQL Benchmark Suite

Reproducible local benchmark comparing SpanQL's current Cost-Based Optimizer (across linking/pruning regimes and stats availability) against **Vanilla GraphQL** and **GraphQL + DataLoader** on an instrumented SQLite (`node:sqlite`) backend.

## Schema (5 Entities)

`publisher` $\leftrightarrow$ `author` $\leftrightarrow$ `book` $\leftrightarrow$ `review` $\leftrightarrow$ `reader`

Defined in [schema.spql.yml](./schema.spql.yml) and [src/schema.ts](./src/schema.ts).

## Systems & Regimes Evaluated

1. **`graphql_vanilla`**: Standard nested GraphQL resolvers without batching (exhibits N+1 queries).
2. **`graphql_dataloader`**: Per-request `DataLoader` batching into `WHERE ... IN (...)` queries.
3. **SpanQL Profiles** ([src/spanql-profiles.ts](./src/spanql-profiles.ts)), each evaluated **with stats** (`stats` — computed from SQLite tables) and **without stats** (`nostats`):
   - `heavy_res_heavy_prune`: Bidirectional result edges on all relations + prune rules on all parent$\to$child links.
   - `heavy_res_light_prune`: Bidirectional result edges on all relations + single prune rule (`author -> best_selling`).
   - `light_res_heavy_prune`: Sparse unidirectional result edges + full prune rules.
   - `light_res_light_prune`: Minimal unidirectional result edge + single prune rule.

## Dataset Scales & DB Modes

- **`small`**: 40 publishers, 200 authors, 800 books, 2,400 reviews, 400 readers
- **`medium`**: 150 publishers, 1,000 authors, 5,000 books, 20,000 reviews, 2,500 readers
- **`large`**: 400 publishers, 3,000 authors, 15,000 books, 60,000 reviews, 7,500 readers
- **DB RTT Modes**: `0ms` (in-process SQLite CPU + I/O) and `2ms` (simulated async DB round-trip delay).

## Metrics Collected

- End-to-end latency (`meanTotalMs`, `p50TotalMs`, `p95TotalMs`, `p99TotalMs`)
- SpanQL planning + decoding + stitching time (`meanPlanningMs`) vs execution time (`meanExecutionMs`)
- DB I/O: `sqlQueries`, `joinQueries`, `sqlBytesSent`, `dbBytesRead` (bytes returned from DB), `rowsReturned`
- Network wire size: `wireRequestBytes` (SpanQL GET `?r=&q=&p=` vs GraphQL POST `{ query }`) and `responseBytes`
- `prunedNodes` / `totalNodes`

## Commands

```bash
npm --prefix benchmarks install
npm --prefix benchmarks run build
npm --prefix benchmarks run verify       # Verify GraphQL & SpanQL equivalence + CBO inversion
npm --prefix benchmarks run bench        # Full suite -> results/benchmark-results.json & summary.csv
npm --prefix benchmarks run bench:quick  # Fast small+medium smoke run
npm --prefix benchmarks run bench:compare -- --size=large   # Greedy vs Anal-Lin vs CounterfactualNet (Table-1 SQLite comparison)
node benchmarks/dist/exp-wide-check.js   # Wide-parent 1:N SQLite PRUNE_JOIN overfetch check
```
