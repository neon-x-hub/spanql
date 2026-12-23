import { readFileSync, writeFileSync, mkdirSync } from 'node:fs';
import { dirname, join } from 'node:path';
import { fileURLToPath } from 'node:url';
import { GNSRegistry, type QueryNode, type SchemaGraph } from '@spanql/ql-lib';
import { SpanQLBrowserClient } from '@spanql/client';
import {
  AdaptiveQueryPlanner,
  ExecutionEngine,
  GatewayQueryDecoder,
  StitchingEngine,
  hydrateSchemaGraph,
  type AdaptivePlanResult,
  type CounterfactualWeights,
  type PlannerStrategy,
  type SLAPolicy,
  type SelectivityMap,
} from '../../packages/core/dist/src/index.js';
import {
  buildSelectivityMap,
  createSeededDatabase,
  DATASET_SCALES,
  TrackedDatabase,
  type DatasetSize,
} from './db.js';
import { GraphQLBenchmarkRunner, type GraphQLMode } from './graphql-runner.js';
import { SCHEMA_CONFIG, SCHEMA_YAML_PATH } from './schema.js';
import { createSpanQLRunner } from './spanql-harness.js';
import { createSpanQLResolvers } from './spanql-profiles.js';
import { createWorkload, type BenchmarkQuery } from './workload.js';

const __dirname = dirname(fileURLToPath(import.meta.url));
const RESULTS_DIR = join(__dirname, '..', 'results');
const WEIGHTS_PATH =
  process.env.BENCH_WEIGHTS_PATH ||
  join(__dirname, '..', '..', 'ml', 'artifacts', 'counterfactual_weights_platt.json');

interface SingleRunSample {
  totalMs: number;
  planningMs: number;
  stitchMs: number;
  executionMs: number;
  sqlQueries: number;
  dbBytesRead: number;
  rowsReturned: number;
  wireRequestBytes: number;
  prunedNodes: number;
  totalNodes: number;
  abstained: boolean;
  cacheHit: boolean;
}

interface AggRow {
  configId: string;
  label: string;
  datasetSize: DatasetSize;
  dbRttMs: number;
  queryId: string;
  iterations: number;
  meanTotalMs: number;
  p95TotalMs: number;
  meanPlanningMs: number;
  meanStitchMs: number;
  sqlQueries: number;
  dbBytesRead: number;
  rowsReturned: number;
  wireRequestBytes: number;
  prunedNodes: number;
  totalNodes: number;
  abstainRatePct: number;
  cacheHitRatePct: number;
}

interface AdaptiveBenchConfig {
  id: string;
  label: string;
  strategy: Exclude<PlannerStrategy, 'greedy'>;
  withSfmp: boolean;
  withWarmup: boolean;
  useWeights: boolean;
  safeGate: boolean;
  enableCache?: boolean;
  sla: SLAPolicy;
}

function percentile(sorted: number[], p: number): number {
  if (sorted.length === 0) return 0;
  const idx = Math.min(sorted.length - 1, Math.max(0, Math.ceil((p / 100) * sorted.length) - 1));
  return sorted[idx];
}

function canonicalNormalize(val: any): any {
  if (Array.isArray(val)) {
    const mapped = val.map(canonicalNormalize);
    return mapped.sort((a, b) => JSON.stringify(a).localeCompare(JSON.stringify(b)));
  }
  if (val && typeof val === 'object') {
    const out: Record<string, any> = {};
    for (const k of Object.keys(val).sort()) {
      if (val[k] !== undefined) out[k] = canonicalNormalize(val[k]);
    }
    return out;
  }
  return val;
}

function collectSettledNodeBytes(node: QueryNode, map: Map<number, number>): void {
  if (node.status === 'SETTLED' && Array.isArray(node.results)) {
    map.set(node.node_id, Buffer.byteLength(JSON.stringify(node.results), 'utf8'));
  }
  if (node.children) {
    for (const c of node.children) collectSettledNodeBytes(c, map);
  }
}

async function createAdaptiveHarness(db: TrackedDatabase) {
  const rootContextIds: Record<string, number> = {};
  for (const [idx, name] of Object.keys(SCHEMA_CONFIG).sort().entries()) {
    rootContextIds[name] = idx + 1;
  }
  const gns = new GNSRegistry(SCHEMA_CONFIG, { rootContextIds });
  const resolvers = createSpanQLResolvers(db, 'heavy_res_heavy_prune');
  const schemaGraph: SchemaGraph = await hydrateSchemaGraph({
    schemaPath: SCHEMA_YAML_PATH,
    resolverFuncs: resolvers,
  });
  const decoder = new GatewayQueryDecoder({ gns, schemaGraph });
  const engine = new ExecutionEngine({ typeTolerance: 'strong', retry: 1, backoff: 0 });
  const stitcher = new StitchingEngine(schemaGraph);
  const browser = new SpanQLBrowserClient({
    endpoint: 'http://benchmark.local/spanql',
    schema: SCHEMA_CONFIG,
  });

  const explicitStoreMap: Record<string, string> = {
    publisher: 'sqlite',
    author: 'sqlite',
    book: 'sqlite',
    review: 'sqlite',
    reader: 'sqlite',
  };

  return { gns, resolvers, schemaGraph, decoder, engine, stitcher, browser, explicitStoreMap };
}

function makePlanner(
  harness: Awaited<ReturnType<typeof createAdaptiveHarness>>,
  cfg: AdaptiveBenchConfig,
  sfMap: SelectivityMap,
  weights: CounterfactualWeights
): AdaptiveQueryPlanner {
  return new AdaptiveQueryPlanner({
    schemaGraph: harness.schemaGraph,
    strategy: cfg.strategy,
    sfMap: cfg.withSfmp ? sfMap : undefined,
    greedySfMap: cfg.withSfmp ? sfMap : undefined,
    useSfmpFeatures: cfg.withSfmp,
    counterfactualWeights: cfg.useWeights ? weights : undefined,
    uncertaintyMethod: 'sngp',
    uncertaintyThreshold: cfg.safeGate ? weights.uncertaintyThreshold ?? 0.2384 : 1.5,
    dominanceThreshold: cfg.safeGate ? 0.50 : 0.0,
    fallbackTarget: 'greedy',
    bypassSafetyGate: !cfg.safeGate,
    enableCache: cfg.enableCache ?? false,
    defaultSla: cfg.sla,
    profilerOptions: {
      warmupSamplesPerEntity: 2,
      explicitStoreMap: harness.explicitStoreMap,
    },
    banditOptions: { algorithm: 'none' },
  });
}

async function runAdaptiveOnce(
  harness: Awaited<ReturnType<typeof createAdaptiveHarness>>,
  db: TrackedDatabase,
  planner: AdaptiveQueryPlanner,
  sla: SLAPolicy,
  q: BenchmarkQuery,
  observe: boolean
): Promise<{ sample: SingleRunSample; data: any }> {
  db.resetMetrics();
  const encoded = harness.browser.encodeQueryParams(q.spanql);
  const wireRequestBytes = Buffer.byteLength(`?r=${encoded.r}&q=${encoded.q}&p=${encoded.p}`, 'utf8');

  const t0 = performance.now();
  const rootNode = harness.decoder.decodeRequest(encoded);
  const planResult: AdaptivePlanResult = planner.generatePlan(rootNode, sla);
  const report = await harness.engine.execute(rootNode, planResult.chosen.plan, harness.resolvers, harness.schemaGraph);
  const perNodeBytes = new Map<number, number>();
  collectSettledNodeBytes(rootNode, perNodeBytes);
  const tStitch0 = performance.now();
  const data = harness.stitcher.stitch(rootNode);
  const stitchMs = performance.now() - tStitch0;
  const totalMs = performance.now() - t0;

  const dbMetrics = db.getMetrics();
  if (observe) {
    planner.observeExecution(rootNode, report, planResult, {
      stitchMs,
      perNodeDbBytes: perNodeBytes,
      totalDbBytes: dbMetrics.dbBytesRead,
      totalWallMs: totalMs,
    });
  }

  const prunedNodes = report.snapshot.node_metrics.filter((m) => m.status === 'PRUNED').length;
  const totalNodes = report.snapshot.node_metrics.length;

  return {
    data,
    sample: {
      totalMs,
      planningMs: planResult.breakdownMs.total,
      stitchMs,
      executionMs: report.snapshot.total_execution_time_ms,
      sqlQueries: dbMetrics.sqlQueries,
      dbBytesRead: dbMetrics.dbBytesRead,
      rowsReturned: dbMetrics.rowsReturned,
      wireRequestBytes,
      prunedNodes,
      totalNodes,
      abstained: Boolean(planResult.abstainedToGreedy || planResult.abstainedToAnalytical),
      cacheHit: planResult.cacheHit,
    },
  };
}

function aggregate(
  configId: string,
  label: string,
  size: DatasetSize,
  dbRttMs: number,
  queryId: string,
  samples: SingleRunSample[]
): AggRow {
  const times = samples.map((s) => s.totalMs).sort((a, b) => a - b);
  const avg = (fn: (s: SingleRunSample) => number) =>
    samples.reduce((acc, s) => acc + fn(s), 0) / samples.length;
  const first = samples[0];
  return {
    configId,
    label,
    datasetSize: size,
    dbRttMs,
    queryId,
    iterations: samples.length,
    meanTotalMs: Number(avg((s) => s.totalMs).toFixed(3)),
    p95TotalMs: Number(percentile(times, 95).toFixed(3)),
    meanPlanningMs: Number(avg((s) => s.planningMs).toFixed(3)),
    meanStitchMs: Number(avg((s) => s.stitchMs).toFixed(3)),
    sqlQueries: first.sqlQueries,
    dbBytesRead: first.dbBytesRead,
    rowsReturned: first.rowsReturned,
    wireRequestBytes: first.wireRequestBytes,
    prunedNodes: first.prunedNodes,
    totalNodes: first.totalNodes,
    abstainRatePct: Number(((samples.filter((s) => s.abstained).length / samples.length) * 100).toFixed(1)),
    cacheHitRatePct: Number(((samples.filter((s) => s.cacheHit).length / samples.length) * 100).toFixed(1)),
  };
}

function printTable1Comparison(rows: AggRow[], size: DatasetSize) {
  const order = [...new Set(rows.filter((r) => r.datasetSize === size).map((r) => r.configId))];
  const r0 = rows.filter((r) => r.datasetSize === size && r.dbRttMs === 0);
  const r2 = rows.filter((r) => r.datasetSize === size && r.dbRttMs === 2);

  console.log(`\n=== Table-1 Style Comparison (dataset=${size}, Q1-Q10 totals) ===`);
  console.log(
    [
      'System / Planner'.padEnd(44),
      '0ms Mean'.padStart(9),
      '0ms P95'.padStart(9),
      '2ms Mean'.padStart(9),
      'SQL Qs'.padStart(7),
      'DB(MB)'.padStart(7),
      'Rows'.padStart(8),
      'Wire'.padStart(5),
      'Pruned'.padStart(7),
      'Plan(ms)'.padStart(9),
    ].join(' | ')
  );
  console.log('-'.repeat(138));

  for (const cid of order) {
    const q0 = r0.filter((r) => r.configId === cid);
    const q2 = r2.filter((r) => r.configId === cid);
    const ref = q0.length > 0 ? q0 : q2;
    if (ref.length === 0) continue;

    const label = ref[0].label;
    const mean0 = q0.length ? q0.reduce((s, x) => s + x.meanTotalMs, 0).toFixed(2) : '---';
    const p95_0 = q0.length ? q0.reduce((s, x) => s + x.p95TotalMs, 0).toFixed(2) : '---';
    const mean2 = q2.length ? q2.reduce((s, x) => s + x.meanTotalMs, 0).toFixed(2) : '---';
    const sqlQ = ref.reduce((s, x) => s + x.sqlQueries, 0);
    const dbMb = (ref.reduce((s, x) => s + x.dbBytesRead, 0) / (1024 * 1024)).toFixed(2);
    const rowsRet = ref.reduce((s, x) => s + x.rowsReturned, 0);
    const wire = (ref.reduce((s, x) => s + x.wireRequestBytes, 0) / ref.length).toFixed(0);
    const pruned = cid.startsWith('graphql')
      ? '---'
      : `${ref.reduce((s, x) => s + x.prunedNodes, 0)}/${ref.reduce((s, x) => s + x.totalNodes, 0)}`;
    const planMs = cid.startsWith('graphql')
      ? '---'
      : cid.startsWith('spanql')
        ? `${ref.reduce((s, x) => s + x.meanPlanningMs, 0).toFixed(1)}*`
        : `${ref.reduce((s, x) => s + x.meanPlanningMs, 0).toFixed(2)}`;

    console.log(
      [
        label.padEnd(44),
        mean0.padStart(9),
        p95_0.padStart(9),
        mean2.padStart(9),
        String(sqlQ).padStart(7),
        dbMb.padStart(7),
        rowsRet.toLocaleString('en-US').padStart(8),
        wire.padStart(5),
        pruned.padStart(7),
        planMs.padStart(9),
      ].join(' | ')
    );
  }
}

async function main() {
  const args = process.argv.slice(2);
  let size: DatasetSize = 'large';
  let iters = 5;
  let warmPasses = 2;
  for (const a of args) {
    if (a.startsWith('--size=')) size = a.split('=')[1] as DatasetSize;
    else if (a.startsWith('--iters=')) iters = Number(a.split('=')[1]);
  }

  const weights = JSON.parse(readFileSync(WEIGHTS_PATH, 'utf-8')) as CounterfactualWeights;
  const rawDb = createSeededDatabase(size);
  const sfMap = buildSelectivityMap(rawDb);
  const workload = createWorkload(rawDb);

  const adaptiveConfigs: AdaptiveBenchConfig[] = [
    {
      id: 'anal_lin_sf_cold',
      label: 'Analytical-Linear (+SFMP, Cold)',
      strategy: 'analytical_linear',
      withSfmp: true,
      withWarmup: false,
      useWeights: false,
      safeGate: false,
      sla: { mode: 'balanced', ioWeightLambda: 0.00005 },
    },
    {
      id: 'anal_lin_sf_warm',
      label: 'Analytical-Linear (+SFMP, Warm)',
      strategy: 'analytical_linear',
      withSfmp: true,
      withWarmup: true,
      useWeights: false,
      safeGate: false,
      sla: { mode: 'balanced', ioWeightLambda: 0.00005 },
    },
    {
      id: 'anal_lin_nosf_cold',
      label: 'Analytical-Linear (No-SFMP, Cold)',
      strategy: 'analytical_linear',
      withSfmp: false,
      withWarmup: false,
      useWeights: false,
      safeGate: false,
      sla: { mode: 'balanced', ioWeightLambda: 0.00005 },
    },
    {
      id: 'anal_lin_nosf_warm',
      label: 'Analytical-Linear (No-SFMP, Warm)',
      strategy: 'analytical_linear',
      withSfmp: false,
      withWarmup: true,
      useWeights: false,
      safeGate: false,
      sla: { mode: 'balanced', ioWeightLambda: 0.00005 },
    },
    {
      id: 'cf_raw_sf_cold',
      label: 'CounterfactualNet Raw (+SFMP, Cold)',
      strategy: 'learned_zeroshot',
      withSfmp: true,
      withWarmup: false,
      useWeights: true,
      safeGate: false,
      sla: { mode: 'balanced', ioWeightLambda: 0.00005 },
    },
    {
      id: 'cf_raw_sf_warm',
      label: 'CounterfactualNet Raw (+SFMP, Warm)',
      strategy: 'learned_zeroshot',
      withSfmp: true,
      withWarmup: true,
      useWeights: true,
      safeGate: false,
      sla: { mode: 'balanced', ioWeightLambda: 0.00005 },
    },
    {
      id: 'cf_raw_nosf_cold',
      label: 'CounterfactualNet Raw (No-SFMP, Cold)',
      strategy: 'learned_zeroshot',
      withSfmp: false,
      withWarmup: false,
      useWeights: true,
      safeGate: false,
      sla: { mode: 'balanced', ioWeightLambda: 0.00005 },
    },
    {
      id: 'cf_raw_nosf_warm',
      label: 'CounterfactualNet Raw (No-SFMP, Warm)',
      strategy: 'learned_zeroshot',
      withSfmp: false,
      withWarmup: true,
      useWeights: true,
      safeGate: false,
      sla: { mode: 'balanced', ioWeightLambda: 0.00005 },
    },
    {
      id: 'cf_raw_sf_warm_io',
      label: 'CounterfactualNet Raw (+SFMP, Warm, 1e-3)',
      strategy: 'learned_zeroshot',
      withSfmp: true,
      withWarmup: true,
      useWeights: true,
      safeGate: false,
      sla: { mode: 'io_capped', ioWeightLambda: 0.001 },
    },
    {
      id: 'cf_safe_sf_cold',
      label: 'CounterfactualNet SafeGate (+SFMP, Cold)',
      strategy: 'learned_zeroshot',
      withSfmp: true,
      withWarmup: false,
      useWeights: true,
      safeGate: true,
      sla: { mode: 'balanced', ioWeightLambda: 0.00005 },
    },
    {
      id: 'cf_safe_sf_warm',
      label: 'CounterfactualNet SafeGate (+SFMP, Warm)',
      strategy: 'learned_zeroshot',
      withSfmp: true,
      withWarmup: true,
      useWeights: true,
      safeGate: true,
      sla: { mode: 'balanced', ioWeightLambda: 0.00005 },
    },
    {
      id: 'cf_raw_sf_warm_cache',
      label: 'CounterfactualNet Raw (+SFMP, Warm+Cache)',
      strategy: 'learned_zeroshot',
      withSfmp: true,
      withWarmup: true,
      useWeights: true,
      safeGate: false,
      enableCache: true,
      sla: { mode: 'balanced', ioWeightLambda: 0.00005 },
    },
  ];

  // Parity verification on all exactParityExpected queries before timing
  {
    const dbCheck = new TrackedDatabase(rawDb, 0);
    const gqlCheck = new GraphQLBenchmarkRunner(dbCheck);
    const harnessCheck = await createAdaptiveHarness(dbCheck);
    const checkConfigs = [adaptiveConfigs[1], adaptiveConfigs[5], adaptiveConfigs[7], adaptiveConfigs[8]];
    for (const q of workload) {
      if (!q.exactParityExpected) continue;
      const gRes = await gqlCheck.execute(q.graphql, 'graphql_dataloader');
      const expectedRaw = Array.isArray(gRes.data) ? gRes.data : Object.values(gRes.data ?? {})[0];
      const expectedNorm = canonicalNormalize(expectedRaw);
      for (const cfg of checkConfigs) {
        const pl = makePlanner(harnessCheck, cfg, sfMap, weights);
        const out = await runAdaptiveOnce(harnessCheck, dbCheck, pl, cfg.sla, q, true);
        const gotRaw = Array.isArray(out.data) ? out.data : Object.values(out.data ?? {})[0];
        const gotNorm = canonicalNormalize(gotRaw);
        if (JSON.stringify(expectedNorm) !== JSON.stringify(gotNorm)) {
          throw new Error(`Parity mismatch for ${cfg.id} on ${q.id}! expected=${Array.isArray(expectedRaw) ? expectedRaw.length : typeof expectedRaw}, got=${Array.isArray(gotRaw) ? gotRaw.length : typeof gotRaw}`);
        }
      }
    }
    console.log('Verified exact result parity vs GraphQL+DataLoader on all exactParityExpected queries.');
  }

  const allRows: AggRow[] = [];

  for (const rttMs of [0, 2]) {
    const db = new TrackedDatabase(rawDb, rttMs);
    const gql = new GraphQLBenchmarkRunner(db);
    const adaptiveHarness = await createAdaptiveHarness(db);

    // Light V8 JIT warmup (excluded from metrics and cold telemetry)
    for (const q of workload.slice(0, 3)) {
      await gql.execute(q.graphql, 'graphql_dataloader');
    }

    // 1. GraphQL baselines
    const gqlModes: GraphQLMode[] =
      rttMs > 0 && size === 'large' ? ['graphql_dataloader'] : ['graphql_vanilla', 'graphql_dataloader'];
    for (const mode of gqlModes) {
      const label = mode === 'graphql_vanilla' ? 'GraphQL (Vanilla)' : 'GraphQL + DataLoader';
      for (const q of workload) {
        if (mode === 'graphql_dataloader') {
          await gql.execute(q.graphql, mode);
        }
        const samples: SingleRunSample[] = [];
        for (let i = 0; i < iters; i++) {
          db.resetMetrics();
          const wireRequestBytes = Buffer.byteLength(JSON.stringify({ query: q.graphql }), 'utf8');
          const t0 = performance.now();
          await gql.execute(q.graphql, mode);
          const totalMs = performance.now() - t0;
          const m = db.getMetrics();
          samples.push({
            totalMs,
            planningMs: 0,
            stitchMs: 0,
            executionMs: totalMs,
            sqlQueries: m.sqlQueries,
            dbBytesRead: m.dbBytesRead,
            rowsReturned: m.rowsReturned,
            wireRequestBytes,
            prunedNodes: 0,
            totalNodes: 0,
            abstained: false,
            cacheHit: false,
          });
        }
        allRows.push(aggregate(mode, label, size, rttMs, q.id, samples));
      }
    }

    // 2. Existing SpanQL Greedy baselines (HeavyRes+HeavyPrune, +SFMP and No-SFMP)
    for (const withStats of [true, false]) {
      const runner = await createSpanQLRunner({
        db,
        profile: 'heavy_res_heavy_prune',
        sfMap: withStats ? sfMap : null,
      });
      const cid = withStats ? 'spanql_greedy_sf' : 'spanql_greedy_nosf';
      const label = withStats ? 'SpanQL Greedy (+SFMP)' : 'SpanQL Greedy (No-SFMP)';

      for (const q of workload) {
        const enc = runner.encode(q.spanql);
        await runner.executeEncoded(enc); // 1 JIT warmup (greedy is static/deterministic)
        const samples: SingleRunSample[] = [];
        for (let i = 0; i < iters; i++) {
          db.resetMetrics();
          const t0 = performance.now();
          const encoded = runner.encode(q.spanql);
          const report = await runner.executeEncoded(encoded);
          const totalMs = performance.now() - t0;
          const m = db.getMetrics();
          samples.push({
            totalMs,
            planningMs: Math.max(0, totalMs - report.snapshot.total_execution_time_ms),
            stitchMs: 0,
            executionMs: report.snapshot.total_execution_time_ms,
            sqlQueries: m.sqlQueries,
            dbBytesRead: m.dbBytesRead,
            rowsReturned: m.rowsReturned,
            wireRequestBytes: encoded.wireBytes,
            prunedNodes: report.snapshot.node_metrics.filter((x) => x.status === 'PRUNED').length,
            totalNodes: report.snapshot.node_metrics.length,
            abstained: false,
            cacheHit: false,
          });
        }
        allRows.push(aggregate(cid, label, size, rttMs, q.id, samples));
      }
      runner.close();
    }

    // 3. Analytical-Linear and CounterfactualNet x {SFMP, No-SFMP} x {Cold, Warm}
    for (const cfg of adaptiveConfigs) {
      const planner = makePlanner(adaptiveHarness, cfg, sfMap, weights);

      if (cfg.withWarmup) {
        for (let w = 0; w < warmPasses; w++) {
          for (const q of workload) {
            await runAdaptiveOnce(adaptiveHarness, db, planner, cfg.sla, q, true);
          }
        }
      }

      for (const q of workload) {
        const samples: SingleRunSample[] = [];
        for (let i = 0; i < iters; i++) {
          // For Cold configs, observe=false guarantees zero historical telemetry across all queries/iters
          const activePlanner = cfg.withWarmup
            ? planner
            : makePlanner(adaptiveHarness, cfg, sfMap, weights);
          const { sample } = await runAdaptiveOnce(
            adaptiveHarness,
            db,
            activePlanner,
            cfg.sla,
            q,
            cfg.withWarmup
          );
          samples.push(sample);
        }
        allRows.push(aggregate(cfg.id, cfg.label, size, rttMs, q.id, samples));
      }
    }
  }

  rawDb.close();

  printTable1Comparison(allRows, size);

  mkdirSync(RESULTS_DIR, { recursive: true });
  const prefix = process.env.BENCH_OUT_PREFIX || '';
  const jsonPath = join(RESULTS_DIR, `${prefix}planner-comparison.json`);
  writeFileSync(jsonPath, JSON.stringify({ datasetSize: size, scales: DATASET_SCALES[size], rows: allRows }, null, 2), 'utf-8');

  const csvHeader = [
    'datasetSize',
    'dbRttMs',
    'configId',
    'label',
    'queryId',
    'meanTotalMs',
    'p95TotalMs',
    'meanPlanningMs',
    'sqlQueries',
    'dbBytesRead',
    'rowsReturned',
    'wireRequestBytes',
    'prunedNodes',
    'totalNodes',
    'abstainRatePct',
    'cacheHitRatePct',
  ].join(',');
  const csvLines = [
    csvHeader,
    ...allRows.map((r) =>
      [
        r.datasetSize,
        r.dbRttMs,
        r.configId,
        `"${r.label}"`,
        r.queryId,
        r.meanTotalMs,
        r.p95TotalMs,
        r.meanPlanningMs,
        r.sqlQueries,
        r.dbBytesRead,
        r.rowsReturned,
        r.wireRequestBytes,
        r.prunedNodes,
        r.totalNodes,
        r.abstainRatePct,
        r.cacheHitRatePct,
      ].join(',')
    ),
  ];
  const csvPath = join(RESULTS_DIR, `${prefix}planner-comparison.csv`);
  writeFileSync(csvPath, csvLines.join('\n'), 'utf-8');
  console.log(`\nSaved planner comparison JSON: ${jsonPath}`);
  console.log(`Saved planner comparison CSV : ${csvPath}`);
}

main().catch((err) => {
  console.error(err);
  process.exit(1);
});
