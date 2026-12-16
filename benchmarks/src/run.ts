import { mkdirSync, writeFileSync } from 'node:fs';
import { dirname, join } from 'node:path';
import { fileURLToPath } from 'node:url';
import {
  buildSelectivityMap,
  createSeededDatabase,
  DATASET_SCALES,
  TrackedDatabase,
  type DatasetSize,
} from './db.js';
import { GraphQLBenchmarkRunner, type GraphQLMode } from './graphql-runner.js';
import { createSpanQLRunner, type SpanQLRunnerInstance } from './spanql-harness.js';
import { SPANQL_PROFILES, type SpanQLProfileName } from './spanql-profiles.js';
import { createWorkload, type BenchmarkQuery } from './workload.js';

const __dirname = dirname(fileURLToPath(import.meta.url));
const RESULTS_DIR = join(__dirname, '..', 'results');

interface SingleRunSample {
  totalMs: number;
  planningAndStitchMs: number;
  executionMs: number;
  sqlQueries: number;
  joinQueries: number;
  sqlBytesSent: number;
  dbBytesRead: number;
  rowsReturned: number;
  wireRequestBytes: number;
  responseBytes: number;
  prunedNodes: number;
  totalNodes: number;
}

interface AggregatedQueryResult {
  datasetSize: DatasetSize;
  dbRttMs: number;
  system: string;
  profile: string;
  withStats: boolean;
  queryId: string;
  category: string;
  depth: number;
  iterations: number;
  meanTotalMs: number;
  p50TotalMs: number;
  p95TotalMs: number;
  p99TotalMs: number;
  meanPlanningMs: number;
  meanExecutionMs: number;
  sqlQueries: number;
  joinQueries: number;
  sqlBytesSent: number;
  dbBytesRead: number;
  rowsReturned: number;
  wireRequestBytes: number;
  responseBytes: number;
  prunedNodes: number;
  totalNodes: number;
}

function percentile(sorted: number[], p: number): number {
  if (sorted.length === 0) return 0;
  const idx = Math.min(sorted.length - 1, Math.max(0, Math.ceil((p / 100) * sorted.length) - 1));
  return sorted[idx];
}

function countQueryTreeNodes(node: { children?: any[] | null }): number {
  let count = 1;
  if (node.children) {
    for (const c of node.children) count += countQueryTreeNodes(c);
  }
  return count;
}

async function measureSpanQL(
  runner: SpanQLRunnerInstance,
  db: TrackedDatabase,
  q: BenchmarkQuery
): Promise<SingleRunSample> {
  db.resetMetrics();

  const t0 = performance.now();
  const encoded = runner.encode(q.spanql);
  const report = await runner.executeEncoded(encoded);
  const t1 = performance.now();

  const dbMetrics = db.getMetrics();
  const totalMs = t1 - t0;
  const executionMs = report.snapshot.total_execution_time_ms;
  const planningAndStitchMs = Math.max(0, totalMs - executionMs);
  const prunedNodes = report.snapshot.node_metrics.filter((m) => m.status === 'PRUNED').length;
  const totalNodes = report.snapshot.node_metrics.length;
  const responseBytes = Buffer.byteLength(JSON.stringify(report.data), 'utf8');

  return {
    totalMs,
    planningAndStitchMs,
    executionMs,
    sqlQueries: dbMetrics.sqlQueries,
    joinQueries: dbMetrics.joinQueries,
    sqlBytesSent: dbMetrics.sqlBytesSent,
    dbBytesRead: dbMetrics.dbBytesRead,
    rowsReturned: dbMetrics.rowsReturned,
    wireRequestBytes: encoded.wireBytes,
    responseBytes,
    prunedNodes,
    totalNodes,
  };
}

async function measureGraphQL(
  runner: GraphQLBenchmarkRunner,
  db: TrackedDatabase,
  q: BenchmarkQuery,
  mode: GraphQLMode
): Promise<SingleRunSample> {
  db.resetMetrics();
  const wireRequestBytes = Buffer.byteLength(JSON.stringify({ query: q.graphql }), 'utf8');

  const t0 = performance.now();
  const res = await runner.execute(q.graphql, mode);
  const t1 = performance.now();

  if (res.errors?.length) {
    throw new Error(`GraphQL error in ${mode} on ${q.id}: ${JSON.stringify(res.errors)}`);
  }

  const dbMetrics = db.getMetrics();
  const totalMs = t1 - t0;
  const responseBytes = Buffer.byteLength(JSON.stringify(res.data), 'utf8');

  return {
    totalMs,
    planningAndStitchMs: 0,
    executionMs: totalMs,
    sqlQueries: dbMetrics.sqlQueries,
    joinQueries: dbMetrics.joinQueries,
    sqlBytesSent: dbMetrics.sqlBytesSent,
    dbBytesRead: dbMetrics.dbBytesRead,
    rowsReturned: dbMetrics.rowsReturned,
    wireRequestBytes,
    responseBytes,
    prunedNodes: 0,
    totalNodes: countQueryTreeNodes({ children: null }), // N/A for GraphQL
  };
}

function aggregateSamples(
  meta: Omit<
    AggregatedQueryResult,
    | 'iterations'
    | 'meanTotalMs'
    | 'p50TotalMs'
    | 'p95TotalMs'
    | 'p99TotalMs'
    | 'meanPlanningMs'
    | 'meanExecutionMs'
    | 'sqlQueries'
    | 'joinQueries'
    | 'sqlBytesSent'
    | 'dbBytesRead'
    | 'rowsReturned'
    | 'wireRequestBytes'
    | 'responseBytes'
    | 'prunedNodes'
    | 'totalNodes'
  >,
  samples: SingleRunSample[]
): AggregatedQueryResult {
  const times = samples.map((s) => s.totalMs).sort((a, b) => a - b);
  const avg = (fn: (s: SingleRunSample) => number) =>
    samples.reduce((sum, s) => sum + fn(s), 0) / samples.length;

  const first = samples[0];
  return {
    ...meta,
    iterations: samples.length,
    meanTotalMs: Number(avg((s) => s.totalMs).toFixed(3)),
    p50TotalMs: Number(percentile(times, 50).toFixed(3)),
    p95TotalMs: Number(percentile(times, 95).toFixed(3)),
    p99TotalMs: Number(percentile(times, 99).toFixed(3)),
    meanPlanningMs: Number(avg((s) => s.planningAndStitchMs).toFixed(3)),
    meanExecutionMs: Number(avg((s) => s.executionMs).toFixed(3)),
    sqlQueries: first.sqlQueries,
    joinQueries: first.joinQueries,
    sqlBytesSent: first.sqlBytesSent,
    dbBytesRead: first.dbBytesRead,
    rowsReturned: first.rowsReturned,
    wireRequestBytes: first.wireRequestBytes,
    responseBytes: first.responseBytes,
    prunedNodes: first.prunedNodes,
    totalNodes: first.totalNodes,
  };
}

function parseArgs() {
  const args = process.argv.slice(2);
  const quick = args.includes('--quick');

  let sizes: DatasetSize[] = quick ? ['small', 'medium'] : ['small', 'medium', 'large'];
  let rtts: number[] = quick ? [0] : [0, 2];
  let iterations = quick ? 3 : 5;
  let warmup = quick ? 1 : 2;

  for (const arg of args) {
    if (arg.startsWith('--sizes=')) {
      sizes = arg.split('=')[1].split(',') as DatasetSize[];
    } else if (arg.startsWith('--rtts=')) {
      rtts = arg.split('=')[1].split(',').map(Number);
    } else if (arg.startsWith('--iters=')) {
      iterations = Number(arg.split('=')[1]);
    }
  }

  return { quick, sizes, rtts, iterations, warmup };
}

function printSummaryTable(results: AggregatedQueryResult[], size: DatasetSize, rttMs: number) {
  const subset = results.filter((r) => r.datasetSize === size && r.dbRttMs === rttMs);
  if (subset.length === 0) return;

  const systems = [...new Set(subset.map((r) => r.system))];
  console.log(`\n--- Summary (size=${size}, dbRtt=${rttMs}ms) ---`);
  console.log(
    [
      'System'.padEnd(40),
      'Mean(ms)'.padStart(10),
      'P95(ms)'.padStart(10),
      'SQL Qs'.padStart(9),
      'DB Read(KB)'.padStart(12),
      'Rows'.padStart(10),
      'Wire(B)'.padStart(9),
      'Pruned'.padStart(8),
    ].join(' | ')
  );
  console.log('-'.repeat(122));

  for (const sys of systems) {
    const rows = subset.filter((r) => r.system === sys);
    const totalMeanMs = rows.reduce((s, r) => s + r.meanTotalMs, 0);
    const totalP95Ms = rows.reduce((s, r) => s + r.p95TotalMs, 0);
    const totalSql = rows.reduce((s, r) => s + r.sqlQueries, 0);
    const totalDbKb = rows.reduce((s, r) => s + r.dbBytesRead, 0) / 1024;
    const totalRows = rows.reduce((s, r) => s + r.rowsReturned, 0);
    const avgWire = rows.reduce((s, r) => s + r.wireRequestBytes, 0) / rows.length;
    const totalPruned = rows.reduce((s, r) => s + r.prunedNodes, 0);
    const totalNodes = rows.reduce((s, r) => s + r.totalNodes, 0);
    const pruneStr = sys.startsWith('spanql') ? `${totalPruned}/${totalNodes}` : '-';

    console.log(
      [
        sys.padEnd(40),
        totalMeanMs.toFixed(2).padStart(10),
        totalP95Ms.toFixed(2).padStart(10),
        String(totalSql).padStart(9),
        totalDbKb.toFixed(1).padStart(12),
        String(totalRows).padStart(10),
        avgWire.toFixed(0).padStart(9),
        pruneStr.padStart(8),
      ].join(' | ')
    );
  }
}

async function main() {
  const { sizes, rtts, iterations, warmup } = parseArgs();
  const allResults: AggregatedQueryResult[] = [];

  for (const size of sizes) {
    console.log(
      `\n========================================================================\n` +
        `Dataset: ${size} (${JSON.stringify(DATASET_SCALES[size])})\n` +
        `========================================================================`
    );

    const rawDb = createSeededDatabase(size);
    const sfMap = buildSelectivityMap(rawDb);
    const workload = createWorkload(rawDb);

    for (const rttMs of rtts) {
      // Skip simulated RTT on large for graphql_vanilla if N+1 > 5000 queries would stall Windows timers
      const db = new TrackedDatabase(rawDb, rttMs);
      const gqlRunner = new GraphQLBenchmarkRunner(db);

      // 1. GraphQL Baselines
      const gqlModes: GraphQLMode[] =
        rttMs > 0 && size === 'large' ? ['graphql_dataloader'] : ['graphql_vanilla', 'graphql_dataloader'];

      for (const mode of gqlModes) {
        for (const q of workload) {
          for (let w = 0; w < warmup; w++) {
            await measureGraphQL(gqlRunner, db, q, mode);
          }
          const samples: SingleRunSample[] = [];
          for (let i = 0; i < iterations; i++) {
            samples.push(await measureGraphQL(gqlRunner, db, q, mode));
          }
          allResults.push(
            aggregateSamples(
              {
                datasetSize: size,
                dbRttMs: rttMs,
                system: mode,
                profile: mode,
                withStats: false,
                queryId: q.id,
                category: q.category,
                depth: q.depth,
              },
              samples
            )
          );
        }
      }

      // 2. SpanQL Profiles x (withStats, noStats)
      for (const profile of SPANQL_PROFILES) {
        for (const withStats of [true, false]) {
          const runner = await createSpanQLRunner({
            db,
            profile,
            sfMap: withStats ? sfMap : null,
          });
          const sysName = `spanql:${profile}:${withStats ? 'stats' : 'nostats'}`;

          for (const q of workload) {
            for (let w = 0; w < warmup; w++) {
              await measureSpanQL(runner, db, q);
            }
            const samples: SingleRunSample[] = [];
            for (let i = 0; i < iterations; i++) {
              samples.push(await measureSpanQL(runner, db, q));
            }
            allResults.push(
              aggregateSamples(
                {
                  datasetSize: size,
                  dbRttMs: rttMs,
                  system: sysName,
                  profile,
                  withStats,
                  queryId: q.id,
                  category: q.category,
                  depth: q.depth,
                },
                samples
              )
            );
          }

          runner.close();
        }
      }

      printSummaryTable(allResults, size, rttMs);
    }

    rawDb.close();
  }

  mkdirSync(RESULTS_DIR, { recursive: true });
  const jsonPath = join(RESULTS_DIR, 'benchmark-results.json');
  writeFileSync(jsonPath, JSON.stringify(allResults, null, 2), 'utf-8');

  const csvHeader = [
    'datasetSize',
    'dbRttMs',
    'system',
    'profile',
    'withStats',
    'queryId',
    'category',
    'depth',
    'iterations',
    'meanTotalMs',
    'p50TotalMs',
    'p95TotalMs',
    'p99TotalMs',
    'meanPlanningMs',
    'meanExecutionMs',
    'sqlQueries',
    'joinQueries',
    'sqlBytesSent',
    'dbBytesRead',
    'rowsReturned',
    'wireRequestBytes',
    'responseBytes',
    'prunedNodes',
    'totalNodes',
  ].join(',');

  const csvLines = [
    csvHeader,
    ...allResults.map((r) =>
      [
        r.datasetSize,
        r.dbRttMs,
        r.system,
        r.profile,
        r.withStats,
        r.queryId,
        r.category,
        r.depth,
        r.iterations,
        r.meanTotalMs,
        r.p50TotalMs,
        r.p95TotalMs,
        r.p99TotalMs,
        r.meanPlanningMs,
        r.meanExecutionMs,
        r.sqlQueries,
        r.joinQueries,
        r.sqlBytesSent,
        r.dbBytesRead,
        r.rowsReturned,
        r.wireRequestBytes,
        r.responseBytes,
        r.prunedNodes,
        r.totalNodes,
      ].join(',')
    ),
  ];

  const csvPath = join(RESULTS_DIR, 'summary.csv');
  writeFileSync(csvPath, csvLines.join('\n'), 'utf-8');
  console.log(`\nSaved JSON results to: ${jsonPath}`);
  console.log(`Saved CSV summary  to: ${csvPath}`);
}

main().catch((err) => {
  console.error(err);
  process.exit(1);
});
