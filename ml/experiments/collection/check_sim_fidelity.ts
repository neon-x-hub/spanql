import { mkdirSync, writeFileSync } from 'node:fs';
import { join } from 'node:path';
import {
  AdaptiveQueryPlanner,
  buildExecutionPlanFromModes,
  evaluateEdgeModes,
  extractGraphFeatures,
  type EdgeActionMode,
} from '@spanql/core';
import { getMlDirs } from '../../testbed/src/paths.js';
import { buildCalibrationSpecs } from '../../testbed/src/schema-specs.js';
import {
  buildSchemaWorkload,
  HeterogeneousTestbedEnv,
} from '../../testbed/src/testbed-env.js';

type TestQuerySpec = ReturnType<typeof buildSchemaWorkload>[number];

interface FidelitySample {
  schemaId: string;
  queryId: string;
  hypothesis: 'H1' | 'H2' | 'H4';
  poolCap: number;
  modes: EdgeActionMode[];
  realExecMs: number;
  realDbBytes: number;
  simExecMs: number;
  simDbBytes: number;
  queueWaitMs: number;
  cacheHits: number;
  cacheMisses: number;
}

function summarizeGroup(rows: FidelitySample[]) {
  if (rows.length === 0) {
    return { n: 0, maeMs: 0, biasMsPct: 0, maeKb: 0, biasBytesPct: 0 };
  }
  let sumAbsMs = 0;
  let sumRelBiasMs = 0;
  let sumAbsBytes = 0;
  let sumRelBiasBytes = 0;
  for (const r of rows) {
    sumAbsMs += Math.abs(r.simExecMs - r.realExecMs);
    sumRelBiasMs += (r.simExecMs - r.realExecMs) / Math.max(0.5, r.realExecMs);
    sumAbsBytes += Math.abs(r.simDbBytes - r.realDbBytes);
    sumRelBiasBytes += (r.simDbBytes - r.realDbBytes) / Math.max(256, r.realDbBytes);
  }
  return {
    n: rows.length,
    maeMs: Number((sumAbsMs / rows.length).toFixed(3)),
    biasMsPct: Number(((100 * sumRelBiasMs) / rows.length).toFixed(2)),
    maeKb: Number((sumAbsBytes / rows.length / 1024).toFixed(3)),
    biasBytesPct: Number(((100 * sumRelBiasBytes) / rows.length).toFixed(2)),
  };
}

/**
 * Simulator physics predictor mirroring ml/src/sim_generator.py's store queue,
 * 1:N join overfetch, and cache-hit physics directly from store parameters.
 */
function simulateRunPhysics(
  env: HeterogeneousTestbedEnv,
  planner: AdaptiveQueryPlanner,
  query: TestQuerySpec,
  modes: EdgeActionMode[],
  params: { lockScale: number; contentionExp: number; httpOverheadMs: number; cacheHitWeight: number }
): { simExecMs: number; simDbBytes: number } {
  const encoded = env.browser.encodeQueryParams(query.dsl);
  const root = env.decoder.decodeRequest(encoded);
  const features = extractGraphFeatures(root, env.schemaGraph, planner.profiler);
  const baseTable = (planner as any).analyticalLinear.predictCostTable(features, planner.profiler);

  const spec = env.spec;
  const V = features.nodes.length;
  const E = features.edges.length;
  const poolCap = Math.max(1, spec.poolCap ?? 3);
  const poolBaseMs = spec.poolBaseMs ?? 4;
  const contentionMs = spec.poolContentionMs ?? 3.2;
  const httpBaseMs = spec.httpBaseMs ?? 26;
  const httpWorkers = Math.max(1, spec.httpWorkers ?? 2);

  // Estimate query-conditioned unpruned rows per node from selectivity * total_rows
  const nodeBytesPerRow = features.nodes.map((_, i) =>
    Math.max(64, baseTable.nodeStandalone[i].dbBytes / Math.max(1, baseTable.nodeStandalone[i].rows))
  );

  // Wave simulation matching ExecutionEngine concurrency on pool_db & http_api
  const adjChild: number[][] = Array.from({ length: V }, () => []);
  const edgeMap = new Map<string, number>();
  for (let e = 0; e < E; e++) {
    const ed = features.edges[e];
    const pIdx = features.nodeIndexById.get(ed.parent.node_id)!;
    const cIdx = features.nodeIndexById.get(ed.child.node_id)!;
    adjChild[pIdx].push(cIdx);
    edgeMap.set(`${pIdx}->${cIdx}`, e);
  }

  // Approximate per-node standalone latencies & bytes using store specs
  const nodeMs = new Float64Array(V);
  const nodeBytes = new Float64Array(V);
  let poolActiveInParallelWave = 0;
  let httpActiveInParallelWave = 0;

  for (let i = 0; i < V; i++) {
    const entName = features.nodes[i].type;
    const entSpec = spec.entities.find((e) => e.name === entName)!;
    const snap = planner.profiler.getEntitySnapshot(entName);
    const estRows = Math.max(1, snap.ewmaRows);
    const bpr = nodeBytesPerRow[i];

    if (entSpec.store === 'pool_db') {
      nodeMs[i] = poolBaseMs;
      nodeBytes[i] = estRows * bpr;
    } else if (entSpec.store === 'cache') {
      const hasColdCat = query.dsl.includes(
        `cat: "${entSpec.categories[entSpec.categories.length - 1]}"`
      );
      const effHitProb = hasColdCat ? 0.15 : (entSpec.baseCacheHitProb ?? 0.78);
      nodeMs[i] = effHitProb * 0.4 + (1 - effHitProb) * poolBaseMs;
      nodeBytes[i] = estRows * bpr * (effHitProb * params.cacheHitWeight + (1 - effHitProb));
    } else {
      nodeMs[i] = httpBaseMs + params.httpOverheadMs + 0.06 * Math.min(20, estRows);
      nodeBytes[i] = estRows * bpr;
    }
  }

  // Count concurrent pool_db / http_api nodes across SPECULATE_PARALLEL edges
  const parallelStoreNodes: number[] = [];
  let totalExecMs = nodeMs[0];
  let totalBytes = nodeBytes[0];

  for (let e = 0; e < E; e++) {
    const ed = features.edges[e];
    const pIdx = features.nodeIndexById.get(ed.parent.node_id)!;
    const cIdx = features.nodeIndexById.get(ed.child.node_id)!;
    const entSpec = spec.entities.find((x) => x.name === features.nodes[cIdx].type)!;
    const mode = modes[e];

    if (mode === 'SPECULATE_PARALLEL') {
      parallelStoreNodes.push(cIdx);
      if (entSpec.store === 'pool_db') poolActiveInParallelWave += 1;
      if (entSpec.store === 'http_api') httpActiveInParallelWave += 1;
      totalBytes += nodeBytes[cIdx];
    } else if (mode === 'PRUNE_JOIN') {
      const rel = spec.relations.find((r) => r.parent === features.nodes[pIdx].type && r.child === features.nodes[cIdx].type);
      const fan = Math.max(1, rel?.avgFanout ?? 1);
      // PRUNE_JOIN executes SQL JOIN on parent's store: faster single round-trip, H2 bytes blowup when 1:N unselective
      totalBytes += nodeBytes[pIdx] * Math.min(fan, 4.0) * 0.65;
    } else {
      // CHAIN_TOP_DOWN or CHAIN_BOTTOM_UP
      totalExecMs += nodeMs[cIdx];
      totalBytes += nodeBytes[cIdx] * 0.25;
    }
  }

  if (parallelStoreNodes.length > 0) {
    const parMax = Math.max(...parallelStoreNodes.map((idx) => nodeMs[idx]));
    const activePool = Math.min(poolCap, poolActiveInParallelWave);
    const queuedPool = Math.max(0, poolActiveInParallelWave - poolCap);
    const h1LockPenalty =
      activePool > 1
        ? params.lockScale * contentionMs * Math.pow(activePool - 1, params.contentionExp)
        : 0;
    const h1QueueWait = queuedPool * (poolBaseMs + params.lockScale * contentionMs);
    const httpQueueWaves = Math.ceil(Math.max(1, httpActiveInParallelWave) / httpWorkers);
    totalExecMs = Math.max(totalExecMs, nodeMs[0], parMax * httpQueueWaves + h1LockPenalty + h1QueueWait);
  }

  return {
    simExecMs: Math.max(0.5, totalExecMs),
    simDbBytes: Math.max(128, totalBytes),
  };
}

async function main() {
  const { resultsDir } = getMlDirs(import.meta.url);
  mkdirSync(resultsDir, { recursive: true });

  const specs = buildCalibrationSpecs();
  const samples: FidelitySample[] = [];
  const rawRecords: Array<{
    schemaIdx: number;
    poolCap: number;
    hypothesis: 'H1' | 'H2' | 'H4';
    query: TestQuerySpec;
    modes: EdgeActionMode[];
    realExecMs: number;
    realDbBytes: number;
  }> = [];

  // Target ~200 real executions across University and Logistics across poolCap={3, 1}
  const poolCaps = [3, 1];
  for (let sIdx = 0; sIdx < specs.length; sIdx++) {
    const baseSpec = specs[sIdx];
    for (const poolCap of poolCaps) {
      const spec = { ...baseSpec, poolCap };
      const env = await HeterogeneousTestbedEnv.create(spec, 2026 + sIdx * 10 + poolCap);
      try {
        const queries = buildSchemaWorkload(spec, env.db);
        const planner = new AdaptiveQueryPlanner({
          schemaGraph: env.schemaGraph,
          strategy: 'analytical_linear',
          profilerOptions: { warmupSamplesPerEntity: 4, explicitStoreMap: env.getExplicitStoreMap() },
        });

        // Warmup telemetry profiler with 3 clean passes over workload
        for (let w = 0; w < 3; w++) {
          for (const q of queries) {
            await env.runWithAdaptive(q, planner, { mode: 'balanced' }, { observe: true });
          }
        }

        // Select targeted queries for H1, H2, H4 and run 50 per (schema, poolCap) -> 200 total
        const targeted: Array<{ q: TestQuerySpec; hyp: 'H1' | 'H2' | 'H4' }> = [];
        for (const q of queries) {
          if (q.id === 'W6_shared_pool_branch' || q.id === 'W1_deep_root_sel' || q.id === 'W2_child_selective') {
            targeted.push({ q, hyp: 'H1' });
          } else if (q.id === 'W3_1n_overfetch' || q.id === 'W8_cel_limit_h2') {
            targeted.push({ q, hyp: 'H2' });
          } else if (q.id === 'W7_reverse_cache_h4') {
            targeted.push({ q, hyp: 'H4' });
          }
        }

        let runsDone = 0;
        while (runsDone < 50) {
          for (const item of targeted) {
            if (runsDone >= 50) break;
            const encoded = env.browser.encodeQueryParams(item.q.dsl);
            const probeRoot = env.decoder.decodeRequest(encoded);
            const features = extractGraphFeatures(probeRoot, env.schemaGraph, planner.profiler);

            // Pick diverse mode vectors (greedy, specular parallel, chain bottom-up)
            const candidateModes: EdgeActionMode[][] = [];
            candidateModes.push(features.edges.map((e) => e.eligibleModes[0]));
            if (features.edges.every((e) => e.eligibleModes.includes('SPECULATE_PARALLEL'))) {
              candidateModes.push(features.edges.map(() => 'SPECULATE_PARALLEL'));
            }
            if (features.edges.every((e) => e.eligibleModes.includes('CHAIN_TOP_DOWN'))) {
              candidateModes.push(features.edges.map(() => 'CHAIN_TOP_DOWN'));
            }

            for (const modes of candidateModes) {
              if (runsDone >= 50) break;
              const simPred = simulateRunPhysics(env, planner, item.q, modes, {
                lockScale: 1.0,
                contentionExp: 1.4,
                httpOverheadMs: 3.0,
                cacheHitWeight: 0.25,
              });

              env.poolStore.resetMetrics();
              env.cacheStore.resetMetrics();
              env.httpStore.resetMetrics();

              const execRoot = env.decoder.decodeRequest(encoded);
              const execFeat = extractGraphFeatures(execRoot, env.schemaGraph, planner.profiler);
              const plan = buildExecutionPlanFromModes(execFeat, modes);
              const report = await env.engine.execute(
                execRoot,
                plan,
                env.resolvers,
                env.schemaGraph
              );
              env.stitcher.stitch(execRoot);

              const pm = env.poolStore.getMetrics();
              const cm = env.cacheStore.getMetrics();
              const hm = env.httpStore.getMetrics();
              const realDbBytes = pm.bytesRead + cm.bytesRead + hm.bytesRead;
              const realExecMs = report.snapshot.total_execution_time_ms;

              samples.push({
                schemaId: spec.id,
                queryId: item.q.id,
                hypothesis: item.hyp,
                poolCap,
                modes,
                realExecMs,
                realDbBytes,
                simExecMs: simPred.simExecMs,
                simDbBytes: simPred.simDbBytes,
                queueWaitMs: pm.totalQueueWaitMs + hm.totalQueueWaitMs,
                cacheHits: cm.cacheHits,
                cacheMisses: cm.cacheMisses,
              });
              runsDone += 1;
            }
          }
        }
      } finally {
        await env.close();
      }
    }
  }

  const h1Rows = samples.filter((s) => s.hypothesis === 'H1');
  const h2Rows = samples.filter((s) => s.hypothesis === 'H2');
  const h4Rows = samples.filter((s) => s.hypothesis === 'H4');

  const overall = summarizeGroup(samples);
  const h1Summary = summarizeGroup(h1Rows);
  const h2Summary = summarizeGroup(h2Rows);
  const h4Summary = summarizeGroup(h4Rows);

  const output = {
    totalRuns: samples.length,
    overall,
    byHypothesis: {
      H1_concurrency: h1Summary,
      H2_join_stitch: h2Summary,
      H4_cache_coupling: h4Summary,
    },
    h1BiasExceeds10Pct: Math.abs(h1Summary.biasMsPct) > 10.0,
    samples: samples.slice(0, 20),
  };

  writeFileSync(join(resultsDir, 'sim_fidelity.json'), JSON.stringify(output, null, 2), 'utf-8');
  console.log('=== Phase 0.5 / Step 3: Sim-to-Real Fidelity Check ===');
  console.log(`Total runs: ${output.totalRuns}`);
  console.log('Overall:', output.overall);
  console.log('H1 (concurrency):', h1Summary);
  console.log('H2 (1:N join):   ', h2Summary);
  console.log('H4 (cache):      ', h4Summary);
  console.log(`H1 |bias| > 10%: ${output.h1BiasExceeds10Pct}`);
}

main().catch((err) => {
  console.error(err);
  process.exit(1);
});
