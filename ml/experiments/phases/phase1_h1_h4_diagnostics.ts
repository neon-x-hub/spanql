import { mkdirSync, readFileSync, writeFileSync } from 'node:fs';
import { join } from 'node:path';
import {
  AdaptiveQueryPlanner,
  type CounterfactualWeights,
} from '@spanql/core';
import { getMlDirs } from '../../testbed/src/paths.js';
import { buildHeldOutZeroShotSpecs } from '../../testbed/src/schema-specs.js';
import { buildSchemaWorkload, HeterogeneousTestbedEnv } from '../../testbed/src/testbed-env.js';

const { resultsDir: RESULTS_DIR, artifactsDir: ARTIFACTS_DIR } = getMlDirs(import.meta.url);
const WEIGHTS_PATH = join(ARTIFACTS_DIR, 'counterfactual_weights.json');

function classifyHypothesis(queryId: string): string {
  if (queryId.includes('W6') || queryId.includes('W9')) return 'H1_concurrency_contention';
  if (queryId.includes('W3') || queryId.includes('W8')) return 'H2_1n_join_stitch';
  if (queryId.includes('W5') || queryId.includes('W2')) return 'H3_correlations';
  return 'H4_cache_coupling';
}

async function main() {
  const weights = JSON.parse(readFileSync(WEIGHTS_PATH, 'utf-8')) as CounterfactualWeights;
  const baseSpec = {
    ...buildHeldOutZeroShotSpecs()[0], // Book-Author held-out schema
    poolCap: 2, // Tighten pool cap to accentuate H1 contention!
    poolBaseMs: 5,
    poolContentionMs: 5.5,
    httpBaseMs: 28,
    httpWorkers: 2,
  };

  console.log('\n=== Phase 1: H1-H4 Analytical Failure Mode & Diagnostic Decomposition ===');
  const env = await HeterogeneousTestbedEnv.create(baseSpec, 4040);
  const workload = buildSchemaWorkload(baseSpec, env.db);

  // 1. Test online same_store inference WITHOUT explicitStoreMap!
  // Uses SW-UCB exploration during warm-up so entities run both concurrently & sequentially.
  const inferredProfilerPlanner = new AdaptiveQueryPlanner({
    schemaGraph: env.schemaGraph,
    strategy: 'analytical_linear',
    profilerOptions: { warmupSamplesPerEntity: 15 },
    banditOptions: { algorithm: 'sw_ucb', explorationBudgetRate: 0.45, guardrailP99Multiplier: 3.0 },
  });
  for (let i = 0; i < 60; i++) {
    await env.runWithAdaptive(workload[i % workload.length], inferredProfilerPlanner, { mode: 'latency_first' });
  }
  const samePubAuth = inferredProfilerPlanner.profiler.areSameStore('publisher', 'author');
  const sameBookReader = inferredProfilerPlanner.profiler.areSameStore('book', 'reader');
  const diffPubRev = inferredProfilerPlanner.profiler.areSameStore('publisher', 'review');
  console.log(
    `Online same_store inference (no explicit tags): publisher~author=${samePubAuth}, book~reader=${sameBookReader}, publisher~review=${diffPubRev}`
  );

  // 2. Instantiate fair comparison planners with identical online profiler warm-up & symmetric SFMP
  const makePlanner = (strategy: 'analytical_linear' | 'analytical_nonlinear' | 'heft_analytical' | 'learned_zeroshot') =>
    new AdaptiveQueryPlanner({
      schemaGraph: env.schemaGraph,
      strategy,
      sfMap: env.sfMap,
      counterfactualWeights: strategy === 'learned_zeroshot' ? weights : undefined,
      uncertaintyThreshold: 1.5, // evaluate raw learned model across H1-H4 here
      banditOptions: { algorithm: 'none' },
      profilerOptions: {
        warmupSamplesPerEntity: 4,
        explicitStoreMap: env.getExplicitStoreMap(),
      },
    });

  const pLin = makePlanner('analytical_linear');
  const pNonLin = makePlanner('analytical_nonlinear');
  const pHeft = makePlanner('heft_analytical');
  const pLearned = makePlanner('learned_zeroshot');

  // Shared warm-up (45 queries -> all leaf entities settled >= 5 times)
  for (let i = 0; i < 45; i++) {
    const q = workload[i % workload.length];
    await env.runWithAdaptive(q, pLin);
    await env.runWithAdaptive(q, pNonLin);
    await env.runWithAdaptive(q, pHeft);
    await env.runWithAdaptive(q, pLearned);
  }

  const perQuery: any[] = [];
  const ITERS = 3;

  for (const q of workload) {
    const hyp = classifyHypothesis(q.id);
    const oracle = await env.runEmpiricalOracle(q, 24);

    const runBatch = async (pl: AdaptiveQueryPlanner) => {
      const walls: number[] = [];
      const preds: number[] = [];
      const bytes: number[] = [];
      const predBytes: number[] = [];
      for (let i = 0; i < ITERS; i++) {
        const res = await env.runWithAdaptive(q, pl, { mode: 'balanced' }, { observe: false });
        walls.push(res.wallMs);
        preds.push(res.predictedTotalMs ?? res.wallMs);
        bytes.push(res.dbBytesRead);
        predBytes.push(res.predictedDbBytes ?? res.dbBytesRead);
      }
      const mean = (xs: number[]) => xs.reduce((a, b) => a + b, 0) / xs.length;
      const wMean = mean(walls);
      const pMean = mean(preds);
      const bMean = mean(bytes);
      const pbMean = mean(predBytes);
      const absErr = Math.abs(pMean - wMean);
      const relErr = absErr / Math.max(1, wMean);
      const byteRelErr = Math.abs(pbMean - bMean) / Math.max(256, bMean);
      return { wMean, pMean, bMean, absErr, relErr, byteRelErr };
    };

    const rLin = await runBatch(pLin);
    const rNonLin = await runBatch(pNonLin);
    const rHeft = await runBatch(pHeft);
    const rLearned = await runBatch(pLearned);

    perQuery.push({
      queryId: q.id,
      hypothesis: hyp,
      oracleMs: Number(oracle.bestParetoBalanced.wallMs.toFixed(2)),
      oracleKB: Number((oracle.bestParetoBalanced.dbBytesRead / 1024).toFixed(1)),
      linMs: Number(rLin.wMean.toFixed(2)),
      linPredMs: Number(rLin.pMean.toFixed(2)),
      linRelErr: Number(rLin.relErr.toFixed(3)),
      linByteRelErr: Number(rLin.byteRelErr.toFixed(3)),
      linKB: Number((rLin.bMean / 1024).toFixed(1)),
      nonLinMs: Number(rNonLin.wMean.toFixed(2)),
      nonLinPredMs: Number(rNonLin.pMean.toFixed(2)),
      nonLinRelErr: Number(rNonLin.relErr.toFixed(3)),
      nonLinByteRelErr: Number(rNonLin.byteRelErr.toFixed(3)),
      nonLinKB: Number((rNonLin.bMean / 1024).toFixed(1)),
      heftMs: Number(rHeft.wMean.toFixed(2)),
      heftKB: Number((rHeft.bMean / 1024).toFixed(1)),
      learnedMs: Number(rLearned.wMean.toFixed(2)),
      learnedPredMs: Number(rLearned.pMean.toFixed(2)),
      learnedRelErr: Number(rLearned.relErr.toFixed(3)),
      learnedByteRelErr: Number(rLearned.byteRelErr.toFixed(3)),
      learnedKB: Number((rLearned.bMean / 1024).toFixed(1)),
    });
  }

  await env.close();

  // Aggregate by hypothesis slice
  const byHyp: Record<string, any> = {};
  for (const hyp of [
    'H1_concurrency_contention',
    'H2_1n_join_stitch',
    'H3_correlations',
    'H4_cache_coupling',
  ]) {
    const sub = perQuery.filter((r) => r.hypothesis === hyp);
    const sum = (k: string) => sub.reduce((s, r) => s + r[k], 0);
    const avg = (k: string) => sum(k) / Math.max(1, sub.length);
    byHyp[hyp] = {
      queries: sub.length,
      oracleMs: Number(sum('oracleMs').toFixed(2)),
      linMs: Number(sum('linMs').toFixed(2)),
      nonLinMs: Number(sum('nonLinMs').toFixed(2)),
      heftMs: Number(sum('heftMs').toFixed(2)),
      learnedMs: Number(sum('learnedMs').toFixed(2)),
      linMAPE: Number((avg('linRelErr') * 100).toFixed(1)),
      nonLinMAPE: Number((avg('nonLinRelErr') * 100).toFixed(1)),
      learnedMAPE: Number((avg('learnedRelErr') * 100).toFixed(1)),
      linBytesMAPE: Number((avg('linByteRelErr') * 100).toFixed(1)),
      nonLinBytesMAPE: Number((avg('nonLinByteRelErr') * 100).toFixed(1)),
      learnedBytesMAPE: Number((avg('learnedByteRelErr') * 100).toFixed(1)),
      linKB: Number(sum('linKB').toFixed(1)),
      learnedKB: Number(sum('learnedKB').toFixed(1)),
      oracleKB: Number(sum('oracleKB').toFixed(1)),
    };
  }

  console.log('\n--- Diagnostic Decomposition by Hypothesis (H1-H4) ---');
  console.table(byHyp);

  // 3. Held-Out Unseen H1 Contention Topology & Regime Check
  // Clinical schema (unseen 5-node topology + 3-way same_store pool_db serialization) with poolCap=1, poolContentionMs=8.5, httpWorkers=1
  const clinicalH1Spec = {
    ...buildHeldOutZeroShotSpecs()[2],
    poolCap: 1,
    poolBaseMs: 4.5,
    poolContentionMs: 8.5,
    httpBaseMs: 30,
    httpWorkers: 1,
  };
  const envH1 = await HeterogeneousTestbedEnv.create(clinicalH1Spec, 7171);
  const wH1 = buildSchemaWorkload(clinicalH1Spec, envH1.db);
  const mkH1 = (st: 'analytical_linear' | 'analytical_nonlinear' | 'learned_zeroshot') =>
    new AdaptiveQueryPlanner({
      schemaGraph: envH1.schemaGraph,
      strategy: st,
      sfMap: envH1.sfMap,
      counterfactualWeights: st === 'learned_zeroshot' ? weights : undefined,
      uncertaintyThreshold: 1.5,
      banditOptions: { algorithm: 'none' },
      profilerOptions: { warmupSamplesPerEntity: 15, explicitStoreMap: envH1.getExplicitStoreMap() },
    });
  const h1Lin = mkH1('analytical_linear');
  const h1Non = mkH1('analytical_nonlinear');
  const h1Lrn = mkH1('learned_zeroshot');
  for (let i = 0; i < 28; i++) {
    const q = wH1[i % wH1.length];
    await envH1.runWithAdaptive(q, h1Lin);
    await envH1.runWithAdaptive(q, h1Non);
    await envH1.runWithAdaptive(q, h1Lrn);
  }
  const heldOutH1Rows: any[] = [];
  for (const q of [wH1[5], wH1[8]]) {
    const avg3 = async (pl: AdaptiveQueryPlanner) => {
      const ws: number[] = [];
      const ps: number[] = [];
      for (let i = 0; i < 3; i++) {
        const r = await envH1.runWithAdaptive(q, pl, { mode: 'balanced' }, { observe: false });
        ws.push(r.wallMs);
        ps.push(r.predictedTotalMs ?? r.wallMs);
      }
      const w = ws.reduce((a, b) => a + b, 0) / 3;
      const p = ps.reduce((a, b) => a + b, 0) / 3;
      return { w, p, relErr: Math.abs(p - w) / Math.max(1, w) };
    };
    const rL = await avg3(h1Lin);
    const rN = await avg3(h1Non);
    const rZ = await avg3(h1Lrn);
    heldOutH1Rows.push({
      queryId: q.id,
      linMs: Number(rL.w.toFixed(2)),
      linMAPE: Number((rL.relErr * 100).toFixed(1)),
      nonLinMs: Number(rN.w.toFixed(2)),
      nonLinMAPE: Number((rN.relErr * 100).toFixed(1)),
      learnedMs: Number(rZ.w.toFixed(2)),
      learnedMAPE: Number((rZ.relErr * 100).toFixed(1)),
    });
  }
  await envH1.close();
  console.log('\n--- Held-Out Extreme H1 Check (Clinical poolCap=1, httpWorkers=1) ---');
  console.table(heldOutH1Rows);

  mkdirSync(RESULTS_DIR, { recursive: true });
  writeFileSync(
    join(RESULTS_DIR, 'phase1_diagnostics.json'),
    JSON.stringify(
      {
        sameStoreInference: { samePubAuth, sameBookReader, diffPubRev },
        byHypothesis: byHyp,
        heldOutH1: heldOutH1Rows,
        perQuery,
      },
      null,
      2
    ),
    'utf-8'
  );
  console.log('Saved ml/results/phase1_diagnostics.json');
}

main().catch((err) => {
  console.error(err);
  process.exit(1);
});
