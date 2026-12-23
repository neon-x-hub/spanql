import { mkdirSync, readFileSync, writeFileSync } from 'node:fs';
import { join } from 'node:path';
import {
  AdaptiveQueryPlanner,
  type BanditAlgorithm,
  type CounterfactualWeights,
  type UncertaintyMethod,
} from '@spanql/core';
import { getMlDirs } from '../../testbed/src/paths.js';
import { buildHeldOutZeroShotSpecs } from '../../testbed/src/schema-specs.js';
import { buildSchemaWorkload, HeterogeneousTestbedEnv } from '../../testbed/src/testbed-env.js';

const { resultsDir: RESULTS_DIR, artifactsDir: ARTIFACTS_DIR } = getMlDirs(import.meta.url);
const WEIGHTS_PATH = join(ARTIFACTS_DIR, 'counterfactual_weights.json');

function pQuantile(vals: number[], q: number): number {
  if (vals.length === 0) return 0;
  const s = [...vals].sort((a, b) => a - b);
  return s[Math.min(s.length - 1, Math.floor(s.length * q))];
}

async function runExperiment2A(weights: CounterfactualWeights) {
  console.log('\n=== Exp 2A: Uncertainty Estimator Calibration (SNGP vs Conformal vs Mahalanobis) ===');
  const specs = buildHeldOutZeroShotSpecs();
  const inSpec = specs[0]; // book_author (warmed up)
  const oodSpec = { ...specs[2], poolBaseMs: 18, httpBaseMs: 110 }; // clinical shifted latency

  const envIn = await HeterogeneousTestbedEnv.create(inSpec, 5050);
  const envOod = await HeterogeneousTestbedEnv.create(oodSpec, 6060);
  const wIn = buildSchemaWorkload(inSpec, envIn.db);
  const wOod = buildSchemaWorkload(oodSpec, envOod.db);

  const methods: UncertaintyMethod[] = ['sngp', 'conformal', 'mahalanobis'];
  const summary: any[] = [];

  for (const method of methods) {
    const threshold = method === 'mahalanobis' ? 0.30 : method === 'sngp' ? weights.uncertaintyThreshold : 0.45;
    const planner = new AdaptiveQueryPlanner({
      schemaGraph: envIn.schemaGraph,
      strategy: 'learned_zeroshot',
      sfMap: envIn.sfMap,
      counterfactualWeights: weights,
      uncertaintyMethod: method,
      uncertaintyThreshold: threshold,
      dominanceThreshold: 0.0,
      fallbackTarget: 'greedy',
      profilerOptions: { warmupSamplesPerEntity: 4, explicitStoreMap: envIn.getExplicitStoreMap() },
    });

    // Warm up all entities thoroughly (72 queries so rare reader nodes exceed warmupMin) and collect conformal residuals
    const calResiduals: number[] = [];
    for (let i = 0; i < 72; i++) {
      const r = await envIn.runWithAdaptive(wIn[i % wIn.length], planner);
      if (r.predictedTotalMs) {
        calResiduals.push(Math.abs(r.wallMs - r.predictedTotalMs) / Math.max(1, r.wallMs));
      }
    }
    if (method === 'conformal') {
      planner.uncertaintyGate.calibrateConformal(calResiduals);
    }

    // Evaluate In-Distribution (false-abstention rate & latency)
    let inAbstain = 0;
    const inLats: number[] = [];
    for (let i = 0; i < 24; i++) {
      const r = await envIn.runWithAdaptive(wIn[i % wIn.length], planner, { mode: 'balanced' }, { observe: false });
      if (r.abstained || r.planResult?.abstainedToGreedy) inAbstain += 1;
      inLats.push(r.wallMs);
    }

    // Evaluate OOD / Cold-Start / Shifted Latency (true OOD abstention rate)
    const oodPlanner = new AdaptiveQueryPlanner({
      schemaGraph: envOod.schemaGraph,
      strategy: 'learned_zeroshot',
      sfMap: envOod.sfMap,
      counterfactualWeights: weights,
      uncertaintyMethod: method,
      uncertaintyThreshold: method === 'conformal' ? planner.uncertaintyGate.getThreshold() : threshold,
      dominanceThreshold: 0.0,
      fallbackTarget: 'greedy',
      profilerOptions: { warmupSamplesPerEntity: 4, explicitStoreMap: envOod.getExplicitStoreMap() },
    });
    if (method === 'conformal') {
      oodPlanner.uncertaintyGate.calibrateConformal(calResiduals);
    }
    let oodAbstain = 0;
    const oodLats: number[] = [];
    for (let i = 0; i < 16; i++) {
      const r = await envOod.runWithAdaptive(wOod[i % wOod.length], oodPlanner, { mode: 'balanced' }, { observe: false });
      if (r.abstained || r.planResult?.abstainedToGreedy) oodAbstain += 1;
      oodLats.push(r.wallMs);
    }

    summary.push({
      method,
      calibratedThreshold: Number(planner.uncertaintyGate.getThreshold().toFixed(4)),
      inDistFalseAbstainPct: Number(((inAbstain / 24) * 100).toFixed(1)),
      oodAbstainPct: Number(((oodAbstain / 16) * 100).toFixed(1)),
      inDistMeanMs: Number((inLats.reduce((a, b) => a + b, 0) / inLats.length).toFixed(2)),
      oodMeanMs: Number((oodLats.reduce((a, b) => a + b, 0) / oodLats.length).toFixed(2)),
      oodP95Ms: Number(pQuantile(oodLats, 0.95).toFixed(2)),
    });
  }

  await envIn.close();
  await envOod.close();
  console.table(summary);
  return summary;
}

async function runExperiment2B(weights: CounterfactualWeights) {
  console.log('\n=== Exp 2B: Non-Stationary Rule-Archetype Bandits & Regret Under Drift ===');
  const spec = buildHeldOutZeroShotSpecs()[0]; // book_author

  const algos: BanditAlgorithm[] = ['sw_ucb', 'd_ucb', 'lin_ucb', 'none'];
  const banditSummaries: any[] = [];
  const regretCurves: Record<string, number[]> = {};

  for (const algo of algos) {
    const env = await HeterogeneousTestbedEnv.create({ ...spec, poolCap: 3, poolBaseMs: 4, httpBaseMs: 22 }, 7070);
    const workload = buildSchemaWorkload(spec, env.db);
      const planner = new AdaptiveQueryPlanner({
        schemaGraph: env.schemaGraph,
        strategy: 'learned_zeroshot',
        sfMap: env.sfMap,
        counterfactualWeights: weights,
        uncertaintyThreshold: 1.5,
        dominanceThreshold: 0.0,
        fallbackTarget: 'analytical_linear',
        banditOptions: {
          algorithm: algo,
          windowSize: 24,
          discountGamma: 0.92,
          ucbCoeff: 0.35,
          explorationBudgetRate: 0.08, // explicit bounded exploration budget
          guardrailP99Multiplier: 1.5,
        },
        profilerOptions: {
          warmupSamplesPerEntity: 5,
          explicitStoreMap: env.getExplicitStoreMap(),
          driftCooldownQueries: 20,
        },
      });

    // Precompute hindsight regime best latencies for Regime 1 (steps 0..49), Regime 2 (50..99), Regime 3 (100..149)
    const regimeOracles = new Map<string, number>();
    const computeRegimeOracles = async (tag: string, indices: number[]) => {
      for (const idx of indices) {
        const q = workload[idx];
        const o = await env.runEmpiricalOracle(q, 20);
        regimeOracles.set(`${tag}:${q.id}`, o.bestLatency.wallMs);
      }
    };

    await computeRegimeOracles('R1', [0, 1, 3]);
    // Regime 2: query-flow shift to 1:N overfetch + H1 contention + H3 correlations
    await computeRegimeOracles('R2', [2, 4, 5, 7]);
    // Regime 3: backend latency & pool contention spike + cache flush
    env.poolStore.setConfig({ poolCap: 2, baseDelayMs: 9, contentionFactorMs: 6 });
    env.httpStore.setConfig({ baseLatencyMs: 65, maxWorkers: 2 });
    env.cacheStore.flush();
    await computeRegimeOracles('R3', [2, 5, 6, 7]);

    // Reset stores back to Regime 1 for the live stream!
    env.poolStore.setConfig({ poolCap: 3, baseDelayMs: 4, contentionFactorMs: 3.0 });
    env.httpStore.setConfig({ baseLatencyMs: 22, maxWorkers: 2 });

    const TOTAL_STEPS = 180;
    const cumRegret: number[] = [];
    const stepRegrets: number[] = [];
    let regretAcc = 0;
    let explorations = 0;
    let guardrails = 0;
    const allLats: number[] = [];

    for (let step = 0; step < TOTAL_STEPS; step++) {
      let qIdx: number;
      let rTag: string;
      if (step < 60) {
        rTag = 'R1';
        qIdx = [0, 1, 3][step % 3];
      } else if (step < 120) {
        rTag = 'R2';
        qIdx = [2, 4, 5, 7][step % 4];
      } else {
        if (step === 120) {
          env.poolStore.setConfig({ poolCap: 2, baseDelayMs: 9, contentionFactorMs: 6 });
          env.httpStore.setConfig({ baseLatencyMs: 65, maxWorkers: 2 });
          env.cacheStore.flush();
        }
        rTag = 'R3';
        qIdx = [2, 5, 6, 7][step % 4];
      }

      const q = workload[qIdx];
      const res = await env.runWithAdaptive(q, planner, { mode: 'balanced' });
      const oracleMs = regimeOracles.get(`${rTag}:${q.id}`) ?? res.wallMs;
      const stepRegret = Math.max(0, res.wallMs - oracleMs);
      stepRegrets.push(stepRegret);
      regretAcc += stepRegret;
      cumRegret.push(Number(regretAcc.toFixed(2)));
      allLats.push(res.wallMs);
      if (res.isExploration) explorations += 1;
      if (res.guardrailTriggered) guardrails += 1;
    }

    // Compute queries-to-recover after R3 drift (step 120): first window >= 10 where rolling-10 step regret <= 1.25x pre-drift rolling mean
    const preDriftMean = stepRegrets.slice(80, 120).reduce((a, b) => a + b, 0) / 40;
    const recoverThresh = Math.max(3.0, preDriftMean * 1.25);
    let queriesToRecoverR3 = TOTAL_STEPS - 120;
    for (let s = 129; s < TOTAL_STEPS; s++) {
      const r10 = stepRegrets.slice(s - 9, s + 1).reduce((a, b) => a + b, 0) / 10;
      if (r10 <= recoverThresh) {
        queriesToRecoverR3 = s - 120;
        break;
      }
    }
    const finalRolling10Ms = stepRegrets.slice(-10).reduce((a, b) => a + b, 0) / 10;

    regretCurves[algo] = cumRegret;
    const postDriftRegret = cumRegret[TOTAL_STEPS - 1] - cumRegret[119];
    banditSummaries.push({
      algorithm: algo,
      totalSteps: TOTAL_STEPS,
      explorations,
      guardrails,
      finalCumRegretMs: Number(regretAcc.toFixed(1)),
      postDriftRegretMs: Number(postDriftRegret.toFixed(1)),
      queriesToRecoverR3,
      finalRolling10RegretMs: Number(finalRolling10Ms.toFixed(2)),
      meanLatencyMs: Number((allLats.reduce((a, b) => a + b, 0) / allLats.length).toFixed(2)),
      p99LatencyMs: Number(pQuantile(allLats, 0.99).toFixed(2)),
    });

    await env.close();
  }

  console.table(banditSummaries);
  return { banditSummaries, regretCurves };
}

async function runExperiment2C(weights: CounterfactualWeights) {
  console.log('\n=== Exp 2C: Plan Cache Bucket Granularity & Gateway Overhead Breakdown ===');
  const spec = buildHeldOutZeroShotSpecs()[0];
  const env = await HeterogeneousTestbedEnv.create(spec, 8080);
  const workload = buildSchemaWorkload(spec, env.db);

  const configs = [
    { label: 'no_cache', enableCache: false, bucketWidth: 0.5 },
    { label: 'fine_0.25', enableCache: true, bucketWidth: 0.25 },
    { label: 'medium_0.50', enableCache: true, bucketWidth: 0.50 },
    { label: 'coarse_1.00', enableCache: true, bucketWidth: 1.00 },
  ];

  const cacheResults: any[] = [];
  let hitBreakdown: any = null;
  let missBreakdown: any = null;

  for (const cfg of configs) {
    const planner = new AdaptiveQueryPlanner({
      schemaGraph: env.schemaGraph,
      strategy: 'learned_zeroshot',
      counterfactualWeights: weights,
      uncertaintyThreshold: 1.5,
      enableCache: cfg.enableCache,
      cacheBucketWidth: cfg.bucketWidth,
      banditOptions: { algorithm: 'none' },
      profilerOptions: {
        warmupSamplesPerEntity: 6,
        explicitStoreMap: env.getExplicitStoreMap(),
        driftCooldownQueries: 20,
      },
    });

    const hitTimes: number[] = [];
    const missTimes: number[] = [];
    const hitBreakdowns: any[] = [];
    const missBreakdowns: any[] = [];
    const execLats: number[] = [];
    const preShiftExecs: number[] = [];
    const postShiftHitExecs: number[] = [];
    const postShiftMissExecs: number[] = [];
    const staleOldHitExecs: number[] = [];
    const freshHitExecs: number[] = [];
    let lastInvalidationStep = -1;

    // Pre-warm profiler on 27 steady queries so isWarmedUp is true, then reset cache stats
    env.poolStore.setConfig({ poolCap: 3, baseDelayMs: 4, contentionFactorMs: 3.0 });
    for (let w = 0; w < 27; w++) {
      await env.runWithAdaptive(workload[w % workload.length], planner, { mode: 'balanced' });
    }
    planner.cache.hits = 0;
    planner.cache.misses = 0;
    planner.cache.invalidations = 0;

    // 90-query stream with mid-stream pool shift at step 45 to trigger ADWIN invalidations
    for (let step = 0; step < 90; step++) {
      if (step === 45) {
        env.poolStore.setConfig({ poolCap: 2, baseDelayMs: 14, contentionFactorMs: 6.5 });
      }
      const prevInv = planner.cache.invalidations;
      const q = workload[step % workload.length];
      const res = await env.runWithAdaptive(q, planner, { mode: 'balanced' });
      execLats.push(res.wallMs);
      if (step < 45) preShiftExecs.push(res.wallMs);
      if (planner.cache.invalidations > prevInv) {
        lastInvalidationStep = step;
      }

      if (res.planResult) {
        if (res.cacheHit) {
          hitTimes.push(res.planningMs);
          hitBreakdowns.push(res.planResult.breakdownMs);
          if (step >= 45) postShiftHitExecs.push(res.wallMs);
          const age = lastInvalidationStep >= 0 ? step - lastInvalidationStep : step;
          if (age <= 12) freshHitExecs.push(res.wallMs);
          else staleOldHitExecs.push(res.wallMs);
        } else {
          missTimes.push(res.planningMs);
          missBreakdowns.push(res.planResult.breakdownMs);
          if (step >= 45) postShiftMissExecs.push(res.wallMs);
        }
      }
    }

    const totalReqs = planner.cache.hits + planner.cache.misses;
    const avgArr = (xs: number[]) => (xs.length ? xs.reduce((a, b) => a + b, 0) / xs.length : 0);

    cacheResults.push({
      config: cfg.label,
      hitRatePct: totalReqs > 0 ? Number(((planner.cache.hits / totalReqs) * 100).toFixed(1)) : 0,
      invalidations: planner.cache.invalidations,
      meanPlanMs: Number(avgArr([...hitTimes, ...missTimes]).toFixed(3)),
      meanExecWallMs: Number(avgArr(execLats).toFixed(2)),
      preShiftMeanMs: Number(avgArr(preShiftExecs).toFixed(2)),
      postShiftHitMeanMs: Number(avgArr(postShiftHitExecs).toFixed(2)),
      postShiftMissMeanMs: Number(avgArr(postShiftMissExecs).toFixed(2)),
      freshHitMeanMs: Number(avgArr(freshHitExecs).toFixed(2)),
      olderBucketHitMeanMs: Number(avgArr(staleOldHitExecs).toFixed(2)),
    });

    if (cfg.label === 'medium_0.50') {
      const avgField = (arr: any[], f: string) =>
        Number((arr.reduce((s, x) => s + (x[f] ?? 0), 0) / Math.max(1, arr.length)).toFixed(4));
      hitBreakdown = {
        samples: hitBreakdowns.length,
        totalPlanningWithDecodeMs: Number(avgArr(hitTimes).toFixed(4)),
        featureExtractMs: avgField(hitBreakdowns, 'featureExtract'),
        cacheLookupMs: avgField(hitBreakdowns, 'cacheLookup'),
        modelInferenceMs: avgField(hitBreakdowns, 'modelInference'),
        searchMs: avgField(hitBreakdowns, 'search'),
      };
      missBreakdown = {
        samples: missBreakdowns.length,
        totalPlanningWithDecodeMs: Number(avgArr(missTimes).toFixed(4)),
        featureExtractMs: avgField(missBreakdowns, 'featureExtract'),
        cacheLookupMs: avgField(missBreakdowns, 'cacheLookup'),
        modelInferenceMs: avgField(missBreakdowns, 'modelInference'),
        searchMs: avgField(missBreakdowns, 'search'),
      };
    }
  }

  await env.close();
  console.table(cacheResults);
  console.log('Gateway Planning Breakdown (medium_0.50):');
  console.log('  Cache Hit :', hitBreakdown);
  console.log('  Cache Miss:', missBreakdown);
  return { cacheResults, hitBreakdown, missBreakdown };
}

async function main() {
  const weights = JSON.parse(readFileSync(WEIGHTS_PATH, 'utf-8')) as CounterfactualWeights;
  const exp2A = await runExperiment2A(weights);
  const exp2B = await runExperiment2B(weights);
  const exp2C = await runExperiment2C(weights);

  mkdirSync(RESULTS_DIR, { recursive: true });
  writeFileSync(
    join(RESULTS_DIR, 'phase2_results.json'),
    JSON.stringify({ exp2A, exp2B, exp2C }, null, 2),
    'utf-8'
  );
  console.log('Saved ml/results/phase2_results.json');
}

main().catch((err) => {
  console.error(err);
  process.exit(1);
});
