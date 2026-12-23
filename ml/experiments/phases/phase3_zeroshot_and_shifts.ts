import { mkdirSync, readFileSync, writeFileSync } from 'node:fs';
import { join } from 'node:path';
import {
  AdaptiveQueryPlanner,
  type SLAPolicy,
  type CounterfactualWeights,
} from '@spanql/core';
import { getMlDirs } from '../../testbed/src/paths.js';
import { buildHeldOutZeroShotSpecs, type MultiStoreSchemaSpec } from '../../testbed/src/schema-specs.js';
import { buildSchemaWorkload, HeterogeneousTestbedEnv } from '../../testbed/src/testbed-env.js';

const { resultsDir: RESULTS_DIR, artifactsDir: ARTIFACTS_DIR } = getMlDirs(import.meta.url);

async function evaluateSchemaZeroShot(
  spec: MultiStoreSchemaSpec,
  weightsCalibrated: CounterfactualWeights,
  weightsSimOnly: CounterfactualWeights,
  seed: number
) {
  const env = await HeterogeneousTestbedEnv.create(spec, seed);
  const workload = buildSchemaWorkload(spec, env.db);

  const makePlanner = (
    strategy: 'analytical_linear' | 'analytical_nonlinear' | 'heft_analytical' | 'learned_zeroshot',
    weights?: CounterfactualWeights
  ) =>
    new AdaptiveQueryPlanner({
      schemaGraph: env.schemaGraph,
      strategy,
      sfMap: env.sfMap,
      counterfactualWeights: weights,
      fallbackTarget: 'greedy',
      greedySfMap: env.sfMap,
      dominanceThreshold: 0.55,
      uncertaintyThreshold: weights ? Math.max(weights.uncertaintyThreshold * 1.45, 0.35) : 1.5,
      banditOptions: { algorithm: 'none' },
      profilerOptions: {
        warmupSamplesPerEntity: 3,
        explicitStoreMap: env.getExplicitStoreMap(),
      },
    });

  const pHeft = makePlanner('heft_analytical');
  const pAnalLin = makePlanner('analytical_linear');
  const pAnalNonLin = makePlanner('analytical_nonlinear');
  const pSimOnly = makePlanner('learned_zeroshot', weightsSimOnly);
  const pZeroShot = makePlanner('learned_zeroshot', weightsCalibrated);

  // Warm up online telemetry profilers thoroughly across all entities (54 queries -> every leaf settled >= 5 times)
  for (let i = 0; i < 54; i++) {
    const q = workload[i % workload.length];
    await env.runWithAdaptive(q, pHeft);
    await env.runWithAdaptive(q, pAnalLin);
    await env.runWithAdaptive(q, pAnalNonLin);
    await env.runWithAdaptive(q, pSimOnly);
    await env.runWithAdaptive(q, pZeroShot);
  }

  let totGreedyNoSfMs = 0,
    totGreedyNoSfKB = 0,
    totGreedyMs = 0,
    totHeftMs = 0,
    totAnalLinMs = 0,
    totAnalNonLinMs = 0,
    totSimOnlyMs = 0,
    totZeroShotMs = 0,
    totOracleMs = 0;

  let totGreedyKB = 0,
    totHeftKB = 0,
    totAnalLinKB = 0,
    totSimOnlyKB = 0,
    totZeroShotKB = 0,
    totOracleKB = 0;

  let totZeroShotLatencyFirstMs = 0,
    totZeroShotLatencyFirstKB = 0;
  let totZeroShotIoCappedMs = 0,
    totZeroShotIoCappedKB = 0;

  const uncDists: number[] = [];
  const perQueryStats: Array<{
    queryId: string;
    greedyMs: number;
    greedyKB: number;
    zeroShotMs: number;
    zeroShotKB: number;
    oracleStrictCeiling: boolean;
    oracleBoth10Ceiling: boolean;
    oracleOne10NoLossCeiling: boolean;
    learnedStrictDom: boolean;
    learnedBoth10: boolean;
    learnedOne10NoLoss: boolean;
    greedyDominatesLearned: boolean;
    abstainedToGreedy: boolean;
    domDecision: string;
  }> = [];
  const ITERS = 2;
  for (const q of workload) {
    const oracle = await env.runEmpiricalOracle(q, 64, 2);
    totOracleMs += oracle.bestParetoBalanced.wallMs;
    totOracleKB += oracle.bestParetoBalanced.dbBytesRead / 1024;

    const avgRun = async (fn: () => Promise<any>) => {
      let w = 0,
        b = 0,
        u = 0;
      let lastRes: any = null;
      for (let i = 0; i < ITERS; i++) {
        const r = await fn();
        w += r.wallMs;
        b += r.dbBytesRead;
        u = r.epistemicUncertainty ?? u;
        lastRes = r;
      }
      return { wallMs: w / ITERS, kb: b / ITERS / 1024, unc: u, lastRes };
    };

    const gNo = await avgRun(() => env.runWithGreedy(q, false));
    const g = await avgRun(() => env.runWithGreedy(q, true));
    const h = await avgRun(() => env.runWithAdaptive(q, pHeft, { mode: 'balanced' }, { observe: false }));
    const al = await avgRun(() => env.runWithAdaptive(q, pAnalLin, { mode: 'balanced' }, { observe: false }));
    const anl = await avgRun(() => env.runWithAdaptive(q, pAnalNonLin, { mode: 'balanced' }, { observe: false }));
    const so = await avgRun(() => env.runWithAdaptive(q, pSimOnly, { mode: 'balanced' }, { observe: false }));
    const zs = await avgRun(() => env.runWithAdaptive(q, pZeroShot, { mode: 'balanced' }, { observe: false }));
    uncDists.push(zs.unc);

    const oracleStrictCeiling = oracle.allOutcomes.some((o) => o.wallMs < g.wallMs && o.dbBytesRead < g.kb * 1024);
    const oracleBoth10Ceiling = oracle.allOutcomes.some((o) => o.wallMs <= g.wallMs * 0.90 && o.dbBytesRead <= g.kb * 1024 * 0.90);
    const oracleOne10NoLossCeiling = oracle.allOutcomes.some(
      (o) =>
        (o.wallMs <= g.wallMs * 0.90 && o.dbBytesRead <= g.kb * 1024 * 1.02) ||
        (o.dbBytesRead <= g.kb * 1024 * 0.90 && o.wallMs <= g.wallMs * 1.02)
    );

    const learnedStrictDom = zs.wallMs < g.wallMs && zs.kb < g.kb;
    const learnedBoth10 = zs.wallMs <= g.wallMs * 0.90 && zs.kb <= g.kb * 0.90;
    const learnedOne10NoLoss =
      (zs.wallMs <= g.wallMs * 0.90 && zs.kb <= g.kb * 1.02) ||
      (zs.kb <= g.kb * 0.90 && zs.wallMs <= g.wallMs * 1.02);
    const greedyDominatesLearned = g.wallMs < zs.wallMs * 0.96 && g.kb < zs.kb * 0.96;

    perQueryStats.push({
      queryId: q.id,
      greedyMs: Number(g.wallMs.toFixed(1)),
      greedyKB: Number(g.kb.toFixed(1)),
      zeroShotMs: Number(zs.wallMs.toFixed(1)),
      zeroShotKB: Number(zs.kb.toFixed(1)),
      oracleStrictCeiling,
      oracleBoth10Ceiling,
      oracleOne10NoLossCeiling,
      learnedStrictDom,
      learnedBoth10,
      learnedOne10NoLoss,
      greedyDominatesLearned,
      abstainedToGreedy: Boolean(zs.lastRes?.planResult?.abstainedToGreedy),
      domDecision: zs.lastRes?.planResult?.domDecision ?? 'unknown',
    });

    const lf = await env.runWithAdaptive(q, pZeroShot, { mode: 'latency_first' }, { observe: false });
    const ic = await env.runWithAdaptive(
      q,
      pZeroShot,
      { mode: 'io_capped', maxDbBytes: oracle.bestParetoBalanced.dbBytesRead * 1.1 },
      { observe: false }
    );

    totGreedyNoSfMs += gNo.wallMs;
    totGreedyNoSfKB += gNo.kb;
    totGreedyMs += g.wallMs;
    totGreedyKB += g.kb;
    totHeftMs += h.wallMs;
    totHeftKB += h.kb;
    totAnalLinMs += al.wallMs;
    totAnalLinKB += al.kb;
    totAnalNonLinMs += anl.wallMs;
    totSimOnlyMs += so.wallMs;
    totSimOnlyKB += so.kb;
    totZeroShotMs += zs.wallMs;
    totZeroShotKB += zs.kb;
    totZeroShotLatencyFirstMs += lf.wallMs;
    totZeroShotLatencyFirstKB += lf.dbBytesRead / 1024;
    totZeroShotIoCappedMs += ic.wallMs;
    totZeroShotIoCappedKB += ic.dbBytesRead / 1024;
  }

  await env.close();

  const meanProtoDist = uncDists.reduce((a, b) => a + b, 0) / Math.max(1, uncDists.length);
  const nQ = Math.max(1, perQueryStats.length);
  const strictCeilCnt = perQueryStats.filter((x) => x.oracleStrictCeiling).length;
  const both10CeilCnt = perQueryStats.filter((x) => x.oracleBoth10Ceiling).length;
  const one10CeilCnt = perQueryStats.filter((x) => x.oracleOne10NoLossCeiling).length;
  const learnedStrictCnt = perQueryStats.filter((x) => x.learnedStrictDom).length;
  const learnedBoth10Cnt = perQueryStats.filter((x) => x.learnedBoth10).length;
  const learnedOne10Cnt = perQueryStats.filter((x) => x.learnedOne10NoLoss).length;
  const regressedCnt = perQueryStats.filter((x) => x.greedyDominatesLearned).length;

  return {
    schemaId: spec.id,
    label: spec.label,
    meanProtoDist: Number(meanProtoDist.toFixed(4)),
    greedyNoSfMs: Number(totGreedyNoSfMs.toFixed(1)),
    greedyNoSfKB: Number(totGreedyNoSfKB.toFixed(1)),
    greedyMs: Number(totGreedyMs.toFixed(1)),
    heftMs: Number(totHeftMs.toFixed(1)),
    analLinMs: Number(totAnalLinMs.toFixed(1)),
    analNonLinMs: Number(totAnalNonLinMs.toFixed(1)),
    simOnlyMs: Number(totSimOnlyMs.toFixed(1)),
    zeroShotMs: Number(totZeroShotMs.toFixed(1)),
    oracleMs: Number(totOracleMs.toFixed(1)),
    greedyKB: Number(totGreedyKB.toFixed(1)),
    heftKB: Number(totHeftKB.toFixed(1)),
    analLinKB: Number(totAnalLinKB.toFixed(1)),
    simOnlyKB: Number(totSimOnlyKB.toFixed(1)),
    zeroShotKB: Number(totZeroShotKB.toFixed(1)),
    oracleKB: Number(totOracleKB.toFixed(1)),
    slaLatencyFirst: { ms: Number(totZeroShotLatencyFirstMs.toFixed(1)), kb: Number(totZeroShotLatencyFirstKB.toFixed(1)) },
    slaIoCapped: { ms: Number(totZeroShotIoCappedMs.toFixed(1)), kb: Number(totZeroShotIoCappedKB.toFixed(1)) },
    dominanceAudit: {
      queries: perQueryStats.length,
      oracleStrictCeilingPct: Number(((strictCeilCnt / nQ) * 100).toFixed(1)),
      oracleBoth10CeilingPct: Number(((both10CeilCnt / nQ) * 100).toFixed(1)),
      oracleOne10CeilingPct: Number(((one10CeilCnt / nQ) * 100).toFixed(1)),
      learnedStrictDomPct: Number(((learnedStrictCnt / nQ) * 100).toFixed(1)),
      learnedBoth10Pct: Number(((learnedBoth10Cnt / nQ) * 100).toFixed(1)),
      learnedOne10NoLossPct: Number(((learnedOne10Cnt / nQ) * 100).toFixed(1)),
      achievedOverBoth10CeilingPct: both10CeilCnt > 0 ? Number(((learnedBoth10Cnt / both10CeilCnt) * 100).toFixed(1)) : 100.0,
      achievedOverStrictCeilingPct: strictCeilCnt > 0 ? Number(((learnedStrictCnt / strictCeilCnt) * 100).toFixed(1)) : 100.0,
      greedyDominatesLearnedPct: Number(((regressedCnt / nQ) * 100).toFixed(1)),
    },
    perQueryCeilings: perQueryStats,
  };
}

async function runDistributionShiftSweep(weights: CounterfactualWeights) {
  console.log('\n=== Exp 3B: Distribution-Shift Sweep (Fan-out & Latency Heterogeneity) ===');
  const baseSpec = buildHeldOutZeroShotSpecs()[0];

  const regimes = [
    { name: '1x_in_dist', fanoutMult: 1.0, httpBaseMs: 25, poolCap: 3 },
    { name: '1.5x_light', fanoutMult: 1.5, httpBaseMs: 42, poolCap: 3 },
    { name: '2.5x_mid', fanoutMult: 2.5, httpBaseMs: 72, poolCap: 2 },
    { name: '4.0x_strong', fanoutMult: 4.0, httpBaseMs: 110, poolCap: 2 },
    { name: '6.0x_heavy', fanoutMult: 6.0, httpBaseMs: 155, poolCap: 2 },
    { name: '8.0x_extreme', fanoutMult: 8.0, httpBaseMs: 210, poolCap: 1 },
  ];

  const out: any[] = [];
  for (const reg of regimes) {
    const shiftedSpec: MultiStoreSchemaSpec = {
      ...baseSpec,
      poolCap: reg.poolCap,
      httpBaseMs: reg.httpBaseMs,
      entities: baseSpec.entities.map((e, i) => ({
        ...e,
        rows: i >= 1 ? Math.min(8000, Math.round(e.rows * (i >= 2 ? reg.fanoutMult : 1))) : e.rows,
      })),
      relations: baseSpec.relations.map((r) => ({
        ...r,
        avgFanout: r.isList ? r.avgFanout * reg.fanoutMult : r.avgFanout,
      })),
    };

    const env = await HeterogeneousTestbedEnv.create(shiftedSpec, 9191);
    const workload = buildSchemaWorkload(shiftedSpec, env.db).slice(0, 6);
    const pLin = new AdaptiveQueryPlanner({
      schemaGraph: env.schemaGraph,
      strategy: 'analytical_linear',
      sfMap: env.sfMap,
      banditOptions: { algorithm: 'none' },
      profilerOptions: { warmupSamplesPerEntity: 4, explicitStoreMap: env.getExplicitStoreMap() },
    });
    const pZero = new AdaptiveQueryPlanner({
      schemaGraph: env.schemaGraph,
      strategy: 'learned_zeroshot',
      sfMap: env.sfMap,
      counterfactualWeights: weights,
      fallbackTarget: 'analytical_linear',
      dominanceThreshold: 0.0,
      uncertaintyThreshold: 1.5, // raw unguarded learned model
      banditOptions: { algorithm: 'none' },
      profilerOptions: { warmupSamplesPerEntity: 4, explicitStoreMap: env.getExplicitStoreMap() },
    });
    const pGuarded = new AdaptiveQueryPlanner({
      schemaGraph: env.schemaGraph,
      strategy: 'learned_zeroshot',
      sfMap: env.sfMap,
      counterfactualWeights: weights,
      fallbackTarget: 'greedy',
      greedySfMap: env.sfMap,
      dominanceThreshold: 0.55,
      uncertaintyMethod: 'sngp',
      uncertaintyThreshold: weights.uncertaintyThreshold,
      banditOptions: { algorithm: 'sw_ucb', windowSize: 20, explorationBudgetRate: 0.15 },
      profilerOptions: { warmupSamplesPerEntity: 4, explicitStoreMap: env.getExplicitStoreMap() },
    });

    for (let i = 0; i < 36; i++) {
      await env.runWithAdaptive(workload[i % workload.length], pLin);
      await env.runWithAdaptive(workload[i % workload.length], pZero);
      await env.runWithAdaptive(workload[i % workload.length], pGuarded);
    }

    let gMs = 0,
      linMs = 0,
      zsMs = 0,
      gdMs = 0,
      oraMs = 0;
    let gKB = 0,
      linKB = 0,
      zsKB = 0,
      gdKB = 0,
      abstainCount = 0;

    for (const q of workload) {
      const rg = await env.runWithGreedy(q, true);
      const rl = await env.runWithAdaptive(q, pLin, { mode: 'balanced' }, { observe: false });
      const rz = await env.runWithAdaptive(q, pZero, { mode: 'balanced' }, { observe: false });
      const rd = await env.runWithAdaptive(q, pGuarded, { mode: 'balanced' }, { observe: false });
      const ro = await env.runEmpiricalOracle(q, 64, 2);
      gMs += rg.wallMs;
      gKB += rg.dbBytesRead / 1024;
      linMs += rl.wallMs;
      linKB += rl.dbBytesRead / 1024;
      zsMs += rz.wallMs;
      zsKB += rz.dbBytesRead / 1024;
      gdMs += rd.wallMs;
      gdKB += rd.dbBytesRead / 1024;
      if (rd.abstained || rd.planResult?.abstainedToGreedy) abstainCount += 1;
      oraMs += ro.bestParetoBalanced.wallMs;
    }

    await env.close();
    out.push({
      regime: reg.name,
      greedyMs: Number(gMs.toFixed(1)),
      analLinMs: Number(linMs.toFixed(1)),
      zeroShotRawMs: Number(zsMs.toFixed(1)),
      zeroShotMs: Number(zsMs.toFixed(1)),
      guardedMs: Number(gdMs.toFixed(1)),
      abstainPct: Number(((abstainCount / workload.length) * 100).toFixed(0)),
      oracleMs: Number(oraMs.toFixed(1)),
      greedyKB: Number(gKB.toFixed(1)),
      analLinKB: Number(linKB.toFixed(1)),
      zeroShotKB: Number(zsKB.toFixed(1)),
      guardedKB: Number(gdKB.toFixed(1)),
    });
  }

  console.table(out);
  return out;
}

async function runOperatorShiftAblation(
  weightsFull: CounterfactualWeights,
  weightsEqOnly: CounterfactualWeights
) {
  console.log('\n=== Exp 3C: Operator-Distribution Shift Ablation (Eq-Only Trained -> Range/CEL Test) ===');
  const spec = buildHeldOutZeroShotSpecs()[1]; // E-Commerce held-out
  const env = await HeterogeneousTestbedEnv.create(spec, 6262);
  const allWorkload = buildSchemaWorkload(spec, env.db);
  const eqQueries = allWorkload.filter((q) => q.isEqualityOnly);
  const rangeCelQueries = allWorkload.filter((q) => !q.isEqualityOnly);

  const mk = (w?: CounterfactualWeights, st: 'analytical_linear' | 'learned_zeroshot' = 'learned_zeroshot') =>
    new AdaptiveQueryPlanner({
      schemaGraph: env.schemaGraph,
      strategy: st,
      sfMap: env.sfMap,
      counterfactualWeights: w,
      uncertaintyThreshold: 1.5,
      banditOptions: { algorithm: 'none' },
      profilerOptions: { warmupSamplesPerEntity: 12, explicitStoreMap: env.getExplicitStoreMap() },
    });

  const pLin = mk(undefined, 'analytical_linear');
  const pFull = mk(weightsFull);
  const pEqOnly = mk(weightsEqOnly);

  // Warm up ONLY on equality queries!
  for (let i = 0; i < 25; i++) {
    const q = eqQueries[i % eqQueries.length];
    await env.runWithAdaptive(q, pLin);
    await env.runWithAdaptive(q, pFull);
    await env.runWithAdaptive(q, pEqOnly);
  }

  // Test zero-shot on unseen Range + CEL queries
  let linMs = 0,
    fullMs = 0,
    eqMs = 0,
    oraMs = 0;
  let linKB = 0,
    fullKB = 0,
    eqKB = 0;

  for (const q of rangeCelQueries) {
    const rl = await env.runWithAdaptive(q, pLin, { mode: 'balanced' }, { observe: false });
    const rf = await env.runWithAdaptive(q, pFull, { mode: 'balanced' }, { observe: false });
    const re = await env.runWithAdaptive(q, pEqOnly, { mode: 'balanced' }, { observe: false });
    const ro = await env.runEmpiricalOracle(q, 64, 2);
    linMs += rl.wallMs;
    linKB += rl.dbBytesRead / 1024;
    fullMs += rf.wallMs;
    fullKB += rf.dbBytesRead / 1024;
    eqMs += re.wallMs;
    eqKB += re.dbBytesRead / 1024;
    oraMs += ro.bestParetoBalanced.wallMs;
  }

  await env.close();
  const res = {
    rangeCelQueryCount: rangeCelQueries.length,
    analLinMs: Number(linMs.toFixed(1)),
    eqOnlyModelMs: Number(eqMs.toFixed(1)),
    fullModelMs: Number(fullMs.toFixed(1)),
    oracleMs: Number(oraMs.toFixed(1)),
    analLinKB: Number(linKB.toFixed(1)),
    eqOnlyModelKB: Number(eqKB.toFixed(1)),
    fullModelKB: Number(fullKB.toFixed(1)),
  };
  console.table([res]);
  return res;
}

async function main() {
  const weightsCal = JSON.parse(readFileSync(join(ARTIFACTS_DIR, 'counterfactual_weights.json'), 'utf-8')) as CounterfactualWeights;
  const weightsSim = JSON.parse(readFileSync(join(ARTIFACTS_DIR, 'counterfactual_weights_sim_only.json'), 'utf-8')) as CounterfactualWeights;
  const weightsEq = JSON.parse(readFileSync(join(ARTIFACTS_DIR, 'counterfactual_weights_eq_only.json'), 'utf-8')) as CounterfactualWeights;

  console.log('\n=== Exp 3A: Cross-Schema Zero-Shot Transfer Across 4 Held-Out Schemas ===');
  const heldOutSpecs = buildHeldOutZeroShotSpecs();
  const crossSchemaResults: any[] = [];
  for (let i = 0; i < heldOutSpecs.length; i++) {
    const r = await evaluateSchemaZeroShot(heldOutSpecs[i], weightsCal, weightsSim, 1000 + i * 111);
    crossSchemaResults.push(r);
  }
  console.table(
    crossSchemaResults.map((r) => ({
      Schema: r.label,
      GreedyMs: r.greedyMs,
      HEFTMs: r.heftMs,
      AnalLinMs: r.analLinMs,
      SimOnlyMs: r.simOnlyMs,
      ZeroShotMs: r.zeroShotMs,
      OracleMs: r.oracleMs,
      GreedyKB: r.greedyKB,
      ZeroShotKB: r.zeroShotKB,
      OracleKB: r.oracleKB,
    }))
  );
  console.table(
    crossSchemaResults.map((r) => ({
      Schema: r.label,
      StrictCeil: `${r.dominanceAudit.oracleStrictCeilingPct}%`,
      Both10Ceil: `${r.dominanceAudit.oracleBoth10CeilingPct}%`,
      LearnedStrict: `${r.dominanceAudit.learnedStrictDomPct}%`,
      LearnedBoth10: `${r.dominanceAudit.learnedBoth10Pct}%`,
      AchvOverBoth10Ceil: `${r.dominanceAudit.achievedOverBoth10CeilingPct}%`,
      One10NoLoss: `${r.dominanceAudit.learnedOne10NoLossPct}%`,
      GreedyDomLearned: `${r.dominanceAudit.greedyDominatesLearnedPct}%`,
    }))
  );

  const shiftSweep = await runDistributionShiftSweep(weightsCal);
  const operatorShift = await runOperatorShiftAblation(weightsCal, weightsEq);

  mkdirSync(RESULTS_DIR, { recursive: true });
  writeFileSync(
    join(RESULTS_DIR, 'phase3_results.json'),
    JSON.stringify({ crossSchemaResults, shiftSweep, operatorShift }, null, 2),
    'utf-8'
  );
  console.log('Saved ml/results/phase3_results.json');
}

main().catch((err) => {
  console.error(err);
  process.exit(1);
});
