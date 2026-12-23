import { mkdirSync, readFileSync, writeFileSync } from 'node:fs';
import { join } from 'node:path';
import {
  AdaptiveQueryPlanner,
  evaluateGreedyFallbackCandidate,
  extractGraphFeatures,
  type CounterfactualWeights,
} from '@spanql/core';
import { getMlDirs } from '../../testbed/src/paths.js';
import { buildHeldOutZeroShotSpecs } from '../../testbed/src/schema-specs.js';
import { buildSchemaWorkload, HeterogeneousTestbedEnv } from '../../testbed/src/testbed-env.js';

const { resultsDir: RESULTS_DIR, artifactsDir: ARTIFACTS_DIR } = getMlDirs(import.meta.url);

async function main() {
  const weights = JSON.parse(readFileSync(join(ARTIFACTS_DIR, 'counterfactual_weights.json'), 'utf-8')) as CounterfactualWeights;
  const weightsPlatt = JSON.parse(readFileSync(join(ARTIFACTS_DIR, 'counterfactual_weights_platt.json'), 'utf-8')) as CounterfactualWeights;
  const heldOutSpecs = buildHeldOutZeroShotSpecs();
  const lam = 1e-6;
  const lamBytes = lam * 1024;
  const uncThresh95 = Math.max(weightsPlatt.uncertaintyThreshold * 1.45, 0.40);

  const diagRows: any[] = [];
  const sliceMap: Record<string, number[]> = {
    'SPECULATE x same_store=true': [],
    'SPECULATE x same_store=false': [],
    'NO_SPECULATE': [],
  };

  for (let sIdx = 0; sIdx < heldOutSpecs.length; sIdx++) {
    const spec = heldOutSpecs[sIdx];
    const env = await HeterogeneousTestbedEnv.create(spec, 1000 + sIdx * 111);
    const workload = buildSchemaWorkload(spec, env.db);
    const pZS = new AdaptiveQueryPlanner({
      schemaGraph: env.schemaGraph,
      strategy: 'learned_zeroshot',
      counterfactualWeights: weights,
      fallbackTarget: 'greedy',
      greedySfMap: env.sfMap,
      dominanceThreshold: 0.0,
      uncertaintyThreshold: Math.max(weights.uncertaintyThreshold * 1.45, 0.40),
      banditOptions: { algorithm: 'none' },
      profilerOptions: { warmupSamplesPerEntity: 3, explicitStoreMap: env.getExplicitStoreMap() },
    });
    const pSafe95 = new AdaptiveQueryPlanner({
      schemaGraph: env.schemaGraph,
      strategy: 'learned_zeroshot',
      counterfactualWeights: weightsPlatt,
      fallbackTarget: 'greedy',
      greedySfMap: env.sfMap,
      dominanceThreshold: 0.95,
      uncertaintyThreshold: uncThresh95,
      banditOptions: { algorithm: 'none' },
      profilerOptions: { warmupSamplesPerEntity: 3, explicitStoreMap: env.getExplicitStoreMap() },
    });

    for (let i = 0; i < 54; i++) {
      const q = workload[i % workload.length];
      await env.runWithAdaptive(q, pZS);
      await env.runWithAdaptive(q, pSafe95);
    }

    for (const q of workload) {
      const rg = await env.runWithGreedy(q, true);
      const gMs = rg.wallMs;
      const gKb = rg.dbBytesRead / 1024;
      const jG = gMs + lamBytes * gKb;

      const enc = env.browser.encodeQueryParams(q.dsl);
      const qRoot = env.decoder.decodeRequest(enc);
      const qFeat = extractGraphFeatures(qRoot, env.schemaGraph, pSafe95.profiler);
      const resZS = pZS.generatePlan(env.decoder.decodeRequest(enc), { mode: 'balanced', ioWeightLambda: lam });
      const res95 = pSafe95.generatePlan(env.decoder.decodeRequest(enc), { mode: 'balanced', ioWeightLambda: lam });

      const zsCostTable = pSafe95['counterfactualModel']!.predictCostTable(qFeat, pSafe95.profiler);
      const zsGreedyPred = evaluateGreedyFallbackCandidate(qRoot, env.schemaGraph, env.sfMap, qFeat, zsCostTable);
      const chosenZS = resZS.chosen;
      const tL = chosenZS.predictedTotalMs;
      const bL = chosenZS.predictedDbBytes;
      const tG = zsGreedyPred.predictedTotalMs;
      const bG = zsGreedyPred.predictedDbBytes;
      const scoreL = tL + lam * bL;
      const scoreG = tG + lam * bG;
      const relUnc = Math.min(1.0, res95.epistemicUncertainty / Math.max(1e-6, uncThresh95));
      const greedyPredBetter = tG <= tL && bG <= bL && (tG < tL || bG < bL);
      const strongSlaMargin = !greedyPredBetter && scoreL < scoreG * (1.0 - (0.14 + 0.06 * relUnc));

      const sameAsGreedy =
        chosenZS.edgeModes.length === zsGreedyPred.edgeModes.length &&
        chosenZS.edgeModes.every((m, idx) => m === zsGreedyPred.edgeModes[idx]);
      const slaDeployed =
        !sameAsGreedy &&
        !res95.abstainedToAnalytical &&
        res95.epistemicUncertainty <= uncThresh95 &&
        (!res95.abstainedToGreedy || strongSlaMargin);

      // Measure real outcome of chosenZS
      const realZ = await env.measureEdgeModes(q, chosenZS.edgeModes, 2);
      const zMs = realZ.wallMs;
      const zKb = realZ.dbBytesRead / 1024;
      const jZ = zMs + lamBytes * zKb;

      const sameStoreNodeSet = new Set<number>();
      for (const [u, v] of qFeat.sameStorePairs) {
        sameStoreNodeSet.add(u);
        sameStoreNodeSet.add(v);
      }

      const flippedToSpecEdges: string[] = [];
      let specOnSameStore = false;
      for (let e = 0; e < qFeat.edges.length; e++) {
        const edge = qFeat.edges[e];
        const gm = zsGreedyPred.edgeModes[e];
        const lm = chosenZS.edgeModes[e];
        const pIdx = qFeat.nodeIndexById.get(edge.parent.node_id)!;
        const cIdx = qFeat.nodeIndexById.get(edge.child.node_id)!;
        const touchesSS = sameStoreNodeSet.has(pIdx) || sameStoreNodeSet.has(cIdx);
        if (lm === 'SPECULATE_PARALLEL' && gm !== 'SPECULATE_PARALLEL') {
          flippedToSpecEdges.push(`${edge.parent.type}->${edge.child.type}(ss=${touchesSS})`);
          if (touchesSS) specOnSameStore = true;
        }
      }
      const anySpec = chosenZS.edgeModes.includes('SPECULATE_PARALLEL');
      const mapeT = (Math.abs(tL - zMs) / Math.max(0.5, zMs)) * 100;
      if (anySpec && specOnSameStore) sliceMap['SPECULATE x same_store=true'].push(mapeT);
      else if (anySpec) sliceMap['SPECULATE x same_store=false'].push(mapeT);
      else sliceMap['NO_SPECULATE'].push(mapeT);

      const jRegressedPct = ((jZ - jG) / Math.max(0.1, jG)) * 100;
      if (slaDeployed && jZ > jG * 1.005) {
        diagRows.push({
          schema: spec.id,
          queryId: q.id,
          predDeltaT: Number((tL - tG).toFixed(2)),
          actualDeltaT: Number((zMs - gMs).toFixed(2)),
          predJGainPct: Number((((scoreG - scoreL) / scoreG) * 100).toFixed(1)),
          actualJGainPct: Number((-jRegressedPct).toFixed(1)),
          plattDom: Number((res95.dominanceProb ?? 0).toFixed(3)),
          unc: Number(res95.epistemicUncertainty.toFixed(3)),
          specOnSameStore,
          flippedToSpec: flippedToSpecEdges.join('; '),
          greedyModes: zsGreedyPred.edgeModes.join(','),
          learnedModes: chosenZS.edgeModes.join(','),
        });
      }
    }
    await env.close();
  }

  console.log('\n=== Diagnostic C: Per-Query SafeGate-SLA Regressions at lam=1e-6 ===');
  console.table(diagRows);

  console.log('\n=== Held-Out Prediction Latency MAPE by SPECULATE x same_store at lam=1e-6 ===');
  for (const [k, xs] of Object.entries(sliceMap)) {
    const m = xs.reduce((a, b) => a + b, 0) / Math.max(1, xs.length);
    console.log(`  ${k}: n=${xs.length}, MAPE=${m.toFixed(1)}%`);
  }

  mkdirSync(RESULTS_DIR, { recursive: true });
  writeFileSync(
    join(RESULTS_DIR, 'diag_1e6.json'),
    JSON.stringify({ regressedQueriesAt1e6: diagRows, heldOutSpecMape: sliceMap }, null, 2),
    'utf-8'
  );
}

main().catch((e) => {
  console.error(e);
  process.exit(1);
});
