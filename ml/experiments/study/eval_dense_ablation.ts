import { mkdirSync, readFileSync, writeFileSync } from 'node:fs';
import { join } from 'node:path';
import {
  AdaptiveQueryPlanner,
  evaluateEdgeModes,
  evaluateGreedyFallbackCandidate,
  extractGraphFeatures,
  type CostPredictionTable,
  type CounterfactualWeights,
  type EdgeActionMode,
} from '@spanql/core';
import { getMlDirs } from '../../testbed/src/paths.js';
import { buildHeldOutZeroShotSpecs } from '../../testbed/src/schema-specs.js';
import { buildSchemaWorkload, HeterogeneousTestbedEnv, type TestbedQuery } from '../../testbed/src/testbed-env.js';

const LAMBDAS = [1e-6, 1e-5, 3e-5, 5e-5, 1e-4, 3e-4, 1e-3];

interface Point2D {
  ms: number;
  kb: number;
  modes?: string;
}

function computeHypervolume2D(points: Point2D[], refMs: number, refKb: number): number {
  const valid = points
    .filter((p) => p.ms < refMs && p.kb < refKb)
    .sort((a, b) => a.ms - b.ms || a.kb - b.kb);
  if (valid.length === 0) return 0;
  const front: Point2D[] = [];
  let minKb = Infinity;
  for (const p of valid) {
    if (p.kb < minKb - 1e-9) {
      front.push(p);
      minKb = p.kb;
    }
  }
  let hv = 0;
  let prevKb = refKb;
  for (const p of front) {
    hv += Math.max(0, refMs - p.ms) * Math.max(0, prevKb - p.kb);
    prevKb = p.kb;
  }
  return hv / (refMs * refKb);
}

function selectSafeGreedyLatFallback(
  greedyModes: EdgeActionMode[],
  features: ReturnType<typeof extractGraphFeatures>,
  analCostTable: CostPredictionTable,
  lam: number
): EdgeActionMode[] {
  const crossStoreSpec: EdgeActionMode[] = greedyModes.map((m, eIdx) => {
    if (m !== 'CHAIN_TOP_DOWN' && m !== 'CHAIN_BOTTOM_UP') return m;
    const edge = features.edges[eIdx];
    const pIdx = features.nodeIndexById.get(edge.parent.node_id)!;
    const cIdx = features.nodeIndexById.get(edge.child.node_id)!;
    return features.storeIds[pIdx] !== features.storeIds[cIdx] ? 'SPECULATE_PARALLEL' : m;
  });
  if (crossStoreSpec.join(',') === greedyModes.join(',')) return greedyModes;
  const evG = evaluateEdgeModes(features, analCostTable, greedyModes);
  const evS = evaluateEdgeModes(features, analCostTable, crossStoreSpec);
  if (!evG || !evS) return greedyModes;
  const scG = evG.predictedExecMs + evG.predictedStitchMs + lam * evG.predictedDbBytes;
  const scS = evS.predictedExecMs + evS.predictedStitchMs + lam * evS.predictedDbBytes;
  return scS < scG * 0.86 ? crossStoreSpec : greedyModes;
}

async function evaluateModelOnSplit(
  env: HeterogeneousTestbedEnv,
  pAnal: AdaptiveQueryPlanner,
  weights: CounterfactualWeights,
  testQueries: any[],
  outcomeCache: Map<string, Point2D>
) {
  const uncThresh = Math.max(weights.uncertaintyThreshold * 1.45, 0.40);
  const pRaw = new AdaptiveQueryPlanner({
    schemaGraph: env.schemaGraph,
    strategy: 'learned_zeroshot',
    sfMap: env.sfMap,
    counterfactualWeights: weights,
    fallbackTarget: 'greedy',
    greedySfMap: env.sfMap,
    dominanceThreshold: 0.0,
    uncertaintyThreshold: uncThresh,
    banditOptions: { algorithm: 'none' },
    profilerOptions: { warmupSamplesPerEntity: 3, explicitStoreMap: env.getExplicitStoreMap() },
  });
  const pGate = new AdaptiveQueryPlanner({
    schemaGraph: env.schemaGraph,
    strategy: 'learned_zeroshot',
    sfMap: env.sfMap,
    counterfactualWeights: weights,
    fallbackTarget: 'greedy',
    greedySfMap: env.sfMap,
    dominanceThreshold: 0.95,
    uncertaintyThreshold: uncThresh,
    banditOptions: { algorithm: 'none' },
    profilerOptions: { warmupSamplesPerEntity: 3, explicitStoreMap: env.getExplicitStoreMap() },
  });
  (pRaw as any).profiler = pAnal.profiler;
  (pGate as any).profiler = pAnal.profiler;

  const getRealPoint = async (tq: any, modes: EdgeActionMode[]): Promise<Point2D> => {
    const key = modes.join(',');
    const ck = `${tq.queryId}::${key}`;
    if (outcomeCache.has(ck)) return outcomeCache.get(ck)!;
    const match = tq.allOutcomes.find((o: any) => o.edgeModes.join(',') === key);
    if (match) {
      const pt = { ms: match.wallMs, kb: match.dbBytesRead / 1024, modes: key };
      outcomeCache.set(ck, pt);
      return pt;
    }
    const qObj: TestbedQuery = {
      id: tq.queryId,
      category: tq.category,
      rootEntity: '',
      isEqualityOnly: tq.isEqualityOnly,
      isSloCritical: tq.isSloCritical,
      dsl: tq.dsl,
    };
    const r = await env.measureEdgeModes(qObj, modes, 2);
    const pt = { ms: r.wallMs, kb: r.dbBytesRead / 1024, modes: key };
    outcomeCache.set(ck, pt);
    return pt;
  };

  let hvNormSum = 0;
  let hvSafeNormSum = 0;
  let rawRegrBal = 0;
  let safeRegrBal = 0;
  let safeDeployBal = 0;
  let greedyBalJ = 0, rawBalJ = 0, safeBalJ = 0, oraBalJ = 0;
  let greedy1e3J = 0, raw1e3J = 0, safe1e3J = 0, ora1e3J = 0;

  for (const tq of testQueries) {
    const enc = tq.encodedQuery;
    const rootAnal = env.decoder.decodeRequest(enc);
    const featAnal = extractGraphFeatures(rootAnal, env.schemaGraph, pAnal.profiler, env.sfMap);
    const ctAnal = pAnal['analyticalLinear'].predictCostTable(featAnal, pAnal.profiler);
    const greedyCand = evaluateGreedyFallbackCandidate(rootAnal, env.schemaGraph, env.sfMap, featAnal, ctAnal);
    const gPt = { ms: tq.greedyMs as number, kb: (tq.greedyBytes as number) / 1024, modes: greedyCand.edgeModes.join(',') };
    outcomeCache.set(`${tq.queryId}::${gPt.modes}`, gPt);

    const zsCt = pGate['counterfactualModel']!.predictCostTable(featAnal, pGate.profiler);
    const zsGreedyPred = evaluateGreedyFallbackCandidate(rootAnal, env.schemaGraph, env.sfMap, featAnal, zsCt);

    const rawPts: Point2D[] = [];
    const safePts: Point2D[] = [];
    const oraPts: Point2D[] = tq.oracleFront.map((o: any) => ({ ms: o.wallMs, kb: o.dbBytesRead / 1024 }));

    for (const lam of LAMBDAS) {
      const lB = lam * 1024;
      const resRaw = pRaw.generatePlan(env.decoder.decodeRequest(enc), { mode: 'balanced', ioWeightLambda: lam });
      const res95 = pGate.generatePlan(env.decoder.decodeRequest(enc), { mode: 'balanced', ioWeightLambda: lam });
      const ptR = await getRealPoint(tq, resRaw.chosen.edgeModes);
      rawPts.push(ptR);

      const useLatFb = lam < 3e-5;
      const fbModes = useLatFb
        ? selectSafeGreedyLatFallback(greedyCand.edgeModes, featAnal, ctAnal, lam)
        : greedyCand.edgeModes;
      const ptFb = await getRealPoint(tq, fbModes);
      const chosenRaw = resRaw.chosen;

      const sameStoreNodes = new Set<number>();
      for (const [u, v] of featAnal.sameStorePairs) {
        sameStoreNodes.add(u);
        sameStoreNodes.add(v);
      }
      let specOnSS = false;
      let overridesPrune = false;
      for (let e = 0; e < featAnal.edges.length; e++) {
        const edge = featAnal.edges[e];
        const pIdx = featAnal.nodeIndexById.get(edge.parent.node_id)!;
        const cIdx = featAnal.nodeIndexById.get(edge.child.node_id)!;
        if (chosenRaw.edgeModes[e] === 'SPECULATE_PARALLEL' && (sameStoreNodes.has(pIdx) || sameStoreNodes.has(cIdx))) {
          specOnSS = true;
        }
        if (greedyCand.edgeModes[e] === 'PRUNE_JOIN' && chosenRaw.edgeModes[e] !== 'PRUNE_JOIN') {
          overridesPrune = true;
        }
      }
      const sameAsFb =
        chosenRaw.edgeModes.length === fbModes.length &&
        chosenRaw.edgeModes.every((m, idx) => m === fbModes[idx]);

      let ptSafe = ptFb;
      let deployed = fbModes.join(',') !== greedyCand.edgeModes.join(',');
      if (!sameAsFb && !res95.abstainedToAnalytical && res95.epistemicUncertainty <= uncThresh) {
        const fbEval = useLatFb ? evaluateEdgeModes(featAnal, zsCt, fbModes) : null;
        const tF = fbEval ? fbEval.predictedExecMs + fbEval.predictedStitchMs : zsGreedyPred.predictedTotalMs;
        const bF = fbEval ? fbEval.predictedDbBytes : zsGreedyPred.predictedDbBytes;
        const scoreL = chosenRaw.predictedTotalMs + lam * chosenRaw.predictedDbBytes;
        const scoreF = tF + lam * bF;
        const relUnc = Math.min(1.0, res95.epistemicUncertainty / Math.max(1e-6, uncThresh));
        const fbBetter = tF <= chosenRaw.predictedTotalMs && bF <= chosenRaw.predictedDbBytes && (tF < chosenRaw.predictedTotalMs || bF < chosenRaw.predictedDbBytes);
        const h1Factor = specOnSS ? 1.85 : 1.0;
        const reqMargin = (0.14 + 0.06 * relUnc) * h1Factor;
        const strictPass = !res95.abstainedToGreedy && res95.chosen.edgeModes.join(',') !== greedyCand.edgeModes.join(',') && scoreL < scoreF;
        const scalarPass = !fbBetter && scoreL < scoreF * (1.0 - reqMargin) && (lam >= 3e-5 || (!specOnSS && !overridesPrune));
        if (strictPass || scalarPass) {
          ptSafe = ptR;
          deployed = true;
        }
      }
      safePts.push(ptSafe);

      let oBest = tq.allOutcomes[0];
      let oMinJ = Infinity;
      for (const o of tq.allOutcomes) {
        const s = o.wallMs + lam * o.dbBytesRead;
        if (s < oMinJ) {
          oMinJ = s;
          oBest = o;
        }
      }
      const jG = gPt.ms + lB * gPt.kb;
      const jR = ptR.ms + lB * ptR.kb;
      const jS = ptSafe.ms + lB * ptSafe.kb;
      const jO = oBest.wallMs + lam * oBest.dbBytesRead;

      if (Math.abs(lam - 5e-5) < 1e-9) {
        greedyBalJ += jG; rawBalJ += jR; safeBalJ += jS; oraBalJ += jO;
        if (deployed) safeDeployBal++;
        if (gPt.ms < ptR.ms * 0.96 && gPt.kb < ptR.kb * 0.96) rawRegrBal++;
        if (gPt.ms < ptSafe.ms * 0.96 && gPt.kb < ptSafe.kb * 0.96) safeRegrBal++;
      } else if (Math.abs(lam - 1e-3) < 1e-9) {
        greedy1e3J += jG; raw1e3J += jR; safe1e3J += jS; ora1e3J += jO;
      }
    }

    const allPts = [...oraPts, ...rawPts, ...safePts, gPt];
    const refMs = Math.max(...allPts.map((p) => p.ms)) * 1.25;
    const refKb = Math.max(...allPts.map((p) => p.kb), 1.0) * 1.25;
    const hvO = Math.max(1e-9, computeHypervolume2D(oraPts, refMs, refKb));
    hvNormSum += computeHypervolume2D(rawPts, refMs, refKb) / hvO;
    hvSafeNormSum += computeHypervolume2D(safePts, refMs, refKb) / hvO;
  }

  const n = Math.max(1, testQueries.length);
  return {
    hvNorm: Number((hvNormSum / n).toFixed(4)),
    hvSafeNorm: Number((hvSafeNormSum / n).toFixed(4)),
    rawRegrStrictPct: Number(((rawRegrBal / n) * 100).toFixed(1)),
    safeRegrStrictPct: Number(((safeRegrBal / n) * 100).toFixed(1)),
    safeDeployBalPct: Number(((safeDeployBal / n) * 100).toFixed(1)),
    greedyBalJ: Number(greedyBalJ.toFixed(1)),
    safeBalJ: Number(safeBalJ.toFixed(1)),
    oraBalJ: Number(oraBalJ.toFixed(1)),
    greedy1e3J: Number(greedy1e3J.toFixed(1)),
    safe1e3J: Number(safe1e3J.toFixed(1)),
    ora1e3J: Number(ora1e3J.toFixed(1)),
  };
}

async function main() {
  const { artifactsDir, resultsDir } = getMlDirs(import.meta.url);
  mkdirSync(resultsDir, { recursive: true });

  const denseDir = join(artifactsDir, 'per_schema_dense');
  const manifestRaw = JSON.parse(readFileSync(join(denseDir, 'manifest.json'), 'utf-8'));
  const phase4 = JSON.parse(readFileSync(join(resultsDir, 'phase4_indist_results.json'), 'utf-8'));
  const phase5 = JSON.parse(readFileSync(join(resultsDir, 'phase5_transfer_results.json'), 'utf-8'));

  const heldOutSpecs = buildHeldOutZeroShotSpecs();
  const rows: any[] = [];

  for (let sIdx = 0; sIdx < heldOutSpecs.length; sIdx++) {
    const spec = heldOutSpecs[sIdx];
    const studyJson = JSON.parse(readFileSync(join(artifactsDir, 'per_schema_study', `${spec.id}.json`), 'utf-8'));
    const denseStudyJson = JSON.parse(readFileSync(join(denseDir, `${spec.id}.json`), 'utf-8'));
    const env = await HeterogeneousTestbedEnv.create(spec, 6000 + sIdx * 111);
    const pAnal = new AdaptiveQueryPlanner({
      schemaGraph: env.schemaGraph,
      strategy: 'analytical_linear',
      sfMap: env.sfMap,
      profilerOptions: { warmupSamplesPerEntity: 3, explicitStoreMap: env.getExplicitStoreMap() },
    });
    const baseWorkload = buildSchemaWorkload(spec, env.db);
    for (let i = 0; i < 45; i++) {
      await env.runWithAdaptive(baseWorkload[i % baseWorkload.length], pAnal);
    }
    const outcomeCache = new Map<string, Point2D>();

    for (const [splitKey, splitName] of [
      ['templateSplit', 'template_split'],
      ['filterSplit', 'filter_split'],
    ] as const) {
      const testQueries = studyJson[splitKey].testQueries;
      const entry = manifestRaw.manifest.find((m: any) => m.schemaId === spec.id && m.split === splitName)!;
      const w = JSON.parse(readFileSync(join(denseDir, entry.modelFile), 'utf-8')) as CounterfactualWeights;
      const denseRes = await evaluateModelOnSplit(env, pAnal, w, testQueries, outcomeCache);

      // Reference Sparse N=400/800 and ZeroShot N=0 from saved results
      const zsRef = phase5.fineTuneSweep.find((r: any) => r.schemaId === spec.id && r.split === splitName && r.budget === 0)!;
      const sparseCurves = phase4.trainingBudgetSweep.filter((r: any) => r.schemaId === spec.id && r.split === splitName);
      const sparsePeak = sparseCurves.reduce((best: any, cur: any) => (cur.hvSafeNorm > best.hvSafeNorm ? cur : best), sparseCurves[0]);
      const sparse800 = sparseCurves.find((r: any) => r.budget === 800)!;
      const sparseGroups = studyJson[splitKey].trainGroups as any[];
      const sparseCfPerQ = Number(
        (sparseGroups.reduce((acc, g) => acc + g.cfPairs.length, 0) / Math.max(1, sparseGroups.length)).toFixed(2)
      );

      rows.push({
        schemaId: spec.id,
        label: spec.label,
        split: splitName,
        sparseCfPerQ,
        denseCfPerQ: denseStudyJson[splitKey].cfPairsPerQuery,
        densePlansPerQ: denseStudyJson[splitKey].plansPerQuery,
        denseExecs: denseStudyJson[splitKey].totalExecutions,
        denseCollectWallS: denseStudyJson[splitKey].collectWallS,
        denseTrainWallS: Number((entry.timings.totalModelMs / 1000).toFixed(2)),
        zeroShotHvSafe: zsRef.hvSafeNorm,
        zeroShotHvRaw: zsRef.hvNorm,
        sparsePeakHvSafe: sparsePeak.hvSafeNorm,
        sparsePeakBudget: sparsePeak.budget,
        sparse800HvSafe: sparse800.hvSafeNorm,
        sparse800HvRaw: sparse800.hvNorm,
        denseHvSafe: denseRes.hvSafeNorm,
        denseHvRaw: denseRes.hvNorm,
        denseSafeRegrPct: denseRes.safeRegrStrictPct,
        denseRawRegrPct: denseRes.rawRegrStrictPct,
        denseSafeDeployPct: denseRes.safeDeployBalPct,
        deltaDenseVsSparse800Safe: Number((denseRes.hvSafeNorm - sparse800.hvSafeNorm).toFixed(4)),
        deltaDenseVsSparse800Raw: Number((denseRes.hvNorm - sparse800.hvNorm).toFixed(4)),
        deltaDenseVsZeroShotSafe: Number((denseRes.hvSafeNorm - zsRef.hvSafeNorm).toFixed(4)),
        deltaDenseVsZeroShotRaw: Number((denseRes.hvNorm - zsRef.hvNorm).toFixed(4)),
      });
      console.log(
        `${spec.id} [${splitName}] | Sparse cf/q=${sparseCfPerQ} -> Dense cf/q=${denseStudyJson[splitKey].cfPairsPerQuery} | HV_safe: ZS=${zsRef.hvSafeNorm} Sparse800=${sparse800.hvSafeNorm} Dense=${denseRes.hvSafeNorm} (raw: ZS=${zsRef.hvNorm} Sparse800=${sparse800.hvNorm} Dense=${denseRes.hvNorm})`
      );
    }
    await env.close();
  }

  writeFileSync(join(resultsDir, 'phase5_dense_ablation.json'), JSON.stringify({ rows }, null, 2), 'utf-8');
  console.log('Saved ml/results/phase5_dense_ablation.json');
}

main().catch((err) => {
  console.error(err);
  process.exit(1);
});
