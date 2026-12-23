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

function pearsonR(xs: number[], ys: number[]): number {
  const n = xs.length;
  if (n < 2) return 0;
  const mx = xs.reduce((a, b) => a + b, 0) / n;
  const my = ys.reduce((a, b) => a + b, 0) / n;
  let num = 0, dx2 = 0, dy2 = 0;
  for (let i = 0; i < n; i++) {
    const dx = xs[i] - mx;
    const dy = ys[i] - my;
    num += dx * dy;
    dx2 += dx * dx;
    dy2 += dy * dy;
  }
  const den = Math.sqrt(dx2 * dy2);
  return den < 1e-12 ? 0 : Number((num / den).toFixed(4));
}

async function evaluateModelOnSplit(
  env: HeterogeneousTestbedEnv,
  pAnal: AdaptiveQueryPlanner,
  weights: CounterfactualWeights,
  testQueries: any[],
  outcomeCache: Map<string, Point2D>,
  extraDiagnostic = false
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
  // Share warmed profiler stats from pAnal so schema baselines stay identical across models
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
  let hvAnalNormSum = 0;
  let hvGreedyNormSum = 0;
  let hvGreedyNoSfNormSum = 0;
  let strictDomBal = 0;
  let both10Bal = 0;
  let rawRegrBal = 0;
  let safeRegrBal = 0;
  let safeDeployBal = 0;
  let greedyNoSfBalJ = 0, greedyNoSf1e3J = 0, greedyNoSf1e6J = 0;
  let greedyBalJ = 0, rawBalJ = 0, safeBalJ = 0, analBalJ = 0, oraBalJ = 0;
  let greedy1e3J = 0, raw1e3J = 0, safe1e3J = 0, anal1e3J = 0, ora1e3J = 0;
  let greedy1e6J = 0, raw1e6J = 0, safe1e6J = 0, anal1e6J = 0, ora1e6J = 0;

  // Gap decomposition diagnostics
  const protoDists: number[] = [];
  const latMapeList: number[] = [];
  const byteMapeList: number[] = [];
  const domErrList: number[] = [];

  for (const tq of testQueries) {
    const enc = tq.encodedQuery;
    const rootAnal = env.decoder.decodeRequest(enc);
    const featAnal = extractGraphFeatures(rootAnal, env.schemaGraph, pAnal.profiler, env.sfMap);
    const ctAnal = pAnal['analyticalLinear'].predictCostTable(featAnal, pAnal.profiler);
    const greedyCand = evaluateGreedyFallbackCandidate(rootAnal, env.schemaGraph, env.sfMap, featAnal, ctAnal);
    const gPt = { ms: tq.greedyMs as number, kb: (tq.greedyBytes as number) / 1024, modes: greedyCand.edgeModes.join(',') };
    const gNoSfPt = {
      ms: (tq.greedyNoStatsMs ?? tq.greedyMs) as number,
      kb: ((tq.greedyNoStatsBytes ?? tq.greedyBytes) as number) / 1024,
    };
    outcomeCache.set(`${tq.queryId}::${gPt.modes}`, gPt);

    const zsCt = pGate['counterfactualModel']!.predictCostTable(featAnal, pGate.profiler);
    const zsGreedyPred = evaluateGreedyFallbackCandidate(rootAnal, env.schemaGraph, env.sfMap, featAnal, zsCt);
    if (extraDiagnostic) {
      protoDists.push(zsCt.epistemicUncertainty);
    }

    const rawPts: Point2D[] = [];
    const safePts: Point2D[] = [];
    const analPts: Point2D[] = [];
    const oraPts: Point2D[] = tq.oracleFront.map((o: any) => ({ ms: o.wallMs, kb: o.dbBytesRead / 1024 }));

    for (const lam of LAMBDAS) {
      const lB = lam * 1024;
      const resAnal = pAnal.generatePlan(env.decoder.decodeRequest(enc), { mode: 'balanced', ioWeightLambda: lam });
      const ptAnal = await getRealPoint(tq, resAnal.chosen.edgeModes);
      analPts.push(ptAnal);
      const resRaw = pRaw.generatePlan(env.decoder.decodeRequest(enc), { mode: 'balanced', ioWeightLambda: lam });
      const res95 = pGate.generatePlan(env.decoder.decodeRequest(enc), { mode: 'balanced', ioWeightLambda: lam });
      const ptR = await getRealPoint(tq, resRaw.chosen.edgeModes);
      rawPts.push(ptR);

      if (extraDiagnostic && Math.abs(lam - 5e-5) < 1e-9) {
        latMapeList.push((Math.abs(resRaw.chosen.predictedTotalMs - ptR.ms) / Math.max(0.5, ptR.ms)) * 100);
        const ptRBytes = ptR.kb * 1024;
        byteMapeList.push((Math.abs(resRaw.chosen.predictedDbBytes - ptRBytes) / Math.max(128, ptRBytes)) * 100);
        const actualDom = ptR.ms < gPt.ms * 0.99 && ptR.kb < gPt.kb * 0.99 ? 1.0 : 0.0;
        domErrList.push(Math.abs((res95.dominanceProb ?? 0) - actualDom));
      }

      // SafeGate-SLA logic (Phase 1 Fix A + B)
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

      // Find Oracle winner for this lambda
      let oBest = tq.allOutcomes[0];
      let oMinJ = Infinity;
      for (const o of tq.allOutcomes) {
        const s = o.wallMs + lam * o.dbBytesRead;
        if (s < oMinJ) {
          oMinJ = s;
          oBest = o;
        }
      }
      const jGNoSf = gNoSfPt.ms + lB * gNoSfPt.kb;
      const jG = gPt.ms + lB * gPt.kb;
      const jAnal = ptAnal.ms + lB * ptAnal.kb;
      const jR = ptR.ms + lB * ptR.kb;
      const jS = ptSafe.ms + lB * ptSafe.kb;
      const jO = oBest.wallMs + lam * oBest.dbBytesRead;

      if (Math.abs(lam - 5e-5) < 1e-9) {
        greedyNoSfBalJ += jGNoSf; greedyBalJ += jG; analBalJ += jAnal; rawBalJ += jR; safeBalJ += jS; oraBalJ += jO;
        if (deployed) safeDeployBal++;
        if (ptR.ms < gPt.ms && ptR.kb < gPt.kb) strictDomBal++;
        if (ptR.ms <= gPt.ms * 0.9 && ptR.kb <= gPt.kb * 0.9) both10Bal++;
        if (gPt.ms < ptR.ms * 0.96 && gPt.kb < ptR.kb * 0.96) rawRegrBal++;
        if (gPt.ms < ptSafe.ms * 0.96 && gPt.kb < ptSafe.kb * 0.96) safeRegrBal++;
      } else if (Math.abs(lam - 1e-3) < 1e-9) {
        greedyNoSf1e3J += jGNoSf; greedy1e3J += jG; anal1e3J += jAnal; raw1e3J += jR; safe1e3J += jS; ora1e3J += jO;
      } else if (Math.abs(lam - 1e-6) < 1e-9) {
        greedyNoSf1e6J += jGNoSf; greedy1e6J += jG; anal1e6J += jAnal; raw1e6J += jR; safe1e6J += jS; ora1e6J += jO;
      }
    }

    const allPts = [...oraPts, ...rawPts, ...safePts, ...analPts, gPt, gNoSfPt];
    const refMs = Math.max(...allPts.map((p) => p.ms)) * 1.25;
    const refKb = Math.max(...allPts.map((p) => p.kb), 1.0) * 1.25;
    const hvO = Math.max(1e-9, computeHypervolume2D(oraPts, refMs, refKb));
    hvNormSum += computeHypervolume2D(rawPts, refMs, refKb) / hvO;
    hvSafeNormSum += computeHypervolume2D(safePts, refMs, refKb) / hvO;
    hvAnalNormSum += computeHypervolume2D(analPts, refMs, refKb) / hvO;
    hvGreedyNormSum += computeHypervolume2D([gPt], refMs, refKb) / hvO;
    hvGreedyNoSfNormSum += computeHypervolume2D([gNoSfPt], refMs, refKb) / hvO;
  }

  const n = Math.max(1, testQueries.length);
  const meanArr = (xs: number[]) => xs.reduce((a, b) => a + b, 0) / Math.max(1, xs.length);

  return {
    hvNorm: Number((hvNormSum / n).toFixed(4)),
    hvSafeNorm: Number((hvSafeNormSum / n).toFixed(4)),
    hvAnalNorm: Number((hvAnalNormSum / n).toFixed(4)),
    hvGreedyNorm: Number((hvGreedyNormSum / n).toFixed(4)),
    hvGreedyNoSfNorm: Number((hvGreedyNoSfNormSum / n).toFixed(4)),
    strictDomPct: Number(((strictDomBal / n) * 100).toFixed(1)),
    both10Pct: Number(((both10Bal / n) * 100).toFixed(1)),
    rawRegrStrictPct: Number(((rawRegrBal / n) * 100).toFixed(1)),
    safeRegrStrictPct: Number(((safeRegrBal / n) * 100).toFixed(1)),
    safeDeployBalPct: Number(((safeDeployBal / n) * 100).toFixed(1)),
    greedyNoSfBalJ: Number(greedyNoSfBalJ.toFixed(1)),
    greedyBalJ: Number(greedyBalJ.toFixed(1)),
    analBalJ: Number(analBalJ.toFixed(1)),
    rawBalJ: Number(rawBalJ.toFixed(1)),
    safeBalJ: Number(safeBalJ.toFixed(1)),
    oraBalJ: Number(oraBalJ.toFixed(1)),
    greedyNoSf1e3J: Number(greedyNoSf1e3J.toFixed(1)),
    greedy1e3J: Number(greedy1e3J.toFixed(1)),
    anal1e3J: Number(anal1e3J.toFixed(1)),
    raw1e3J: Number(raw1e3J.toFixed(1)),
    safe1e3J: Number(safe1e3J.toFixed(1)),
    ora1e3J: Number(ora1e3J.toFixed(1)),
    greedyNoSf1e6J: Number(greedyNoSf1e6J.toFixed(1)),
    greedy1e6J: Number(greedy1e6J.toFixed(1)),
    anal1e6J: Number(anal1e6J.toFixed(1)),
    raw1e6J: Number(raw1e6J.toFixed(1)),
    safe1e6J: Number(safe1e6J.toFixed(1)),
    ora1e6J: Number(ora1e6J.toFixed(1)),
    diagnostics: extraDiagnostic
      ? {
          meanSngpProtoDist: Number(meanArr(protoDists).toFixed(4)),
          latencyMapePct: Number(meanArr(latMapeList).toFixed(2)),
          dbBytesMapePct: Number(meanArr(byteMapeList).toFixed(2)),
          domCalError: Number(meanArr(domErrList).toFixed(4)),
        }
      : undefined,
  };
}

async function main() {
  const { artifactsDir, resultsDir } = getMlDirs(import.meta.url);
  mkdirSync(resultsDir, { recursive: true });

  const zsWeights = JSON.parse(readFileSync(join(artifactsDir, 'counterfactual_weights_platt.json'), 'utf-8')) as CounterfactualWeights;
  const manifestRaw = JSON.parse(readFileSync(join(artifactsDir, 'per_schema_models', 'manifest.json'), 'utf-8'));
  const coldStartBench = manifestRaw.coldStartBenchN500;
  const manifest = manifestRaw.manifest as Array<any>;

  const heldOutSpecs = buildHeldOutZeroShotSpecs();
  const phase2Rows: any[] = [];
  const phase3Rows: any[] = [];
  const adapterRows: any[] = [];
  const transferGapRows: any[] = [];

  for (let sIdx = 0; sIdx < heldOutSpecs.length; sIdx++) {
    const spec = heldOutSpecs[sIdx];
    const studyJson = JSON.parse(readFileSync(join(artifactsDir, 'per_schema_study', `${spec.id}.json`), 'utf-8'));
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

      // Baseline N=0 Zero-Shot
      const zsRes = await evaluateModelOnSplit(env, pAnal, zsWeights, testQueries, outcomeCache, true);
      phase3Rows.push({
        schemaId: spec.id,
        label: spec.label,
        split: splitName,
        budget: 0,
        kind: 'zeroshot',
        trainWallS: 0,
        ...zsRes,
      });

      // Fresh N_train sweep (Phase 2)
      let fullN800HV = zsRes.hvNorm;
      for (const entry of manifest.filter((m) => m.schemaId === spec.id && m.split === splitName && m.kind === 'fresh')) {
        const w = JSON.parse(readFileSync(join(artifactsDir, 'per_schema_models', entry.modelFile), 'utf-8')) as CounterfactualWeights;
        const mRes = await evaluateModelOnSplit(env, pAnal, w, testQueries, outcomeCache, entry.budget === 800);
        if (entry.budget === 800) fullN800HV = mRes.hvNorm;
        phase2Rows.push({
          schemaId: spec.id,
          label: spec.label,
          split: splitName,
          budget: entry.budget,
          trainWallS: Number((entry.timings.totalModelMs / 1000).toFixed(2)),
          ...mRes,
        });
      }

      // Fine-tune N_fine sweep (Phase 3)
      for (const entry of manifest.filter((m) => m.schemaId === spec.id && m.split === splitName && m.kind === 'finetune')) {
        const w = JSON.parse(readFileSync(join(artifactsDir, 'per_schema_models', entry.modelFile), 'utf-8')) as CounterfactualWeights;
        const mRes = await evaluateModelOnSplit(env, pAnal, w, testQueries, outcomeCache, false);
        phase3Rows.push({
          schemaId: spec.id,
          label: spec.label,
          split: splitName,
          budget: entry.budget,
          kind: 'finetune',
          trainWallS: Number((entry.timings.totalModelMs / 1000).toFixed(2)),
          ...mRes,
        });
      }

      // Frozen-trunk + 325-param PerSchemaAdapter sweep (Phase 3B)
      adapterRows.push({
        schemaId: spec.id,
        label: spec.label,
        split: splitName,
        budget: 0,
        kind: 'zeroshot',
        trainWallS: 0,
        ...zsRes,
      });
      for (const entry of manifest.filter((m) => m.schemaId === spec.id && m.split === splitName && m.kind === 'adapter')) {
        const w = JSON.parse(readFileSync(join(artifactsDir, 'per_schema_models', entry.modelFile), 'utf-8')) as CounterfactualWeights;
        const mRes = await evaluateModelOnSplit(env, pAnal, w, testQueries, outcomeCache, entry.budget === 500);
        adapterRows.push({
          schemaId: spec.id,
          label: spec.label,
          split: splitName,
          budget: entry.budget,
          kind: 'adapter',
          trainWallS: Number((entry.timings.totalModelMs / 1000).toFixed(2)),
          ...mRes,
        });
      }

      // Transfer gap decomposition row (Phase 3.2)
      const diag = zsRes.diagnostics!;
      transferGapRows.push({
        schemaId: spec.id,
        label: spec.label,
        split: splitName,
        zeroShotHV: zsRes.hvNorm,
        fullTrainedHV800: fullN800HV,
        transferGapHV: Number((fullN800HV - zsRes.hvNorm).toFixed(4)),
        structuralMismatchSngpDist: diag.meanSngpProtoDist,
        latencyCurveMapePct: diag.latencyMapePct,
        selectivityWidthMapePct: diag.dbBytesMapePct,
        domCalibrationError: diag.domCalError,
      });

      console.log(
        `Evaluated ${spec.id} [${splitName}] | ZS_HV=${zsRes.hvNorm} -> Full800_HV=${fullN800HV} (gap=${(fullN800HV - zsRes.hvNorm).toFixed(3)})`
      );
    }

    await env.close();
  }

  // Correlations for Phase 3.2
  const gaps = transferGapRows.map((r) => r.transferGapHV);
  const gapCorrelations = {
    structuralMismatchR: pearsonR(transferGapRows.map((r) => r.structuralMismatchSngpDist), gaps),
    latencyCurveMapeR: pearsonR(transferGapRows.map((r) => r.latencyCurveMapePct), gaps),
    selectivityWidthMapeR: pearsonR(transferGapRows.map((r) => r.selectivityWidthMapePct), gaps),
    domCalibrationErrorR: pearsonR(transferGapRows.map((r) => r.domCalibrationError), gaps),
  };

  writeFileSync(
    join(resultsDir, 'phase4_indist_results.json'),
    JSON.stringify({ coldStartBenchN500: coldStartBench, trainingBudgetSweep: phase2Rows }, null, 2),
    'utf-8'
  );
  writeFileSync(
    join(resultsDir, 'phase5_transfer_results.json'),
    JSON.stringify({ fineTuneSweep: phase3Rows, adapterSweep: adapterRows, transferGapDecomposition: transferGapRows, gapCorrelations }, null, 2),
    'utf-8'
  );
  console.log('\nTransfer Gap Correlations vs transferGapHV:', gapCorrelations);
  console.log('Saved phase4_indist_results.json and phase5_transfer_results.json');
}

main().catch((err) => {
  console.error(err);
  process.exit(1);
});
