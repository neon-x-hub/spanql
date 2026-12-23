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
import { buildSchemaWorkload, HeterogeneousTestbedEnv } from '../../testbed/src/testbed-env.js';

const { resultsDir: RESULTS_DIR, artifactsDir: ARTIFACTS_DIR } = getMlDirs(import.meta.url);
const LAMBDAS = [1e-6, 1e-5, 3e-5, 5e-5, 1e-4, 3e-4, 1e-3];
// 41 log-spaced lambdas from 1e-7 to 1e-2 for quantifying Greedy's near-optimal window
const DENSE_LAMBDAS = Array.from({ length: 41 }, (_, i) => Number((10 ** (-7 + (i * 5) / 40)).toPrecision(4)));

function buildGreedy4Templates(
  greedyModes: EdgeActionMode[],
  features: ReturnType<typeof extractGraphFeatures>,
  costTable: CostPredictionTable
): EdgeActionMode[][] {
  const seen = new Set<string>();
  const out: EdgeActionMode[][] = [];
  const push = (modes: EdgeActionMode[]) => {
    const k = modes.join(',');
    if (seen.has(k)) return;
    if (evaluateEdgeModes(features, costTable, modes)) {
      seen.add(k);
      out.push(modes);
    }
  };
  push(greedyModes);
  // Template 2: No 1:N Prune (convert list PRUNE_JOIN -> CHAIN_TOP_DOWN)
  push(
    greedyModes.map((m, eIdx) => {
      const e = features.edges[eIdx];
      return m === 'PRUNE_JOIN' && e.isList ? 'CHAIN_TOP_DOWN' : m;
    })
  );
  // Template 3: Speculate unpruned chains
  push(greedyModes.map((m) => (m === 'CHAIN_TOP_DOWN' || m === 'CHAIN_BOTTOM_UP' ? 'SPECULATE_PARALLEL' : m)));
  // Template 4: Speculate all edges
  push(greedyModes.map(() => 'SPECULATE_PARALLEL'));
  return out;
}

/**
 * Fix B latency-first safe heuristic fallback: only speculates unpruned chain edges
 * that cross heterogeneous backing stores (avoiding H1 pool contention) when
 * analytical predicted J_lambda improves by >= 14%.
 */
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

interface Point2D {
  ms: number;
  kb: number;
  modes?: string;
}

/**
 * Computes exact 2D dominated Hypervolume relative to reference point (refMs, refKb).
 * Higher HV = closer to ideal (0, 0) and broader Pareto coverage.
 */
function computeHypervolume2D(points: Point2D[], refMs: number, refKb: number): number {
  const valid = points
    .filter((p) => p.ms < refMs && p.kb < refKb)
    .sort((a, b) => a.ms - b.ms || a.kb - b.kb);
  if (valid.length === 0) return 0;

  // Keep only non-dominated front sorted by ascending ms (descending kb)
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
    const width = Math.max(0, refMs - p.ms);
    const height = Math.max(0, prevKb - p.kb);
    hv += width * height;
    prevKb = p.kb;
  }
  return hv / (refMs * refKb);
}

function minDistToFront(p: Point2D, front: Point2D[], gMs: number, gKb: number): { dist: number; latRatio: number; kbRatio: number } {
  let bestDist = Infinity;
  let bestLatR = 1.0;
  let bestKbR = 1.0;
  for (const o of front) {
    const dt = Math.max(0, (p.ms - o.ms) / Math.max(0.5, gMs));
    const db = Math.max(0, (p.kb - o.kb) / Math.max(1.0, gKb));
    const d = Math.sqrt(dt * dt + db * db);
    if (d < bestDist) {
      bestDist = d;
      bestLatR = p.ms / Math.max(0.5, o.ms);
      bestKbR = p.kb / Math.max(0.5, o.kb);
    }
  }
  return { dist: bestDist, latRatio: bestLatR, kbRatio: bestKbR };
}

async function main() {
  const weights = JSON.parse(readFileSync(join(ARTIFACTS_DIR, 'counterfactual_weights.json'), 'utf-8')) as CounterfactualWeights;
  const weightsPlatt = JSON.parse(readFileSync(join(ARTIFACTS_DIR, 'counterfactual_weights_platt.json'), 'utf-8')) as CounterfactualWeights;

  const heldOutSpecs = buildHeldOutZeroShotSpecs();
  const perSchemaResults: any[] = [];
  const safeGateResults: any[] = [];

  // Aggregate lambda table across all 36 queries
  const aggByLambda = LAMBDAS.map((lam) => ({
    lambda: lam,
    greedyJ: 0,
    greedy3TplJ: 0,
    heftJ: 0,
    analLinJ: 0,
    zeroShotJ: 0,
    safeStrictJ: 0,
    safeSlaJ: 0,
    oracleJ: 0,
    greedyMs: 0,
    greedy3TplMs: 0,
    zeroShotMs: 0,
    safeSlaMs: 0,
    oracleMs: 0,
    greedyKB: 0,
    greedy3TplKB: 0,
    zeroShotKB: 0,
    safeSlaKB: 0,
    oracleKB: 0,
    zsWithin5PctOracleCount: 0,
    zsWithin10PctOracleCount: 0,
    greedyWithin5PctOracleCount: 0,
    greedyWithin10PctOracleCount: 0,
    zsBeatsGreedyJCount: 0,
    // SafeGate Strict (P>=0.95) decomposition
    sgStrictDeployCount: 0,
    sgStrictDepGreedyJ: 0,
    sgStrictDepLearnedJ: 0,
    sgStrictRegrStrict: 0,
    sgStrictRegrJ: 0,
    // SafeGate-SLA decomposition
    sgSlaDeployCount: 0,
    sgSlaDepGreedyJ: 0,
    sgSlaDepLearnedJ: 0,
    sgSlaRegrStrict: 0,
    sgSlaRegrJ: 0,
    totalPairs: 0,
    // Symmetric No-SFMP ablation totals
    greedyNoSfJ: 0,
    analNoSfJ: 0,
    zeroShotNoSfJ: 0,
    greedyNoSfMs: 0,
    analNoSfMs: 0,
    zeroShotNoSfMs: 0,
    greedyNoSfKB: 0,
    analNoSfKB: 0,
    zeroShotNoSfKB: 0,
  }));

  const denseWindow = DENSE_LAMBDAS.map((lam) => ({
    lambda: lam,
    greedyJ: 0,
    oracleJ: 0,
    zsFixedBalJ: 0,
    perSchema: {} as Record<string, { greedyJ: number; oracleJ: number; greedyMs: number; greedyKB: number; oracleMs: number; oracleKB: number }>,
  }));

  // Per-query distinct modes deployed by SafeGate across LAMBDAS
  const allSafeStrictDistinct: number[] = [];
  const allSafeSlaDistinct: number[] = [];

  let totalQueries = 0;
  let greedyInSearchSpaceCount = 0;

  console.log('\n=== Phase 3D: Cross-Schema Lambda-Sweep, Pareto HV & SLA Coverage ===');
  for (let sIdx = 0; sIdx < heldOutSpecs.length; sIdx++) {
    const spec = heldOutSpecs[sIdx];
    const env = await HeterogeneousTestbedEnv.create(spec, 1000 + sIdx * 111);
    const workload = buildSchemaWorkload(spec, env.db);

    const pHeft = new AdaptiveQueryPlanner({
      schemaGraph: env.schemaGraph,
      strategy: 'heft_analytical',
      sfMap: env.sfMap,
      profilerOptions: { warmupSamplesPerEntity: 3, explicitStoreMap: env.getExplicitStoreMap() },
    });
    const pAnal = new AdaptiveQueryPlanner({
      schemaGraph: env.schemaGraph,
      strategy: 'analytical_linear',
      sfMap: env.sfMap,
      profilerOptions: { warmupSamplesPerEntity: 3, explicitStoreMap: env.getExplicitStoreMap() },
    });
    const pZS = new AdaptiveQueryPlanner({
      schemaGraph: env.schemaGraph,
      strategy: 'learned_zeroshot',
      sfMap: env.sfMap,
      counterfactualWeights: weights,
      fallbackTarget: 'greedy',
      greedySfMap: env.sfMap,
      dominanceThreshold: 0.0, // Pure Pareto traversal across lambda
      uncertaintyThreshold: Math.max(weights.uncertaintyThreshold * 1.45, 0.40),
      banditOptions: { algorithm: 'none' },
      profilerOptions: { warmupSamplesPerEntity: 3, explicitStoreMap: env.getExplicitStoreMap() },
    });
    const pSafe50 = new AdaptiveQueryPlanner({
      schemaGraph: env.schemaGraph,
      strategy: 'learned_zeroshot',
      sfMap: env.sfMap,
      counterfactualWeights: weightsPlatt,
      fallbackTarget: 'greedy',
      greedySfMap: env.sfMap,
      dominanceThreshold: 0.50,
      uncertaintyThreshold: Math.max(weightsPlatt.uncertaintyThreshold * 1.45, 0.40),
      banditOptions: { algorithm: 'none' },
      profilerOptions: { warmupSamplesPerEntity: 3, explicitStoreMap: env.getExplicitStoreMap() },
    });
    const pSafe95 = new AdaptiveQueryPlanner({
      schemaGraph: env.schemaGraph,
      strategy: 'learned_zeroshot',
      sfMap: env.sfMap,
      counterfactualWeights: weightsPlatt,
      fallbackTarget: 'greedy',
      greedySfMap: env.sfMap,
      dominanceThreshold: 0.95,
      uncertaintyThreshold: Math.max(weightsPlatt.uncertaintyThreshold * 1.45, 0.40),
      banditOptions: { algorithm: 'none' },
      profilerOptions: { warmupSamplesPerEntity: 3, explicitStoreMap: env.getExplicitStoreMap() },
    });
    const pAnalNoSf = new AdaptiveQueryPlanner({
      schemaGraph: env.schemaGraph,
      strategy: 'analytical_linear',
      useSfmpFeatures: false,
      profilerOptions: { warmupSamplesPerEntity: 3, explicitStoreMap: env.getExplicitStoreMap() },
    });
    const pZSNoSf = new AdaptiveQueryPlanner({
      schemaGraph: env.schemaGraph,
      strategy: 'learned_zeroshot',
      useSfmpFeatures: false,
      counterfactualWeights: weights,
      fallbackTarget: 'greedy',
      dominanceThreshold: 0.0,
      uncertaintyThreshold: Math.max(weights.uncertaintyThreshold * 1.45, 0.40),
      banditOptions: { algorithm: 'none' },
      profilerOptions: { warmupSamplesPerEntity: 3, explicitStoreMap: env.getExplicitStoreMap() },
    });

    // Warm up all entities cleanly
    for (let i = 0; i < 54; i++) {
      const q = workload[i % workload.length];
      await env.runWithAdaptive(q, pHeft);
      await env.runWithAdaptive(q, pAnal);
      await env.runWithAdaptive(q, pZS);
      await env.runWithAdaptive(q, pSafe50);
      await env.runWithAdaptive(q, pSafe95);
      await env.runWithAdaptive(q, pAnalNoSf);
      await env.runWithAdaptive(q, pZSNoSf);
    }

    const schemaLamStats = LAMBDAS.map((lam) => ({
      lambda: lam,
      greedyMs: 0,
      greedyKB: 0,
      heftMs: 0,
      heftKB: 0,
      greedy3TplMs: 0,
      greedy3TplKB: 0,
      analLinMs: 0,
      analLinKB: 0,
      zeroShotMs: 0,
      zeroShotKB: 0,
      safeSlaMs: 0,
      safeSlaKB: 0,
      oracleMs: 0,
      oracleKB: 0,
      zsBeatsGreedyJ: 0,
      zsWithin5Pct: 0,
      zsWithin10Pct: 0,
      greedyWithin5Pct: 0,
      greedyWithin10Pct: 0,
    }));

    const hvGreedyList: number[] = [];
    const hvAnalList: number[] = [];
    const hvZSList: number[] = [];
    const hvOracleList: number[] = [];
    const distinctZSPtsPerQuery: number[] = [];
    const distinctAnalPtsPerQuery: number[] = [];
    const distinctOraPtsPerQuery: number[] = [];
    const distinctSafeSlaPtsPerQuery: number[] = [];
    const numEdgesPerQuery: number[] = [];
    const numCandPerQuery: number[] = [];
    const oraFrontSizePerQuery: number[] = [];
    const undominatedRateList: number[] = [];
    const distToFrontZS: number[] = [];
    const distToFrontGreedy: number[] = [];

    // SafeGate counters at balanced lambda = 5e-5
    let sgGreedyMs = 0, sgGreedyKB = 0;
    let sg50Ms = 0, sg50KB = 0, sg50Regr = 0, sg50Strict = 0, sg50Fallback = 0;
    let sg95Ms = 0, sg95KB = 0, sg95Regr = 0, sg95Strict = 0, sg95Fallback = 0;

    for (const q of workload) {
      totalQueries += 1;
      // Verify Greedy edgeModes is inside valid search space
      const enc = env.browser.encodeQueryParams(q.dsl);
      const qRoot = env.decoder.decodeRequest(enc);
      const qFeatAnal = extractGraphFeatures(qRoot, env.schemaGraph, pAnal.profiler, env.sfMap);
      const qFeat = extractGraphFeatures(qRoot, env.schemaGraph, pZS.profiler, env.sfMap);
      const ctDummy = pAnal['analyticalLinear'].predictCostTable(qFeatAnal, pAnal.profiler);
      const greedyCand = evaluateGreedyFallbackCandidate(qRoot, env.schemaGraph, env.sfMap, qFeat, ctDummy);
      if (evaluateEdgeModes(qFeat, ctDummy, greedyCand.edgeModes) !== null) {
        greedyInSearchSpaceCount += 1;
      }

      // Measure Greedy (+SFMP), Greedy (No-SFMP), & HEFT (+SFMP) (2 iters each)
      let gMs = 0, gBytes = 0, gNoSfMs = 0, gNoSfBytes = 0, hMs = 0, hBytes = 0;
      for (let it = 0; it < 2; it++) {
        const rg = await env.runWithGreedy(q, true);
        const rgn = await env.runWithGreedy(q, false);
        const rh = await env.runWithAdaptive(q, pHeft, { mode: 'balanced' }, { observe: false });
        gMs += rg.wallMs;
        gBytes += rg.dbBytesRead;
        gNoSfMs += rgn.wallMs;
        gNoSfBytes += rgn.dbBytesRead;
        hMs += rh.wallMs;
        hBytes += rh.dbBytesRead;
      }
      gMs /= 2;
      const gKb = gBytes / 2 / 1024;
      gNoSfMs /= 2;
      const gNoSfKb = gNoSfBytes / 2 / 1024;
      hMs /= 2;
      const hKb = hBytes / 2 / 1024;

      // Measure Empirical Oracle Front & per-lambda winners
      const oracle = await env.runEmpiricalOracle(q, 64, 2);
      const oraFront: Point2D[] = oracle.empiricalParetoFront.map((p) => ({
        ms: p.wallMs,
        kb: p.dbBytesRead / 1024,
        modes: p.edgeModes.join(','),
      }));

      numEdgesPerQuery.push(qFeat.edges.length);
      numCandPerQuery.push(oracle.allOutcomes.length);
      oraFrontSizePerQuery.push(oraFront.length);

      // Deduplicate mode sweeps so we only execute unique edge-mode assignments once!
      const modeExecCache = new Map<string, Point2D>();
      const greedyModesKey = greedyCand.edgeModes.join(',');
      modeExecCache.set(greedyModesKey, { ms: gMs, kb: gKb, modes: greedyModesKey });

      const getOrRunModes = async (modes: EdgeActionMode[]): Promise<Point2D & { modesKey: string }> => {
        const key = modes.join(',');
        if (modeExecCache.has(key)) {
          return { ...modeExecCache.get(key)!, modesKey: key };
        }
        const matchOra = oracle.allOutcomes.find((o) => o.edgeModes.join(',') === key);
        if (matchOra) {
          const pt = { ms: matchOra.wallMs, kb: matchOra.dbBytesRead / 1024, modes: key };
          modeExecCache.set(key, pt);
          return { ...pt, modesKey: key };
        }
        const r = await env.measureEdgeModes(q, modes, 2);
        const pt = { ms: r.wallMs, kb: r.dbBytesRead / 1024, modes: key };
        modeExecCache.set(key, pt);
        return { ...pt, modesKey: key };
      };

      const runModesCached = async (
        planner: AdaptiveQueryPlanner,
        lam: number
      ): Promise<Point2D & { modesKey: string; planRes: ReturnType<AdaptiveQueryPlanner['generatePlan']> }> => {
        const planRes = planner.generatePlan(env.decoder.decodeRequest(enc), {
          mode: 'balanced',
          ioWeightLambda: lam,
        });
        const pt = await getOrRunModes(planRes.chosen.edgeModes);
        return { ...pt, planRes };
      };

      const g3Templates = buildGreedy4Templates(greedyCand.edgeModes, qFeat, ctDummy);
      const zsCostTable = pSafe95['counterfactualModel']!.predictCostTable(qFeat, pSafe95.profiler);
      const zsGreedyPred = evaluateGreedyFallbackCandidate(qRoot, env.schemaGraph, env.sfMap, qFeat, zsCostTable);
      const uncThresh95 = Math.max(weightsPlatt.uncertaintyThreshold * 1.45, 0.40);

      // Measure lambda-insensitive ZeroShot(5e-5) for dense window comparison
      const zsFixedBalPt = await runModesCached(pZS, 5e-5);
      for (const dw of denseWindow) {
        const oBestD = oracle.bestForLambda(dw.lambda);
        const lB = dw.lambda * 1024;
        const jG = gMs + lB * gKb;
        const jO = oBestD.wallMs + lB * (oBestD.dbBytesRead / 1024);
        const jZF = zsFixedBalPt.ms + lB * zsFixedBalPt.kb;
        dw.greedyJ += jG;
        dw.oracleJ += jO;
        dw.zsFixedBalJ += jZF;
        if (!dw.perSchema[spec.id]) {
          dw.perSchema[spec.id] = { greedyJ: 0, oracleJ: 0, greedyMs: 0, greedyKB: 0, oracleMs: 0, oracleKB: 0 };
        }
        const ps = dw.perSchema[spec.id];
        ps.greedyJ += jG;
        ps.oracleJ += jO;
        ps.greedyMs += gMs;
        ps.greedyKB += gKb;
        ps.oracleMs += oBestD.wallMs;
        ps.oracleKB += oBestD.dbBytesRead / 1024;
      }

      const zsPoints: Point2D[] = [];
      const analPoints: Point2D[] = [];
      const zsNoSfPoints: Point2D[] = [];
      const analNoSfPoints: Point2D[] = [];
      const zsModeSet = new Set<string>();
      const analModeSet = new Set<string>();
      const oraModeSet = new Set<string>();
      const safeStrictModeSet = new Set<string>();
      const safeSlaModeSet = new Set<string>();

      for (let li = 0; li < LAMBDAS.length; li++) {
        const lam = LAMBDAS[li];
        const lamBytes = lam * 1024; // scale to ms + lamBytes * kb
        const ptA = await runModesCached(pAnal, lam);
        const ptZ = await runModesCached(pZS, lam);
        const pt95 = await runModesCached(pSafe95, lam);
        const ptANoSf = await runModesCached(pAnalNoSf, lam);
        const ptZNoSf = await runModesCached(pZSNoSf, lam);

        // 4-Template Lambda-Tuned Greedy heuristic (Analytical cost evaluation over greedy templates)
        let bestTModes = g3Templates[0];
        let bestTScor = Infinity;
        for (const tModes of g3Templates) {
          const ev = evaluateEdgeModes(qFeat, ctDummy, tModes);
          if (ev) {
            const sc = ev.predictedExecMs + ev.predictedStitchMs + lam * ev.predictedDbBytes;
            if (sc < bestTScor) {
              bestTScor = sc;
              bestTModes = tModes;
            }
          }
        }
        const ptG3T = await getOrRunModes(bestTModes);

        // Fix A + Fix B: H1-aware SafeGate-SLA + Cross-Store Safe-Greedy fallback at latency-first lambda < 3e-5
        const resZS95 = pt95.planRes;
        const chosenZS = ptZ.planRes.chosen;
        const useLatFallback = lam < 3e-5;
        const safeLatModes = useLatFallback
          ? selectSafeGreedyLatFallback(greedyCand.edgeModes, qFeatAnal, ctDummy, lam)
          : greedyCand.edgeModes;
        const fallbackModes = safeLatModes;
        const ptFallback = await getOrRunModes(fallbackModes);

        const sameStoreNodes = new Set<number>();
        for (const [u, v] of qFeat.sameStorePairs) {
          sameStoreNodes.add(u);
          sameStoreNodes.add(v);
        }
        let specOnSameStore = false;
        let hasHighVar = false;
        let overridesPruneToSpec = false;
        for (let e = 0; e < qFeat.edges.length; e++) {
          const edge = qFeat.edges[e];
          const pIdx = qFeat.nodeIndexById.get(edge.parent.node_id)!;
          const cIdx = qFeat.nodeIndexById.get(edge.child.node_id)!;
          if (chosenZS.edgeModes[e] === 'SPECULATE_PARALLEL' && (sameStoreNodes.has(pIdx) || sameStoreNodes.has(cIdx))) {
            specOnSameStore = true;
          }
          if (greedyCand.edgeModes[e] === 'PRUNE_JOIN' && chosenZS.edgeModes[e] !== 'PRUNE_JOIN') {
            overridesPruneToSpec = true;
          }
          const stP = pSafe95.profiler.getEntitySnapshot(edge.parent.type);
          const stC = pSafe95.profiler.getEntitySnapshot(edge.child.type);
          if (
            stP.ewmaContentionSlopeMs > 0.5 ||
            stC.ewmaContentionSlopeMs > 0.5 ||
            stP.ewmaRowsVar > 1.5 ||
            stC.ewmaRowsVar > 1.5
          ) {
            hasHighVar = true;
          }
        }

        const sameAsFallback =
          chosenZS.edgeModes.length === fallbackModes.length &&
          chosenZS.edgeModes.every((m, idx) => m === fallbackModes[idx]);

        let ptSafeSla: Point2D & { modesKey: string } = ptFallback;
        let slaDeployedLearned = false;
        if (!sameAsFallback && !resZS95.abstainedToAnalytical && resZS95.epistemicUncertainty <= uncThresh95) {
          const tL = chosenZS.predictedTotalMs;
          const bL = chosenZS.predictedDbBytes;
          const fbEval = useLatFallback ? evaluateEdgeModes(qFeat, zsCostTable, fallbackModes) : null;
          const tF = fbEval ? fbEval.predictedExecMs + fbEval.predictedStitchMs : zsGreedyPred.predictedTotalMs;
          const bF = fbEval ? fbEval.predictedDbBytes : zsGreedyPred.predictedDbBytes;
          const scoreL = tL + lam * bL;
          const scoreF = tF + lam * bF;
          const relUnc = Math.min(1.0, resZS95.epistemicUncertainty / Math.max(1e-6, uncThresh95));
          const fallbackPredBetter = tF <= tL && bF <= bL && (tF < tL || bF < bL);
          const baseMargin = 0.14 + 0.06 * relUnc;
          // Fix A: H1 contention penalty factor=2.0 when speculating across shared-store edges
          const h1Factor = specOnSameStore ? (hasHighVar ? 2.0 : 1.75) : 1.0;
          const reqMargin = baseMargin * h1Factor;
          const strictDomPass = !resZS95.abstainedToGreedy && pt95.modesKey !== greedyModesKey && scoreL < scoreF;
          const scalarPass =
            !fallbackPredBetter &&
            scoreL < scoreF * (1.0 - reqMargin) &&
            (lam >= 3e-5 || (!specOnSameStore && !overridesPruneToSpec));
          if (strictDomPass || scalarPass) {
            ptSafeSla = ptZ;
            slaDeployedLearned = true;
          }
        }
        const slaDeployedNonGreedy = ptSafeSla.modesKey !== greedyModesKey;
        const strictDeployed = !pt95.planRes.abstainedToGreedy && pt95.modesKey !== greedyModesKey;

        const oBest = oracle.bestForLambda(lam);
        const oMs = oBest.wallMs;
        const oKb = oBest.dbBytesRead / 1024;
        oraModeSet.add(oBest.edgeModes.join(','));

        zsPoints.push(ptZ);
        analPoints.push(ptA);
        zsNoSfPoints.push(ptZNoSf);
        analNoSfPoints.push(ptANoSf);
        zsModeSet.add(ptZ.modesKey);
        analModeSet.add(ptA.modesKey);
        safeStrictModeSet.add(pt95.modesKey);
        safeSlaModeSet.add(ptSafeSla.modesKey);

        const jG = gMs + lamBytes * gKb;
        const jG3T = ptG3T.ms + lamBytes * ptG3T.kb;
        const jH = hMs + lamBytes * hKb;
        const jA = ptA.ms + lamBytes * ptA.kb;
        const jZ = ptZ.ms + lamBytes * ptZ.kb;
        const j95 = pt95.ms + lamBytes * pt95.kb;
        const jSla = ptSafeSla.ms + lamBytes * ptSafeSla.kb;
        const jO = oMs + lamBytes * oKb;

        const sl = schemaLamStats[li];
        sl.greedyMs += gMs;
        sl.greedyKB += gKb;
        sl.heftMs += hMs;
        sl.heftKB += hKb;
        sl.greedy3TplMs += ptG3T.ms;
        sl.greedy3TplKB += ptG3T.kb;
        sl.analLinMs += ptA.ms;
        sl.analLinKB += ptA.kb;
        sl.zeroShotMs += ptZ.ms;
        sl.zeroShotKB += ptZ.kb;
        sl.safeSlaMs += ptSafeSla.ms;
        sl.safeSlaKB += ptSafeSla.kb;
        sl.oracleMs += oMs;
        sl.oracleKB += oKb;
        if (jZ < jG - 1e-6) sl.zsBeatsGreedyJ += 1;
        if (jZ <= jO * 1.05) sl.zsWithin5Pct += 1;
        if (jZ <= jO * 1.10) sl.zsWithin10Pct += 1;
        if (jG <= jO * 1.05) sl.greedyWithin5Pct += 1;
        if (jG <= jO * 1.10) sl.greedyWithin10Pct += 1;

        const al = aggByLambda[li];
        al.greedyJ += jG;
        al.greedy3TplJ += jG3T;
        al.heftJ += jH;
        al.analLinJ += jA;
        al.zeroShotJ += jZ;
        al.safeStrictJ += j95;
        al.safeSlaJ += jSla;
        al.oracleJ += jO;
        al.greedyMs += gMs;
        al.greedy3TplMs += ptG3T.ms;
        al.zeroShotMs += ptZ.ms;
        al.safeSlaMs += ptSafeSla.ms;
        al.oracleMs += oMs;
        al.greedyKB += gKb;
        al.greedy3TplKB += ptG3T.kb;
        al.zeroShotKB += ptZ.kb;
        al.safeSlaKB += ptSafeSla.kb;
        al.oracleKB += oKb;
        al.greedyNoSfJ += gNoSfMs + lamBytes * gNoSfKb;
        al.analNoSfJ += ptANoSf.ms + lamBytes * ptANoSf.kb;
        al.zeroShotNoSfJ += ptZNoSf.ms + lamBytes * ptZNoSf.kb;
        al.greedyNoSfMs += gNoSfMs;
        al.analNoSfMs += ptANoSf.ms;
        al.zeroShotNoSfMs += ptZNoSf.ms;
        al.greedyNoSfKB += gNoSfKb;
        al.analNoSfKB += ptANoSf.kb;
        al.zeroShotNoSfKB += ptZNoSf.kb;
        if (jZ < jG - 1e-6) al.zsBeatsGreedyJCount += 1;
        if (jZ <= jO * 1.05) al.zsWithin5PctOracleCount += 1;
        if (jZ <= jO * 1.10) al.zsWithin10PctOracleCount += 1;
        if (jG <= jO * 1.05) al.greedyWithin5PctOracleCount += 1;
        if (jG <= jO * 1.10) al.greedyWithin10PctOracleCount += 1;

        if (strictDeployed) {
          al.sgStrictDeployCount += 1;
          al.sgStrictDepGreedyJ += jG;
          al.sgStrictDepLearnedJ += j95;
        }
        if (gMs < pt95.ms * 0.96 && gKb < pt95.kb * 0.96) al.sgStrictRegrStrict += 1;
        if (j95 > jG * 1.04) al.sgStrictRegrJ += 1;

        if (slaDeployedNonGreedy) {
          al.sgSlaDeployCount += 1;
          al.sgSlaDepGreedyJ += jG;
          al.sgSlaDepLearnedJ += jSla;
        }
        if (gMs < ptSafeSla.ms * 0.96 && gKb < ptSafeSla.kb * 0.96) al.sgSlaRegrStrict += 1;
        if (jSla > jG * 1.04) al.sgSlaRegrJ += 1;
        al.totalPairs += 1;

        // Pareto undominated vs Greedy check
        const greedyStrictDomZS = gMs < ptZ.ms * 0.96 && gKb < ptZ.kb * 0.96;
        undominatedRateList.push(greedyStrictDomZS ? 0 : 1);

        distToFrontZS.push(minDistToFront(ptZ, oraFront, gMs, gKb).dist);
      }
      distToFrontGreedy.push(minDistToFront({ ms: gMs, kb: gKb }, oraFront, gMs, gKb).dist);
      distinctZSPtsPerQuery.push(zsModeSet.size);
      distinctAnalPtsPerQuery.push(analModeSet.size);
      distinctOraPtsPerQuery.push(oraModeSet.size);
      distinctSafeSlaPtsPerQuery.push(safeSlaModeSet.size);
      allSafeStrictDistinct.push(safeStrictModeSet.size);
      allSafeSlaDistinct.push(safeSlaModeSet.size);

      // Compute normalized query-level Hypervolume (reference = 1.25x worst observed point)
      const allQ = [...oraFront, ...zsPoints, ...analPoints, { ms: gMs, kb: gKb }, { ms: hMs, kb: hKb }];
      const refMs = Math.max(...allQ.map((x) => x.ms)) * 1.25;
      const refKb = Math.max(...allQ.map((x) => x.kb), 1.0) * 1.25;
      hvGreedyList.push(computeHypervolume2D([{ ms: gMs, kb: gKb }], refMs, refKb));
      hvAnalList.push(computeHypervolume2D(analPoints, refMs, refKb));
      hvZSList.push(computeHypervolume2D(zsPoints, refMs, refKb));
      hvOracleList.push(computeHypervolume2D(oraFront, refMs, refKb));

      // SafeGate audit at balanced lambda = 5e-5 (Platt calibrated th=0.50 & th=0.95)
      const r50 = await env.runWithAdaptive(q, pSafe50, { mode: 'balanced', ioWeightLambda: 5e-5 }, { observe: false });
      const r95 = await env.runWithAdaptive(q, pSafe95, { mode: 'balanced', ioWeightLambda: 5e-5 }, { observe: false });
      const r50Kb = r50.dbBytesRead / 1024;
      const r95Kb = r95.dbBytesRead / 1024;

      sgGreedyMs += gMs; sgGreedyKB += gKb;
      sg50Ms += r50.wallMs; sg50KB += r50Kb;
      if (r50.planResult?.abstainedToGreedy) sg50Fallback += 1;
      if (gMs < r50.wallMs * 0.96 && gKb < r50Kb * 0.96) sg50Regr += 1;
      if (r50.wallMs < gMs && r50Kb < gKb) sg50Strict += 1;

      sg95Ms += r95.wallMs; sg95KB += r95Kb;
      if (r95.planResult?.abstainedToGreedy) sg95Fallback += 1;
      if (gMs < r95.wallMs * 0.96 && gKb < r95Kb * 0.96) sg95Regr += 1;
      if (r95.wallMs < gMs && r95Kb < gKb) sg95Strict += 1;
    }

    await env.close();

    const mean = (xs: number[]) => xs.reduce((a, b) => a + b, 0) / Math.max(1, xs.length);
    const hvO = mean(hvOracleList);
    const hvG = mean(hvGreedyList);
    const hvA = mean(hvAnalList);
    const hvZ = mean(hvZSList);
    const nQ = workload.length;

    perSchemaResults.push({
      schemaId: spec.id,
      label: spec.label,
      meanGreedyHVNorm: Number((hvG / hvO).toFixed(4)),
      meanAnalHVNorm: Number((hvA / hvO).toFixed(4)),
      meanZeroShotHVNorm: Number((hvZ / hvO).toFixed(4)),
      hvGainOverGreedyPct: Number((((hvZ - hvG) / Math.max(1e-6, hvG)) * 100).toFixed(1)),
      meanDistinctZSPointsPerQuery: Number(mean(distinctZSPtsPerQuery).toFixed(2)),
      meanDistinctAnalPointsPerQuery: Number(mean(distinctAnalPtsPerQuery).toFixed(2)),
      meanDistinctOraPointsPerQuery: Number(mean(distinctOraPtsPerQuery).toFixed(2)),
      meanDistinctSafeSlaPointsPerQuery: Number(mean(distinctSafeSlaPtsPerQuery).toFixed(2)),
      diversityAudit: {
        meanEdges: Number(mean(numEdgesPerQuery).toFixed(2)),
        meanValidCandidates: Number(mean(numCandPerQuery).toFixed(1)),
        meanOracleFrontSize: Number(mean(oraFrontSizePerQuery).toFixed(2)),
      },
      undominatedByGreedyPct: Number((mean(undominatedRateList) * 100).toFixed(1)),
      meanDistToParetoFrontZS: Number(mean(distToFrontZS).toFixed(3)),
      meanDistToParetoFrontGreedy: Number(mean(distToFrontGreedy).toFixed(3)),
      oracleDenseCurve: denseWindow.map((dw) => ({
        lambda: dw.lambda,
        ms: Number((dw.perSchema[spec.id]?.oracleMs ?? 0).toFixed(1)),
        kb: Number((dw.perSchema[spec.id]?.oracleKB ?? 0).toFixed(1)),
        greedyExcessOverOraclePct: Number(
          (
            (((dw.perSchema[spec.id]?.greedyJ ?? 0) - (dw.perSchema[spec.id]?.oracleJ ?? 1)) /
              Math.max(1e-6, dw.perSchema[spec.id]?.oracleJ ?? 1)) *
            100
          ).toFixed(1)
        ),
      })),
      byLambda: schemaLamStats.map((sl) => {
        const lB = sl.lambda * 1024;
        const jG = sl.greedyMs + lB * sl.greedyKB;
        const jG3 = sl.greedy3TplMs + lB * sl.greedy3TplKB;
        const jH = sl.heftMs + lB * sl.heftKB;
        const jA = sl.analLinMs + lB * sl.analLinKB;
        const jZ = sl.zeroShotMs + lB * sl.zeroShotKB;
        const jSla = sl.safeSlaMs + lB * sl.safeSlaKB;
        const jO = sl.oracleMs + lB * sl.oracleKB;
        return {
          lambda: sl.lambda,
          greedyJ: Number(jG.toFixed(1)),
          greedy3TplJ: Number(jG3.toFixed(1)),
          heftJ: Number(jH.toFixed(1)),
          analLinJ: Number(jA.toFixed(1)),
          zeroShotJ: Number(jZ.toFixed(1)),
          safeSlaJ: Number(jSla.toFixed(1)),
          oracleJ: Number(jO.toFixed(1)),
          greedyGapVsOraclePct: Number((((jG - jO) / jG) * 100).toFixed(1)),
          zsGapVsGreedyPct: Number((((jG - jZ) / jG) * 100).toFixed(1)), // positive = ZS wins!
          zsWithin5PctOraclePct: Number(((sl.zsWithin5Pct / nQ) * 100).toFixed(1)),
          zsWithin10PctOraclePct: Number(((sl.zsWithin10Pct / nQ) * 100).toFixed(1)),
          greedyWithin5PctOraclePct: Number(((sl.greedyWithin5Pct / nQ) * 100).toFixed(1)),
          greedyWithin10PctOraclePct: Number(((sl.greedyWithin10Pct / nQ) * 100).toFixed(1)),
          greedyMs: Number(sl.greedyMs.toFixed(1)),
          heftMs: Number(sl.heftMs.toFixed(1)),
          greedy3TplMs: Number(sl.greedy3TplMs.toFixed(1)),
          analLinMs: Number(sl.analLinMs.toFixed(1)),
          zeroShotMs: Number(sl.zeroShotMs.toFixed(1)),
          safeSlaMs: Number(sl.safeSlaMs.toFixed(1)),
          oracleMs: Number(sl.oracleMs.toFixed(1)),
          greedyKB: Number(sl.greedyKB.toFixed(1)),
          heftKB: Number(sl.heftKB.toFixed(1)),
          greedy3TplKB: Number(sl.greedy3TplKB.toFixed(1)),
          analLinKB: Number(sl.analLinKB.toFixed(1)),
          zeroShotKB: Number(sl.zeroShotKB.toFixed(1)),
          safeSlaKB: Number(sl.safeSlaKB.toFixed(1)),
          oracleKB: Number(sl.oracleKB.toFixed(1)),
        };
      }),
    });

    safeGateResults.push({
      schema: spec.label,
      greedyMs: Number(sgGreedyMs.toFixed(1)),
      greedyKB: Number(sgGreedyKB.toFixed(1)),
      platt50Ms: Number(sg50Ms.toFixed(1)),
      platt50KB: Number(sg50KB.toFixed(1)),
      platt50FallbackPct: Number(((sg50Fallback / nQ) * 100).toFixed(1)),
      platt50StrictDomPct: Number(((sg50Strict / nQ) * 100).toFixed(1)),
      platt50RegrPct: Number(((sg50Regr / nQ) * 100).toFixed(1)),
      platt95Ms: Number(sg95Ms.toFixed(1)),
      platt95KB: Number(sg95KB.toFixed(1)),
      platt95FallbackPct: Number(((sg95Fallback / nQ) * 100).toFixed(1)),
      platt95StrictDomPct: Number(((sg95Strict / nQ) * 100).toFixed(1)),
      platt95RegrPct: Number(((sg95Regr / nQ) * 100).toFixed(1)),
    });
  }

  const aggLambdaSummary = aggByLambda.map((a) => ({
    lambda: a.lambda,
    greedyTotalJ: Number(a.greedyJ.toFixed(1)),
    greedy3TplTotalJ: Number(a.greedy3TplJ.toFixed(1)),
    analLinTotalJ: Number(a.analLinJ.toFixed(1)),
    zeroShotTotalJ: Number(a.zeroShotJ.toFixed(1)),
    safeStrictTotalJ: Number(a.safeStrictJ.toFixed(1)),
    safeSlaTotalJ: Number(a.safeSlaJ.toFixed(1)),
    oracleTotalJ: Number(a.oracleJ.toFixed(1)),
    greedyVsOracleGapPct: Number((((a.greedyJ - a.oracleJ) / a.greedyJ) * 100).toFixed(1)),
    greedyExcessOverOraclePct: Number((((a.greedyJ - a.oracleJ) / Math.max(1e-6, a.oracleJ)) * 100).toFixed(1)),
    greedy3TplVsGreedyWinPct: Number((((a.greedyJ - a.greedy3TplJ) / a.greedyJ) * 100).toFixed(1)),
    zeroShotVsGreedyWinPct: Number((((a.greedyJ - a.zeroShotJ) / a.greedyJ) * 100).toFixed(1)),
    zeroShotVsGreedy3TplWinPct: Number((((a.greedy3TplJ - a.zeroShotJ) / a.greedy3TplJ) * 100).toFixed(1)),
    safeSlaVsGreedyWinPct: Number((((a.greedyJ - a.safeSlaJ) / a.greedyJ) * 100).toFixed(1)),
    zsWithin5PctOraclePct: Number(((a.zsWithin5PctOracleCount / a.totalPairs) * 100).toFixed(1)),
    zsWithin10PctOraclePct: Number(((a.zsWithin10PctOracleCount / a.totalPairs) * 100).toFixed(1)),
    greedyWithin5PctOraclePct: Number(((a.greedyWithin5PctOracleCount / a.totalPairs) * 100).toFixed(1)),
    greedyWithin10PctOraclePct: Number(((a.greedyWithin10PctOracleCount / a.totalPairs) * 100).toFixed(1)),
    zsBeatsGreedyJRatePct: Number(((a.zsBeatsGreedyJCount / a.totalPairs) * 100).toFixed(1)),
    greedyTotalMs: Number(a.greedyMs.toFixed(1)),
    zeroShotTotalMs: Number(a.zeroShotMs.toFixed(1)),
    safeSlaTotalMs: Number(a.safeSlaMs.toFixed(1)),
    greedyTotalKB: Number(a.greedyKB.toFixed(1)),
    zeroShotTotalKB: Number(a.zeroShotKB.toFixed(1)),
    safeSlaTotalKB: Number(a.safeSlaKB.toFixed(1)),
  }));

  const safeGateByLambdaSummary = aggByLambda.map((a) => ({
    lambda: a.lambda,
    strictDeployRatePct: Number(((a.sgStrictDeployCount / a.totalPairs) * 100).toFixed(1)),
    strictImproveOnDeployedPct:
      a.sgStrictDeployCount > 0
        ? Number((((a.sgStrictDepGreedyJ - a.sgStrictDepLearnedJ) / Math.max(1e-6, a.sgStrictDepGreedyJ)) * 100).toFixed(1))
        : null,
    strictOverallVsGreedyPct: Number((((a.greedyJ - a.safeStrictJ) / a.greedyJ) * 100).toFixed(1)),
    strictRegrStrictPct: Number(((a.sgStrictRegrStrict / a.totalPairs) * 100).toFixed(1)),
    strictRegrJPct: Number(((a.sgStrictRegrJ / a.totalPairs) * 100).toFixed(1)),
    slaDeployRatePct: Number(((a.sgSlaDeployCount / a.totalPairs) * 100).toFixed(1)),
    slaImproveOnDeployedPct:
      a.sgSlaDeployCount > 0
        ? Number((((a.sgSlaDepGreedyJ - a.sgSlaDepLearnedJ) / Math.max(1e-6, a.sgSlaDepGreedyJ)) * 100).toFixed(1))
        : null,
    slaOverallVsGreedyPct: Number((((a.greedyJ - a.safeSlaJ) / a.greedyJ) * 100).toFixed(1)),
    slaRegrStrictPct: Number(((a.sgSlaRegrStrict / a.totalPairs) * 100).toFixed(1)),
    slaRegrJPct: Number(((a.sgSlaRegrJ / a.totalPairs) * 100).toFixed(1)),
  }));

  const meanAll = (xs: number[]) => xs.reduce((a, b) => a + b, 0) / Math.max(1, xs.length);
  const paretoDiversitySummary = {
    meanDistinctSafeStrictPtsPerQuery: Number(meanAll(allSafeStrictDistinct).toFixed(2)),
    meanDistinctSafeSlaPtsPerQuery: Number(meanAll(allSafeSlaDistinct).toFixed(2)),
  };

  const greedyWindowCurve = denseWindow.map((dw) => ({
    lambda: dw.lambda,
    greedyTotalJ: Number(dw.greedyJ.toFixed(1)),
    oracleTotalJ: Number(dw.oracleJ.toFixed(1)),
    zsFixedBalTotalJ: Number(dw.zsFixedBalJ.toFixed(1)),
    greedyExcessOverOraclePct: Number((((dw.greedyJ - dw.oracleJ) / Math.max(1e-6, dw.oracleJ)) * 100).toFixed(2)),
    greedyVsOracleGapPct: Number((((dw.greedyJ - dw.oracleJ) / Math.max(1e-6, dw.greedyJ)) * 100).toFixed(2)),
    zsFixedExcessOverOraclePct: Number((((dw.zsFixedBalJ - dw.oracleJ) / Math.max(1e-6, dw.oracleJ)) * 100).toFixed(2)),
  }));
  const bestWinPt = greedyWindowCurve.reduce((b, cur) =>
    cur.greedyExcessOverOraclePct < b.greedyExcessOverOraclePct ? cur : b
  );
  const greedyNearOptimalWindowSummary = {
    bestLambda: bestWinPt.lambda,
    minExcessOverOraclePct: bestWinPt.greedyExcessOverOraclePct,
    within5PtsOfMinCount: greedyWindowCurve.filter(
      (p) => p.greedyExcessOverOraclePct <= bestWinPt.greedyExcessOverOraclePct + 5.0
    ).length,
    within5PtsOfMinLambdas: greedyWindowCurve
      .filter((p) => p.greedyExcessOverOraclePct <= bestWinPt.greedyExcessOverOraclePct + 5.0)
      .map((p) => p.lambda),
    within35PctExcessLambdas: greedyWindowCurve.filter((p) => p.greedyExcessOverOraclePct <= 35.0).map((p) => p.lambda),
  };

  const aggNoSfmpSummary = aggByLambda.map((a) => ({
    lambda: a.lambda,
    greedyNoSfTotalJ: Number(a.greedyNoSfJ.toFixed(1)),
    analNoSfTotalJ: Number(a.analNoSfJ.toFixed(1)),
    zeroShotNoSfTotalJ: Number(a.zeroShotNoSfJ.toFixed(1)),
    oracleTotalJ: Number(a.oracleJ.toFixed(1)),
    analNoSfVsGreedyNoSfPct: Number((((a.greedyNoSfJ - a.analNoSfJ) / Math.max(1e-6, a.greedyNoSfJ)) * 100).toFixed(1)),
    zsNoSfVsGreedyNoSfPct: Number((((a.greedyNoSfJ - a.zeroShotNoSfJ) / Math.max(1e-6, a.greedyNoSfJ)) * 100).toFixed(1)),
    zsNoSfVsAnalNoSfPct: Number((((a.analNoSfJ - a.zeroShotNoSfJ) / Math.max(1e-6, a.analNoSfJ)) * 100).toFixed(1)),
    greedyNoSfMs: Number(a.greedyNoSfMs.toFixed(1)),
    analNoSfMs: Number(a.analNoSfMs.toFixed(1)),
    zeroShotNoSfMs: Number(a.zeroShotNoSfMs.toFixed(1)),
    greedyNoSfKB: Number(a.greedyNoSfKB.toFixed(1)),
    analNoSfKB: Number(a.analNoSfKB.toFixed(1)),
    zeroShotNoSfKB: Number(a.zeroShotNoSfKB.toFixed(1)),
  }));

  console.log('\n--- Aggregate 4-Schema Lambda-Sweep Summary: WITH SFMP SYMMETRY (36 Queries x 7 Lambdas = 252 Pairs) ---');
  console.table(aggLambdaSummary);
  console.log('\n--- Aggregate 4-Schema Lambda-Sweep Summary: NO-SFMP SYMMETRY (Cold Telemetry Only) ---');
  console.table(aggNoSfmpSummary);

  console.log('\n--- SafeGate Deployment-Rate & Gain Decomposition by Lambda ---');
  console.table(safeGateByLambdaSummary);
  console.log('SafeGate Pareto Diversity:', paretoDiversitySummary);
  console.log('Greedy Near-Optimal Window Summary:', greedyNearOptimalWindowSummary);

  console.log('\n--- Per-Schema Pareto Hypervolume & Diversity Audit ---');
  console.table(
    perSchemaResults.map((s) => ({
      Schema: s.label,
      Edges: s.diversityAudit.meanEdges,
      OraFront: s.diversityAudit.meanOracleFrontSize,
      DistinctOra: s.meanDistinctOraPointsPerQuery,
      DistinctZS: s.meanDistinctZSPointsPerQuery,
      DistinctSafeSla: s.meanDistinctSafeSlaPointsPerQuery,
      GreedyHV: s.meanGreedyHVNorm,
      AnalLinHV: s.meanAnalHVNorm,
      ZeroShotHV: s.meanZeroShotHVNorm,
      HVGainOverGreedy: `+${s.hvGainOverGreedyPct}%`,
      UndominatedPct: `${s.undominatedByGreedyPct}%`,
    }))
  );

  console.log('\n--- SafeGate Platt-Calibrated Zero-Regression Audit (Balanced lam=5e-5) ---');
  console.table(safeGateResults);
  console.log(`Greedy plan included inside B&B candidate space: ${greedyInSearchSpaceCount}/${totalQueries} (${((greedyInSearchSpaceCount / totalQueries) * 100).toFixed(1)}%)`);

  mkdirSync(RESULTS_DIR, { recursive: true });
  writeFileSync(
    join(RESULTS_DIR, 'phase3d_results.json'),
    JSON.stringify(
      {
        greedyInSearchSpaceCount,
        totalQueries,
        aggLambdaSummary,
        aggNoSfmpSummary,
        safeGateByLambdaSummary,
        paretoDiversitySummary,
        greedyNearOptimalWindowSummary,
        greedyWindowCurve,
        perSchemaResults,
        safeGateResults,
      },
      null,
      2
    ),
    'utf-8'
  );
  console.log('Saved ml/results/phase3d_results.json');
}

main().catch((err) => {
  console.error(err);
  process.exit(1);
});
