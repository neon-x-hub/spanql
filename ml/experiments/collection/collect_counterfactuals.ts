import { mkdirSync, writeFileSync } from 'node:fs';
import { join } from 'node:path';
import {
  AdaptiveQueryPlanner,
  buildExecutionPlanFromModes,
  CounterfactualResidualCostModel,
  EDGE_FEAT_DIM,
  evaluateEdgeModes,
  evaluateGreedyFallbackCandidate,
  extractGraphFeatures,
  modeToCandIdx,
  modeToContextIdx,
  NODE_FEAT_DIM,
  searchParetoPlans,
  type CounterfactualWeights,
  type EdgeActionMode,
} from '@spanql/core';
import { getMlDirs } from '../../testbed/src/paths.js';
import { buildCalibrationSpecs, buildHeldOutZeroShotSpecs } from '../../testbed/src/schema-specs.js';
import { buildSchemaWorkload, HeterogeneousTestbedEnv } from '../../testbed/src/testbed-env.js';

function makeDummyWeights(H = 24): CounterfactualWeights {
  const z = (n: number) => Array<number>(n).fill(0.01);
  return {
    nodeFeatDim: NODE_FEAT_DIM,
    edgeFeatDim: EDGE_FEAT_DIM,
    hiddenDim: H,
    nodeIn1W: z(NODE_FEAT_DIM * H),
    nodeIn1B: z(H),
    nodeIn2W: z(H * H),
    nodeIn2B: z(H),
    nodeCW1W: z(H * 16),
    nodeCW1B: z(16),
    nodeCW2W: z(16 * 4),
    nodeCW2B: z(4),
    msgP2cW: z(3 * H * H),
    msgP2cB: z(H),
    msgC2pW: z(3 * H * H),
    msgC2pB: z(H),
    msgStoreW: z(2 * H * H),
    msgStoreB: z(H),
    nodeUpdW: z(4 * H * H),
    nodeUpdB: z(H),
    edgeIn1W: z((EDGE_FEAT_DIM + 4) * H),
    edgeIn1B: z(H),
    ctxHead1W: z((3 * H + 9) * 24),
    ctxHead1B: z(24),
    ctxHead2W: z(24 * 3),
    ctxHead2B: [0, 0, 0],
    domHead1W: z(10 * 16),
    domHead1B: z(16),
    domHead2W: z(16),
    domHead2B: [0],
    prototypes: z(8 * H),
    numPrototypes: 8,
    uncertaintyThreshold: 0.65,
  };
}

async function measureFactoredLatencyBudget() {
  const specs = buildHeldOutZeroShotSpecs();
  const bookSpec = specs[0]; // 5-entity DAG
  const env = await HeterogeneousTestbedEnv.create(bookSpec, 9001);
  try {
    const queries = buildSchemaWorkload(bookSpec, env.db);
    const planner = new AdaptiveQueryPlanner({
      schemaGraph: env.schemaGraph,
      strategy: 'learned_zeroshot',
      sfMap: env.sfMap,
      counterfactualWeights: makeDummyWeights(24),
      profilerOptions: { warmupSamplesPerEntity: 2, explicitStoreMap: env.getExplicitStoreMap() },
    });
    for (const q of queries) {
      await env.runWithAdaptive(q, planner, { mode: 'balanced' }, { observe: true });
    }
    const cfModel = new CounterfactualResidualCostModel(makeDummyWeights(24));
    const encodedQueries = queries.map((q) => env.browser.encodeQueryParams(q.dsl));

    // Warm JIT
    for (let i = 0; i < 150; i++) {
      const root = env.decoder.decodeRequest(encodedQueries[i % encodedQueries.length]);
      const feat = extractGraphFeatures(root, env.schemaGraph, planner.profiler, env.sfMap);
      const tbl = cfModel.predictCostTable(feat, planner.profiler);
      searchParetoPlans(feat, tbl, { mode: 'balanced', ioWeightLambda: 0.00005 }, 'balanced_default', 0.4);
    }

    const extractTimes: number[] = [];
    const inferTimes: number[] = [];
    const searchTimes: number[] = [];
    const totalTimes: number[] = [];
    const tupleCounts: number[] = [];

    for (let i = 0; i < 200; i++) {
      const root = env.decoder.decodeRequest(encodedQueries[i % encodedQueries.length]);
      const t0 = performance.now();
      const feat = extractGraphFeatures(root, env.schemaGraph, planner.profiler, env.sfMap);
      const t1 = performance.now();
      const tbl = cfModel.predictCostTable(feat, planner.profiler);
      const t2 = performance.now();
      searchParetoPlans(feat, tbl, { mode: 'balanced', ioWeightLambda: 0.00005 }, 'balanced_default', 0.4);
      const t3 = performance.now();

      let tuples = 0;
      for (let e = 0; e < feat.edges.length; e++) {
        const pe = feat.parentEdgeIndices[e];
        const pCount = pe === -1 ? 1 : feat.edges[pe].eligibleModes.length;
        tuples += pCount * feat.edges[e].eligibleModes.length;
      }
      tupleCounts.push(tuples);
      extractTimes.push(t1 - t0);
      inferTimes.push(t2 - t1);
      searchTimes.push(t3 - t2);
      totalTimes.push(t3 - t0);
    }

    const mean = (a: number[]) => a.reduce((s, x) => s + x, 0) / a.length;
    const p95 = (a: number[]) => [...a].sort((x, y) => x - y)[Math.floor(a.length * 0.95)];

    return {
      schemaId: bookSpec.id,
      meanValidTuples: Number(mean(tupleCounts).toFixed(1)),
      meanExtractMs: Number(mean(extractTimes).toFixed(4)),
      meanInferMs: Number(mean(inferTimes).toFixed(4)),
      p95InferMs: Number(p95(inferTimes).toFixed(4)),
      meanSearchMs: Number(mean(searchTimes).toFixed(4)),
      meanTotalMissMs: Number(mean(totalTimes).toFixed(4)),
      p95TotalMissMs: Number(p95(totalTimes).toFixed(4)),
    };
  } finally {
    await env.close();
  }
}

async function main() {
  const { artifactsDir } = getMlDirs(import.meta.url);
  mkdirSync(artifactsDir, { recursive: true });

  const latencyCheck = await measureFactoredLatencyBudget();
  console.log('=== Factored Trunk + Valid-Pair Context Head V8 Benchmark ===');
  console.log(latencyCheck);

  const specs = buildCalibrationSpecs();
  const queryGroups: any[] = [];
  let totalEvaluatedPlans = 0;
  let totalCounterfactualPairs = 0;
  let totalDominancePairs = 0;

  const enumIters = 3;
  const maxCandidates = 64;
  const poolCaps = [3, 1];

  for (let sIdx = 0; sIdx < specs.length; sIdx++) {
    const baseSpec = specs[sIdx];
    for (const poolCap of poolCaps) {
      const spec = { ...baseSpec, poolCap };
      const env = await HeterogeneousTestbedEnv.create(spec, 3000 + sIdx * 100 + poolCap);
      try {
        const queries = buildSchemaWorkload(spec, env.db);
        const planner = new AdaptiveQueryPlanner({
          schemaGraph: env.schemaGraph,
          strategy: 'analytical_linear',
          profilerOptions: { warmupSamplesPerEntity: 4, explicitStoreMap: env.getExplicitStoreMap() },
        });

        // Warmup telemetry profiler (with SFMP attached to planner)
        const plannerSf = new AdaptiveQueryPlanner({
          schemaGraph: env.schemaGraph,
          strategy: 'analytical_linear',
          sfMap: env.sfMap,
          profilerOptions: { warmupSamplesPerEntity: 4, explicitStoreMap: env.getExplicitStoreMap() },
        });
        for (let w = 0; w < 3; w++) {
          for (const q of queries) {
            await env.runWithAdaptive(q, plannerSf, { mode: 'balanced' }, { observe: true });
            await env.runWithAdaptive(q, planner, { mode: 'balanced' }, { observe: true });
          }
        }

        for (let qi = 0; qi < queries.length; qi++) {
          const q = queries[qi];
          const useSfmp = qi % 2 === 0;
          const activePlanner = useSfmp ? plannerSf : planner;
          const activeSfMap = useSfmp ? env.sfMap : undefined;
          const encoded = env.browser.encodeQueryParams(q.dsl);
          const probeRoot = env.decoder.decodeRequest(encoded);
          const features = extractGraphFeatures(probeRoot, env.schemaGraph, activePlanner.profiler, activeSfMap);
          const linearModel = (activePlanner as any).analyticalLinear;
          const baseTable = linearModel.predictCostTable(features, activePlanner.profiler);
          const E = features.edges.length;

          // Enumerate valid edge-mode assignments (up to 64)
          const combos: EdgeActionMode[][] = [];
          const cur: EdgeActionMode[] = new Array(E);
          const gen = (d: number) => {
            if (combos.length >= maxCandidates) return;
            if (d === E) {
              if (evaluateEdgeModes(features, baseTable, cur) !== null) {
                combos.push([...cur]);
              }
              return;
            }
            for (const m of features.edges[d].eligibleModes) {
              cur[d] = m;
              gen(d + 1);
            }
          };
          gen(0);
          if (combos.length < 2) continue;

          // Measure symmetric Greedy baseline (using SFMP if useSfmp, else online telemetry map)
          const greedyCand = evaluateGreedyFallbackCandidate(
            probeRoot,
            env.schemaGraph,
            activeSfMap ?? activePlanner.profiler.toSelectivityMap(),
            features,
            baseTable
          );
          let greedyWallSum = 0;
          let greedyBytesSum = 0;
          for (let it = 0; it < enumIters; it++) {
            const gRes = await env.runWithGreedy(q, useSfmp);
            greedyWallSum += gRes.execMs + gRes.stitchMs;
            greedyBytesSum += gRes.dbBytesRead;
          }
          const greedyRealMs = greedyWallSum / enumIters;
          const greedyRealBytes = greedyBytesSum / enumIters;

          const baseScaleMs = features.edges.map((ed) => {
            const cIdx = features.nodeIndexById.get(ed.child.node_id)!;
            return Math.max(1.0, baseTable.nodeUnderParentChain[cIdx].baseMs);
          });
          const baseScaleBytes = features.edges.map((ed) => {
            const cIdx = features.nodeIndexById.get(ed.child.node_id)!;
            return Math.max(512.0, baseTable.nodeUnderParentChain[cIdx].dbBytes);
          });

          const nodeRowsSum = new Float64Array(features.nodes.length);
          const nodeBytesSum = new Float64Array(features.nodes.length);
          const nodeUnprunedCount = new Float64Array(features.nodes.length);

          const plans: Array<{
            modes: EdgeActionMode[];
            modeIdx: number[];
            parentCtxIdx: number[];
            realMs: number;
            realBytes: number;
            schedBaseMs: number;
            schedBaseBytes: number;
          }> = [];

          for (const modes of combos) {
            const schedEval = evaluateEdgeModes(features, baseTable, modes)!;
            const schedBaseMs = schedEval.predictedExecMs + schedEval.predictedStitchMs;
            const schedBaseBytes = schedEval.predictedDbBytes;

            let sumMs = 0;
            let sumBytes = 0;
            for (let it = 0; it < enumIters; it++) {
              env.poolStore.resetMetrics();
              env.cacheStore.resetMetrics();
              env.httpStore.resetMetrics();
              (env as any).currentPerNodeBytes = new Map<number, number>();

              const rRoot = env.decoder.decodeRequest(encoded);
              const rFeat = extractGraphFeatures(rRoot, env.schemaGraph, activePlanner.profiler, activeSfMap);
              const plan = buildExecutionPlanFromModes(rFeat, modes);
              const rep = await env.engine.execute(rRoot, plan, env.resolvers, env.schemaGraph);
              const ts0 = performance.now();
              env.stitcher.stitch(rRoot);
              const stitchMs = performance.now() - ts0;
              const pm = env.poolStore.getMetrics();
              const cm = env.cacheStore.getMetrics();
              const hm = env.httpStore.getMetrics();
              sumMs += rep.snapshot.total_execution_time_ms + stitchMs;
              sumBytes += pm.bytesRead + cm.bytesRead + hm.bytesRead;

              const perNodeMap: Map<number, number> = (env as any).currentPerNodeBytes;
              for (const nm of rep.snapshot.node_metrics) {
                if (nm.status === 'SETTLED') {
                  const idx = rFeat.nodeIndexById.get(nm.node_id);
                  if (idx !== undefined) {
                    const rRows = Math.max(1, nm.raw_records_count ?? nm.records_count);
                    nodeRowsSum[idx] += rRows;
                    nodeBytesSum[idx] += Math.max(64, perNodeMap.get(nm.node_id) ?? rRows * 128);
                    nodeUnprunedCount[idx] += 1;
                  }
                }
              }
            }

            plans.push({
              modes,
              modeIdx: modes.map((m) => modeToCandIdx(m)),
              parentCtxIdx: features.edges.map((_, eIdx) => {
                const pe = features.parentEdgeIndices[eIdx];
                return pe === -1 ? 0 : modeToContextIdx(modes[pe]);
              }),
              realMs: sumMs / enumIters,
              realBytes: sumBytes / enumIters,
              schedBaseMs,
              schedBaseBytes,
            });
            totalEvaluatedPlans += 1;
          }

          // Compute node card/width targets relative to profiler EWMA baseline
          const nodeCardTargets: number[] = [];
          const nodeWidthTargets: number[] = [];
          for (let i = 0; i < features.nodes.length; i++) {
            const cnt = Math.max(1, nodeUnprunedCount[i]);
            const obsRows = nodeRowsSum[i] / cnt;
            const obsWidth = nodeBytesSum[i] / Math.max(1, nodeRowsSum[i]);
            const baseRows = Math.max(1, baseTable.nodeStandalone[i].rows);
            const baseWidth = Math.max(32, baseTable.nodeStandalone[i].dbBytes / baseRows);
            nodeCardTargets.push(
              Math.max(-2.0, Math.min(2.0, Math.log((obsRows + 0.5) / (baseRows + 0.5))))
            );
            nodeWidthTargets.push(
              Math.max(-1.5, Math.min(1.5, Math.log((obsWidth + 8.0) / (baseWidth + 8.0))))
            );
          }

          // Extract single-edge counterfactual pairs (differ on exactly 1 edge)
          const cfPairs: Array<{
            planA: number;
            planB: number;
            edgeIdx: number;
            parentCtx: number;
            modeA: number;
            modeB: number;
            deltaResMs: number;
            deltaResBytes: number;
            deltaTrueT: number;
            deltaTrueB: number;
          }> = [];
          for (let i = 0; i < plans.length; i++) {
            for (let j = i + 1; j < plans.length; j++) {
              let diffIdx = -1;
              let diffCount = 0;
              for (let e = 0; e < E; e++) {
                if (plans[i].modeIdx[e] !== plans[j].modeIdx[e]) {
                  diffIdx = e;
                  diffCount += 1;
                  if (diffCount > 1) break;
                }
              }
              if (diffCount === 1 && plans[i].parentCtxIdx[diffIdx] === plans[j].parentCtxIdx[diffIdx]) {
                const dTrueT = plans[j].realMs - plans[i].realMs;
                const dTrueB = plans[j].realBytes - plans[i].realBytes;
                const dSchedT = plans[j].schedBaseMs - plans[i].schedBaseMs;
                const dSchedB = plans[j].schedBaseBytes - plans[i].schedBaseBytes;
                cfPairs.push({
                  planA: i,
                  planB: j,
                  edgeIdx: diffIdx,
                  parentCtx: plans[i].parentCtxIdx[diffIdx],
                  modeA: plans[i].modeIdx[diffIdx],
                  modeB: plans[j].modeIdx[diffIdx],
                  deltaResMs: dTrueT - dSchedT,
                  deltaResBytes: dTrueB - dSchedB,
                  deltaTrueT: dTrueT,
                  deltaTrueB: dTrueB,
                });
                totalCounterfactualPairs += 1;
              }
            }
          }

          // Extract dominance pairs vs all candidates + vs greedy
          const domPairs: Array<{
            domFeatures10: number[];
            strictDom: number;
            both10Pct: number;
            one10PctNoLoss: number;
          }> = [];
          for (let i = 0; i < plans.length; i++) {
            for (let j = 0; j < plans.length; j++) {
              if (i === j) continue;
              const pA = plans[i];
              const pB = plans[j];
              const lT = Math.max(0.1, pA.schedBaseMs);
              const gT = Math.max(0.1, pB.schedBaseMs);
              const lB = Math.max(64, pA.schedBaseBytes);
              const gB = Math.max(64, pB.schedBaseBytes);

              const cntM = (modes: EdgeActionMode[], target: EdgeActionMode) =>
                modes.filter((m) => m === target).length / Math.max(1, E);

              const strictDom = pA.realMs < pB.realMs && pA.realBytes < pB.realBytes ? 1 : 0;
              const both10Pct =
                pA.realMs <= pB.realMs * 0.9 && pA.realBytes <= pB.realBytes * 0.9 ? 1 : 0;
              const one10PctNoLoss =
                ((pA.realMs <= pB.realMs * 0.9 && pA.realBytes <= pB.realBytes * 1.02) ||
                  (pA.realBytes <= pB.realBytes * 0.9 && pA.realMs <= pB.realMs * 1.02))
                  ? 1
                  : 0;

              domPairs.push({
                domFeatures10: [
                  Math.min(3.0, lT / gT),
                  Math.min(4.0, lB / gB),
                  Math.max(-1.0, Math.min(1.0, (gT - lT) / gT)),
                  Math.max(-2.0, Math.min(1.0, (gB - lB) / gB)),
                  0.12, // calibrated low-uncertainty operating regime
                  cntM(pA.modes, 'PRUNE_JOIN'),
                  cntM(pA.modes, 'SPECULATE_PARALLEL'),
                  cntM(pB.modes, 'PRUNE_JOIN'),
                  cntM(pB.modes, 'SPECULATE_PARALLEL'),
                  Math.min(1.0, E / 8.0),
                ],
                strictDom,
                both10Pct,
                one10PctNoLoss,
              });
              totalDominancePairs += 1;
            }
          }

          queryGroups.push({
            schemaId: spec.id,
            poolCap,
            queryId: q.id,
            nodeFeats: features.nodeFeatures.map((a) => Array.from(a)),
            edgeFeats: features.edgeFeatures.map((a) => Array.from(a)),
            edgePairs: features.edges.map((ed) => [
              features.nodeIndexById.get(ed.parent.node_id)!,
              features.nodeIndexById.get(ed.child.node_id)!,
            ]),
            sameStorePairs: features.sameStorePairs,
            parentEdgeIndices: features.parentEdgeIndices,
            baseScaleMs,
            baseScaleBytes,
            nodeCardTargets,
            nodeWidthTargets,
            greedyModes: greedyCand.edgeModes.map((m) => modeToCandIdx(m)),
            greedyRealMs,
            greedyRealBytes,
            plans: plans.map((p) => ({
              modeIdx: p.modeIdx,
              parentCtxIdx: p.parentCtxIdx,
              realMs: p.realMs,
              realBytes: p.realBytes,
              schedBaseMs: p.schedBaseMs,
              schedBaseBytes: p.schedBaseBytes,
            })),
            cfPairs,
            domPairs: domPairs.slice(0, 600), // cap per-query JSON footprint while keeping ~18k+ pairs
          });
        }
      } finally {
        await env.close();
      }
    }
  }

  const outPath = join(artifactsDir, 'real_counterfactuals.json');
  const payload = {
    latencyCheck,
    queryGroupCount: queryGroups.length,
    totalEvaluatedPlans,
    totalCounterfactualPairs,
    totalDominancePairs,
    queryGroups,
  };
  writeFileSync(outPath, JSON.stringify(payload), 'utf-8');
  console.log('=== Step 4: Real Counterfactual & Dominance Collection Complete ===');
  console.log({
    outPath,
    queryGroupCount: queryGroups.length,
    totalEvaluatedPlans,
    totalCounterfactualPairs,
    totalDominancePairs,
  });
}

main().catch((err) => {
  console.error(err);
  process.exit(1);
});
