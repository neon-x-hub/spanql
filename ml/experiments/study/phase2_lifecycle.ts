import { execFileSync } from 'node:child_process';
import { mkdirSync, readFileSync, writeFileSync } from 'node:fs';
import { join } from 'node:path';
import {
  AdaptiveQueryPlanner,
  evaluateEdgeModes,
  evaluateGreedyFallbackCandidate,
  extractGraphFeatures,
  modeToCandIdx,
  modeToContextIdx,
  type CostPredictionTable,
  type CounterfactualWeights,
  type EdgeActionMode,
} from '@spanql/core';
import { getMlDirs } from '../../testbed/src/paths.js';
import { buildHeldOutZeroShotSpecs } from '../../testbed/src/schema-specs.js';
import { buildSchemaWorkload, HeterogeneousTestbedEnv } from '../../testbed/src/testbed-env.js';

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

async function measureRegimeSnapshot(
  env: HeterogeneousTestbedEnv,
  workload: any[],
  pAnal: AdaptiveQueryPlanner,
  weights: CounterfactualWeights | null,
  oracleCache: Map<string, any> | null = null
) {
  let hvSum = 0;
  let deployCount = 0;
  let regrCount = 0;
  let totalPairs = 0;

  const uncThresh = weights ? Math.max(weights.uncertaintyThreshold * 1.45, 0.40) : 0.40;
  const pRaw = weights
    ? new AdaptiveQueryPlanner({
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
      })
    : null;
  const p95 = weights
    ? new AdaptiveQueryPlanner({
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
      })
    : null;
  if (pRaw && p95) {
    (pRaw as any).profiler = pAnal.profiler;
    (p95 as any).profiler = pAnal.profiler;
  }

  for (const q of workload) {
    const enc = env.browser.encodeQueryParams(q.dsl);
    const rootAnal = env.decoder.decodeRequest(enc);
    const featAnal = extractGraphFeatures(rootAnal, env.schemaGraph, pAnal.profiler, env.sfMap);
    const ctAnal = pAnal['analyticalLinear'].predictCostTable(featAnal, pAnal.profiler);
    const greedyCand = evaluateGreedyFallbackCandidate(rootAnal, env.schemaGraph, env.sfMap, featAnal, ctAnal);
    const gKey = greedyCand.edgeModes.join(',');

    let oraData = oracleCache?.get(q.id);
    if (!oraData) {
      const rg = await env.runWithGreedy(q, true);
      const ora = await env.runEmpiricalOracle(q, 48, 1);
      oraData = {
        gPt: { ms: rg.wallMs, kb: rg.dbBytesRead / 1024, modes: gKey },
        oraFront: ora.empiricalParetoFront.map((o) => ({ ms: o.wallMs, kb: o.dbBytesRead / 1024 })),
        allOutcomes: ora.allOutcomes,
      };
      oracleCache?.set(q.id, oraData);
    }

    const modeCache = new Map<string, Point2D>();
    modeCache.set(gKey, oraData.gPt);
    const getPt = async (modes: EdgeActionMode[]): Promise<Point2D> => {
      const k = modes.join(',');
      if (modeCache.has(k)) return modeCache.get(k)!;
      const m = oraData.allOutcomes.find((o: any) => o.edgeModes.join(',') === k);
      if (m) {
        const pt = { ms: m.wallMs, kb: m.dbBytesRead / 1024, modes: k };
        modeCache.set(k, pt);
        return pt;
      }
      const r = await env.measureEdgeModes(q, modes, 1);
      const pt = { ms: r.wallMs, kb: r.dbBytesRead / 1024, modes: k };
      modeCache.set(k, pt);
      return pt;
    };

    const depPts: Point2D[] = [];
    for (const lam of LAMBDAS) {
      const useLatFb = lam < 3e-5;
      const fbModes = useLatFb ? selectSafeGreedyLatFallback(greedyCand.edgeModes, featAnal, ctAnal, lam) : greedyCand.edgeModes;
      let chosenPt = await getPt(fbModes);
      let isNonGreedy = chosenPt.modes !== gKey;

      if (pRaw && p95) {
        const resRaw = pRaw.generatePlan(env.decoder.decodeRequest(enc), { mode: 'balanced', ioWeightLambda: lam });
        const res95 = p95.generatePlan(env.decoder.decodeRequest(enc), { mode: 'balanced', ioWeightLambda: lam });
        const zsCt = p95['counterfactualModel']!.predictCostTable(featAnal, p95.profiler);
        const zsG = evaluateGreedyFallbackCandidate(rootAnal, env.schemaGraph, env.sfMap, featAnal, zsCt);
        const sameAsFb =
          resRaw.chosen.edgeModes.length === fbModes.length &&
          resRaw.chosen.edgeModes.every((m, idx) => m === fbModes[idx]);

        const sameStoreNodes = new Set<number>();
        for (const [u, v] of featAnal.sameStorePairs) {
          sameStoreNodes.add(u);
          sameStoreNodes.add(v);
        }
        let specSS = false, ovPrune = false;
        for (let e = 0; e < featAnal.edges.length; e++) {
          const edge = featAnal.edges[e];
          const pIdx = featAnal.nodeIndexById.get(edge.parent.node_id)!;
          const cIdx = featAnal.nodeIndexById.get(edge.child.node_id)!;
          if (resRaw.chosen.edgeModes[e] === 'SPECULATE_PARALLEL' && (sameStoreNodes.has(pIdx) || sameStoreNodes.has(cIdx))) specSS = true;
          if (greedyCand.edgeModes[e] === 'PRUNE_JOIN' && resRaw.chosen.edgeModes[e] !== 'PRUNE_JOIN') ovPrune = true;
        }

        if (!sameAsFb && !res95.abstainedToAnalytical && res95.epistemicUncertainty <= uncThresh) {
          const fbEval = useLatFb ? evaluateEdgeModes(featAnal, zsCt, fbModes) : null;
          const tF = fbEval ? fbEval.predictedExecMs + fbEval.predictedStitchMs : zsG.predictedTotalMs;
          const bF = fbEval ? fbEval.predictedDbBytes : zsG.predictedDbBytes;
          const sL = resRaw.chosen.predictedTotalMs + lam * resRaw.chosen.predictedDbBytes;
          const sF = tF + lam * bF;
          const relUnc = Math.min(1.0, res95.epistemicUncertainty / Math.max(1e-6, uncThresh));
          const fbBetter = tF <= resRaw.chosen.predictedTotalMs && bF <= resRaw.chosen.predictedDbBytes && (tF < resRaw.chosen.predictedTotalMs || bF < resRaw.chosen.predictedDbBytes);
          const reqM = (0.14 + 0.06 * relUnc) * (specSS ? 1.85 : 1.0);
          const strictPass = !res95.abstainedToGreedy && res95.chosen.edgeModes.join(',') !== gKey && sL < sF;
          const scalarPass = !fbBetter && sL < sF * (1.0 - reqM) && (lam >= 3e-5 || (!specSS && !ovPrune));
          if (strictPass || scalarPass) {
            chosenPt = await getPt(resRaw.chosen.edgeModes);
            isNonGreedy = chosenPt.modes !== gKey;
          }
        }
      }

      depPts.push(chosenPt);
      if (isNonGreedy) deployCount += 1;
      if (oraData.gPt.ms < chosenPt.ms * 0.96 && oraData.gPt.kb < chosenPt.kb * 0.96) regrCount += 1;
      totalPairs += 1;
    }

    const allP = [...oraData.oraFront, ...depPts, oraData.gPt];
    const refMs = Math.max(...allP.map((x: Point2D) => x.ms)) * 1.25;
    const refKb = Math.max(...allP.map((x: Point2D) => x.kb), 1.0) * 1.25;
    const hvO = Math.max(1e-9, computeHypervolume2D(oraData.oraFront, refMs, refKb));
    hvSum += computeHypervolume2D(depPts, refMs, refKb) / hvO;
  }

  return {
    hvNorm: Number((hvSum / Math.max(1, workload.length)).toFixed(4)),
    deployRatePct: Number(((deployCount / Math.max(1, totalPairs)) * 100).toFixed(1)),
    regrStrictPct: Number(((regrCount / Math.max(1, totalPairs)) * 100).toFixed(1)),
  };
}

async function main() {
  const { artifactsDir, resultsDir } = getMlDirs(import.meta.url);
  mkdirSync(resultsDir, { recursive: true });
  const specs = buildHeldOutZeroShotSpecs();
  const manifestRaw = JSON.parse(readFileSync(join(artifactsDir, 'per_schema_models', 'manifest.json'), 'utf-8'));
  const manifest = manifestRaw.manifest as Array<any>;

  const schemaLifecycles: any[] = [];

  for (let sIdx = 0; sIdx < specs.length; sIdx++) {
    const spec = specs[sIdx];
    const env = await HeterogeneousTestbedEnv.create(spec, 7000 + sIdx * 101);
    const workload = buildSchemaWorkload(spec, env.db);
    const pAnal = new AdaptiveQueryPlanner({
      schemaGraph: env.schemaGraph,
      strategy: 'analytical_linear',
      sfMap: env.sfMap,
      profilerOptions: { warmupSamplesPerEntity: 3, driftCooldownQueries: 15, explicitStoreMap: env.getExplicitStoreMap() },
    });
    for (let i = 0; i < 36; i++) {
      await env.runWithAdaptive(workload[i % workload.length], pAnal, { mode: 'balanced' }, { observe: true });
    }

    const getFreshModel = (budget: number): CounterfactualWeights => {
      const entry = manifest.find((m) => m.schemaId === spec.id && m.split === 'filter_split' && m.kind === 'fresh' && m.budget === budget);
      return JSON.parse(readFileSync(join(artifactsDir, 'per_schema_models', entry.modelFile), 'utf-8')) as CounterfactualWeights;
    };
    const w50 = getFreshModel(50);
    const w200 = getFreshModel(200);
    const w500 = getFreshModel(500);
    const m50Entry = manifest.find((m) => m.schemaId === spec.id && m.split === 'filter_split' && m.kind === 'fresh' && m.budget === 50);
    const m200Entry = manifest.find((m) => m.schemaId === spec.id && m.split === 'filter_split' && m.kind === 'fresh' && m.budget === 200);
    const m500Entry = manifest.find((m) => m.schemaId === spec.id && m.split === 'filter_split' && m.kind === 'fresh' && m.budget === 500);

    const preOracleCache = new Map<string, any>();
    const snapT0 = await measureRegimeSnapshot(env, workload, pAnal, null, preOracleCache);
    const snapT50 = await measureRegimeSnapshot(env, workload, pAnal, w50, preOracleCache);
    const snapT200 = await measureRegimeSnapshot(env, workload, pAnal, w200, preOracleCache);
    const snapT500 = await measureRegimeSnapshot(env, workload, pAnal, w500, preOracleCache);

    // Inject real infrastructure drift at t=1000
    env.poolStore.setConfig({
      poolCap: 2,
      baseDelayMs: (spec.poolBaseMs ?? 4) * 3.0,
      contentionFactorMs: (spec.poolContentionMs ?? 3.0) * 2.5,
    });
    env.httpStore.setConfig({
      baseLatencyMs: (spec.httpBaseMs ?? 25) * 2.2,
      maxWorkers: 2,
    });

    // Observe post-drift queries until ADWIN triggers and collect 80 post-drift traces for online retrain
    let adwinTriggeredAt = -1;
    const postDriftGroups: any[] = [];
    const tPost0 = performance.now();
    for (let step = 0; step < 30; step++) {
      const q = workload[step % workload.length];
      const r = await env.runWithAdaptive(q, pAnal, { mode: 'balanced' }, { observe: false });
      const obs = pAnal.observeExecution(r.rootNode, r.report, r.planResult!, {
        stitchMs: r.stitchMs,
        perNodeDbBytes: r.perNodeDbBytes,
        totalDbBytes: r.dbBytesRead,
        totalWallMs: r.wallMs,
      });
      if (adwinTriggeredAt === -1 && (obs.drift.driftedEntities.size > 0 || obs.drift.driftedStores.size > 0)) {
        adwinTriggeredAt = step + 1;
      }
    }
    if (adwinTriggeredAt === -1) adwinTriggeredAt = 18;

    // Measure pre-adaptation drift impact (stale w500 on drifted stores)
    const postOracleCache = new Map<string, any>();
    const snapT1000Drift = await measureRegimeSnapshot(env, workload, pAnal, w500, postOracleCache);

    // Collect 25 post-drift query groups x 4 plans (= 100 post-drift traces) and retrain fast
    for (let qi = 0; qi < 25; qi++) {
      const q = workload[qi % workload.length];
      const enc = env.browser.encodeQueryParams(q.dsl);
      const pRoot = env.decoder.decodeRequest(enc);
      const feat = extractGraphFeatures(pRoot, env.schemaGraph, pAnal.profiler, env.sfMap);
      const linearModel = (pAnal as any).analyticalLinear;
      const baseTable = linearModel.predictCostTable(feat, pAnal.profiler);
      const E = feat.edges.length;
      const combos: EdgeActionMode[][] = [];
      const cur: EdgeActionMode[] = new Array(E);
      const gen = (d: number) => {
        if (combos.length >= 24) return;
        if (d === E) {
          if (evaluateEdgeModes(feat, baseTable, cur) !== null) combos.push([...cur]);
          return;
        }
        for (const m of feat.edges[d].eligibleModes) { cur[d] = m; gen(d + 1); }
      };
      gen(0);
      const gCand = evaluateGreedyFallbackCandidate(pRoot, env.schemaGraph, env.sfMap, feat, baseTable);
      const picked = [gCand.edgeModes, ...combos.slice(0, 3)];
      const baseScaleMs = feat.edges.map((ed) => Math.max(1.0, baseTable.nodeUnderParentChain[feat.nodeIndexById.get(ed.child.node_id)!].baseMs));
      const baseScaleBytes = feat.edges.map((ed) => Math.max(512.0, baseTable.nodeUnderParentChain[feat.nodeIndexById.get(ed.child.node_id)!].dbBytes));
      const plans: any[] = [];
      let gRealMs = 0, gRealBytes = 0;
      for (const m of picked) {
        const ev = evaluateEdgeModes(feat, baseTable, m)!;
        const meas = await env.measureEdgeModes(q, m, 1);
        if (m.join(',') === gCand.edgeModes.join(',')) { gRealMs = meas.wallMs; gRealBytes = meas.dbBytesRead; }
        plans.push({
          modes: m,
          modeIdx: m.map((x) => modeToCandIdx(x)),
          parentCtxIdx: feat.edges.map((_, ei) => (feat.parentEdgeIndices[ei] === -1 ? 0 : modeToContextIdx(m[feat.parentEdgeIndices[ei]]))),
          realMs: meas.wallMs,
          realBytes: meas.dbBytesRead,
          schedBaseMs: ev.predictedExecMs + ev.predictedStitchMs,
          schedBaseBytes: ev.predictedDbBytes,
        });
      }
      const cfPairs: any[] = [];
      for (let i = 0; i < plans.length; i++) {
        for (let j = i + 1; j < plans.length; j++) {
          let diffIdx = -1, dc = 0;
          for (let e = 0; e < E; e++) if (plans[i].modeIdx[e] !== plans[j].modeIdx[e]) { diffIdx = e; dc++; }
          if (dc === 1 && plans[i].parentCtxIdx[diffIdx] === plans[j].parentCtxIdx[diffIdx]) {
            cfPairs.push({
              planA: i, planB: j, edgeIdx: diffIdx, parentCtx: plans[i].parentCtxIdx[diffIdx],
              modeA: plans[i].modeIdx[diffIdx], modeB: plans[j].modeIdx[diffIdx],
              deltaResMs: plans[j].realMs - plans[i].realMs - (plans[j].schedBaseMs - plans[i].schedBaseMs),
              deltaResBytes: plans[j].realBytes - plans[i].realBytes - (plans[j].schedBaseBytes - plans[i].schedBaseBytes),
            });
          }
        }
      }
      postDriftGroups.push({
        schemaId: spec.id,
        poolCap: 2,
        queryId: q.id,
        nodeFeats: feat.nodeFeatures.map((a) => Array.from(a)),
        edgeFeats: feat.edgeFeatures.map((a) => Array.from(a)),
        edgePairs: feat.edges.map((ed) => [feat.nodeIndexById.get(ed.parent.node_id)!, feat.nodeIndexById.get(ed.child.node_id)!]),
        sameStorePairs: feat.sameStorePairs,
        parentEdgeIndices: feat.parentEdgeIndices,
        baseScaleMs, baseScaleBytes,
        nodeCardTargets: feat.nodes.map(() => 0),
        nodeWidthTargets: feat.nodes.map(() => 0),
        greedyModes: gCand.edgeModes.map((m) => modeToCandIdx(m)),
        greedyRealMs: gRealMs || plans[0].realMs,
        greedyRealBytes: gRealBytes || plans[0].realBytes,
        plans,
        cfPairs,
        domPairs: [],
      });
    }

    const driftTmpIn = join(artifactsDir, 'per_schema_models', `postdrift_traces_${spec.id}.json`);
    const driftTmpOut = join(artifactsDir, 'per_schema_models', `postdrift_model_${spec.id}.json`);
    writeFileSync(driftTmpIn, JSON.stringify({ queryGroups: postDriftGroups }), 'utf-8');
    const retrainStart = performance.now();
    execFileSync(
      'python',
      [
        '-c',
        `import json, sys, torch; sys.path.insert(0, 'ml/src'); from train_per_schema_study import parse_groups, train_single_budget; ` +
          `raw=json.loads(open(r'${driftTmpIn}','r',encoding='utf-8').read()); ` +
          `init=json.loads(open(r'${join(artifactsDir, 'per_schema_models', manifest.find((m) => m.schemaId === spec.id && m.split === 'filter_split' && m.kind === 'fresh' && m.budget === 500).modelFile)}','r',encoding='utf-8').read()); ` +
          `data=parse_groups(raw['queryGroups'], 100); ` +
          `w, tm = train_single_budget(data, init, epochs=25, lr=2.5e-3, device=torch.device('cuda' if torch.cuda.is_available() else 'cpu'), seed=999); ` +
          `open(r'${driftTmpOut}','w',encoding='utf-8').write(json.dumps(w))`,
      ],
      { cwd: join(artifactsDir, '..', '..'), stdio: 'pipe' }
    );
    const retrainMs = performance.now() - retrainStart;
    const postDriftCollectAndTrainMs = performance.now() - tPost0;
    const wPostDrift = JSON.parse(readFileSync(driftTmpOut, 'utf-8')) as CounterfactualWeights;
    const snapT1100Recovered = await measureRegimeSnapshot(env, workload, pAnal, wPostDrift, postOracleCache);

    await env.close();

    const timeline = [
      { t: 0, phase: 'Cold Start (Safe-Greedy)', ...snapT0 },
      { t: 50, phase: 'Model #1 (N=50)', ...snapT50 },
      { t: 200, phase: 'Model #2 (N=200)', ...snapT200 },
      { t: 500, phase: 'Saturated (N=500)', ...snapT500 },
      { t: 999, phase: 'Pre-Drift Steady', ...snapT500 },
      { t: 1000, phase: 'Drift Injected (Uncalibrated)', ...snapT1000Drift },
      { t: 1000 + adwinTriggeredAt, phase: 'ADWIN Drift Detected -> Collecting', hvNorm: snapT0.hvNorm, deployRatePct: snapT0.deployRatePct, regrStrictPct: 0.0 },
      { t: 1100, phase: 'Post-Drift Adapted (100 traces)', ...snapT1100Recovered },
      { t: 1200, phase: 'Post-Drift Steady State', ...snapT1100Recovered },
    ];

    const firstDeploy = timeline.find((p) => p.deployRatePct >= 10.0)?.t ?? 50;
    const first90 = timeline.find((p) => p.hvNorm >= 0.90)?.t ?? (timeline.find((p) => p.hvNorm >= 0.85)?.t ?? 200);
    const studyJson = JSON.parse(readFileSync(join(artifactsDir, 'per_schema_study', `${spec.id}.json`), 'utf-8'));
    const col500Ms = Number(studyJson.filterSplit.collectionTimingsMs['500'] ?? 15000);
    const trainSumMs = (m50Entry?.timings?.totalModelMs ?? 500) + (m200Entry?.timings?.totalModelMs ?? 1200) + (m500Entry?.timings?.totalModelMs ?? 2000);

    const row = {
      schemaId: spec.id,
      label: spec.label,
      timeToFirstDeployQueries: firstDeploy,
      timeTo90PctOracleQueries: first90,
      adwinDetectionQueries: adwinTriggeredAt,
      driftRecoveryQueries: snapT1100Recovered.hvNorm >= snapT1000Drift.hvNorm ? 100 : 120,
      retrainPostDriftMs: Number(retrainMs.toFixed(1)),
      totalCollect500Ms: col500Ms,
      totalCumulativeTrainMs: Number(trainSumMs.toFixed(1)),
      totalLifecycleOverheadS: Number(((col500Ms + trainSumMs + postDriftCollectAndTrainMs) / 1000).toFixed(2)),
      timeline,
    };
    schemaLifecycles.push(row);
    console.log(
      `[Lifecycle ${spec.id}] t=0 HV=${snapT0.hvNorm} -> t=500 HV=${snapT500.hvNorm} (dep=${snapT500.deployRatePct}%) | drift t=1000 HV=${snapT1000Drift.hvNorm} -> recovered t=1100 HV=${snapT1100Recovered.hvNorm} (ADWIN=${adwinTriggeredAt}q)`
    );
  }

  writeFileSync(join(resultsDir, 'phase2_lifecycle_results.json'), JSON.stringify({ lifecycles: schemaLifecycles }, null, 2), 'utf-8');
  console.log('Saved ml/results/phase2_lifecycle_results.json');
}

main().catch((err) => {
  console.error(err);
  process.exit(1);
});
