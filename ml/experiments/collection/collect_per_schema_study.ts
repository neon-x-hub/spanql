import { mkdirSync, writeFileSync } from 'node:fs';
import { join } from 'node:path';
import {
  AdaptiveQueryPlanner,
  buildExecutionPlanFromModes,
  evaluateEdgeModes,
  evaluateGreedyFallbackCandidate,
  extractGraphFeatures,
  modeToCandIdx,
  modeToContextIdx,
  type EdgeActionMode,
} from '@spanql/core';
import { getMlDirs } from '../../testbed/src/paths.js';
import { buildHeldOutZeroShotSpecs, type MultiStoreSchemaSpec } from '../../testbed/src/schema-specs.js';
import { HeterogeneousTestbedEnv, type TestbedQuery } from '../../testbed/src/testbed-env.js';

function createPrng(seed: number) {
  let x = seed >>> 0;
  return () => {
    x ^= x << 13;
    x ^= x >>> 17;
    x ^= x << 5;
    return (x >>> 0) / 0x100000000;
  };
}

function buildParameterizedQuery(
  spec: MultiStoreSchemaSpec,
  db: any,
  templateId: string,
  catPool: readonly number[], // e.g. [0,1] for train filter_split, [2,3] for test
  scoreFrac: number,
  limitVal: number,
  instanceTag: string
): TestbedQuery {
  const e0 = spec.entities[0];
  const e1 = spec.entities[1];
  const e2 = spec.entities[2];
  const e3 = spec.entities[3];
  const e4 = spec.entities[4]!;
  const r01 = spec.relations.find((r) => r.parent === e0.name && r.child === e1.name)!;
  const r12 = spec.relations.find((r) => r.parent === e1.name && r.child === e2.name)!;
  const r23 = spec.relations.find((r) => r.parent === e2.name && r.child === e3.name)!;
  const r34 = spec.relations.find((r) => r.parent === e3.name && r.child === e4.name)!;

  const pickCat = (ent: typeof e0, offset: number) => ent.categories[catPool[offset % catPool.length] % ent.categories.length];
  const s1Thresh = Math.round(e1.scoreRange[0] + (e1.scoreRange[1] - e1.scoreRange[0]) * scoreFrac);
  const s2Thresh = Math.round(e2.scoreRange[0] + (e2.scoreRange[1] - e2.scoreRange[0]) * scoreFrac);

  const lblCat = pickCat(e2, 1);
  const lblRows = db.prepare(`SELECT label FROM tbl_${e2.name} WHERE cat = ? LIMIT 8`).all(lblCat) as Array<{ label: string }>;
  const targetLbl = lblRows.length > 0 ? lblRows[Math.abs(limitVal) % lblRows.length].label : `${e2.name}_lbl_1`;

  switch (templateId) {
    case 'W1_deep_root_sel':
      return {
        id: `${templateId}_${instanceTag}`,
        category: 'deep_root_selective',
        rootEntity: e0.name,
        isEqualityOnly: true,
        dsl: `${e0.name}:\n  id\n  label\n  cat: "${pickCat(e0, 0)}"\n  ${r01.field}:\n    id\n    label\n    ${r12.field}:\n      id\n      label\n      ${r23.field}:\n        id\n        score`,
      };
    case 'W2_child_selective':
      return {
        id: `${templateId}_${instanceTag}`,
        category: 'child_selective',
        rootEntity: e1.name,
        isEqualityOnly: false,
        dsl: `${e1.name}:\n  id\n  label\n  cat\n  ${r12.field}:\n    id\n    label\n    cat: "${pickCat(e2, 0)}"\n    score: gt(${s2Thresh})`,
      };
    case 'W3_1n_overfetch':
      return {
        id: `${templateId}_${instanceTag}`,
        category: 'unselective_1n',
        rootEntity: e0.name,
        isEqualityOnly: true,
        isSloCritical: true,
        dsl: `${e0.name}:\n  id\n  label\n  cat: "${pickCat(e0, 1)}"\n  ${r01.field}:\n    id\n    label\n    cat\n    score`,
      };
    case 'W4_unprunable_invert':
      return {
        id: `${templateId}_${instanceTag}`,
        category: 'unprunable_inversion',
        rootEntity: e1.name,
        isEqualityOnly: true,
        dsl: `${e1.name}:\n  id\n  label\n  cat: "${pickCat(e1, 0)}"\n  ${r12.field}:\n    id\n    label: "${targetLbl}"\n    score`,
      };
    case 'W5_correlated_pred':
      return {
        id: `${templateId}_${instanceTag}`,
        category: 'correlated_h3',
        rootEntity: e0.name,
        isEqualityOnly: true,
        dsl: `${e0.name}:\n  id\n  cat: "${pickCat(e0, 0)}"\n  ${r01.field}:\n    id\n    cat: "${pickCat(e1, 1)}"\n    ${r12.field}:\n      id\n      cat: "${pickCat(e2, 0)}"`,
      };
    case 'W6_shared_pool_branch':
      return {
        id: `${templateId}_${instanceTag}`,
        category: 'contention_h1',
        rootEntity: e1.name,
        isEqualityOnly: false,
        dsl: `${e1.name}:\n  id\n  label\n  score: gte(${s1Thresh})\n  ${r01.backField}:\n    id\n    label\n    cat\n  ${r12.field}:\n    id\n    label\n    ${r23.field}:\n      id\n      score`,
      };
    case 'W7_reverse_cache_h4':
      return {
        id: `${templateId}_${instanceTag}`,
        category: 'cache_coupling_h4',
        rootEntity: e2.name,
        isEqualityOnly: true,
        dsl: `${e2.name}:\n  id\n  label\n  cat: "${pickCat(e2, 0)}"\n  ${r12.backField}:\n    id\n    label\n  ${r23.field}:\n    id\n    cat: "${pickCat(e3, 1)}"`,
      };
    case 'W8_cel_limit_h2':
      return {
        id: `${templateId}_${instanceTag}`,
        category: 'cel_limit_h2',
        rootEntity: e0.name,
        isEqualityOnly: false,
        dsl: `${e0.name}:\n  id\n  label\n  ${r01.field}:\n    id\n    score\n    _filter: score > ${s1Thresh}\n    _limit: ${limitVal}`,
      };
    default: // W9_5node_full_chain
      return {
        id: `${templateId}_${instanceTag}`,
        category: 'full_5node',
        rootEntity: e1.name,
        isEqualityOnly: true,
        dsl: `${e1.name}:\n  id\n  cat: "${pickCat(e1, 1)}"\n  ${r12.field}:\n    id\n    cat\n    ${r23.field}:\n      id\n      score\n      ${r34.field}:\n        id\n        cat`,
      };
  }
}

function select4DiversePlans(
  combos: EdgeActionMode[][],
  greedyModes: EdgeActionMode[],
  rng: () => number
): EdgeActionMode[][] {
  const chosen: EdgeActionMode[][] = [];
  const seen = new Set<string>();
  const add = (m: EdgeActionMode[]) => {
    const k = m.join(',');
    if (!seen.has(k)) {
      seen.add(k);
      chosen.push(m);
    }
  };
  add(greedyModes);

  // Prioritize single-edge counterfactual diffs from greedy
  const oneDiff = combos.filter((c) => {
    let d = 0;
    for (let i = 0; i < greedyModes.length; i++) if (c[i] !== greedyModes[i]) d++;
    return d === 1;
  });
  for (let i = 0; i < oneDiff.length && chosen.length < 3; i++) {
    const pick = oneDiff[Math.floor(rng() * oneDiff.length)];
    add(pick);
  }
  // Also include a speculate-rich & chain-rich plan
  const specRich = combos.filter((c) => c.includes('SPECULATE_PARALLEL'));
  if (specRich.length > 0 && chosen.length < 4) {
    add(specRich[Math.floor(rng() * specRich.length)]);
  }
  let guard = 0;
  while (chosen.length < Math.min(4, combos.length) && guard++ < 30) {
    add(combos[Math.floor(rng() * combos.length)]);
  }
  return chosen;
}

async function executeOnceAndMeasure(
  env: HeterogeneousTestbedEnv,
  planner: AdaptiveQueryPlanner,
  encoded: ReturnType<HeterogeneousTestbedEnv['browser']['encodeQueryParams']>,
  modes: EdgeActionMode[]
) {
  env.poolStore.resetMetrics();
  env.cacheStore.resetMetrics();
  env.httpStore.resetMetrics();
  (env as any).currentPerNodeBytes = new Map<number, number>();

  const t0 = performance.now();
  const rRoot = env.decoder.decodeRequest(encoded);
  const rFeat = extractGraphFeatures(rRoot, env.schemaGraph, planner.profiler, env.sfMap);
  const plan = buildExecutionPlanFromModes(rFeat, modes);
  const rep = await env.engine.execute(rRoot, plan, env.resolvers, env.schemaGraph);
  env.stitcher.stitch(rRoot);
  const wallMs = performance.now() - t0;

  const pm = env.poolStore.getMetrics();
  const cm = env.cacheStore.getMetrics();
  const hm = env.httpStore.getMetrics();
  const realBytes = pm.bytesRead + cm.bytesRead + hm.bytesRead;
  const perNodeMap: Map<number, number> = (env as any).currentPerNodeBytes;

  return { rep, rFeat, wallMs, realBytes, perNodeMap };
}

async function collectSplitForSchema(
  env: HeterogeneousTestbedEnv,
  spec: MultiStoreSchemaSpec,
  splitName: 'template_split' | 'filter_split',
  planner: AdaptiveQueryPlanner,
  rng: () => number
) {
  const linearModel = (planner as any).analyticalLinear;
  const trainTemplates =
    splitName === 'template_split'
      ? ['W1_deep_root_sel', 'W2_child_selective', 'W3_1n_overfetch', 'W5_correlated_pred', 'W6_shared_pool_branch', 'W9_5node_full_chain']
      : [
          'W1_deep_root_sel',
          'W2_child_selective',
          'W3_1n_overfetch',
          'W4_unprunable_invert',
          'W5_correlated_pred',
          'W6_shared_pool_branch',
          'W7_reverse_cache_h4',
          'W8_cel_limit_h2',
          'W9_5node_full_chain',
        ];
  const trainCatPool = splitName === 'template_split' ? [0, 1, 2, 3] : [0, 1];
  const testCatPool = splitName === 'template_split' ? [0, 1, 2, 3] : [2, 3];

  const trainGroups: any[] = [];
  let cumulativeTraces = 0;
  let traceStartMs = performance.now();
  const collectionTimings: Record<number, number> = {};

  // 200 query instances x 4 real executions = 800 single-execution traces
  for (let gi = 0; gi < 200; gi++) {
    const tmpl = trainTemplates[gi % trainTemplates.length];
    const scoreFrac =
      splitName === 'template_split' ? 0.15 + (gi % 7) * 0.1 : 0.12 + (gi % 5) * 0.08;
    const limitVal = [10, 12, 16, 20][gi % 4];
    const shiftedCats = [
      trainCatPool[gi % trainCatPool.length],
      trainCatPool[(gi + 1) % trainCatPool.length],
    ];
    const q = buildParameterizedQuery(spec, env.db, tmpl, shiftedCats, scoreFrac, limitVal, `${splitName}_tr${gi}`);
    const encoded = env.browser.encodeQueryParams(q.dsl);
    const probeRoot = env.decoder.decodeRequest(encoded);
    const features = extractGraphFeatures(probeRoot, env.schemaGraph, planner.profiler, env.sfMap);
    const baseTable = linearModel.predictCostTable(features, planner.profiler);
    const E = features.edges.length;
    if (E === 0) continue;

    const combos: EdgeActionMode[][] = [];
    const cur: EdgeActionMode[] = new Array(E);
    const gen = (d: number) => {
      if (combos.length >= 64) return;
      if (d === E) {
        if (evaluateEdgeModes(features, baseTable, cur) !== null) combos.push([...cur]);
        return;
      }
      for (const m of features.edges[d].eligibleModes) {
        cur[d] = m;
        gen(d + 1);
      }
    };
    gen(0);
    if (combos.length < 2) continue;

    const greedyCand = evaluateGreedyFallbackCandidate(
      probeRoot,
      env.schemaGraph,
      env.sfMap,
      features,
      baseTable
    );
    const sampled = select4DiversePlans(combos, greedyCand.edgeModes, rng);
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
    const plans: any[] = [];
    let greedyRealMs = 0;
    let greedyRealBytes = 0;

    for (const modes of sampled) {
      const schedEval = evaluateEdgeModes(features, baseTable, modes)!;
      const schedBaseMs = schedEval.predictedExecMs + schedEval.predictedStitchMs;
      const schedBaseBytes = schedEval.predictedDbBytes;
      const exec = await executeOnceAndMeasure(env, planner, encoded, modes);
      cumulativeTraces += 1;
      for (const milestone of [20, 50, 100, 200, 400, 500, 800]) {
        if (cumulativeTraces === milestone && collectionTimings[milestone] === undefined) {
          collectionTimings[milestone] = Number((performance.now() - traceStartMs).toFixed(1));
        }
      }

      for (const nm of exec.rep.snapshot.node_metrics) {
        if (nm.status === 'SETTLED') {
          const idx = exec.rFeat.nodeIndexById.get(nm.node_id);
          if (idx !== undefined) {
            const rRows = Math.max(1, nm.raw_records_count ?? nm.records_count);
            nodeRowsSum[idx] += rRows;
            nodeBytesSum[idx] += Math.max(64, exec.perNodeMap.get(nm.node_id) ?? rRows * 128);
            nodeUnprunedCount[idx] += 1;
          }
        }
      }

      if (modes.join(',') === greedyCand.edgeModes.join(',')) {
        greedyRealMs = exec.wallMs;
        greedyRealBytes = exec.realBytes;
      }

      plans.push({
        modes,
        modeIdx: modes.map((m) => modeToCandIdx(m)),
        parentCtxIdx: features.edges.map((_, eIdx) => {
          const pe = features.parentEdgeIndices[eIdx];
          return pe === -1 ? 0 : modeToContextIdx(modes[pe]);
        }),
        realMs: exec.wallMs,
        realBytes: exec.realBytes,
        schedBaseMs,
        schedBaseBytes,
        cumulativeTraceIdx: cumulativeTraces,
      });
    }

    const nodeCardTargets: number[] = [];
    const nodeWidthTargets: number[] = [];
    for (let i = 0; i < features.nodes.length; i++) {
      if (nodeUnprunedCount[i] === 0) {
        nodeCardTargets.push(0);
        nodeWidthTargets.push(0);
        continue;
      }
      const cnt = nodeUnprunedCount[i];
      const obsRows = nodeRowsSum[i] / cnt;
      const obsWidth = nodeBytesSum[i] / Math.max(1, nodeRowsSum[i]);
      const baseRows = Math.max(1, baseTable.nodeStandalone[i].rows);
      const baseWidth = Math.max(32, baseTable.nodeStandalone[i].dbBytes / baseRows);
      nodeCardTargets.push(Math.max(-2.0, Math.min(2.0, Math.log((obsRows + 0.5) / (baseRows + 0.5)))));
      nodeWidthTargets.push(Math.max(-1.5, Math.min(1.5, Math.log((obsWidth + 8.0) / (baseWidth + 8.0)))));
    }

    const cfPairs: any[] = [];
    for (let i = 0; i < plans.length; i++) {
      for (let j = i + 1; j < plans.length; j++) {
        let diffIdx = -1;
        let diffCount = 0;
        for (let e = 0; e < E; e++) {
          if (plans[i].modeIdx[e] !== plans[j].modeIdx[e]) {
            diffIdx = e;
            diffCount++;
            if (diffCount > 1) break;
          }
        }
        if (diffCount === 1 && plans[i].parentCtxIdx[diffIdx] === plans[j].parentCtxIdx[diffIdx]) {
          cfPairs.push({
            planA: i,
            planB: j,
            edgeIdx: diffIdx,
            parentCtx: plans[i].parentCtxIdx[diffIdx],
            modeA: plans[i].modeIdx[diffIdx],
            modeB: plans[j].modeIdx[diffIdx],
            deltaResMs: plans[j].realMs - plans[i].realMs - (plans[j].schedBaseMs - plans[i].schedBaseMs),
            deltaResBytes: plans[j].realBytes - plans[i].realBytes - (plans[j].schedBaseBytes - plans[i].schedBaseBytes),
          });
        }
      }
    }

    const domPairs: any[] = [];
    for (let i = 0; i < plans.length; i++) {
      for (let j = 0; j < plans.length; j++) {
        if (i === j) continue;
        const pA = plans[i], pB = plans[j];
        const lT = Math.max(0.1, pA.schedBaseMs), gT = Math.max(0.1, pB.schedBaseMs);
        const lB = Math.max(64, pA.schedBaseBytes), gB = Math.max(64, pB.schedBaseBytes);
        const cntM = (modes: EdgeActionMode[], target: EdgeActionMode) =>
          modes.filter((m) => m === target).length / Math.max(1, E);
        const strictDom = pA.realMs < pB.realMs && pA.realBytes < pB.realBytes ? 1 : 0;
        const one10PctNoLoss =
          (pA.realMs <= pB.realMs * 0.9 && pA.realBytes <= pB.realBytes * 1.02) ||
          (pA.realBytes <= pB.realBytes * 0.9 && pA.realMs <= pB.realMs * 1.02)
            ? 1
            : 0;
        domPairs.push({
          domFeatures10: [
            Math.min(3.0, lT / gT),
            Math.min(4.0, lB / gB),
            Math.max(-1.0, Math.min(1.0, (gT - lT) / gT)),
            Math.max(-2.0, Math.min(1.0, (gB - lB) / gB)),
            0.12,
            cntM(pA.modes, 'PRUNE_JOIN'),
            cntM(pA.modes, 'SPECULATE_PARALLEL'),
            cntM(pB.modes, 'PRUNE_JOIN'),
            cntM(pB.modes, 'SPECULATE_PARALLEL'),
            Math.min(1.0, E / 8.0),
          ],
          strictDom,
          one10PctNoLoss,
        });
      }
    }

    trainGroups.push({
      schemaId: spec.id,
      poolCap: spec.poolCap ?? 3,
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
      plans,
      cfPairs,
      domPairs,
    });
  }

  // Test queries (9 per split) + full Empirical Oracle outcomes
  const testSpecs =
    splitName === 'template_split'
      ? [
          { t: 'W4_unprunable_invert', cats: [testCatPool[0], testCatPool[1]], sf: 0.45, lim: 12 },
          { t: 'W4_unprunable_invert', cats: [testCatPool[2], testCatPool[3]], sf: 0.72, lim: 8 },
          { t: 'W4_unprunable_invert', cats: [testCatPool[1], testCatPool[2]], sf: 0.30, lim: 15 },
          { t: 'W7_reverse_cache_h4', cats: [testCatPool[0], testCatPool[3]], sf: 0.55, lim: 12 },
          { t: 'W7_reverse_cache_h4', cats: [testCatPool[2], testCatPool[1]], sf: 0.40, lim: 12 },
          { t: 'W7_reverse_cache_h4', cats: [testCatPool[3], testCatPool[0]], sf: 0.65, lim: 12 },
          { t: 'W8_cel_limit_h2', cats: [testCatPool[0], testCatPool[1]], sf: 0.40, lim: 12 },
          { t: 'W8_cel_limit_h2', cats: [testCatPool[2], testCatPool[3]], sf: 0.62, lim: 8 },
          { t: 'W8_cel_limit_h2', cats: [testCatPool[1], testCatPool[3]], sf: 0.28, lim: 18 },
        ]
      : [
          'W1_deep_root_sel',
          'W2_child_selective',
          'W3_1n_overfetch',
          'W4_unprunable_invert',
          'W5_correlated_pred',
          'W6_shared_pool_branch',
          'W7_reverse_cache_h4',
          'W8_cel_limit_h2',
          'W9_5node_full_chain',
        ].map((t, ti) => ({
          t,
          cats: [testCatPool[ti % 2], testCatPool[(ti + 1) % 2]],
          sf: 0.60 + (ti % 4) * 0.07,
          lim: 6 + (ti % 3) * 2,
        }));

  const testQueries: any[] = [];
  for (let ti = 0; ti < testSpecs.length; ti++) {
    const ts = testSpecs[ti];
    const q = buildParameterizedQuery(spec, env.db, ts.t, ts.cats, ts.sf, ts.lim, `${splitName}_te${ti}`);
    const rg1 = await env.runWithGreedy(q, true);
    const rg2 = await env.runWithGreedy(q, true);
    const gMs = (rg1.wallMs + rg2.wallMs) / 2;
    const gBytes = (rg1.dbBytesRead + rg2.dbBytesRead) / 2;
    const rn1 = await env.runWithGreedy(q, false);
    const rn2 = await env.runWithGreedy(q, false);
    const gNoStatsMs = (rn1.wallMs + rn2.wallMs) / 2;
    const gNoStatsBytes = (rn1.dbBytesRead + rn2.dbBytesRead) / 2;
    const oracle = await env.runEmpiricalOracle(q, 64, 2);
    const enc = env.browser.encodeQueryParams(q.dsl);
    testQueries.push({
      queryId: q.id,
      templateId: ts.t,
      dsl: q.dsl,
      category: q.category,
      isEqualityOnly: q.isEqualityOnly,
      isSloCritical: Boolean(q.isSloCritical),
      encodedQuery: enc,
      greedyMs: gMs,
      greedyBytes: gBytes,
      greedyNoStatsMs: gNoStatsMs,
      greedyNoStatsBytes: gNoStatsBytes,
      oracleFront: oracle.empiricalParetoFront.map((o) => ({
        edgeModes: o.edgeModes,
        wallMs: o.wallMs,
        dbBytesRead: o.dbBytesRead,
      })),
      allOutcomes: oracle.allOutcomes.map((o) => ({
        edgeModes: o.edgeModes,
        wallMs: o.wallMs,
        dbBytesRead: o.dbBytesRead,
      })),
    });
  }

  return {
    splitName,
    totalTracesCollected: cumulativeTraces,
    collectionTimingsMs: collectionTimings,
    trainGroups,
    testQueries,
  };
}

async function main() {
  const { artifactsDir } = getMlDirs(import.meta.url);
  const outDir = join(artifactsDir, 'per_schema_study');
  mkdirSync(outDir, { recursive: true });

  const heldOutSpecs = buildHeldOutZeroShotSpecs();
  const rng = createPrng(20261218);

  for (let sIdx = 0; sIdx < heldOutSpecs.length; sIdx++) {
    const spec = heldOutSpecs[sIdx];
    const t0 = performance.now();
    const env = await HeterogeneousTestbedEnv.create(spec, 5000 + sIdx * 137);
    const planner = new AdaptiveQueryPlanner({
      schemaGraph: env.schemaGraph,
      strategy: 'analytical_linear',
      sfMap: env.sfMap,
      profilerOptions: { warmupSamplesPerEntity: 4, explicitStoreMap: env.getExplicitStoreMap() },
    });

    // Profiler warmup across base templates
    for (let w = 0; w < 4; w++) {
      for (const t of ['W1_deep_root_sel', 'W2_child_selective', 'W3_1n_overfetch', 'W4_unprunable_invert', 'W5_correlated_pred', 'W6_shared_pool_branch', 'W7_reverse_cache_h4', 'W8_cel_limit_h2', 'W9_5node_full_chain']) {
        const q = buildParameterizedQuery(spec, env.db, t, [0, 1, 2, 3], 0.45, 12, `warm_${w}`);
        await env.runWithAdaptive(q, planner, { mode: 'balanced' }, { observe: true });
      }
    }

    const templateSplit = await collectSplitForSchema(env, spec, 'template_split', planner, rng);
    const filterSplit = await collectSplitForSchema(env, spec, 'filter_split', planner, rng);
    await env.close();

    const fileOut = join(outDir, `${spec.id}.json`);
    writeFileSync(
      fileOut,
      JSON.stringify({
        schemaId: spec.id,
        label: spec.label,
        templateSplit,
        filterSplit,
      }),
      'utf-8'
    );
    const sec = ((performance.now() - t0) / 1000).toFixed(1);
    console.log(
      `Saved ${fileOut} in ${sec}s | tmpl=${templateSplit.totalTracesCollected} traces (500@${templateSplit.collectionTimingsMs[500]}ms), filt=${filterSplit.totalTracesCollected} traces (500@${filterSplit.collectionTimingsMs[500]}ms)`
    );
  }
}

main().catch((err) => {
  console.error(err);
  process.exit(1);
});
