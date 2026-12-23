import { mkdirSync, readFileSync, writeFileSync } from 'node:fs';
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

const NUM_QUERIES_PER_SPLIT = 100;
const MAX_PLANS_PER_QUERY = 16;
const ITERS_PER_PLAN = 3;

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
  catPool: readonly number[],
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
    default:
      return {
        id: `${templateId}_${instanceTag}`,
        category: 'full_5node',
        rootEntity: e1.name,
        isEqualityOnly: true,
        dsl: `${e1.name}:\n  id\n  cat: "${pickCat(e1, 1)}"\n  ${r12.field}:\n    id\n    cat\n    ${r23.field}:\n      id\n      score\n      ${r34.field}:\n        id\n        cat`,
      };
  }
}

function selectDense16Plans(
  combos: EdgeActionMode[][],
  greedyModes: EdgeActionMode[],
  rng: () => number
): EdgeActionMode[][] {
  if (combos.length <= MAX_PLANS_PER_QUERY) return [...combos];
  const chosen: EdgeActionMode[][] = [];
  const seen = new Set<string>();
  const add = (m: EdgeActionMode[]) => {
    const k = m.join(',');
    if (!seen.has(k) && chosen.length < MAX_PLANS_PER_QUERY) {
      seen.add(k);
      chosen.push(m);
    }
  };
  const hamming = (a: EdgeActionMode[], b: EdgeActionMode[]) => {
    let d = 0;
    for (let i = 0; i < a.length; i++) if (a[i] !== b[i]) d++;
    return d;
  };

  add(greedyModes);
  // 1-hop counterfactual neighbors from greedy first
  const oneHop = combos.filter((c) => hamming(c, greedyModes) === 1);
  for (const c of oneHop) add(c);

  // 2-hop / counterfactual neighbors of oneHop anchors so cfPairs form a dense local lattice
  const anchors = chosen.slice(1, Math.min(4, chosen.length));
  for (const a of anchors) {
    const neighbors = combos.filter((c) => hamming(c, a) === 1);
    for (const n of neighbors) add(n);
  }

  // Fill remaining slots with SPECULATE_PARALLEL + diverse combos
  const specRich = combos.filter((c) => c.includes('SPECULATE_PARALLEL'));
  for (const s of specRich) {
    if (chosen.length >= MAX_PLANS_PER_QUERY) break;
    add(s);
  }
  let guard = 0;
  while (chosen.length < MAX_PLANS_PER_QUERY && guard++ < 120) {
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

async function collectDenseSplit(
  env: HeterogeneousTestbedEnv,
  spec: MultiStoreSchemaSpec,
  splitName: 'template_split' | 'filter_split',
  existingTestQueries: any[],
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

  const trainGroups: any[] = [];
  let totalExecutions = 0;
  let totalPlans = 0;
  const tStart = performance.now();

  for (let gi = 0; gi < NUM_QUERIES_PER_SPLIT; gi++) {
    const tmpl = trainTemplates[gi % trainTemplates.length];
    const scoreFrac = splitName === 'template_split' ? 0.15 + (gi % 7) * 0.1 : 0.12 + (gi % 5) * 0.08;
    const limitVal = [10, 12, 16, 20][gi % 4];
    const shiftedCats = [
      trainCatPool[gi % trainCatPool.length],
      trainCatPool[(gi + 1) % trainCatPool.length],
    ];
    const q = buildParameterizedQuery(spec, env.db, tmpl, shiftedCats, scoreFrac, limitVal, `dense_${splitName}_tr${gi}`);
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

    const greedyCand = evaluateGreedyFallbackCandidate(probeRoot, env.schemaGraph, env.sfMap, features, baseTable);
    const sampled = selectDense16Plans(combos, greedyCand.edgeModes, rng);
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

      let wallSum = 0;
      let bytesSum = 0;
      for (let it = 0; it < ITERS_PER_PLAN; it++) {
        const exec = await executeOnceAndMeasure(env, planner, encoded, modes);
        totalExecutions += 1;
        wallSum += exec.wallMs;
        bytesSum += exec.realBytes;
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
      }
      const meanMs = wallSum / ITERS_PER_PLAN;
      const meanBytes = bytesSum / ITERS_PER_PLAN;
      totalPlans += 1;

      if (modes.join(',') === greedyCand.edgeModes.join(',')) {
        greedyRealMs = meanMs;
        greedyRealBytes = meanBytes;
      }

      plans.push({
        modes,
        modeIdx: modes.map((m) => modeToCandIdx(m)),
        parentCtxIdx: features.edges.map((_, eIdx) => {
          const pe = features.parentEdgeIndices[eIdx];
          return pe === -1 ? 0 : modeToContextIdx(modes[pe]);
        }),
        realMs: meanMs,
        realBytes: meanBytes,
        schedBaseMs,
        schedBaseBytes,
        cumulativeTraceIdx: totalExecutions,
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

  const totalCf = trainGroups.reduce((s, g) => s + g.cfPairs.length, 0);
  const collectWallS = Number(((performance.now() - tStart) / 1000).toFixed(2));
  return {
    splitName,
    numQueries: trainGroups.length,
    totalPlans,
    totalExecutions,
    totalCfPairs: totalCf,
    cfPairsPerQuery: Number((totalCf / Math.max(1, trainGroups.length)).toFixed(2)),
    plansPerQuery: Number((totalPlans / Math.max(1, trainGroups.length)).toFixed(2)),
    collectWallS,
    trainGroups,
    testQueries: existingTestQueries,
  };
}

async function main() {
  const { artifactsDir } = getMlDirs(import.meta.url);
  const studyDir = join(artifactsDir, 'per_schema_study');
  const outDir = join(artifactsDir, 'per_schema_dense');
  mkdirSync(outDir, { recursive: true });

  const heldOutSpecs = buildHeldOutZeroShotSpecs();
  const rng = createPrng(20261219);

  for (let sIdx = 0; sIdx < heldOutSpecs.length; sIdx++) {
    const spec = heldOutSpecs[sIdx];
    const studyJson = JSON.parse(readFileSync(join(studyDir, `${spec.id}.json`), 'utf-8'));
    const env = await HeterogeneousTestbedEnv.create(spec, 5500 + sIdx * 137);
    const planner = new AdaptiveQueryPlanner({
      schemaGraph: env.schemaGraph,
      strategy: 'analytical_linear',
      sfMap: env.sfMap,
      profilerOptions: { warmupSamplesPerEntity: 4, explicitStoreMap: env.getExplicitStoreMap() },
    });

    for (let w = 0; w < 4; w++) {
      for (const t of [
        'W1_deep_root_sel',
        'W2_child_selective',
        'W3_1n_overfetch',
        'W4_unprunable_invert',
        'W5_correlated_pred',
        'W6_shared_pool_branch',
        'W7_reverse_cache_h4',
        'W8_cel_limit_h2',
        'W9_5node_full_chain',
      ]) {
        const q = buildParameterizedQuery(spec, env.db, t, [0, 1, 2, 3], 0.45, 12, `dense_warm_${w}`);
        await env.runWithAdaptive(q, planner, { mode: 'balanced' }, { observe: true });
      }
    }

    const templateSplit = await collectDenseSplit(
      env,
      spec,
      'template_split',
      studyJson.templateSplit.testQueries,
      planner,
      rng
    );
    const filterSplit = await collectDenseSplit(
      env,
      spec,
      'filter_split',
      studyJson.filterSplit.testQueries,
      planner,
      rng
    );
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
    console.log(
      `Saved Dense ${spec.id} | tmpl: ${templateSplit.totalExecutions} execs (${templateSplit.collectWallS}s, ${templateSplit.cfPairsPerQuery} cf/q) | filt: ${filterSplit.totalExecutions} execs (${filterSplit.collectWallS}s, ${filterSplit.cfPairsPerQuery} cf/q)`
    );
  }
}

main().catch((err) => {
  console.error(err);
  process.exit(1);
});
