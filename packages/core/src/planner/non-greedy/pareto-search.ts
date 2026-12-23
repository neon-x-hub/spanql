import type { QueryNode, SchemaGraph } from '@spanql/ql-lib';
import type { SelectivityMap } from '../../io/selectivity-provider.js';
import { QueryPlanner } from '../query-planner.js';
import type { ExecutionPlan } from '../types.js';
import type {
  CostPredictionTable,
  EdgeActionMode,
  ExtractedGraphFeatures,
  ParetoPlanCandidate,
  RuleArchetypeId,
  SLAPolicy,
} from './types.js';

export function modeToContextIdx(mode: EdgeActionMode): number {
  switch (mode) {
    case 'PRUNE_JOIN':
      return 1;
    case 'CHAIN_TOP_DOWN':
      return 2;
    case 'CHAIN_BOTTOM_UP':
      return 3;
    case 'SPECULATE_PARALLEL':
      return 4;
  }
}

export function modeToCandIdx(mode: EdgeActionMode): number {
  switch (mode) {
    case 'PRUNE_JOIN':
      return 0;
    case 'CHAIN_TOP_DOWN':
      return 1;
    case 'CHAIN_BOTTOM_UP':
      return 2;
    case 'SPECULATE_PARALLEL':
      return 3;
  }
}

export interface EvaluatedPlanMetrics {
  predictedExecMs: number;
  predictedStitchMs: number;
  predictedDbBytes: number;
}

function getAllowedModesForRule(
  baseModes: readonly EdgeActionMode[],
  isList: boolean,
  fanout: number,
  pSel: number,
  cSel: number,
  rule: RuleArchetypeId
): EdgeActionMode[] {
  if (rule === 'veto_1n_prune_high_fanout' && isList && fanout >= 2.0) {
    const filtered = baseModes.filter((m) => m !== 'PRUNE_JOIN');
    if (filtered.length > 0) return filtered;
  }
  if (rule === 'strict_cbo_chain') {
    const filtered = baseModes.filter((m) => m !== 'SPECULATE_PARALLEL');
    if (filtered.length > 0) return filtered;
  }
  if (rule === 'speculate_parallel_high_rtt' && baseModes.includes('SPECULATE_PARALLEL')) {
    // Prioritize SPECULATE_PARALLEL first when unprunable or list
    return ['SPECULATE_PARALLEL', ...baseModes.filter((m) => m !== 'SPECULATE_PARALLEL')];
  }
  if (rule === 'prefer_bottom_up_selective' && cSel < pSel && baseModes.includes('CHAIN_BOTTOM_UP')) {
    return ['CHAIN_BOTTOM_UP', ...baseModes.filter((m) => m !== 'CHAIN_BOTTOM_UP')];
  }
  if (rule === 'allow_1n_prune' && baseModes.includes('PRUNE_JOIN')) {
    return ['PRUNE_JOIN', ...baseModes.filter((m) => m !== 'PRUNE_JOIN')];
  }
  return [...baseModes];
}

export function evaluateEdgeModes(
  features: ExtractedGraphFeatures,
  costTable: CostPredictionTable,
  modes: readonly EdgeActionMode[]
): EvaluatedPlanMetrics | null {
  const V = features.nodes.length;
  const E = features.edges.length;

  // 1. Resolve pruning parent pointer per node
  const prunedBy = new Int32Array(V).fill(-1);
  for (let e = 0; e < E; e++) {
    if (modes[e] === 'PRUNE_JOIN') {
      const edge = features.edges[e];
      const pIdx = features.nodeIndexById.get(edge.parent.node_id)!;
      const cIdx = features.nodeIndexById.get(edge.child.node_id)!;
      prunedBy[cIdx] = pIdx;
    }
  }

  const getActive = (idx: number): number => {
    let cur = idx;
    let guard = 0;
    while (prunedBy[cur] !== -1 && guard++ < V) {
      cur = prunedBy[cur];
    }
    return cur;
  };

  // 2. Build active DAG adjacency and detect cycles
  const deps: number[][] = Array.from({ length: V }, () => []);
  const succs: number[][] = Array.from({ length: V }, () => []);
  const inDegree = new Int32Array(V);
  const isActive = new Uint8Array(V);
  for (let i = 0; i < V; i++) {
    if (prunedBy[i] === -1) isActive[i] = 1;
  }

  for (let e = 0; e < E; e++) {
    const mode = modes[e];
    if (mode === 'PRUNE_JOIN' || mode === 'SPECULATE_PARALLEL') continue;
    const edge = features.edges[e];
    const pAct = getActive(features.nodeIndexById.get(edge.parent.node_id)!);
    const cAct = getActive(features.nodeIndexById.get(edge.child.node_id)!);
    if (pAct === cAct) continue;

    const from = mode === 'CHAIN_TOP_DOWN' ? pAct : cAct;
    const to = mode === 'CHAIN_TOP_DOWN' ? cAct : pAct;
    if (!succs[from].includes(to)) {
      succs[from].push(to);
      deps[to].push(from);
      inDegree[to] += 1;
    }
  }

  // Topological order check
  const topo: number[] = [];
  const q: number[] = [];
  const remIn = new Int32Array(inDegree);
  for (let i = 0; i < V; i++) {
    if (isActive[i] && remIn[i] === 0) q.push(i);
  }
  while (q.length > 0) {
    const u = q.shift()!;
    topo.push(u);
    for (const v of succs[u]) {
      remIn[v] -= 1;
      if (remIn[v] === 0) q.push(v);
    }
  }
  let activeCount = 0;
  for (let i = 0; i < V; i++) if (isActive[i]) activeCount++;
  if (topo.length < activeCount) {
    return null; // Cycle detected, invalid DAG
  }

  // 3. Per-node effective latency & DB bytes given incoming chain / outgoing prune
  const pruneSelFactor = new Float64Array(V).fill(1.0);
  for (let e = 0; e < E; e++) {
    if (modes[e] === 'PRUNE_JOIN') {
      const edge = features.edges[e];
      const pAct = getActive(features.nodeIndexById.get(edge.parent.node_id)!);
      const cIdx = features.nodeIndexById.get(edge.child.node_id)!;
      const cSel = Math.max(0.12, Math.min(1.0, features.edgeFeatures[e][9]));
      if (features.nodeFeatures[cIdx][7] > 0.5) {
        pruneSelFactor[pAct] *= Math.max(0.18, cSel);
      }
    }
  }

  const nodeBaseMs = new Float64Array(V);
  const nodeContention = new Float64Array(V);
  let totalDbBytes = 0;
  let totalStitchMs = 0;

  for (let i = 0; i < V; i++) {
    if (!isActive[i]) continue;
    const constrainedByParent = features.edges.some((edge, eIdx) => {
      if (modes[eIdx] !== 'CHAIN_TOP_DOWN') return false;
      const cAct = getActive(features.nodeIndexById.get(edge.child.node_id)!);
      return cAct === i;
    });
    const constrainedByChild = features.edges.some((edge, eIdx) => {
      if (modes[eIdx] !== 'CHAIN_BOTTOM_UP') return false;
      const pAct = getActive(features.nodeIndexById.get(edge.parent.node_id)!);
      return pAct === i;
    });

    const costRec = constrainedByChild
      ? costTable.nodeUnderChildChain[i]
      : constrainedByParent
        ? costTable.nodeUnderParentChain[i]
        : costTable.nodeStandalone[i];

    nodeBaseMs[i] = costRec.baseMs * (0.4 + 0.6 * pruneSelFactor[i]);
    nodeContention[i] = costRec.contentionSlopeMs;
    totalDbBytes += costRec.dbBytes * pruneSelFactor[i];
  }

  // Apply PRUNE_JOIN costs, StitchingEngine costs, and learned counterfactual residuals INSIDE nodeBaseMs
  // so that the wave `max(...)` computation naturally treats residuals as non-linear per-edge latencies.
  for (let e = 0; e < E; e++) {
    const edge = features.edges[e];
    const ec = costTable.edgeCosts[e];
    if (modes[e] !== 'PRUNE_JOIN') {
      totalStitchMs += ec.stitchMs;
    }
    if (modes[e] === 'PRUNE_JOIN') {
      const pAct = getActive(features.nodeIndexById.get(edge.parent.node_id)!);
      const cIdx = features.nodeIndexById.get(edge.child.node_id)!;
      nodeBaseMs[pAct] += ec.pruneJoinParentExtraMs;
      // nodeUnderParentChain[cIdx].dbBytes already incorporates pSel via estInboundKeys;
      // apply width-based 1:N column duplication multiplier directly.
      totalDbBytes += costTable.nodeUnderParentChain[cIdx].dbBytes * ec.pruneJoinBytesMultiplier;
    }

    if (costTable.residualLookup && e < costTable.residualLookup.edgeCount) {
      const pEdgeIdx = features.parentEdgeIndices?.[e] ?? -1;
      const pCtxIdx = pEdgeIdx === -1 ? 0 : modeToContextIdx(modes[pEdgeIdx]);
      const cModeIdx = modeToCandIdx(modes[e]);
      const off = ((e * 5 + pCtxIdx) * 4 + cModeIdx) * 3;
      const resMs = costTable.residualLookup.data[off];
      const resBytes = costTable.residualLookup.data[off + 1];

      const targetIdx =
        modes[e] === 'CHAIN_BOTTOM_UP'
          ? getActive(features.nodeIndexById.get(edge.parent.node_id)!)
          : getActive(features.nodeIndexById.get(edge.child.node_id)!);
      nodeBaseMs[targetIdx] = Math.max(0.05, nodeBaseMs[targetIdx] + resMs);
      totalDbBytes = Math.max(64, totalDbBytes + resBytes);
    }
  }

  // 4. Simulate DAG wave critical-path schedule accounting for same-store concurrency
  const startMs = new Float64Array(V);
  const finishMs = new Float64Array(V);

  // First pass: ideal start times from DAG dependencies
  for (const u of topo) {
    let earliest = 0;
    for (const d of deps[u]) {
      if (finishMs[d] > earliest) earliest = finishMs[d];
    }
    startMs[u] = earliest;
    finishMs[u] = earliest + nodeBaseMs[u];
  }

  // Second pass: adjust durations for concurrent overlap on same backing store
  let makespan = 0;
  for (const u of topo) {
    let earliest = 0;
    for (const d of deps[u]) {
      if (finishMs[d] > earliest) earliest = finishMs[d];
    }
    let concurrentOnStore = 0;
    for (const other of topo) {
      if (other === u) continue;
      if (features.storeIds[u] !== features.storeIds[other]) continue;
      if (startMs[other] < earliest + nodeBaseMs[u] && finishMs[other] > earliest) {
        concurrentOnStore += 1;
      }
    }
    startMs[u] = earliest;
    finishMs[u] = earliest + nodeBaseMs[u] + nodeContention[u] * concurrentOnStore;
    if (finishMs[u] > makespan) makespan = finishMs[u];
  }

  return {
    predictedExecMs: makespan,
    predictedStitchMs: totalStitchMs,
    predictedDbBytes: totalDbBytes,
  };
}

export function buildExecutionPlanFromModes(
  features: ExtractedGraphFeatures,
  modes: readonly EdgeActionMode[]
): ExecutionPlan {
  const V = features.nodes.length;
  const E = features.edges.length;

  // Reset node statuses cleanly
  for (const node of features.nodes) {
    node.status = 'PENDING';
    node.pruned_by = null;
    node.dependency_count = 0;
  }

  for (let e = 0; e < E; e++) {
    if (modes[e] === 'PRUNE_JOIN') {
      const edge = features.edges[e];
      edge.child.status = 'PRUNED';
      edge.child.pruned_by = edge.parent;
    }
  }

  const getActiveNode = (idx: number) => {
    let cur = features.nodes[idx];
    let guard = 0;
    while (cur.status === 'PRUNED' && cur.pruned_by && guard++ < V) {
      cur = cur.pruned_by;
    }
    return cur;
  };

  const activeNodes = features.nodes.filter((n) => n.status !== 'PRUNED');
  const depsMap = new Map<number, number[]>();
  const succsMap = new Map<number, number[]>();
  for (const n of activeNodes) {
    depsMap.set(n.node_id, []);
    succsMap.set(n.node_id, []);
  }

  for (let e = 0; e < E; e++) {
    const mode = modes[e];
    if (mode === 'PRUNE_JOIN' || mode === 'SPECULATE_PARALLEL') continue;
    const edge = features.edges[e];
    const pAct = getActiveNode(features.nodeIndexById.get(edge.parent.node_id)!);
    const cAct = getActiveNode(features.nodeIndexById.get(edge.child.node_id)!);
    if (pAct.node_id === cAct.node_id) continue;

    const fromId = mode === 'CHAIN_TOP_DOWN' ? pAct.node_id : cAct.node_id;
    const toId = mode === 'CHAIN_TOP_DOWN' ? cAct.node_id : pAct.node_id;

    const dArr = depsMap.get(toId)!;
    if (!dArr.includes(fromId)) {
      dArr.push(fromId);
      succsMap.get(fromId)!.push(toId);
    }
  }

  const entrypoints: number[] = [];
  for (const n of activeNodes) {
    const d = depsMap.get(n.node_id)!;
    n.dependency_count = d.length;
    if (d.length === 0) entrypoints.push(n.node_id);
  }
  entrypoints.sort((a, b) => a - b);

  const tasks = activeNodes
    .map((n) => {
      const dependencies = [...depsMap.get(n.node_id)!].sort((a, b) => a - b);
      const dependents = [...succsMap.get(n.node_id)!].sort((a, b) => a - b);
      return { node_id: n.node_id, type: n.type, dependencies, dependents };
    })
    .sort((a, b) => a.node_id - b.node_id);

  return { entrypoints, tasks };
}

function computeParetoFrontRaw(
  candidates: Array<{
    edgeModes: EdgeActionMode[];
    predictedExecMs: number;
    predictedStitchMs: number;
    predictedTotalMs: number;
    predictedDbBytes: number;
  }>
) {
  const sorted = [...candidates].sort(
    (a, b) => a.predictedTotalMs - b.predictedTotalMs || a.predictedDbBytes - b.predictedDbBytes
  );
  const front: typeof candidates = [];
  let bestBytes = Infinity;
  for (const c of sorted) {
    if (c.predictedDbBytes < bestBytes - 1e-6) {
      front.push(c);
      bestBytes = c.predictedDbBytes;
    }
  }
  return front;
}

export function selectFromParetoFront(front: ParetoPlanCandidate[], sla: SLAPolicy): ParetoPlanCandidate {
  if (front.length === 1) return front[0];

  if (sla.mode === 'latency_first') {
    if (sla.maxDbBytes !== undefined) {
      const feasible = front.filter((c) => c.predictedDbBytes <= sla.maxDbBytes!);
      if (feasible.length > 0) return feasible[0];
    }
    return front[0];
  }

  if (sla.mode === 'io_capped') {
    const maxB = sla.maxDbBytes ?? front[0].predictedDbBytes;
    const feasible = front.filter((c) => c.predictedDbBytes <= maxB);
    if (feasible.length > 0) return feasible[0];
    return front[front.length - 1];
  }

  // balanced scalarization over normalized trade-off
  const lambda = sla.ioWeightLambda ?? 0.00005; // ms per byte
  let best = front[0];
  let bestScore = Infinity;
  for (const c of front) {
    const score = c.predictedTotalMs + lambda * c.predictedDbBytes;
    if (score < bestScore) {
      bestScore = score;
      best = c;
    }
  }
  return best;
}

/**
 * Option A Non-Greedy Search:
 * - Exact Branch-and-Bound for small trees (|E| <= 5, <= 1024 states)
 * - Time-bounded Branch-and-Bound + Iterated Local Search (<= 0.40ms) for larger trees
 */
export function searchParetoPlans(
  features: ExtractedGraphFeatures,
  costTable: CostPredictionTable,
  sla: SLAPolicy,
  ruleArchetype: RuleArchetypeId = 'balanced_default',
  searchBudgetMs = 0.4
): {
  chosen: ParetoPlanCandidate;
  paretoFront: ParetoPlanCandidate[];
  searchMs: number;
} {
  const t0 = performance.now();
  const E = features.edges.length;

  if (E === 0) {
    const evalRes = evaluateEdgeModes(features, costTable, [])!;
    const plan = buildExecutionPlanFromModes(features, []);
    const candidate: ParetoPlanCandidate = {
      edgeModes: [],
      plan,
      predictedExecMs: evalRes.predictedExecMs,
      predictedStitchMs: evalRes.predictedStitchMs,
      predictedTotalMs: evalRes.predictedExecMs + evalRes.predictedStitchMs,
      predictedDbBytes: evalRes.predictedDbBytes,
      planningTimeMs: performance.now() - t0,
    };
    return { chosen: candidate, paretoFront: [candidate], searchMs: candidate.planningTimeMs };
  }

  const modeChoices: EdgeActionMode[][] = features.edges.map((edge, idx) => {
    const ef = features.edgeFeatures[idx];
    const fanout = Math.expm1(ef[5] * 5.0);
    const pSel = ef[8];
    const cSel = ef[9];
    return getAllowedModesForRule(edge.eligibleModes, edge.isList, fanout, pSel, cSel, ruleArchetype);
  });

  // Optimistic lower bound on min per-node standalone latency for B&B pruning
  const minNodeLatency = features.nodes.reduce(
    (m, _, i) => Math.min(m, costTable.nodeUnderParentChain[i].baseMs, costTable.nodeStandalone[i].baseMs),
    Infinity
  );

  const candidates: Array<{
    edgeModes: EdgeActionMode[];
    predictedExecMs: number;
    predictedStitchMs: number;
    predictedTotalMs: number;
    predictedDbBytes: number;
  }> = [];
  let bestLatencySoFar = Infinity;
  let bestBytesAtMinLat = Infinity;
  const maxStates = E <= 5 ? 1024 : 256;
  let visited = 0;

  const currentModes: EdgeActionMode[] = new Array(E);

  const recordCandidate = (modes: EdgeActionMode[]) => {
    const metrics = evaluateEdgeModes(features, costTable, modes);
    if (!metrics) return;
    const totalMs = metrics.predictedExecMs + metrics.predictedStitchMs;
    candidates.push({
      edgeModes: [...modes],
      predictedExecMs: metrics.predictedExecMs,
      predictedStitchMs: metrics.predictedStitchMs,
      predictedTotalMs: totalMs,
      predictedDbBytes: metrics.predictedDbBytes,
    });
    if (totalMs < bestLatencySoFar) {
      bestLatencySoFar = totalMs;
      bestBytesAtMinLat = metrics.predictedDbBytes;
    }
  };

  const dfs = (depth: number, optimLatBound: number) => {
    if (visited >= maxStates || (E > 5 && performance.now() - t0 > searchBudgetMs * 0.7)) {
      return;
    }
    if (depth === E) {
      visited += 1;
      recordCandidate(currentModes);
      return;
    }
    // Admissible lower-bound prune only when solely latency_first and clearly dominated
    if (
      sla.mode === 'latency_first' &&
      sla.maxDbBytes === undefined &&
      optimLatBound > bestLatencySoFar * 1.15 &&
      bestBytesAtMinLat < Infinity
    ) {
      return;
    }

    for (const m of modeChoices[depth]) {
      currentModes[depth] = m;
      const lb = depth === 0 ? minNodeLatency : optimLatBound;
      dfs(depth + 1, lb);
    }
  };

  if (E <= 5) {
    dfs(0, 0);
  } else {
    // Seed with greedy-ordered baseline + local search neighborhood within 0.40ms budget
    const greedySeed = modeChoices.map((choices) => choices[0]);
    recordCandidate(greedySeed);

    // Coordinate ascent / 1-opt & 2-opt neighborhood search over edges
    let seed = [...greedySeed];
    for (let pass = 0; pass < 3 && performance.now() - t0 < searchBudgetMs; pass++) {
      let improved = false;
      for (let e = 0; e < E && performance.now() - t0 < searchBudgetMs; e++) {
        for (const alt of modeChoices[e]) {
          if (alt === seed[e]) continue;
          const trial = [...seed];
          trial[e] = alt;
          recordCandidate(trial);
          const last = candidates[candidates.length - 1];
          if (last && last.predictedTotalMs < bestLatencySoFar + 1e-6) {
            seed = trial;
            improved = true;
          }
        }
      }
      if (!improved) break;
    }
  }

  const rawFront = computeParetoFrontRaw(candidates);
  const front: ParetoPlanCandidate[] = rawFront.map((c) => ({
    ...c,
    plan: buildExecutionPlanFromModes(features, c.edgeModes),
    planningTimeMs: 0,
  }));
  const chosen = selectFromParetoFront(front, sla);
  // Ensure QueryNode properties reflect the final chosen plan!
  chosen.plan = buildExecutionPlanFromModes(features, chosen.edgeModes);
  const searchMs = performance.now() - t0;
  chosen.planningTimeMs = searchMs;

  return { chosen, paretoFront: front, searchMs };
}

/**
 * HEFT-Analytical Baseline (adaptation of Topcuoglu, Hariri, & Wu, IEEE TPDS 2002):
 * Computes upward ranks using EWMA resolver times and edge transfer costs across
 * non-pruned orientations, picking the lowest makespan schedule on heterogeneous stores.
 */
export function scheduleWithHEFT(
  features: ExtractedGraphFeatures,
  costTable: CostPredictionTable
): {
  chosen: ParetoPlanCandidate;
  searchMs: number;
} {
  const t0 = performance.now();
  const E = features.edges.length;
  const V = features.nodes.length;

  // Evaluate candidate direction assignments (excluding SPECULATE_PARALLEL unless unlinked)
  // ranked by HEFT upward rank priority
  const baseChoices: EdgeActionMode[][] = features.edges.map((edge) => {
    const opts: EdgeActionMode[] = [];
    if (edge.canPrune) opts.push('PRUNE_JOIN');
    if (edge.hasPtoC) opts.push('CHAIN_TOP_DOWN');
    if (edge.hasCtoP) opts.push('CHAIN_BOTTOM_UP');
    if (opts.length === 0) opts.push('SPECULATE_PARALLEL');
    return opts;
  });

  // Compute upward rank heuristic per node to bias direction of bidirectional edges
  const rankU = new Float64Array(V);
  const computeUpwardRank = (idx: number): number => {
    let maxChild = 0;
    for (let e = 0; e < E; e++) {
      const edge = features.edges[e];
      const pIdx = features.nodeIndexById.get(edge.parent.node_id)!;
      if (pIdx === idx) {
        const cIdx = features.nodeIndexById.get(edge.child.node_id)!;
        const comm = costTable.nodeUnderParentChain[cIdx].dbBytes / 100000.0;
        const r = comm + computeUpwardRank(cIdx);
        if (r > maxChild) maxChild = r;
      }
    }
    rankU[idx] = costTable.nodeStandalone[idx].baseMs + maxChild;
    return rankU[idx];
  };
  if (V > 0) computeUpwardRank(0);

  const modes: EdgeActionMode[] = features.edges.map((edge, e) => {
    const choices = baseChoices[e];
    if (choices.includes('PRUNE_JOIN')) return 'PRUNE_JOIN';
    const pIdx = features.nodeIndexById.get(edge.parent.node_id)!;
    const cIdx = features.nodeIndexById.get(edge.child.node_id)!;
    if (choices.includes('CHAIN_TOP_DOWN') && choices.includes('CHAIN_BOTTOM_UP')) {
      return rankU[cIdx] > rankU[pIdx] ? 'CHAIN_TOP_DOWN' : 'CHAIN_BOTTOM_UP';
    }
    return choices[0];
  });

  const metrics = evaluateEdgeModes(features, costTable, modes)!;
  const plan = buildExecutionPlanFromModes(features, modes);
  const searchMs = performance.now() - t0;

  return {
    chosen: {
      edgeModes: modes,
      plan,
      predictedExecMs: metrics.predictedExecMs,
      predictedStitchMs: metrics.predictedStitchMs,
      predictedTotalMs: metrics.predictedExecMs + metrics.predictedStitchMs,
      predictedDbBytes: metrics.predictedDbBytes,
      planningTimeMs: searchMs,
    },
    searchMs,
  };
}

/**
 * Computes the exact EdgeActionMode[] chosen by SpanQL's standard Greedy QueryPlanner
 * and returns its evaluated candidate metrics using the active CostPredictionTable.
 */
export function evaluateGreedyFallbackCandidate(
  root: QueryNode,
  schemaGraph: SchemaGraph,
  sfMap: SelectivityMap,
  features: ExtractedGraphFeatures,
  costTable: CostPredictionTable
): ParetoPlanCandidate {
  const t0 = performance.now();
  const greedyPlanner = new QueryPlanner({ schemaGraph, sfMap });
  const greedyPlan = greedyPlanner.generatePlan(root);

  const taskDeps = new Map<number, number[]>();
  for (const t of greedyPlan.tasks) {
    taskDeps.set(t.node_id, t.dependencies);
  }

  const getActiveNodeId = (n: QueryNode): number => {
    let cur: QueryNode = n;
    let guard = 0;
    while (cur.status === 'PRUNED' && cur.pruned_by && guard++ < features.nodes.length) {
      cur = cur.pruned_by;
    }
    return cur.node_id;
  };

  const edgeModes: EdgeActionMode[] = features.edges.map((edge) => {
    if (edge.child.status === 'PRUNED') {
      return 'PRUNE_JOIN';
    }
    const pActId = getActiveNodeId(edge.parent);
    const cActId = getActiveNodeId(edge.child);
    if (pActId !== cActId) {
      const cDeps = taskDeps.get(cActId) ?? [];
      if (cDeps.includes(pActId)) return 'CHAIN_TOP_DOWN';
      const pDeps = taskDeps.get(pActId) ?? [];
      if (pDeps.includes(cActId)) return 'CHAIN_BOTTOM_UP';
    }
    return 'SPECULATE_PARALLEL';
  });

  const evalMetrics = evaluateEdgeModes(features, costTable, edgeModes);
  const predictedExecMs = evalMetrics ? evalMetrics.predictedExecMs : 5.0;
  const predictedStitchMs = evalMetrics ? evalMetrics.predictedStitchMs : 0.1;
  const predictedDbBytes = evalMetrics ? evalMetrics.predictedDbBytes : 1024;
  // Re-build clean QueryNode flags & ExecutionPlan matching greedy
  const cleanPlan = buildExecutionPlanFromModes(features, edgeModes);

  return {
    edgeModes,
    plan: cleanPlan,
    predictedExecMs,
    predictedStitchMs,
    predictedTotalMs: predictedExecMs + predictedStitchMs,
    predictedDbBytes,
    planningTimeMs: performance.now() - t0,
  };
}
