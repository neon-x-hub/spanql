import type { QueryNode } from '@spanql/ql-lib';
import {
  RULE_ARCHETYPES,
  type EdgeActionMode,
  type ExtractedGraphFeatures,
  type ParetoPlanCandidate,
  type RuleArchetypeId,
  type SLAPolicy,
} from './types.js';
import { getOperatorSignature } from './feature-extractor.js';
import type { OnlineTelemetryProfiler } from './telemetry-profiler.js';
import { buildExecutionPlanFromModes } from './pareto-search.js';

export type BanditAlgorithm = 'sw_ucb' | 'd_ucb' | 'lin_ucb' | 'none';

export interface BanditOptions {
  algorithm?: BanditAlgorithm;
  windowSize?: number; // SW-UCB tau
  discountGamma?: number; // D-UCB gamma
  ucbCoeff?: number;
  explorationBudgetRate?: number; // max fraction of exploratory queries (default 0.02)
  guardrailP99Multiplier?: number; // e.g. 1.5x incumbent p99
  cooldownQueries?: number;
}

interface ArmObservation {
  step: number;
  reward: number; // higher is better: negative normalized latency
}

export class RuleArchetypeBandit {
  private readonly algo: BanditAlgorithm;
  private readonly tau: number;
  private readonly gamma: number;
  private readonly ucbCoeff: number;
  private readonly explorationRate: number;
  private readonly guardrailMult: number;
  private readonly cooldownQueries: number;

  private stepCount = 0;
  private windowHist = new Map<RuleArchetypeId, ArmObservation[]>();
  private dCounts = new Map<RuleArchetypeId, number>();
  private dRewards = new Map<RuleArchetypeId, number>();
  private blacklistUntilStep = new Map<RuleArchetypeId, number>();
  private incumbentLatencies: number[] = [];
  private totalExplored = 0;
  private burstRemaining = 0;

  // LinUCB per-arm diagonal-ridge state (6 context dims)
  private readonly ctxDim = 6;
  private linA = new Map<RuleArchetypeId, Float64Array>();
  private linB = new Map<RuleArchetypeId, Float64Array>();

  constructor(options: BanditOptions = {}) {
    this.algo = options.algorithm ?? 'sw_ucb';
    this.tau = options.windowSize ?? 80;
    this.gamma = options.discountGamma ?? 0.96;
    this.ucbCoeff = options.ucbCoeff ?? 0.35;
    this.explorationRate = options.explorationBudgetRate ?? 0.02;
    this.guardrailMult = options.guardrailP99Multiplier ?? 1.5;
    this.cooldownQueries = options.cooldownQueries ?? 40;

    for (const arm of RULE_ARCHETYPES) {
      this.windowHist.set(arm, []);
      this.dCounts.set(arm, 0);
      this.dRewards.set(arm, 0);
      this.blacklistUntilStep.set(arm, -1);

      const a = new Float64Array(this.ctxDim).fill(1.0); // diagonal ridge
      const b = new Float64Array(this.ctxDim).fill(0.0);
      this.linA.set(arm, a);
      this.linB.set(arm, b);
    }
  }

  private buildContextVector(features: ExtractedGraphFeatures): Float64Array {
    const vec = new Float64Array(this.ctxDim);
    const V = Math.max(1, features.nodes.length);
    const E = Math.max(1, features.edges.length);
    let listCount = 0;
    let avgFan = 0;
    let sameStoreCount = 0;
    for (const ef of features.edgeFeatures) {
      listCount += ef[0];
      avgFan += ef[5];
      sameStoreCount += ef[7];
    }
    let avgBase = 0;
    let filtFrac = 0;
    for (const nf of features.nodeFeatures) {
      avgBase += nf[14];
      filtFrac += nf[7];
    }
    vec[0] = Math.min(1, V / 8.0);
    vec[1] = listCount / E;
    vec[2] = avgFan / E;
    vec[3] = sameStoreCount / E;
    vec[4] = avgBase / V;
    vec[5] = filtFrac / V;
    return vec;
  }

  triggerDriftBurst(steps = 15): void {
    this.burstRemaining = Math.max(this.burstRemaining, steps);
  }

  selectRule(
    features: ExtractedGraphFeatures,
    opts: { allowExplore: boolean; isSloCritical?: boolean }
  ): { rule: RuleArchetypeId; isExploration: boolean } {
    this.stepCount += 1;
    if (this.algo === 'none' || !opts.allowExplore || opts.isSloCritical) {
      return { rule: this.getBestIncumbent(features), isExploration: false };
    }

    // Strict exploration budget cap (temporarily boosted when ADWIN detects regime drift)
    const activeRate = this.burstRemaining > 0 ? Math.max(this.explorationRate, 0.30) : this.explorationRate;
    if (this.burstRemaining > 0) this.burstRemaining -= 1;
    const maxExploreAllowed = Math.max(1, Math.floor(this.stepCount * activeRate));
    const budgetAvailable = this.totalExplored < maxExploreAllowed || this.burstRemaining > 0;

    const ctx = this.buildContextVector(features);
    let bestArm: RuleArchetypeId = 'balanced_default';
    let bestScore = -Infinity;

    for (const arm of RULE_ARCHETYPES) {
      const blUntil = this.blacklistUntilStep.get(arm) ?? -1;
      if (this.stepCount <= blUntil) continue;

      let ucbScore: number;
      if (this.algo === 'sw_ucb') {
        const obs = this.windowHist.get(arm)!.filter((o) => this.stepCount - o.step <= this.tau);
        this.windowHist.set(arm, obs);
        if (obs.length === 0) {
          ucbScore = budgetAvailable ? 1e6 : 0;
        } else {
          const mean = obs.reduce((s, o) => s + o.reward, 0) / obs.length;
          const bonus =
            budgetAvailable
              ? this.ucbCoeff * Math.sqrt(Math.log(Math.min(this.stepCount, this.tau) + 1) / obs.length)
              : 0;
          ucbScore = mean + bonus;
        }
      } else if (this.algo === 'd_ucb') {
        const n = this.dCounts.get(arm)!;
        const r = this.dRewards.get(arm)!;
        const totalN = Array.from(this.dCounts.values()).reduce((s, v) => s + v, 0);
        if (n < 1e-3) {
          ucbScore = budgetAvailable ? 1e6 : 0;
        } else {
          const mean = r / n;
          const bonus = budgetAvailable ? this.ucbCoeff * Math.sqrt(Math.log(totalN + 1) / n) : 0;
          ucbScore = mean + bonus;
        }
      } else {
        // lin_ucb (diagonal ridge)
        const a = this.linA.get(arm)!;
        const b = this.linB.get(arm)!;
        let pred = 0;
        let varTerm = 0;
        for (let k = 0; k < this.ctxDim; k++) {
          const theta = b[k] / a[k];
          pred += theta * ctx[k];
          varTerm += (ctx[k] * ctx[k]) / a[k];
        }
        ucbScore = pred + (budgetAvailable ? this.ucbCoeff * Math.sqrt(varTerm) : 0);
      }

      if (ucbScore > bestScore) {
        bestScore = ucbScore;
        bestArm = arm;
      }
    }

    const incumbent = this.getBestIncumbent(features);
    const isExplore = bestArm !== incumbent && budgetAvailable;
    if (isExplore) {
      this.totalExplored += 1;
      return { rule: bestArm, isExploration: true };
    }
    return { rule: incumbent, isExploration: false };
  }

  private getBestIncumbent(features: ExtractedGraphFeatures): RuleArchetypeId {
    if (this.algo === 'none') return 'balanced_default';
    const ctx = this.buildContextVector(features);
    let bestArm: RuleArchetypeId = 'balanced_default';
    let bestMean = -Infinity;

    for (const arm of RULE_ARCHETYPES) {
      const blUntil = this.blacklistUntilStep.get(arm) ?? -1;
      if (this.stepCount <= blUntil) continue;

      let mean = -1e3;
      if (this.algo === 'sw_ucb') {
        const obs = this.windowHist.get(arm)!.filter((o) => this.stepCount - o.step <= this.tau);
        if (obs.length > 0) mean = obs.reduce((s, o) => s + o.reward, 0) / obs.length;
      } else if (this.algo === 'd_ucb') {
        const n = this.dCounts.get(arm)!;
        if (n >= 1e-3) mean = this.dRewards.get(arm)! / n;
      } else {
        const a = this.linA.get(arm)!;
        const b = this.linB.get(arm)!;
        let pred = 0;
        for (let k = 0; k < this.ctxDim; k++) pred += (b[k] / a[k]) * ctx[k];
        mean = pred;
      }

      if (mean > bestMean) {
        bestMean = mean;
        bestArm = arm;
      }
    }
    return bestMean === -1e3 ? 'balanced_default' : bestArm;
  }

  // Per-query-shape EWMA cost baseline to de-confound query difficulty from arm reward
  private topoBaselines = new Map<string, number>();

  recordReward(
    arm: RuleArchetypeId,
    features: ExtractedGraphFeatures,
    observedLatencyMs: number,
    observedDbBytes: number,
    isExploration: boolean
  ): { guardrailTriggered: boolean } {
    // Baseline-subtracted cost advantage (higher = better relative to that query shape's moving baseline)
    const rawCost = Math.log1p(observedLatencyMs) + 0.15 * Math.log1p(observedDbBytes / 1024);
    const topoSig = `${features.nodes.map((n) => n.type).join('>')}|${features.edges.map((e) => e.canPrune ? '1' : '0').join('')}`;
    const prevBase = this.topoBaselines.get(topoSig) ?? rawCost;
    const reward = Math.max(-2.0, Math.min(2.0, prevBase - rawCost));
    this.topoBaselines.set(topoSig, 0.85 * prevBase + 0.15 * rawCost);

    // Update p99 guardrail tracking from non-exploratory runs
    let guardrailTriggered = false;
    if (!isExploration) {
      this.incumbentLatencies.push(observedLatencyMs);
      if (this.incumbentLatencies.length > 200) this.incumbentLatencies.shift();
    } else if (this.incumbentLatencies.length >= 20) {
      const sorted = [...this.incumbentLatencies].sort((a, b) => a - b);
      const p99 = sorted[Math.min(sorted.length - 1, Math.floor(sorted.length * 0.99))];
      if (observedLatencyMs > p99 * this.guardrailMult) {
        this.blacklistUntilStep.set(arm, this.stepCount + this.cooldownQueries);
        guardrailTriggered = true;
      }
    }

    // Update sliding window
    const hist = this.windowHist.get(arm)!;
    hist.push({ step: this.stepCount, reward });
    if (hist.length > this.tau * 2) hist.shift();

    // Update discounted stats
    for (const a of RULE_ARCHETYPES) {
      this.dCounts.set(a, this.dCounts.get(a)! * this.gamma);
      this.dRewards.set(a, this.dRewards.get(a)! * this.gamma);
    }
    this.dCounts.set(arm, this.dCounts.get(arm)! + 1.0);
    this.dRewards.set(arm, this.dRewards.get(arm)! + reward);

    // Update LinUCB diagonal ridge with forgetting factor
    const ctx = this.buildContextVector(features);
    const aArr = this.linA.get(arm)!;
    const bArr = this.linB.get(arm)!;
    for (let k = 0; k < this.ctxDim; k++) {
      aArr[k] = 0.98 * aArr[k] + ctx[k] * ctx[k];
      bArr[k] = 0.98 * bArr[k] + reward * ctx[k];
    }

    return { guardrailTriggered };
  }
}

export type UncertaintyMethod = 'sngp' | 'conformal' | 'mahalanobis';

export class EpistemicUncertaintyGate {
  private readonly method: UncertaintyMethod;
  private threshold: number;
  private conformalResiduals: number[] = [];
  private readonly alphaTarget: number;

  constructor(options: { method?: UncertaintyMethod; threshold?: number; conformalAlpha?: number } = {}) {
    this.method = options.method ?? 'sngp';
    this.threshold = options.threshold ?? 0.65;
    this.alphaTarget = options.conformalAlpha ?? 0.05;
  }

  calibrateConformal(residuals: number[]): void {
    if (residuals.length === 0) return;
    const sorted = [...residuals].map((r) => Math.abs(r)).sort((a, b) => a - b);
    const qIdx = Math.min(sorted.length - 1, Math.ceil((1 - this.alphaTarget) * (sorted.length + 1)) - 1);
    this.threshold = sorted[Math.max(0, qIdx)];
    this.conformalResiduals = sorted;
  }

  recordObservedResidual(predictedMs: number, actualMs: number): void {
    const relErr = Math.abs(actualMs - predictedMs) / Math.max(1.0, actualMs);
    this.conformalResiduals.push(relErr);
    if (this.conformalResiduals.length > 200) this.conformalResiduals.shift();
  }

  shouldAbstain(
    epistemicScore: number,
    isWarmedUp: boolean,
    recentPredictedRelUncertainty?: number
  ): boolean {
    if (!isWarmedUp) return true;
    if (this.method === 'conformal') {
      const score = recentPredictedRelUncertainty ?? epistemicScore;
      return score > this.threshold;
    }
    return epistemicScore > this.threshold;
  }

  getThreshold(): number {
    return this.threshold;
  }

  getRecentMeanError(window = 8): number | undefined {
    if (this.conformalResiduals.length === 0) return undefined;
    const tail = this.conformalResiduals.slice(-window);
    return tail.reduce((a, b) => a + b, 0) / tail.length;
  }
}

interface CachedPlanEntry {
  key: string;
  edgeModes: EdgeActionMode[];
  predictedExecMs: number;
  predictedStitchMs: number;
  predictedTotalMs: number;
  predictedDbBytes: number;
  entities: string[];
  stores: string[];
  ruleArchetype: RuleArchetypeId;
}

export class TwoTierPlanCache {
  private readonly bucketStep: number; // log-space bucket width (e.g. 0.25 fine, 0.5 medium, 1.0 coarse)
  private readonly maxSize: number;
  private cache = new Map<string, CachedPlanEntry>();
  private entityIndex = new Map<string, Set<string>>();
  private storeIndex = new Map<string, Set<string>>();

  public hits = 0;
  public misses = 0;
  public invalidations = 0;

  constructor(options: { bucketWidth?: number; maxSize?: number } = {}) {
    this.bucketStep = options.bucketWidth ?? 0.5;
    this.maxSize = options.maxSize ?? 512;
  }

  private quantize(val: number): number {
    const logV = Math.log1p(Math.max(0, val));
    return Math.round(logV / this.bucketStep);
  }

  buildCacheKey(
    root: QueryNode,
    profiler: OnlineTelemetryProfiler,
    sla: SLAPolicy
  ): { key: string; entities: string[]; stores: string[] } {
    const parts: string[] = [];
    const entities = new Set<string>();
    const stores = new Set<string>();

    const walk = (node: QueryNode) => {
      const ops = getOperatorSignature(node);
      const snap = profiler.getEntitySnapshot(node.type, ops.primaryOpKey);
      const storeTag = profiler.getResolvedStoreTag(node.type);
      entities.add(node.type);
      stores.add(storeTag);

      const latBucket = this.quantize(snap.ewmaBaseMs);
      const selBucket = Math.round(snap.selectivityQuantile * 4);
      parts.push(`${node.type}:${ops.primaryOpKey}:L${latBucket}:S${selBucket}`);

      if (node.children && node.children.length > 0) {
        const sortedKids = [...node.children].sort((a, b) =>
          (a.activePath ?? a.type).localeCompare(b.activePath ?? b.type)
        );
        parts.push('(');
        for (const c of sortedKids) {
          const field = c.activePath ? c.activePath.split('.').pop()! : c.type;
          const eSnap = profiler.getEdgeSnapshot(node.type, c.type, field);
          parts.push(`->${field}:F${this.quantize(eSnap.ewmaFanout)}`);
          walk(c);
        }
        parts.push(')');
      }
    };

    walk(root);
    const slaKey = `${sla.mode}:${sla.maxDbBytes ?? ''}:${sla.ioWeightLambda ?? ''}:${sla.clientId ?? ''}`;
    return {
      key: `${slaKey}|${parts.join('')}`,
      entities: [...entities],
      stores: [...stores],
    };
  }

  lookup(
    key: string,
    features: ExtractedGraphFeatures
  ): { hit: boolean; candidate?: ParetoPlanCandidate; ruleArchetype?: RuleArchetypeId } {
    const entry = this.cache.get(key);
    if (!entry) {
      this.misses += 1;
      return { hit: false };
    }
    this.hits += 1;
    const plan = buildExecutionPlanFromModes(features, entry.edgeModes);
    return {
      hit: true,
      ruleArchetype: entry.ruleArchetype,
      candidate: {
        edgeModes: [...entry.edgeModes],
        plan,
        predictedExecMs: entry.predictedExecMs,
        predictedStitchMs: entry.predictedStitchMs,
        predictedTotalMs: entry.predictedTotalMs,
        predictedDbBytes: entry.predictedDbBytes,
        planningTimeMs: 0,
      },
    };
  }

  insert(
    key: string,
    entities: string[],
    stores: string[],
    candidate: ParetoPlanCandidate,
    ruleArchetype: RuleArchetypeId
  ): void {
    if (this.cache.size >= this.maxSize) {
      const oldestKey = this.cache.keys().next().value;
      if (oldestKey) this.deleteKey(oldestKey);
    }

    this.cache.set(key, {
      key,
      edgeModes: [...candidate.edgeModes],
      predictedExecMs: candidate.predictedExecMs,
      predictedStitchMs: candidate.predictedStitchMs,
      predictedTotalMs: candidate.predictedTotalMs,
      predictedDbBytes: candidate.predictedDbBytes,
      entities,
      stores,
      ruleArchetype,
    });

    for (const ent of entities) {
      let set = this.entityIndex.get(ent);
      if (!set) {
        set = new Set();
        this.entityIndex.set(ent, set);
      }
      set.add(key);
    }
    for (const st of stores) {
      let set = this.storeIndex.get(st);
      if (!set) {
        set = new Set();
        this.storeIndex.set(st, set);
      }
      set.add(key);
    }
  }

  private deleteKey(key: string): void {
    const entry = this.cache.get(key);
    if (!entry) return;
    this.cache.delete(key);
    for (const ent of entry.entities) this.entityIndex.get(ent)?.delete(key);
    for (const st of entry.stores) this.storeIndex.get(st)?.delete(key);
  }

  invalidateOnDrift(driftedEntities: Set<string>, driftedStores: Set<string>): number {
    const toDelete = new Set<string>();
    for (const ent of driftedEntities) {
      for (const k of this.entityIndex.get(ent) ?? []) toDelete.add(k);
    }
    for (const st of driftedStores) {
      for (const k of this.storeIndex.get(st) ?? []) toDelete.add(k);
    }
    for (const k of toDelete) {
      this.deleteKey(k);
    }
    this.invalidations += toDelete.size;
    return toDelete.size;
  }

  clear(): void {
    this.cache.clear();
    this.entityIndex.clear();
    this.storeIndex.clear();
  }
}
