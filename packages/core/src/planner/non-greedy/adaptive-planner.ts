import type { QueryNode, SchemaGraph } from '@spanql/ql-lib';
import type { SelectivityMap } from '../../io/selectivity-provider.js';
import type { ExecutionReport } from '../../resolver/types.js';
import {
  AnalyticalLinearCostModel,
  AnalyticalNonLinearCostModel,
  CounterfactualResidualCostModel,
  TreeMLPCostModel,
  type CostModel,
  type CounterfactualWeights,
  type TreeMLPWeights,
} from './cost-models.js';
import {
  EpistemicUncertaintyGate,
  RuleArchetypeBandit,
  TwoTierPlanCache,
  type BanditOptions,
  type UncertaintyMethod,
} from './bandit-and-cache.js';
import { extractGraphFeatures } from './feature-extractor.js';
import {
  evaluateGreedyFallbackCandidate,
  scheduleWithHEFT,
  searchParetoPlans,
} from './pareto-search.js';
import { OnlineTelemetryProfiler, type DriftReport, type ProfilerOptions } from './telemetry-profiler.js';
import type {
  AdaptivePlanResult,
  DominanceClassification,
  ParetoPlanCandidate,
  PlannerStrategy,
  SLAPolicy,
} from './types.js';

export interface AdaptivePlannerOptions {
  schemaGraph: SchemaGraph;
  strategy?: Exclude<PlannerStrategy, 'greedy'>;
  treeMlpWeights?: TreeMLPWeights;
  counterfactualWeights?: CounterfactualWeights;
  dominanceThreshold?: number;
  fallbackTarget?: 'greedy' | 'analytical_linear';
  greedySfMap?: SelectivityMap;
  /** Optional SFMP selectivity statistics supplied symmetrically to analytical and learned planners. */
  sfMap?: SelectivityMap;
  /** Whether to inject `sfMap` priors into `extractGraphFeatures`. Defaults to `Boolean(sfMap ?? greedySfMap)`. */
  useSfmpFeatures?: boolean;
  profilerOptions?: ProfilerOptions;
  banditOptions?: BanditOptions;
  uncertaintyMethod?: UncertaintyMethod;
  uncertaintyThreshold?: number;
  enableCache?: boolean;
  cacheBucketWidth?: number;
  defaultSla?: SLAPolicy;
  searchBudgetMs?: number;
  /** When true, deploy the raw cost-model Pareto plan directly without SNGP or DomHead fallback (for ablation benchmarks). */
  bypassSafetyGate?: boolean;
}

export class AdaptiveQueryPlanner {
  private readonly schemaGraph: SchemaGraph;
  private strategy: Exclude<PlannerStrategy, 'greedy'>;
  public readonly profiler: OnlineTelemetryProfiler;
  private readonly analyticalLinear = new AnalyticalLinearCostModel();
  private readonly analyticalNonLinear = new AnalyticalNonLinearCostModel();
  private learnedModel: TreeMLPCostModel | null = null;
  private counterfactualModel: CounterfactualResidualCostModel | null = null;
  private readonly dominanceThreshold: number;
  private readonly fallbackTarget: 'greedy' | 'analytical_linear';
  private readonly greedySfMap?: SelectivityMap;
  private readonly sfMap?: SelectivityMap;
  private readonly useSfmpFeatures: boolean;
  public readonly bandit: RuleArchetypeBandit;
  public readonly uncertaintyGate: EpistemicUncertaintyGate;
  public readonly cache: TwoTierPlanCache;
  private readonly enableCache: boolean;
  private readonly defaultSla: SLAPolicy;
  private readonly searchBudgetMs: number;
  private readonly bypassSafetyGate: boolean;

  constructor(options: AdaptivePlannerOptions) {
    this.schemaGraph = options.schemaGraph;
    this.strategy = options.strategy ?? 'analytical_linear';
    this.profiler = new OnlineTelemetryProfiler(options.profilerOptions);
    this.bandit = new RuleArchetypeBandit(options.banditOptions);
    if (options.treeMlpWeights) {
      this.learnedModel = new TreeMLPCostModel(options.treeMlpWeights);
    }
    if (options.counterfactualWeights) {
      this.counterfactualModel = new CounterfactualResidualCostModel(options.counterfactualWeights);
    }
    this.dominanceThreshold = options.dominanceThreshold ?? 0.55;
    this.fallbackTarget =
      options.fallbackTarget ?? (options.counterfactualWeights ? 'greedy' : 'analytical_linear');
    this.greedySfMap = options.greedySfMap;
    this.sfMap = options.sfMap ?? options.greedySfMap;
    this.useSfmpFeatures = options.useSfmpFeatures ?? Boolean(this.sfMap);
    this.uncertaintyGate = new EpistemicUncertaintyGate({
      method: options.uncertaintyMethod ?? 'sngp',
      threshold:
        options.uncertaintyThreshold ??
        options.counterfactualWeights?.uncertaintyThreshold ??
        options.treeMlpWeights?.uncertaintyThreshold ??
        0.65,
    });
    this.enableCache = options.enableCache ?? false;
    this.cache = new TwoTierPlanCache({ bucketWidth: options.cacheBucketWidth ?? 0.5 });
    this.defaultSla = options.defaultSla ?? { mode: 'balanced', ioWeightLambda: 0.00005 };
    this.searchBudgetMs = options.searchBudgetMs ?? 0.4;
    this.bypassSafetyGate = options.bypassSafetyGate ?? false;
  }

  setLearnedWeights(weights: TreeMLPWeights): void {
    this.learnedModel = new TreeMLPCostModel(weights);
  }

  setCounterfactualWeights(weights: CounterfactualWeights): void {
    this.counterfactualModel = new CounterfactualResidualCostModel(weights);
  }

  setStrategy(strategy: Exclude<PlannerStrategy, 'greedy'>): void {
    this.strategy = strategy;
    this.cache.clear();
  }

  generatePlan(
    root: QueryNode,
    slaPolicy?: SLAPolicy,
    opts?: { isSloCritical?: boolean; bypassCache?: boolean }
  ): AdaptivePlanResult {
    const tTotalStart = performance.now();
    const sla = slaPolicy ?? this.defaultSla;

    // 1. Feature extraction
    const tFeatStart = performance.now();
    const features = extractGraphFeatures(
      root,
      this.schemaGraph,
      this.profiler,
      this.useSfmpFeatures ? this.sfMap : undefined
    );
    const featureExtractMs = performance.now() - tFeatStart;

    // 2. Two-tier plan cache lookup
    const tCacheStart = performance.now();
    let cacheKeyInfo: { key: string; entities: string[]; stores: string[] } | null = null;
    if (this.enableCache && !opts?.bypassCache) {
      cacheKeyInfo = this.cache.buildCacheKey(root, this.profiler, sla);
      const cached = this.cache.lookup(cacheKeyInfo.key, features);
      if (cached.hit && cached.candidate) {
        const cacheLookupMs = performance.now() - tCacheStart;
        const totalMs = performance.now() - tTotalStart;
        cached.candidate.planningTimeMs = totalMs;
        return {
          chosen: cached.candidate,
          paretoFront: [cached.candidate],
          strategyUsed: this.strategy,
          ruleArchetype: cached.ruleArchetype ?? 'balanced_default',
          cacheHit: true,
          abstainedToAnalytical: false,
          isExploration: false,
          epistemicUncertainty: 0,
          breakdownMs: {
            featureExtract: featureExtractMs,
            modelInference: 0,
            search: 0,
            cacheLookup: cacheLookupMs,
            total: totalMs,
          },
        };
      }
    }
    const cacheLookupMs = performance.now() - tCacheStart;

    // 3. HEFT-Analytical baseline path
    if (this.strategy === 'heft_analytical') {
      const costTable = this.analyticalLinear.predictCostTable(features, this.profiler);
      const { chosen, searchMs } = scheduleWithHEFT(features, costTable);
      const totalMs = performance.now() - tTotalStart;
      chosen.planningTimeMs = totalMs;
      return {
        chosen,
        paretoFront: [chosen],
        strategyUsed: 'heft_analytical',
        ruleArchetype: 'balanced_default',
        cacheHit: false,
        abstainedToAnalytical: false,
        isExploration: false,
        epistemicUncertainty: costTable.epistemicUncertainty,
        breakdownMs: {
          featureExtract: featureExtractMs,
          modelInference: costTable.inferenceMs,
          search: searchMs,
          cacheLookup: cacheLookupMs,
          total: totalMs,
        },
      };
    }

    // 4. Cost model prediction (Option A: single batched forward pass)
    let activeModel: CostModel =
      this.strategy === 'analytical_nonlinear' ? this.analyticalNonLinear : this.analyticalLinear;
    if (this.strategy === 'learned_zeroshot') {
      if (this.counterfactualModel) {
        activeModel = this.counterfactualModel;
      } else if (this.learnedModel) {
        activeModel = this.learnedModel;
      }
    }

    let costTable = activeModel.predictCostTable(features, this.profiler);
    let abstainedToAnalytical = false;
    let abstainedToGreedy = false;
    let dominanceProb: number | undefined;
    let domDecision: DominanceClassification | undefined;
    const isWarmedUp = this.profiler.isQueryWarmedUp(root);

    const recentErr = this.uncertaintyGate.getRecentMeanError();
    if (
      !this.bypassSafetyGate &&
      this.strategy === 'learned_zeroshot' &&
      this.uncertaintyGate.shouldAbstain(costTable.epistemicUncertainty, isWarmedUp, recentErr)
    ) {
      if (this.fallbackTarget === 'greedy') {
        abstainedToGreedy = true;
        domDecision = 'greedy_fallback';
      } else {
        abstainedToAnalytical = true;
        costTable = this.analyticalLinear.predictCostTable(features, this.profiler);
      }
    }

    if (abstainedToGreedy) {
      const sfMap = this.greedySfMap ?? this.profiler.toSelectivityMap();
      const greedyPlan = evaluateGreedyFallbackCandidate(
        root,
        this.schemaGraph,
        sfMap,
        features,
        costTable
      );
      const totalMs = performance.now() - tTotalStart;
      greedyPlan.planningTimeMs = totalMs;

      return {
        chosen: greedyPlan,
        paretoFront: [greedyPlan],
        strategyUsed: 'greedy',
        ruleArchetype: 'balanced_default',
        cacheHit: false,
        abstainedToAnalytical: false,
        abstainedToGreedy: true,
        dominanceProb: 0,
        domDecision: 'greedy_fallback',
        isExploration: false,
        epistemicUncertainty: costTable.epistemicUncertainty,
        breakdownMs: {
          featureExtract: featureExtractMs,
          modelInference: costTable.inferenceMs,
          search: 0,
          cacheLookup: cacheLookupMs,
          total: totalMs,
        },
      };
    }

    // 5. Rule-archetype bandit selection (only when warmed up & confident)
    const { rule, isExploration } = this.bandit.selectRule(features, {
      allowExplore: !abstainedToAnalytical && isWarmedUp,
      isSloCritical: opts?.isSloCritical,
    });

    // 6. Pareto Branch-and-Bound / Local Search
    let { chosen, paretoFront, searchMs } = searchParetoPlans(
      features,
      costTable,
      sla,
      rule,
      this.searchBudgetMs
    );

    // 7. 3-way Dominance Safety Gate vs SpanQL-Greedy
    if (
      !this.bypassSafetyGate &&
      this.strategy === 'learned_zeroshot' &&
      this.counterfactualModel &&
      this.fallbackTarget === 'greedy'
    ) {
      const sfMap = this.greedySfMap ?? this.profiler.toSelectivityMap();
      const greedyPlan = evaluateGreedyFallbackCandidate(
        root,
        this.schemaGraph,
        sfMap,
        features,
        costTable
      );
      dominanceProb = this.counterfactualModel.predictDominanceProb(
        features,
        chosen,
        greedyPlan,
        costTable.epistemicUncertainty
      );

      const sameModes =
        chosen.edgeModes.length === greedyPlan.edgeModes.length &&
        chosen.edgeModes.every((m, idx) => m === greedyPlan.edgeModes[idx]);

      if (!sameModes) {
        const lambda = sla.ioWeightLambda ?? 0.00005;
        const tLearned = chosen.predictedTotalMs;
        const bLearned = chosen.predictedDbBytes;
        const tGreedy = greedyPlan.predictedTotalMs;
        const bGreedy = greedyPlan.predictedDbBytes;
        const scoreLearned = tLearned + lambda * bLearned;
        const scoreGreedy = tGreedy + lambda * bGreedy;

        const greedyStrictlyBetter =
          tGreedy <= tLearned && bGreedy <= bLearned && (tGreedy < tLearned || bGreedy < bLearned);
        const learnedStrictlyBetter =
          tLearned < tGreedy * 0.97 && bLearned < bGreedy * 0.97;

        const slaImprovedWithBound =
          (sla.mode === 'latency_first' &&
            tLearned < tGreedy * 0.95 &&
            bLearned <= bGreedy * 1.12) ||
          (sla.mode === 'io_capped' &&
            bLearned < bGreedy * 0.95 &&
            tLearned <= tGreedy * 1.12 &&
            (sla.maxDbBytes === undefined || bLearned <= sla.maxDbBytes)) ||
          (sla.mode === 'balanced' && scoreLearned < scoreGreedy * 0.98 && tLearned <= tGreedy * 1.12 && bLearned <= bGreedy * 1.12);

        let deployLearned = false;
        if (greedyStrictlyBetter) {
          domDecision = 'greedy_fallback';
        } else if (learnedStrictlyBetter && dominanceProb >= this.dominanceThreshold) {
          domDecision = 'strict_dominates';
          deployLearned = true;
        } else if (slaImprovedWithBound && dominanceProb >= this.dominanceThreshold * 0.80) {
          domDecision = 'sla_compatible';
          deployLearned = true;
        } else if (
          (sla.mode === 'latency_first' && tLearned < tGreedy * 0.93) ||
          (sla.mode === 'io_capped' &&
            bLearned < bGreedy * 0.93 &&
            (sla.maxDbBytes === undefined || bLearned <= sla.maxDbBytes)) ||
          (sla.mode === 'balanced' &&
            scoreLearned < scoreGreedy * 0.95 &&
            dominanceProb >= this.dominanceThreshold)
        ) {
          domDecision = 'incomparable';
          deployLearned = true;
        } else {
          domDecision = 'greedy_fallback';
        }

        if (!deployLearned) {
          chosen = greedyPlan;
          abstainedToGreedy = true;
          const greedyKey = greedyPlan.edgeModes.join('|');
          if (!paretoFront.some((p) => p.edgeModes.join('|') === greedyKey)) {
            paretoFront = [greedyPlan, ...paretoFront];
          }
        }
      } else {
        domDecision = 'sla_compatible';
      }
    }

    if (
      this.enableCache &&
      cacheKeyInfo &&
      !isExploration &&
      !abstainedToAnalytical &&
      !abstainedToGreedy
    ) {
      this.cache.insert(cacheKeyInfo.key, cacheKeyInfo.entities, cacheKeyInfo.stores, chosen, rule);
    }

    const totalMs = performance.now() - tTotalStart;
    chosen.planningTimeMs = totalMs;

    return {
      chosen,
      paretoFront,
      strategyUsed: abstainedToGreedy
        ? 'greedy'
        : abstainedToAnalytical
          ? 'analytical_linear'
          : this.strategy,
      ruleArchetype: rule,
      cacheHit: false,
      abstainedToAnalytical,
      abstainedToGreedy,
      dominanceProb,
      domDecision,
      isExploration,
      epistemicUncertainty: costTable.epistemicUncertainty,
      breakdownMs: {
        featureExtract: featureExtractMs,
        modelInference: costTable.inferenceMs,
        search: searchMs,
        cacheLookup: cacheLookupMs,
        total: totalMs,
      },
    };
  }

  observeExecution(
    root: QueryNode,
    report: ExecutionReport,
    planResult: AdaptivePlanResult,
    extra?: {
      stitchMs?: number;
      perNodeDbBytes?: Map<number, number>;
      totalDbBytes?: number;
      totalWallMs?: number;
    }
  ): { drift: DriftReport; guardrailTriggered: boolean } {
    const drift = this.profiler.recordExecution(root, report, {
      stitchMs: extra?.stitchMs,
      perNodeDbBytes: extra?.perNodeDbBytes,
    });

    if (drift.driftedEntities.size > 0 || drift.driftedStores.size > 0) {
      if (this.enableCache) {
        this.cache.invalidateOnDrift(drift.driftedEntities, drift.driftedStores);
      }
      this.bandit.triggerDriftBurst(15);
    }

    const actualMs = extra?.totalWallMs ?? report.snapshot.total_execution_time_ms;
    this.uncertaintyGate.recordObservedResidual(planResult.chosen.predictedTotalMs, actualMs);

    const features = extractGraphFeatures(
      root,
      this.schemaGraph,
      this.profiler,
      this.useSfmpFeatures ? this.sfMap : undefined
    );
    const { guardrailTriggered } = this.bandit.recordReward(
      planResult.ruleArchetype,
      features,
      actualMs,
      extra?.totalDbBytes ?? planResult.chosen.predictedDbBytes,
      planResult.isExploration
    );

    return { drift, guardrailTriggered };
  }
}
