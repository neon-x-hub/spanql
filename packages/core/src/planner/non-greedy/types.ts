import type { QueryNode } from '@spanql/ql-lib';
import type { ExecutionPlan } from '../types.js';

export type EdgeActionMode =
  | 'PRUNE_JOIN'
  | 'CHAIN_TOP_DOWN'
  | 'CHAIN_BOTTOM_UP'
  | 'SPECULATE_PARALLEL';

export type PlannerStrategy =
  | 'greedy'
  | 'analytical_linear'
  | 'analytical_nonlinear'
  | 'heft_analytical'
  | 'learned_zeroshot';

export interface SLAPolicy {
  mode: 'latency_first' | 'io_capped' | 'balanced';
  maxDbBytes?: number;
  ioWeightLambda?: number;
  clientId?: string;
}

export type RuleArchetypeId =
  | 'balanced_default'
  | 'veto_1n_prune_high_fanout'
  | 'allow_1n_prune'
  | 'speculate_parallel_high_rtt'
  | 'prefer_bottom_up_selective'
  | 'strict_cbo_chain';

export const RULE_ARCHETYPES: readonly RuleArchetypeId[] = [
  'balanced_default',
  'veto_1n_prune_high_fanout',
  'allow_1n_prune',
  'speculate_parallel_high_rtt',
  'prefer_bottom_up_selective',
  'strict_cbo_chain',
];

export interface QueryEdgeInfo {
  edgeKey: string; // `${parent.node_id}->${child.node_id}`
  parent: QueryNode;
  child: QueryNode;
  fieldName: string;
  isList: boolean;
  canPrune: boolean;
  hasPtoC: boolean;
  hasCtoP: boolean;
  eligibleModes: EdgeActionMode[];
}

export const NODE_FEAT_DIM = 30;
export const EDGE_FEAT_DIM = 20;

export interface SfmpNodePrior {
  hasPrior: boolean;
  selectivity: number;
  totalRows: number;
}

export type DominanceClassification =
  | 'strict_dominates'
  | 'sla_compatible'
  | 'incomparable'
  | 'greedy_fallback';

export interface ResidualLookupTable {
  edgeCount: number;
  // Packed [E * 5 * 4 * 3]: index ((e * 5 + parentModeIdx) * 4 + candModeIdx) * 3 + {0:resMs, 1:resBytes, 2:resUnc}
  data: Float32Array;
}

export interface ExtractedGraphFeatures {
  nodes: QueryNode[];
  edges: QueryEdgeInfo[];
  parentEdgeIndices: number[]; // length |E|, -1 if root-incident edge else parent edge index
  nodeIndexById: Map<number, number>;
  nodeFeatures: Float32Array[]; // length |V|, each NODE_FEAT_DIM
  edgeFeatures: Float32Array[]; // length |E|, each EDGE_FEAT_DIM
  sameStorePairs: Array<[number, number]>; // node index pairs sharing backing store
  storeIds: number[]; // per-node store cluster id
  sfmpNodePriors?: SfmpNodePrior[]; // aligned with nodes[] when SFMP priors are supplied
  sfmpEdgeBranching?: number[]; // aligned with edges[], >0 when uniform-branching-factor exists
}

export interface NodeModeCost {
  baseMs: number;
  contentionSlopeMs: number; // extra ms per concurrent query on same store
  dbBytes: number;
  rows: number;
}

export interface EdgeModeCost {
  pruneJoinParentExtraMs: number;
  pruneJoinBytesMultiplier: number;
  stitchMs: number;
  speculatePenaltyBytes: number;
}

export interface CostPredictionTable {
  nodeStandalone: NodeModeCost[]; // baseline standalone cost per node
  nodeUnderParentChain: NodeModeCost[]; // cost when constrained by parent keys
  nodeUnderChildChain: NodeModeCost[]; // cost when constrained by child keys
  edgeCosts: EdgeModeCost[]; // per edge cost deltas
  epistemicUncertainty: number; // scalar uncertainty score (0 = confident, higher = OOD)
  inferenceMs: number;
  residualLookup?: ResidualLookupTable;
  predictedCards?: Float32Array; // length |V| predicted log-cardinalities
  predictedWidths?: Float32Array; // length |V| predicted log-widths
}

export interface ParetoPlanCandidate {
  edgeModes: EdgeActionMode[];
  plan: ExecutionPlan;
  predictedExecMs: number;
  predictedStitchMs: number;
  predictedTotalMs: number;
  predictedDbBytes: number;
  planningTimeMs: number;
}

export interface AdaptivePlanResult {
  chosen: ParetoPlanCandidate;
  paretoFront: ParetoPlanCandidate[];
  strategyUsed: PlannerStrategy;
  ruleArchetype: RuleArchetypeId;
  cacheHit: boolean;
  abstainedToAnalytical: boolean;
  abstainedToGreedy?: boolean;
  dominanceProb?: number;
  domDecision?: DominanceClassification;
  isExploration: boolean;
  epistemicUncertainty: number;
  breakdownMs: {
    featureExtract: number;
    modelInference: number;
    search: number;
    cacheLookup: number;
    total: number;
  };
}
