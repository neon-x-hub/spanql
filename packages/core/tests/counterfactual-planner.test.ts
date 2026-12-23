import type { ExecutionReport } from '../src/resolver/types.js';
import type { QueryNode, SchemaGraph, SchemaNode, ASTValue } from '@spanql/ql-lib';
import {
  AdaptiveQueryPlanner,
  AnalyticalLinearCostModel,
  CounterfactualResidualCostModel,
  EDGE_FEAT_DIM,
  evaluateEdgeModes,
  extractGraphFeatures,
  NODE_FEAT_DIM,
  OnlineTelemetryProfiler,
  type CounterfactualWeights,
  type EdgeActionMode,
  type ResidualLookupTable,
  type SchemaAdapterWeights,
  type SelectivityMap,
} from '../src/index.js';

function makeASTValue(opFn: string, params: (string | number)[], set = true): ASTValue {
  return {
    set,
    value: null,
    op: { fn: opFn, params },
  };
}

function makeQueryNode(
  nodeId: number,
  type: string,
  params: Array<{ attr: string; opFn: string; params: (string | number)[] }>,
  children: QueryNode[] | null = null
): QueryNode {
  const node: QueryNode = {
    node_id: nodeId,
    type,
    params: params.map((p) => ({
      attr: p.attr,
      value: makeASTValue(p.opFn, p.params),
    })),
    results: [],
    children,
    status: 'PENDING',
    dependency_count: 0,
    pruned_by: null,
  };
  if (children) {
    for (const c of children) {
      c.parent = node;
    }
  }
  return node;
}

function buildTestSchema(): SchemaGraph {
  const authorNode: SchemaNode = {
    name: 'author',
    attributes: [
      { attr_name: 'id', type: 'ID' },
      { attr_name: 'name', type: 'string' },
      { attr_name: 'best_selling', type: 'book' },
      { attr_name: 'review_feed', type: 'review' },
    ],
    private_key: 'id',
    edges: {
      data: [
        { to: 'book', bound: [{ attr: 'best_selling', type: 'HAS_ONE' }] },
        { to: 'review', bound: [{ attr: 'review_feed', type: 'HAS_MANY' }] },
      ],
      result: [
        { to: 'book', type: 'parent', bound_attrs: ['best_selling'] },
        { to: 'review', type: 'parent', bound_attrs: ['review_feed'] },
      ],
      prune: [],
    },
  };

  const bookNode: SchemaNode = {
    name: 'book',
    attributes: [
      { attr_name: 'id', type: 'ID' },
      { attr_name: 'genre', type: 'string' },
      { attr_name: 'author', type: 'author' },
    ],
    private_key: 'id',
    edges: {
      data: [{ to: 'author', bound: [{ attr: 'author', type: 'HAS_ONE' }] }],
      result: [{ to: 'author', type: 'child', bound_attrs: ['author'] }],
      prune: [
        {
          to: 'author',
          type: 'child',
          bound_attrs: ['best_selling'],
          prune_params: ['genre'],
        },
      ],
    },
  };

  const reviewNode: SchemaNode = {
    name: 'review',
    attributes: [
      { attr_name: 'id', type: 'ID' },
      { attr_name: 'rating', type: 'number' },
      { attr_name: 'author', type: 'author' },
    ],
    private_key: 'id',
    edges: {
      data: [{ to: 'author', bound: [{ attr: 'author', type: 'HAS_ONE' }] }],
      result: [{ to: 'author', type: 'child', bound_attrs: ['author'] }],
      prune: [
        {
          to: 'author',
          type: 'child',
          bound_attrs: ['review_feed'],
          prune_params: ['rating'],
        },
      ],
    },
  };

  return new Map<string, SchemaNode>([
    ['author', authorNode],
    ['book', bookNode],
    ['review', reviewNode],
  ]);
}

function makeSyntheticWeights(opts: {
  H?: number;
  ctxBias?: [number, number, number];
  domBias?: number;
  uncertaintyThreshold?: number;
}): CounterfactualWeights {
  const H = opts.H ?? 8;
  const z = (len: number) => Array<number>(len).fill(0);
  const ctxBias = opts.ctxBias ?? [0, 0, 0];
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
    ctxHead2B: [ctxBias[0], ctxBias[1], ctxBias[2]],
    domHead1W: z(10 * 16),
    domHead1B: z(16),
    domHead2W: z(16 * 1),
    domHead2B: [opts.domBias ?? 4.0],
    prototypes: z(1 * H),
    numPrototypes: 1,
    uncertaintyThreshold: opts.uncertaintyThreshold ?? 10.0,
  };
}

function recordWarmupSamples(
  profiler: OnlineTelemetryProfiler,
  root: QueryNode,
  count: number
): void {
  for (let i = 0; i < count; i++) {
    const bookRows = 12 + (i % 4) * 8;
    const revRows = 30 + (i % 3) * 15;
    const authorRows = 10 + (i % 3) * 5;
    const authorMs = 6 + (i % 2);
    const bookMs = 25 + (i % 2);
    const report: ExecutionReport = {
      data: {},
      plan: { entrypoints: [1], tasks: [] },
      snapshot: {
        snapshot_id: `warm-${i}`,
        total_execution_time_ms: authorMs + bookMs + 3,
        node_metrics: [
          {
            node_id: 1,
            status: 'SETTLED',
            pruned_by_node_id: null,
            queued_at_ms: 0,
            executed_at_ms: 0,
            settled_at_ms: authorMs,
            records_count: authorRows,
            inbound_filter_keys_count: 1,
          },
          {
            node_id: 2,
            status: 'SETTLED',
            pruned_by_node_id: null,
            queued_at_ms: 0,
            executed_at_ms: 0,
            settled_at_ms: bookMs,
            records_count: bookRows,
            inbound_filter_keys_count: authorRows,
          },
          {
            node_id: 3,
            status: 'SETTLED',
            pruned_by_node_id: null,
            queued_at_ms: 0,
            executed_at_ms: 0,
            settled_at_ms: 3,
            records_count: revRows,
            inbound_filter_keys_count: authorRows,
          },
        ],
      },
    };
    const perNodeBytes = new Map<number, number>([
      [1, authorRows * 2400], // wide author: ~2400 B/row
      [2, bookRows * 300], // medium book: 300 B/row
      [3, revRows * 120], // narrow review: 120 B/row
    ]);
    profiler.recordExecution(root, report, { stitchMs: 1.2, perNodeDbBytes: perNodeBytes });
  }
}

describe('Counterfactual Residual & Dominance Gate Architecture', () => {
  const schemaGraph = buildTestSchema();

  it('extracts 30D node features and 20D edge features exposing width ratios & card variance', () => {
    const bookChild = makeQueryNode(2, 'book', [{ attr: 'genre', opFn: '=', params: ['sci-fi'] }]);
    const revChild = makeQueryNode(3, 'review', [{ attr: 'rating', opFn: 'gt', params: [4] }]);
    const root = makeQueryNode(1, 'author', [{ attr: 'name', opFn: '=', params: ['Ada'] }], [
      bookChild,
      revChild,
    ]);

    const profiler = new OnlineTelemetryProfiler({
      warmupSamplesPerEntity: 4,
      explicitStoreMap: { author: 'pg', book: 'http', review: 'redis' },
    });
    recordWarmupSamples(profiler, root, 6);

    const features = extractGraphFeatures(root, schemaGraph, profiler);
    expect(features.nodeFeatures[0].length).toBe(NODE_FEAT_DIM);
    expect(features.nodeFeatures[0].length).toBe(30);
    expect(features.edgeFeatures.length).toBe(2);
    expect(features.edgeFeatures[0].length).toBe(EDGE_FEAT_DIM);
    expect(features.edgeFeatures[0].length).toBe(20);
    expect(features.nodeFeatures[0][22]).toBe(0); // No SFMP prior passed
    expect(features.edgeFeatures[0][16]).toBe(0);
    expect(features.nodeFeatures[0][25]).toBe(1); // author.name active attribute is string

    // Wide parent (2400 B/row) vs narrow review child (120 B/row) produces larger width_ratio feature than book (300 B/row)
    const revWidthRatioFeat = features.edgeFeatures[1][14];
    const bookWidthRatioFeat = features.edgeFeatures[0][14];
    expect(revWidthRatioFeat).toBeGreaterThan(bookWidthRatioFeat);
    // Both edges attach directly to root -> parentEdgeIndices[e] === -1 and isRootEdge feature == 1
    expect(features.parentEdgeIndices).toEqual([-1, -1]);
    expect(features.edgeFeatures[0][15]).toBe(1);
    expect(features.edgeFeatures[1][15]).toBe(1);
    // Card variance > 0 at index 20 due to varying row counts across warmup samples
    expect(features.nodeFeatures[1][20]).toBeGreaterThan(0);
  });

  it('applies counterfactual residuals inside wave max(...) rather than additively outside', () => {
    const bookChild = makeQueryNode(2, 'book', [{ attr: 'genre', opFn: '=', params: ['sci-fi'] }]);
    const revChild = makeQueryNode(3, 'review', [{ attr: 'rating', opFn: 'gt', params: [4] }]);
    const root = makeQueryNode(1, 'author', [{ attr: 'name', opFn: '=', params: ['Ada'] }], [
      bookChild,
      revChild,
    ]);

    const profiler = new OnlineTelemetryProfiler({
      warmupSamplesPerEntity: 4,
      explicitStoreMap: { author: 'pg', book: 'http', review: 'redis' },
    });
    recordWarmupSamples(profiler, root, 6);
    const features = extractGraphFeatures(root, schemaGraph, profiler);
    const linear = new AnalyticalLinearCostModel();
    const baseTable = linear.predictCostTable(features, profiler);

    const modes: EdgeActionMode[] = ['SPECULATE_PARALLEL', 'SPECULATE_PARALLEL'];
    const makeLookup = (edge0ResMs: number, edge1ResMs: number): ResidualLookupTable => {
      const data = new Float32Array(2 * 5 * 4 * 3);
      // parentCtx=0 (ROOT), candIdx=3 (SPECULATE_PARALLEL)
      const off0 = ((0 * 5 + 0) * 4 + 3) * 3;
      const off1 = ((1 * 5 + 0) * 4 + 3) * 3;
      data[off0] = edge0ResMs;
      data[off1] = edge1ResMs;
      return { edgeCount: 2, data };
    };

    const baselineEval = evaluateEdgeModes(features, baseTable, modes)!;
    const slowBranchResidual = evaluateEdgeModes(
      features,
      { ...baseTable, residualLookup: makeLookup(15.0, 0.0) },
      modes
    )!;
    const fastBranchResidual = evaluateEdgeModes(
      features,
      { ...baseTable, residualLookup: makeLookup(0.0, 15.0) },
      modes
    )!;

    // Book (edge 0) takes ~25ms while review (edge 1) takes ~3ms.
    // Adding +15ms inside wave max on the bottleneck slow branch raises total time by ~15ms,
    // whereas adding +15ms on the fast 3ms branch keeps it below 25ms so wave max barely changes.
    expect(slowBranchResidual.predictedExecMs).toBeGreaterThan(
      fastBranchResidual.predictedExecMs + 10.0
    );
    expect(slowBranchResidual.predictedExecMs).toBeCloseTo(baselineEval.predictedExecMs + 15.0, 1);
    expect(fastBranchResidual.predictedExecMs).toBeCloseTo(baselineEval.predictedExecMs, 1);
  });

  it('enforces greedy fallback on cold-start OOD and respects 3-way dominance gate decisions', () => {
    const bookChild = makeQueryNode(2, 'book', [{ attr: 'genre', opFn: '=', params: ['sci-fi'] }]);
    const revChild = makeQueryNode(3, 'review', [{ attr: 'rating', opFn: 'gt', params: [4] }]);
    const root = makeQueryNode(1, 'author', [{ attr: 'name', opFn: '=', params: ['Ada'] }], [
      bookChild,
      revChild,
    ]);

    // 1. Cold start -> epistemic abstention -> fallback to greedy
    const coldPlanner = new AdaptiveQueryPlanner({
      schemaGraph,
      strategy: 'learned_zeroshot',
      counterfactualWeights: makeSyntheticWeights({ domBias: 4.0, uncertaintyThreshold: 0.5 }),
      fallbackTarget: 'greedy',
      profilerOptions: {
        warmupSamplesPerEntity: 6,
        explicitStoreMap: { author: 'pg', book: 'http', review: 'redis' },
      },
    });

    const coldRes = coldPlanner.generatePlan(root, { mode: 'balanced', ioWeightLambda: 0.00005 });
    expect(coldRes.abstainedToGreedy).toBe(true);
    expect(coldRes.strategyUsed).toBe('greedy');
    expect(coldRes.domDecision).toBe('greedy_fallback');

    // 2. Warmed up + low dominance probability -> blocks risky non-greedy plan and falls back to greedy
    const gatedPlanner = new AdaptiveQueryPlanner({
      schemaGraph,
      strategy: 'learned_zeroshot',
      counterfactualWeights: makeSyntheticWeights({
        ctxBias: [-0.35, -0.35, 0],
        domBias: -5.0, // P(dom) ~ 0.0067 < 0.55 threshold
        uncertaintyThreshold: 10.0,
      }),
      dominanceThreshold: 0.55,
      fallbackTarget: 'greedy',
      greedySfMap: {
        author: {
          total_rows: 100,
          attributes: {
            name: { type: 'regular', params: { distinct_values: 50, sf_fallback: 0.02 } },
          },
        },
        book: {
          total_rows: 500,
          attributes: {
            genre: { type: 'regular', params: { distinct_values: 5, sf_fallback: 0.2 } },
          },
        },
        review: {
          total_rows: 2000,
          attributes: {
            rating: { type: 'regular', params: { distinct_values: 5, sf_fallback: 0.2 } },
          },
        },
      },
      profilerOptions: {
        warmupSamplesPerEntity: 4,
        explicitStoreMap: { author: 'pg', book: 'http', review: 'redis' },
      },
    });
    recordWarmupSamples(gatedPlanner.profiler, root, 6);
    const lowDomRes = gatedPlanner.generatePlan(root, {
      mode: 'balanced',
      ioWeightLambda: 0.00005,
    });
    // Either matches greedy directly or safely falls back when dominance prob < threshold
    expect(['greedy_fallback', 'sla_compatible']).toContain(lowDomRes.domDecision);
    if (lowDomRes.domDecision === 'greedy_fallback') {
      expect(lowDomRes.abstainedToGreedy).toBe(true);
      expect(lowDomRes.strategyUsed).toBe('greedy');
    }

    // 3. Direct unit check of CounterfactualResidualCostModel lookup table + dominance score
    const cfModel = new CounterfactualResidualCostModel(
      makeSyntheticWeights({ ctxBias: [-0.25, -0.3, 0.02], domBias: 3.0 })
    );
    const features = extractGraphFeatures(root, schemaGraph, gatedPlanner.profiler);
    const costTable = cfModel.predictCostTable(features, gatedPlanner.profiler);
    expect(costTable.residualLookup).toBeDefined();
    expect(costTable.residualLookup!.edgeCount).toBe(2);
    expect(costTable.predictedCards!.length).toBe(3);
    expect(costTable.predictedWidths!.length).toBe(3);
  });

  it('decouples raw DB rows from post-resolution CEL/limit modifiers and preserves ewmaBytesPerRow', () => {
    const bookChild = makeQueryNode(2, 'book', [{ attr: 'genre', opFn: '=', params: ['sci-fi'] }]);
    bookChild.modifiers = { _filter: 'b.rating >= 4', _limit: 5 };
    const root = makeQueryNode(1, 'author', [{ attr: 'name', opFn: '=', params: ['Ada'] }], [bookChild]);

    const profiler = new OnlineTelemetryProfiler({
      warmupSamplesPerEntity: 2,
      explicitStoreMap: { author: 'pg', book: 'http' },
    });

    for (let i = 0; i < 6; i++) {
      const report: ExecutionReport = {
        data: {},
        plan: { entrypoints: [1], tasks: [] },
        snapshot: {
          snapshot_id: `mod-${i}`,
          total_execution_time_ms: 20,
          node_metrics: [
            {
              node_id: 1,
              status: 'SETTLED',
              pruned_by_node_id: null,
              queued_at_ms: 0,
              executed_at_ms: 0,
              settled_at_ms: 5,
              raw_records_count: 10,
              records_count: 10,
              inbound_filter_keys_count: 1,
            },
            {
              node_id: 2,
              status: 'SETTLED',
              pruned_by_node_id: null,
              queued_at_ms: 5,
              executed_at_ms: 5,
              settled_at_ms: 18,
              raw_records_count: 40, // Pre-modifier DB rows
              records_count: 5,      // Post-CEL + _limit: 5 retained rows
              inbound_filter_keys_count: 10,
            },
          ],
        },
      };
      // 40 DB rows * 300 B/row = 12,000 B (NOT 2,400 B/row!)
      profiler.recordExecution(root, report, {
        stitchMs: 1.0,
        perNodeDbBytes: new Map([
          [1, 10 * 2400],
          [2, 40 * 300],
        ]),
      });
    }

    const snap = profiler.getEntitySnapshot('book', 'eq:genre:sci-fi', 'cel+limit:b4', bookChild);
    expect(snap.ewmaBytesPerRow).toBeCloseTo(300, 0);
    expect(snap.ewmaRows).toBeCloseTo(40, 0);
    expect(snap.modRetentionRatio).toBeCloseTo(0.125, 2);

    const linear = new AnalyticalLinearCostModel();
    const feats = extractGraphFeatures(root, schemaGraph, profiler);
    const table = linear.predictCostTable(feats, profiler);
    // Standalone DB bytes uses pre-modifier 40 rows * 300 B/row = 12,000 B; retained rows = 5
    expect(table.nodeStandalone[1].dbBytes).toBeCloseTo(12000, -2);
    expect(table.nodeStandalone[1].rows).toBeCloseTo(5, 0);
    expect(feats.nodeFeatures[1][24]).toBeCloseTo(0.125, 2);
  });

  it('injects SFMP priors symmetrically and applies SchemaAdapterWeights residuals', () => {
    const bookChild = makeQueryNode(2, 'book', [{ attr: 'genre', opFn: 'set', params: ['sci-fi'] }]);
    bookChild.activePath = 'author.books';
    const root = makeQueryNode(1, 'author', [{ attr: 'name', opFn: 'set', params: ['Ada'] }], [bookChild]);

    const sfMap: SelectivityMap = {
      author: {
        total_rows: 1000,
        attributes: {
          name: { type: 'regular', params: { distinct_values: 50, sf_fallback: 0.02 } },
          books: { type: 'uniform-branching-factor', params: { avg_list_size: 4.5 } },
        },
      },
      book: {
        total_rows: 4500,
        attributes: {
          genre: { type: 'discrete', params: { 'sci-fi': 0.1 } },
        },
      },
    };

    const profiler = new OnlineTelemetryProfiler({
      warmupSamplesPerEntity: 2,
      explicitStoreMap: { author: 'pg', book: 'http' },
    });
    const featsWithSfmp = extractGraphFeatures(root, schemaGraph, profiler, sfMap);
    expect(featsWithSfmp.nodeFeatures[0][22]).toBe(1);
    expect(featsWithSfmp.nodeFeatures[1][13]).toBeCloseTo(0.1, 4);
    expect(featsWithSfmp.edgeFeatures[0][16]).toBe(1);
    expect(featsWithSfmp.edgeFeatures[0][17]).toBeCloseTo(Math.log1p(4.5) / 5.0, 4);

    const linear = new AnalyticalLinearCostModel();
    const sfmpTable = linear.predictCostTable(featsWithSfmp, profiler);
    // Standalone book rows = 4500 * 0.1 = 450 rows * default BPR
    expect(sfmpTable.nodeStandalone[1].rows).toBeCloseTo(450, 0);

    // SchemaAdapterWeights adjusts residual multipliers and domBias
    const baseWeights = makeSyntheticWeights({ H: 8, ctxBias: [0.1, 0.2, 0.01], domBias: 0.0 });
    const adapter: SchemaAdapterWeights = {
      bottleneckDim: 4,
      nodeRes1W: Array<number>(8 * 4).fill(0),
      nodeRes1B: Array<number>(4).fill(0),
      nodeRes2W: Array<number>(4 * 8).fill(0),
      nodeRes2B: Array<number>(8).fill(0),
      ctxScale: [2.0, 0.5, 1.0],
      ctxBias: [0.05, -0.05, 0.0],
      domBias: 2.5,
    };
    const baseCf = new CounterfactualResidualCostModel(baseWeights);
    const adpCf = new CounterfactualResidualCostModel({ ...baseWeights, adapter });
    const tBase = baseCf.predictCostTable(featsWithSfmp, profiler);
    const tAdp = adpCf.predictCostTable(featsWithSfmp, profiler);

    const off = ((0 * 5 + 0) * 4 + 3) * 3; // edge 0, parentCtx=0 (ROOT), cand=SPECULATE_PARALLEL
    expect(tAdp.residualLookup!.data[off]).toBeGreaterThan(tBase.residualLookup!.data[off]);
    expect(tAdp.residualLookup!.data[off + 1]).toBeLessThan(tBase.residualLookup!.data[off + 1]);
  });
});
