import type { QueryNode, SchemaGraph, SchemaNode } from '@spanql/ql-lib';
import {
  AdaptiveQueryPlanner,
  OnlineTelemetryProfiler,
  extractGraphFeatures,
  type ExecutionReport,
} from '../src/index.js';

function makeQueryNode(
  nodeId: number,
  type: string,
  activePath: string,
  children: QueryNode[] | null = null,
  hasFilter = false
): QueryNode {
  const node: QueryNode = {
    node_id: nodeId,
    type,
    activePath,
    params: hasFilter
      ? [{ attr: 'genre', value: { set: true, value: 'rare', op: { fn: 'set', params: ['rare'] } } }]
      : [],
    results: [],
    children,
    status: 'PENDING',
    dependency_count: 0,
    pruned_by: null,
  };
  if (children) {
    for (const c of children) c.parent = node;
  }
  return node;
}

function buildTestSchema(): SchemaGraph {
  const authorNode: SchemaNode = {
    name: 'author',
    attributes: [
      { attr_name: 'id', type: 'ID' },
      { attr_name: 'name', type: 'string' },
    ],
    private_key: 'id',
    edges: {
      data: [{ to: 'book', bound: [{ attr: 'books', type: 'HAS_MANY' }] }],
      result: [{ to: 'book', type: 'parent', bound_attrs: ['books'] }],
      prune: [],
    },
  };

  const bookNode: SchemaNode = {
    name: 'book',
    attributes: [
      { attr_name: 'id', type: 'ID' },
      { attr_name: 'genre', type: 'string' },
    ],
    private_key: 'id',
    edges: {
      data: [
        { to: 'author', bound: [{ attr: 'author', type: 'HAS_ONE' }] },
        { to: 'review', bound: [{ attr: 'reviews', type: 'HAS_MANY' }] },
      ],
      result: [
        { to: 'author', type: 'child', bound_attrs: ['author'] },
        { to: 'review', type: 'parent', bound_attrs: ['reviews'] },
      ],
      prune: [{ to: 'author', type: 'child', bound_attrs: ['books'], prune_params: ['genre'] }],
    },
  };

  const reviewNode: SchemaNode = {
    name: 'review',
    attributes: [
      { attr_name: 'id', type: 'ID' },
      { attr_name: 'rating', type: 'number' },
    ],
    private_key: 'id',
    edges: {
      data: [],
      result: [],
      prune: [],
    },
  };

  return new Map([
    ['author', authorNode],
    ['book', bookNode],
    ['review', reviewNode],
  ]);
}

describe('Adaptive Non-Greedy Query Planner', () => {
  const schemaGraph = buildTestSchema();

  it('extracts normalized schema-agnostic features and computes Pareto plans', () => {
    const planner = new AdaptiveQueryPlanner({
      schemaGraph,
      strategy: 'analytical_linear',
      enableCache: true,
    });

    const review = makeQueryNode(3, 'review', 'book.reviews');
    const book = makeQueryNode(2, 'book', 'author.books', [review]);
    const author = makeQueryNode(1, 'author', 'author', [book]);

    const feats = extractGraphFeatures(author, schemaGraph, planner.profiler);
    expect(feats.nodes).toHaveLength(3);
    expect(feats.edges).toHaveLength(2);
    expect(feats.nodeFeatures[0][0]).toBeCloseTo(1 / 3); // relative depth 1/3
    expect(feats.nodeFeatures[2][0]).toBeCloseTo(1.0); // relative depth 3/3

    const res = planner.generatePlan(author, { mode: 'balanced' });
    expect(res.paretoFront.length).toBeGreaterThanOrEqual(1);
    expect(res.chosen.plan.entrypoints.length).toBeGreaterThanOrEqual(1);
  });

  it('infers same_store co-variation online and detects store-level ADWIN drift', () => {
    const profiler = new OnlineTelemetryProfiler({
      warmupSamplesPerEntity: 5,
      driftCooldownQueries: 10,
      driftThresholdMs: 0.2,
    });

    const book = makeQueryNode(2, 'book', 'author.books');
    const author = makeQueryNode(1, 'author', 'author', [book]);

    // Feed 25 overlapping queries where author and book latencies spike together
    let sawStoreDrift = false;
    for (let step = 0; step < 30; step++) {
      const spike = step >= 20 ? 80 : 0;
      const jitter = (step % 3) * 10 + spike;
      const report: ExecutionReport = {
        data: { 1: [], 2: [] },
        plan: { entrypoints: [1, 2], tasks: [] },
        snapshot: {
          snapshot_id: `s${step}`,
          total_execution_time_ms: 15 + jitter,
          node_metrics: [
            {
              node_id: 1,
              status: 'SETTLED',
              pruned_by_node_id: null,
              queued_at_ms: 0,
              executed_at_ms: 0,
              settled_at_ms: 10 + jitter,
              records_count: 50,
              inbound_filter_keys_count: 0,
            },
            {
              node_id: 2,
              status: 'SETTLED',
              pruned_by_node_id: null,
              queued_at_ms: 0,
              executed_at_ms: 1,
              settled_at_ms: 12 + jitter,
              records_count: 200,
              inbound_filter_keys_count: 0,
            },
          ],
        },
      };
      const drift = profiler.recordExecution(author, report);
      if (drift.driftedStores.size > 0 || drift.driftedEntities.size > 0) {
        sawStoreDrift = true;
      }
    }

    expect(profiler.areSameStore('author', 'book')).toBe(true);
    expect(sawStoreDrift).toBe(true);
  });

  it('hits plan cache on repeated queries and supports HEFT-Analytical', () => {
    const planner = new AdaptiveQueryPlanner({
      schemaGraph,
      strategy: 'analytical_linear',
      enableCache: true,
      profilerOptions: { warmupSamplesPerEntity: 2 },
    });

    const book = makeQueryNode(2, 'book', 'author.books', null, true);
    const author = makeQueryNode(1, 'author', 'author', [book]);

    const r1 = planner.generatePlan(author);
    expect(r1.cacheHit).toBe(false);

    const r2 = planner.generatePlan(author);
    expect(r2.cacheHit).toBe(true);

    planner.setStrategy('heft_analytical');
    const rHeft = planner.generatePlan(author);
    expect(rHeft.strategyUsed).toBe('heft_analytical');
    expect(rHeft.chosen.plan.entrypoints.length).toBeGreaterThanOrEqual(1);
  });
});
