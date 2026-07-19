import type { QueryNode, ASTValue, SchemaGraph, SchemaNode } from '@spanql/ql-lib';
import {
  calculateNodeSelectivity,
  calculatePathCardinalities,
  selectivityStrategyRegistry,
  SelectivityMap,
} from '../src/index.js';

// Helper to build ASTValue structures
function makeASTValue(opFn: string, params: (string | number)[], set = true): ASTValue {
  return {
    set,
    value: null,
    op: {
      fn: opFn,
      params,
    },
  };
}

// Helper to build QueryNode structures
function makeQueryNode(type: string, params: Array<{ attr: string; opFn: string; params: (string | number)[] }>): QueryNode {
  return {
    node_id: 1,
    type,
    params: params.map((p) => ({
      attr: p.attr,
      value: makeASTValue(p.opFn, p.params),
    })),
    results: [],
    children: null,
    status: 'PENDING',
    dependency_count: 0,
    pruned_by: null,
  };
}

const TEST_SF_MAP: SelectivityMap = {
  book: {
    total_rows: 10000,
    attributes: {
      uniform_attr: {
        type: 'uniform',
        params: { sf: 0.15 },
      },
      uniform_default: {
        type: 'uniform',
        params: {},
      },
      enum_attr: {
        type: 'discrete',
        params: {
          paperback: 0.7,
          hardcover: 0.25,
          audiobook: 0.05,
        },
      },
      histogram_attr: {
        type: 'equi-depth-histogram',
        params: {
          bins: [
            { min: 0, max: 10, count: 100 },
            { min: 10, max: 20, count: 200 },
            { min: 20, max: 50, count: 500 },
            { min: 50, max: 50, count: 200 }, // Point bin
          ],
        },
      },
      gmm_single: {
        type: 'multi-gaussian-mixture',
        params: {
          mean: 10,
          variance: 4, // stddev = 2
        },
      },
      gmm_multi: {
        type: 'multi-gaussian-mixture',
        params: {
          components: [
            { mean: 5, variance: 1, weight: 0.4 },
            { mean: 15, variance: 9, weight: 0.6 },
          ],
        },
      },
    },
  },
};

describe('Selectivity Calculator Engine', () => {
  // ---------------------------------------------------------------------------
  // 1. Fallbacks & Unknown Attributes
  // ---------------------------------------------------------------------------
  describe('Fallback Behaviors', () => {
    it('returns 1.0 if the entity does not exist in the selectivity map', () => {
      const node = makeQueryNode('non_existent_entity', [
        { attr: 'some_attr', opFn: 'set', params: [10] },
      ]);
      expect(calculateNodeSelectivity(node, TEST_SF_MAP)).toBe(1.0);
    });

    it('returns 1.0 for attributes with no selectivity strategy config', () => {
      const node = makeQueryNode('book', [
        { attr: 'unconfigured_attr', opFn: 'set', params: [10] },
      ]);
      expect(calculateNodeSelectivity(node, TEST_SF_MAP)).toBe(1.0);
    });

    it('ignores parameters where value.set is false', () => {
      const node = makeQueryNode('book', []);
      node.params.push({
        attr: 'uniform_attr',
        value: makeASTValue('set', [10], false), // set: false
      });
      expect(calculateNodeSelectivity(node, TEST_SF_MAP)).toBe(1.0);
    });
  });

  // ---------------------------------------------------------------------------
  // 2. Uniform Selectivity Strategy
  // ---------------------------------------------------------------------------
  describe('Uniform Strategy', () => {
    it('returns the configured constant factor', () => {
      const node = makeQueryNode('book', [
        { attr: 'uniform_attr', opFn: 'set', params: [10] },
      ]);
      expect(calculateNodeSelectivity(node, TEST_SF_MAP)).toBe(0.15);
    });

    it('defaults to 1.0 if constant factor is not configured', () => {
      const node = makeQueryNode('book', [
        { attr: 'uniform_default', opFn: 'gte', params: [50] },
      ]);
      expect(calculateNodeSelectivity(node, TEST_SF_MAP)).toBe(1.0);
    });
  });

  // ---------------------------------------------------------------------------
  // 3. Discrete Selectivity Strategy (Enum / Boolean)
  // ---------------------------------------------------------------------------
  describe('Discrete Strategy', () => {
    it('matches exact equality keys', () => {
      const node = makeQueryNode('book', [
        { attr: 'enum_attr', opFn: 'set', params: ['paperback'] },
      ]);
      expect(calculateNodeSelectivity(node, TEST_SF_MAP)).toBe(0.7);

      const node2 = makeQueryNode('book', [
        { attr: 'enum_attr', opFn: 'set', params: ['audiobook'] },
      ]);
      expect(calculateNodeSelectivity(node2, TEST_SF_MAP)).toBe(0.05);
    });

    it('returns 0.0 for unmatched keys', () => {
      const node = makeQueryNode('book', [
        { attr: 'enum_attr', opFn: 'set', params: ['non_existent_genre'] },
      ]);
      expect(calculateNodeSelectivity(node, TEST_SF_MAP)).toBe(0.0);
    });

    it('returns 1.0 for non-equality operators', () => {
      const node = makeQueryNode('book', [
        { attr: 'enum_attr', opFn: 'rng', params: ['paperback', 'hardcover'] },
      ]);
      expect(calculateNodeSelectivity(node, TEST_SF_MAP)).toBe(1.0);
    });
  });

  // ---------------------------------------------------------------------------
  // 4. Equi-depth Histogram Selectivity Strategy
  // ---------------------------------------------------------------------------
  describe('Equi-depth Histogram Strategy', () => {
    // Total count of bins in test map is 100 + 200 + 500 + 200 = 1000
    it('calculates proportional range overlap correctly', () => {
      // 1. lt / lte (less than or equal to 15)
      // - Bin 1 (0 to 10): fully matches (100 count)
      // - Bin 2 (10 to 20): half matches (200 * (15 - 10)/(20 - 10) = 100 count)
      // Total count = 200 / 1000 = 0.20 selectivity
      const nodeLT = makeQueryNode('book', [
        { attr: 'histogram_attr', opFn: 'lt', params: [15] },
      ]);
      expect(calculateNodeSelectivity(nodeLT, TEST_SF_MAP)).toBeCloseTo(0.20);

      // 2. gt / gte (greater than or equal to 15)
      // - Bin 2 (10 to 20): half matches (200 * (20 - 15)/(20 - 10) = 100 count)
      // - Bin 3 (20 to 50): fully matches (500 count)
      // - Bin 4 (50 to 50): fully matches (200 count)
      // Total count = 800 / 1000 = 0.80 selectivity
      const nodeGT = makeQueryNode('book', [
        { attr: 'histogram_attr', opFn: 'gt', params: [15] },
      ]);
      expect(calculateNodeSelectivity(nodeGT, TEST_SF_MAP)).toBeCloseTo(0.80);

      // 3. rng (range from 5 to 35)
      // - Bin 1 (0 to 10): half matches (100 * (10 - 5)/(10 - 0) = 50 count)
      // - Bin 2 (10 to 20): fully matches (200 count)
      // - Bin 3 (20 to 50): partial matches (500 * (35 - 20)/(50 - 20) = 250 count)
      // Total count = 500 / 1000 = 0.50 selectivity
      const nodeRng = makeQueryNode('book', [
        { attr: 'histogram_attr', opFn: 'rng', params: [5, 35] },
      ]);
      expect(calculateNodeSelectivity(nodeRng, TEST_SF_MAP)).toBeCloseTo(0.50);
    });

    it('mitigates equality predicates with 0.001 discretization delta', () => {
      // Equality at 15
      // - Val falls in Bin 2 (10 to 20). Width is 10.
      // - Probability = 200 * (0.001 / 10) / 1000 = 0.02 / 1000 = 0.00002
      const nodeEQ = makeQueryNode('book', [
        { attr: 'histogram_attr', opFn: 'set', params: [15] },
      ]);
      expect(calculateNodeSelectivity(nodeEQ, TEST_SF_MAP)).toBeCloseTo(0.00002, 6);
    });

    it('returns exact probability for point bins (min === max) without delta scaling', () => {
      // Equality at 50 (point bin 50-50 containing 200 rows)
      // - Probability = 200 / 1000 = 0.20
      const nodeEQPoint = makeQueryNode('book', [
        { attr: 'histogram_attr', opFn: 'set', params: [50] },
      ]);
      expect(calculateNodeSelectivity(nodeEQPoint, TEST_SF_MAP)).toBeCloseTo(0.20);
    });
  });

  // ---------------------------------------------------------------------------
  // 5. Multi-Gaussian Mixture (GMM) Selectivity Strategy
  // ---------------------------------------------------------------------------
  describe('Multi-Gaussian Mixture (GMM) Strategy', () => {
    it('supports single normal distributions via mean/variance parameters', () => {
      // Mean 10, Variance 4 (StdDev 2).
      // CDF at 10 should be exactly 0.50 (median)
      const nodeMedian = makeQueryNode('book', [
        { attr: 'gmm_single', opFn: 'lt', params: [10] },
      ]);
      expect(calculateNodeSelectivity(nodeMedian, TEST_SF_MAP)).toBeCloseTo(0.50);

      // CDF at 12 (1 standard deviation above mean)
      // CDF(1) ≈ 0.8413
      const node1SD = makeQueryNode('book', [
        { attr: 'gmm_single', opFn: 'lt', params: [12] },
      ]);
      expect(calculateNodeSelectivity(node1SD, TEST_SF_MAP)).toBeCloseTo(0.8413, 4);
    });

    it('calculates range probabilities on multi-component GMMs', () => {
      // Component 1: Mean 5, StdDev 1 (weight 0.4)
      // Component 2: Mean 15, StdDev 3 (weight 0.6)
      // CDF at 5:
      // Comp 1: CDF(5; mean=5) = 0.50
      // Comp 2: CDF(5; mean=15, std=3) = CDF((5 - 15)/3) = CDF(-3.33) ≈ 0.0004
      // Total CDF ≈ 0.4 * 0.50 + 0.6 * 0.0004 ≈ 0.2002
      const nodeLT = makeQueryNode('book', [
        { attr: 'gmm_multi', opFn: 'lt', params: [5] },
      ]);
      expect(calculateNodeSelectivity(nodeLT, TEST_SF_MAP)).toBeCloseTo(0.2003, 4);
    });

    it('discretizes GMM point equality queries', () => {
      // Mean 10, Variance 4 (StdDev 2).
      // PDF at 10 = 1 / (2 * sqrt(2 * PI)) ≈ 0.19947
      // Equality at 10 = PDF(10) * 0.001 ≈ 0.0001995
      const nodeEQ = makeQueryNode('book', [
        { attr: 'gmm_single', opFn: 'set', params: [10] },
      ]);
      expect(calculateNodeSelectivity(nodeEQ, TEST_SF_MAP)).toBeCloseTo(0.0001995, 7);
    });
  });

  // ---------------------------------------------------------------------------
  // 6. Composite / Multi-attribute calculations
  // ---------------------------------------------------------------------------
  describe('Composite Selectivity Orchestration', () => {
    it('multiplies multiple active parameters together', () => {
      // Node has two parameterized filters:
      // - uniform_attr (sf = 0.15)
      // - enum_attr ('paperback' -> sf = 0.70)
      // Total selectivity = 0.15 * 0.70 = 0.105
      const node = makeQueryNode('book', [
        { attr: 'uniform_attr', opFn: 'set', params: [10] },
        { attr: 'enum_attr', opFn: 'set', params: ['paperback'] },
      ]);
      expect(calculateNodeSelectivity(node, TEST_SF_MAP)).toBeCloseTo(0.105);
    });
  });

  // ---------------------------------------------------------------------------
  // 7. Path-Aware Cardinality Calculator (Branching Factors)
  // ---------------------------------------------------------------------------
  describe('Path-Aware Cardinality Propagation', () => {
    let mockSchemaGraph: SchemaGraph;

    beforeAll(() => {
      const authorNode: SchemaNode = {
        name: 'author',
        attributes: [
          { attr_name: 'name', type: 'string' },
          { attr_name: 'best_selling', type: 'book' },
        ],
        private_key: 'id',
        edges: {
          data: [],
          result: [
            {
              to: 'book',
              type: 'parent',
              bound_attrs: ['best_selling'],
            },
          ],
          prune: [],
        },
      };

      const bookNode: SchemaNode = {
        name: 'book',
        attributes: [
          { attr_name: 'genre', type: 'string' },
        ],
        private_key: 'id',
        edges: {
          data: [],
          result: [],
          prune: [],
        },
      };

      mockSchemaGraph = new Map([
        ['author', authorNode],
        ['book', bookNode],
      ]);
    });

    const PATH_SF_MAP: SelectivityMap = {
      author: {
        total_rows: 1000,
        attributes: {
          name: {
            type: 'discrete',
            params: { John: 0.1 }, // 10% selectivity
          },
          best_selling: {
            type: 'uniform-branching-factor',
            params: { avg_list_size: 4.0 }, // 4 books per author
          },
        },
      },
      book: {
        total_rows: 5000,
        attributes: {
          genre: {
            type: 'discrete',
            params: { 'Sci-Fi': 0.2 }, // 20% selectivity
          },
        },
      },
    };

    it('propagates cardinalities forward (parent is provider: author -> book)', () => {
      // Root: author, filtered to name = 'John'
      // Child: book, filtered to genre = 'Sci-Fi'
      const childQueryNode = makeQueryNode('book', [
        { attr: 'genre', opFn: 'set', params: ['Sci-Fi'] },
      ]);
      childQueryNode.node_id = 2;

      const rootQueryNode = makeQueryNode('author', [
        { attr: 'name', opFn: 'set', params: ['John'] },
      ]);
      rootQueryNode.node_id = 1;
      rootQueryNode.children = [childQueryNode];

      const res = calculatePathCardinalities(rootQueryNode, PATH_SF_MAP, mockSchemaGraph);

      // Root Author: 1000 * 0.1 = 100
      expect(res.get(1)).toBeCloseTo(100);

      // Child Book: 100 (parent) * 4.0 (branching factor) * 0.2 (selectivity) = 80
      expect(res.get(2)).toBeCloseTo(80);
    });

    it('propagates cardinalities backward (child is provider: book -> author)', () => {
      // Root: book, filtered to genre = 'Sci-Fi'
      // Child: author, filtered to name = 'John'
      const childQueryNode = makeQueryNode('author', [
        { attr: 'name', opFn: 'set', params: ['John'] },
      ]);
      childQueryNode.node_id = 1;

      const rootQueryNode = makeQueryNode('book', [
        { attr: 'genre', opFn: 'set', params: ['Sci-Fi'] },
      ]);
      rootQueryNode.node_id = 2;
      rootQueryNode.children = [childQueryNode];

      const res = calculatePathCardinalities(rootQueryNode, PATH_SF_MAP, mockSchemaGraph);

      // Root Book: 5000 * 0.2 = 1000
      expect(res.get(2)).toBeCloseTo(1000);

      // Child Author (Reverse Traversal):
      // forward BF = 4.0
      // reverse BF = (1000 [author total_rows] * 4.0) / 5000 [book total_rows] = 0.8
      // Expected Child = 1000 (parent) * 0.8 (BF) * 0.1 (selectivity) = 80
      expect(res.get(1)).toBeCloseTo(80);
    });
  });
});
