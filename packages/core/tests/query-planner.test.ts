import type { QueryNode, SchemaGraph, SchemaNode, ASTValue } from '@spanql/ql-lib';
import { QueryPlanner, SelectivityMap } from '../src/index.js';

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
    for (const child of children) {
      child.parent = node;
    }
  }

  return node;
}

describe('QueryPlanner CBO Compilation', () => {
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
        data: [
          {
            to: 'book',
            bound: [{ attr: 'best_selling', type: 'HAS_ONE' }],
          },
        ],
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
        { attr_name: 'review_feed', type: 'review' },
      ],
      private_key: 'id',
      edges: {
        data: [
          {
            to: 'review',
            bound: [{ attr: 'review_feed', type: 'HAS_MANY' }],
          },
        ],
        result: [
          {
            to: 'review',
            type: 'parent',
            bound_attrs: ['review_feed'],
          },
        ],
        prune: [],
      },
    };

    const reviewNode: SchemaNode = {
      name: 'review',
      attributes: [
        { attr_name: 'rating', type: 'number' },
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
      ['review', reviewNode],
    ]);
  });

  describe('Single Node Plan compilation', () => {
    it('returns a plan with 0 dependencies and 1 entrypoint for a single node query', () => {
      const sfMap: SelectivityMap = {
        author: {
          total_rows: 100,
          attributes: {},
        },
      };

      const planner = new QueryPlanner({
        schemaGraph: mockSchemaGraph,
        sfMap,
      });

      const root = makeQueryNode(1, 'author', []);

      const plan = planner.generatePlan(root);

      expect(plan.entrypoints).toEqual([1]);
      expect(plan.tasks).toHaveLength(1);
      expect(plan.tasks[0]).toEqual({
        node_id: 1,
        type: 'author',
        dependencies: [],
        dependents: [],
      });
      expect(root.dependency_count).toBe(0);
    });
  });

  describe('Top-Down vs Bottom-Up Path Orientation', () => {
    it('orients top-down (parent -> child) when parent has lower expected rows', () => {
      const sfMap: SelectivityMap = {
        author: {
          total_rows: 10, // Highly selective parent
          attributes: {
            best_selling: {
              type: 'uniform-branching-factor',
              params: { avg_list_size: 10 },
            },
          },
        },
        book: {
          total_rows: 1000,
          attributes: {},
        },
      };

      const planner = new QueryPlanner({
        schemaGraph: mockSchemaGraph,
        sfMap,
      });

      const child = makeQueryNode(2, 'book', []);
      const parent = makeQueryNode(1, 'author', [], [child]);

      const plan = planner.generatePlan(parent);

      // Parent (10 expected rows) < Child (10 * 10 = 100 expected rows)
      // Orient: parent -> child
      expect(plan.entrypoints).toEqual([1]);
      expect(plan.tasks).toEqual([
        {
          node_id: 1,
          type: 'author',
          dependencies: [],
          dependents: [2],
        },
        {
          node_id: 2,
          type: 'book',
          dependencies: [1],
          dependents: [],
        },
      ]);

      expect(parent.dependency_count).toBe(0);
      expect(child.dependency_count).toBe(1);
    });

    it('orients bottom-up (child -> parent) when child has lower expected rows', () => {
      const sfMap: SelectivityMap = {
        author: {
          total_rows: 1000, // Non-selective parent
          attributes: {
            best_selling: {
              type: 'uniform-branching-factor',
              params: { avg_list_size: 4 },
            },
          },
        },
        book: {
          total_rows: 5000,
          attributes: {
            genre: {
              type: 'discrete',
              params: { 'Sci-Fi': 0.001 }, // Highly selective child filter (selectivity = 0.001)
            },
          },
        },
      };

      const planner = new QueryPlanner({
        schemaGraph: mockSchemaGraph,
        sfMap,
      });

      // Child expected rows = parent(1000) * 4 * 0.001 = 4 expected rows.
      // Parent expected rows = 1000.
      // Parent > Child -> orient: child -> parent
      const child = makeQueryNode(2, 'book', [
        { attr: 'genre', opFn: 'set', params: ['Sci-Fi'] },
      ]);
      const parent = makeQueryNode(1, 'author', [], [child]);

      const plan = planner.generatePlan(parent);

      expect(plan.entrypoints).toEqual([2]);
      expect(plan.tasks).toEqual([
        {
          node_id: 1,
          type: 'author',
          dependencies: [2],
          dependents: [],
        },
        {
          node_id: 2,
          type: 'book',
          dependencies: [],
          dependents: [1],
        },
      ]);

      expect(parent.dependency_count).toBe(1);
      expect(child.dependency_count).toBe(0);
    });
  });

  describe('Junction Merges (Parallel Entrypoints)', () => {
    it('compiles parallel entrypoints that merge into a single target node', () => {
      const sfMap: SelectivityMap = {
        author: {
          total_rows: 100,
          attributes: {
            name: {
              type: 'discrete',
              params: { John: 0.05 }, // 5 expected rows
            },
            best_selling: {
              type: 'uniform-branching-factor',
              params: { avg_list_size: 10.0 },
            },
          },
        },
        book: {
          total_rows: 10000,
          attributes: {
            review_feed: {
              type: 'uniform-branching-factor',
              params: { avg_list_size: 1.0 },
            },
          },
        },
        review: {
          total_rows: 10000,
          attributes: {
            rating: {
              type: 'discrete',
              params: { 5: 0.001 }, // 10 expected rows
            },
          },
        },
      };

      const planner = new QueryPlanner({
        schemaGraph: mockSchemaGraph,
        sfMap,
      });

      // Tree structure: author (root, id=1) -> book (child, id=2) -> review (grandchild, id=3)
      // Expected rows:
      // Author: 100 * 0.05 = 5
      // Book (isolated): 10000. Under Author path: 5 * 10 = 50 rows.
      // Review: 10000 * 0.001 = 10. Under Book path: 50 * 1 * 0.001 = 0.05 rows.
      //
      // Comparison:
      // 1. Author (5) vs Book (50): Author < Book -> orient Author -> Book (1 -> 2)
      // 2. Review (10) vs Book (50): Review < Book -> orient Review -> Book (3 -> 2)
      //
      // Execution Plan:
      // Entrypoints: [1, 3] (Author and Review run in parallel)
      // Book (2) waits for both [1, 3] to complete (dependencies: [1, 3]).

      const reviewNode = makeQueryNode(3, 'review', [
        { attr: 'rating', opFn: 'set', params: [5] },
      ]);
      const bookNode = makeQueryNode(2, 'book', [], [reviewNode]);
      const authorNode = makeQueryNode(1, 'author', [
        { attr: 'name', opFn: 'set', params: ['John'] },
      ], [bookNode]);

      const plan = planner.generatePlan(authorNode);

      expect(plan.entrypoints).toEqual([1, 3]);
      expect(plan.tasks).toEqual([
        {
          node_id: 1,
          type: 'author',
          dependencies: [],
          dependents: [2],
        },
        {
          node_id: 2,
          type: 'book',
          dependencies: [1, 3],
          dependents: [],
        },
        {
          node_id: 3,
          type: 'review',
          dependencies: [],
          dependents: [2],
        },
      ]);

      expect(authorNode.dependency_count).toBe(0);
      expect(reviewNode.dependency_count).toBe(0);
      expect(bookNode.dependency_count).toBe(2);
    });
  });
});
