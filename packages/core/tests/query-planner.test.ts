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
    // 1. Author Node
    // - Bidirectional result edge to 'book' (author <-> book)
    // - Prune edge to 'book' on parameter 'genre' (stored on provider 'book' pointing back to 'author')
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

    // 2. Book Node
    // - Bidirectional result edge back to 'author'
    // - Unidirectional result edge to 'review' (book -> review)
    const bookNode: SchemaNode = {
      name: 'book',
      attributes: [
        { attr_name: 'genre', type: 'string' },
        { attr_name: 'author', type: 'author' },
        { attr_name: 'review_feed', type: 'review' },
      ],
      private_key: 'id',
      edges: {
        data: [
          {
            to: 'author',
            bound: [{ attr: 'author', type: 'HAS_ONE' }],
          },
          {
            to: 'review',
            bound: [{ attr: 'review_feed', type: 'HAS_MANY' }],
          },
        ],
        result: [
          {
            to: 'author',
            type: 'child',
            bound_attrs: ['author'],
          },
          {
            to: 'review',
            type: 'parent',
            bound_attrs: ['review_feed'],
          },
        ],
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

    // 3. Review Node
    // - No result edges (unidirectional book -> review only)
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

    // 4. Isolated Node
    // - No result edges to/from other nodes (async isolated)
    const isolatedNode: SchemaNode = {
      name: 'isolated_node',
      attributes: [
        { attr_name: 'val', type: 'string' },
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
      ['isolated_node', isolatedNode],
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

  describe('Bidirectional CBO Selection', () => {
    it('orients top-down (parent -> child) when parent has lower expected rows', () => {
      const sfMap: SelectivityMap = {
        author: {
          total_rows: 10,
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

      const child = makeQueryNode(2, 'book', [
        { attr: 'name', opFn: 'set', params: ['Dune'] },
      ]);
      const parent = makeQueryNode(1, 'author', [], [child]);

      const plan = planner.generatePlan(parent);

      // Parent (10 rows) < Child (100 rows) -> orient: parent -> child (1 -> 2)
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
    });

    it('orients bottom-up (child -> parent) when child has lower expected rows', () => {
      const sfMap: SelectivityMap = {
        author: {
          total_rows: 1000,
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
            // This filter is NOT in the prune params, so book cannot be pruned.
            name: {
              type: 'discrete',
              params: { 'Dune': 0.001 },
            },
          },
        },
      };

      const planner = new QueryPlanner({
        schemaGraph: mockSchemaGraph,
        sfMap,
      });

      const child = makeQueryNode(2, 'book', [
        { attr: 'name', opFn: 'set', params: ['Dune'] },
      ]);
      const parent = makeQueryNode(1, 'author', [], [child]);

      const plan = planner.generatePlan(parent);

      // Child (1000 * 4 * 0.001 = 4 expected rows) < Parent (1000 expected rows)
      // Orient: child -> parent (2 -> 1)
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
    });
  });

  describe('Unidirectional Constraints', () => {
    it('enforces unidirectional parent -> child even if child has lower expected rows', () => {
      const sfMap: SelectivityMap = {
        book: {
          total_rows: 1000,
          attributes: {
            review_feed: {
              type: 'uniform-branching-factor',
              params: { avg_list_size: 2.0 },
            },
          },
        },
        review: {
          total_rows: 10000,
          attributes: {
            rating: {
              type: 'discrete',
              params: { 5: 0.0001 }, // extremely selective filter -> 1 expected row
            },
          },
        },
      };

      const planner = new QueryPlanner({
        schemaGraph: mockSchemaGraph,
        sfMap,
      });

      const child = makeQueryNode(2, 'review', [
        { attr: 'rating', opFn: 'set', params: [5] },
      ]);
      const parent = makeQueryNode(1, 'book', [], [child]);

      const plan = planner.generatePlan(parent);

      // Even though Child Review (1 row) < Parent Book (1000 rows),
      // the relationship is unidirectional book -> review.
      // Therefore, the planner MUST orient parent -> child (1 -> 2).
      expect(plan.entrypoints).toEqual([1]);
      expect(plan.tasks).toEqual([
        {
          node_id: 1,
          type: 'book',
          dependencies: [],
          dependents: [2],
        },
        {
          node_id: 2,
          type: 'review',
          dependencies: [1],
          dependents: [],
        },
      ]);
    });
  });

  describe('Async Isolated Nodes', () => {
    it('runs nodes concurrently when there are no result edges connecting them', () => {
      const sfMap: SelectivityMap = {
        book: {
          total_rows: 100,
          attributes: {},
        },
        isolated_node: {
          total_rows: 50,
          attributes: {},
        },
      };

      const planner = new QueryPlanner({
        schemaGraph: mockSchemaGraph,
        sfMap,
      });

      const child = makeQueryNode(2, 'isolated_node', []);
      const parent = makeQueryNode(1, 'book', [], [child]);

      const plan = planner.generatePlan(parent);

      // No result edges connect book and isolated_node.
      // They are async isolated execution islands -> both run concurrently.
      expect(plan.entrypoints).toEqual([1, 2]);
      expect(plan.tasks).toEqual([
        {
          node_id: 1,
          type: 'book',
          dependencies: [],
          dependents: [],
        },
        {
          node_id: 2,
          type: 'isolated_node',
          dependencies: [],
          dependents: [],
        },
      ]);

      expect(parent.dependency_count).toBe(0);
      expect(child.dependency_count).toBe(0);
    });
  });

  describe('Prune Edges & Short-circuiting', () => {
    it('prunes the child node and redirects its dependents to the pruner parent', () => {
      const sfMap: SelectivityMap = {
        author: {
          total_rows: 10,
          attributes: {
            best_selling: {
              type: 'uniform-branching-factor',
              params: { avg_list_size: 2 },
            },
          },
        },
        book: {
          total_rows: 100,
          attributes: {
            genre: {
              type: 'discrete',
              params: { 'Sci-Fi': 0.1 },
            },
            review_feed: {
              type: 'uniform-branching-factor',
              params: { avg_list_size: 1.0 },
            },
          },
        },
        review: {
          total_rows: 100,
          attributes: {},
        },
      };

      const planner = new QueryPlanner({
        schemaGraph: mockSchemaGraph,
        sfMap,
      });

      // Tree: author (1) -> book (2) -> review (3)
      // Book has a filter 'genre = Sci-Fi'.
      // Author has a PruneEdge pointing to Book with prune_params = ['genre'].
      // Since Book's only active filter 'genre' is in prune_params, Book is pruned by Author!
      // Review is dependent on Book, but since Book is pruned, Review's dependency redirects to Author (1 -> 3).
      const reviewNode = makeQueryNode(3, 'review', []);
      const bookNode = makeQueryNode(2, 'book', [
        { attr: 'genre', opFn: 'set', params: ['Sci-Fi'] },
      ], [reviewNode]);
      const authorNode = makeQueryNode(1, 'author', [], [bookNode]);

      const plan = planner.generatePlan(authorNode);

      expect(bookNode.status).toBe('PRUNED');
      expect(bookNode.pruned_by).toBe(authorNode);

      // Book task (2) is completely skipped.
      // Review (3) executes after Author (1) settles (unidirectional book -> review translates to author -> review).
      expect(plan.entrypoints).toEqual([1]);
      expect(plan.tasks).toEqual([
        {
          node_id: 1,
          type: 'author',
          dependencies: [],
          dependents: [3],
        },
        {
          node_id: 3,
          type: 'review',
          dependencies: [1],
          dependents: [],
        },
      ]);

      expect(authorNode.dependency_count).toBe(0);
      expect(bookNode.dependency_count).toBe(0);
      expect(reviewNode.dependency_count).toBe(1);
    });
  });
});
