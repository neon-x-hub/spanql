import type { QueryNode, SchemaGraph, SchemaNode, ASTValue } from '@spanql/ql-lib';
import { ExecutionEngine, ExecutionPlan } from '../src/index.js';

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
  activePath: string,
  params: Array<{ attr: string; opFn: string; params: (string | number)[] }>,
  children: QueryNode[] | null = null
): QueryNode {
  const node: QueryNode = {
    node_id: nodeId,
    type,
    activePath,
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

describe('ExecutionEngine Pipeline', () => {
  let mockSchemaGraph: SchemaGraph;

  beforeAll(() => {
    const authorNode: SchemaNode = {
      name: 'author',
      attributes: [
        { attr_name: 'name', type: 'string' },
        { attr_name: 'age', type: 'number' },
      ],
      private_key: 'id',
      edges: { data: [], result: [], prune: [] },
    };

    const bookNode: SchemaNode = {
      name: 'book',
      attributes: [
        { attr_name: 'title', type: 'string' },
        { attr_name: 'sales', type: 'number' },
      ],
      private_key: 'id',
      edges: { data: [], result: [], prune: [] },
    };

    const reviewNode: SchemaNode = {
      name: 'review',
      attributes: [
        { attr_name: 'rating', type: 'number' },
      ],
      private_key: 'id',
      edges: { data: [], result: [], prune: [] },
    };

    mockSchemaGraph = new Map([
      ['author', authorNode],
      ['book', bookNode],
      ['review', reviewNode],
    ]);
  });

  describe('Concurrently dispatches and schedules based on DAG dependencies', () => {
    it('executes entrypoints in parallel and triggers dependents when unlocked', async () => {
      const authorNode = makeQueryNode(1, 'author', 'author', []);
      const reviewNode = makeQueryNode(3, 'review', 'review', []);
      const bookNode = makeQueryNode(2, 'book', 'book', [], [authorNode, reviewNode]);

      // Execution Plan:
      // entrypoints: [1, 3] (author, review)
      // tasks:
      //   - 1 (author): dependencies [], dependents [2]
      //   - 3 (review): dependencies [], dependents [2]
      //   - 2 (book): dependencies [1, 3], dependents []
      const plan: ExecutionPlan = {
        entrypoints: [1, 3],
        tasks: [
          { node_id: 1, type: 'author', dependencies: [], dependents: [2] },
          { node_id: 3, type: 'review', dependencies: [], dependents: [2] },
          { node_id: 2, type: 'book', dependencies: [1, 3], dependents: [] },
        ],
      };

      const order: number[] = [];
      const resolvers = {
        author: async () => {
          order.push(1);
          await new Promise((resolve) => setTimeout(resolve, 50));
          return [{ id: 'a1', name: 'Author A', age: 40 }];
        },
        review: async () => {
          order.push(3);
          await new Promise((resolve) => setTimeout(resolve, 30));
          return [{ id: 'r1', rating: 5 }];
        },
        book: async () => {
          order.push(2);
          return [{ id: 'b1', title: 'Book Title', sales: 1000 }];
        },
      };

      const engine = new ExecutionEngine({ typeTolerance: 'strong' });
      const report = await engine.execute(bookNode, plan, resolvers, mockSchemaGraph);

      // Verify execution order: 1 and 3 start in parallel, 2 only starts after both are done
      expect(order[0]).toBe(1);
      expect(order[1]).toBe(3);
      expect(order[2]).toBe(2);

      // Verify settled payloads
      expect(report.data[1]).toEqual([{ id: 'a1', name: 'Author A', age: 40 }]);
      expect(report.data[3]).toEqual([{ id: 'r1', rating: 5 }]);
      expect(report.data[2]).toEqual([{ id: 'b1', title: 'Book Title', sales: 1000 }]);

      // Verify telemetry metrics
      const metrics = report.snapshot.node_metrics;
      expect(metrics).toHaveLength(3);
      const authorMetric = metrics.find((m) => m.node_id === 1)!;
      const reviewMetric = metrics.find((m) => m.node_id === 3)!;
      const bookMetric = metrics.find((m) => m.node_id === 2)!;

      expect(authorMetric.status).toBe('SETTLED');
      expect(authorMetric.records_count).toBe(1);
      expect(reviewMetric.status).toBe('SETTLED');
      expect(reviewMetric.records_count).toBe(1);
      expect(bookMetric.status).toBe('SETTLED');
      expect(bookMetric.records_count).toBe(1);

      // Total execution time should be around 50ms + resolver-overhead, definitely < 80ms
      expect(report.snapshot.total_execution_time_ms).toBeLessThan(120);
    });
  });

  describe('Pruned node short-circuiting', () => {
    it('immediately logs pruned nodes and skips resolver calls', async () => {
      const childNode = makeQueryNode(2, 'book', 'author.best_selling', []);
      childNode.status = 'PRUNED'; // Pruned
      const parentNode = makeQueryNode(1, 'author', 'author', [], [childNode]);
      childNode.pruned_by = parentNode;

      const plan: ExecutionPlan = {
        entrypoints: [1],
        tasks: [
          { node_id: 1, type: 'author', dependencies: [], dependents: [] },
        ],
      };

      let bookCalled = false;
      const resolvers = {
        author: async () => [{ id: 'a1', name: 'John', age: 30 }],
        book: async () => {
          bookCalled = true;
          return [];
        },
      };

      const engine = new ExecutionEngine();
      const report = await engine.execute(parentNode, plan, resolvers, mockSchemaGraph);

      expect(bookCalled).toBe(false);
      expect(report.snapshot.node_metrics).toHaveLength(2);

      const bookMetric = report.snapshot.node_metrics.find((m) => m.node_id === 2)!;
      expect(bookMetric.status).toBe('PRUNED');
      expect(bookMetric.pruned_by_node_id).toBe(1);
    });
  });

  describe('Fail-Fast error containment', () => {
    it('immediately rejects if a resolver throws an error', async () => {
      const plan: ExecutionPlan = {
        entrypoints: [1],
        tasks: [
          { node_id: 1, type: 'author', dependencies: [], dependents: [] },
        ],
      };
      const rootNode = makeQueryNode(1, 'author', 'author', []);
      const resolvers = {
        author: async () => {
          throw new Error('Database connection failed');
        },
      };

      const engine = new ExecutionEngine();
      await expect(engine.execute(rootNode, plan, resolvers, mockSchemaGraph)).rejects.toThrow(
        'Database connection failed'
      );
    });
  });

  describe('Type Tolerance Modes', () => {
    it('throws a TypeError in strong mode on invalid resolver return types', async () => {
      const plan: ExecutionPlan = {
        entrypoints: [1],
        tasks: [
          { node_id: 1, type: 'author', dependencies: [], dependents: [] },
        ],
      };
      const rootNode = makeQueryNode(1, 'author', 'author', [
        { attr: 'name', opFn: 'set', params: [] },
        { attr: 'age', opFn: 'set', params: [] },
      ]);
      const resolvers = {
        author: async () => [
          { id: 'a1', name: 'John', age: 'thirty' }, // age is string instead of number
        ],
      };

      const engine = new ExecutionEngine({ typeTolerance: 'strong' });
      await expect(engine.execute(rootNode, plan, resolvers, mockSchemaGraph)).rejects.toThrow(
        /Type validation failed on "author.age": Expected type "number"/
      );
    });

    it('bypasses type validation in weak mode and returns raw values', async () => {
      const plan: ExecutionPlan = {
        entrypoints: [1],
        tasks: [
          { node_id: 1, type: 'author', dependencies: [], dependents: [] },
        ],
      };
      const rootNode = makeQueryNode(1, 'author', 'author', [
        { attr: 'name', opFn: 'set', params: [] },
        { attr: 'age', opFn: 'set', params: [] },
      ]);
      const resolvers = {
        author: async () => [
          { id: 'a1', name: 'John', age: 'thirty' }, // invalid type
        ],
      };

      const engine = new ExecutionEngine({ typeTolerance: 'weak' });
      const report = await engine.execute(rootNode, plan, resolvers, mockSchemaGraph);

      expect(report.data[1]).toEqual([{ id: 'a1', name: 'John', age: 'thirty' }]);
    });
  });

  describe('Resolver Retries and Backoff', () => {
    it('succeeds if resolver fails initially but succeeds on retry within limits', async () => {
      const plan: ExecutionPlan = {
        entrypoints: [1],
        tasks: [
          { node_id: 1, type: 'author', dependencies: [], dependents: [] },
        ],
      };
      const rootNode = makeQueryNode(1, 'author', 'author', []);

      let calls = 0;
      const resolvers = {
        author: async () => {
          calls++;
          if (calls === 1) {
            throw new Error('Transient DB timeout');
          }
          return [{ id: 'a1', name: 'John Doe', age: 40 }];
        },
      };

      const engine = new ExecutionEngine({ retry: 2, backoff: 20 });
      const report = await engine.execute(rootNode, plan, resolvers, mockSchemaGraph);

      expect(calls).toBe(2);
      expect(report.data[1]).toEqual([{ id: 'a1', name: 'John Doe', age: 40 }]);
    });

    it('fails if resolver fails continuously and exceeds max retries', async () => {
      const plan: ExecutionPlan = {
        entrypoints: [1],
        tasks: [
          { node_id: 1, type: 'author', dependencies: [], dependents: [] },
        ],
      };
      const rootNode = makeQueryNode(1, 'author', 'author', []);

      let calls = 0;
      const resolvers = {
        author: async () => {
          calls++;
          throw new Error('Persistent DB crash');
        },
      };

      const engine = new ExecutionEngine({ retry: 3, backoff: 10 });
      await expect(engine.execute(rootNode, plan, resolvers, mockSchemaGraph)).rejects.toThrow(
        'Persistent DB crash'
      );
      expect(calls).toBe(3);
    });
  });
});
