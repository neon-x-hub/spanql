import type { QueryNode, ASTValue } from '@spanql/ql-lib';
import { ResolverContext } from '../src/index.js';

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

describe('ResolverContext Wrapper', () => {
  describe('Basic Attributes and Getters', () => {
    it('correctly retrieves structural attributes from the wrapped QueryNode', () => {
      const node = makeQueryNode(1, 'author', 'author', [
        { attr: 'name', opFn: 'set', params: ['John'] },
      ]);
      node.status = 'RESOLVING';
      node.dependency_count = 2;
      node.results = [{ id: 1, name: 'John' }];

      const ctx = new ResolverContext(node);

      expect(ctx.node_id).toBe(1);
      expect(ctx.type).toBe('author');
      expect(ctx.activePath).toBe('author');
      expect(ctx.status).toBe('RESOLVING');
      expect(ctx.dependency_count).toBe(2);
      expect(ctx.pruned_by).toBeNull();
      expect(ctx.results()).toEqual([{ id: 1, name: 'John' }]);
    });

    it('allows updating the status and results array', () => {
      const node = makeQueryNode(1, 'author', 'author', []);
      const ctx = new ResolverContext(node);

      ctx.status = 'SETTLED';
      expect(node.status).toBe('SETTLED');

      ctx.setResults([{ foo: 'bar' }]);
      expect(node.results).toEqual([{ foo: 'bar' }]);
    });
  });

  describe('Params Mapping', () => {
    it('returns a plain dictionary of ASTValues mapped by attribute name', () => {
      const node = makeQueryNode(1, 'book', 'book', [
        { attr: 'genre', opFn: 'set', params: ['Sci-Fi'] },
        { attr: 'sales', opFn: 'gt', params: [1000] },
      ]);

      const ctx = new ResolverContext(node);
      const params = ctx.params();

      expect(params).toHaveProperty('genre');
      expect(params).toHaveProperty('sales');
      expect(params.genre.op.fn).toBe('set');
      expect(params.genre.op.params).toEqual(['Sci-Fi']);
      expect(params.sales.op.fn).toBe('gt');
      expect(params.sales.op.params).toEqual([1000]);
    });
  });

  describe('Child Node Context Traversal', () => {
    it('retrieves the resolver context of a valid child node', () => {
      const childNode = makeQueryNode(2, 'book', 'author.best_selling', []);
      const parentNode = makeQueryNode(1, 'author', 'author', [], [childNode]);

      const parentCtx = new ResolverContext(parentNode);
      const childCtx = parentCtx.child('best_selling');

      expect(childCtx).toBeInstanceOf(ResolverContext);
      expect(childCtx.type).toBe('book');
      expect(childCtx.activePath).toBe('author.best_selling');
    });

    it('throws an error if no child relationship matches the fieldName path', () => {
      const parentNode = makeQueryNode(1, 'author', 'author', []);
      const parentCtx = new ResolverContext(parentNode);

      expect(() => parentCtx.child('best_selling')).toThrow(
        /Child with relationship path "author.best_selling" not found/
      );
    });
  });

  describe('Parent Node Context Traversal', () => {
    it('retrieves the parent resolver context when path is enforced correctly', () => {
      const childNode = makeQueryNode(2, 'book', 'author.best_selling', []);
      makeQueryNode(1, 'author', 'author', [], [childNode]);

      const childCtx = new ResolverContext(childNode);
      const parentCtx = childCtx.parent('author.best_selling');

      expect(parentCtx).toBeInstanceOf(ResolverContext);
      expect(parentCtx.type).toBe('author');
      expect(parentCtx.activePath).toBe('author');
    });

    it('throws error on parent check mismatch or when no parent exists', () => {
      const childNode = makeQueryNode(2, 'book', 'author.best_selling', []);
      const childCtx = new ResolverContext(childNode);

      // Wrong expected path constraint
      expect(() => childCtx.parent('author.another_relation')).toThrow(
        /Parent path mismatch/
      );

      // No parent node mapped
      expect(() => childCtx.parent('author.best_selling')).toThrow(
        /Parent context not available/
      );
    });
    it('safely checks child existence using hasChild and childOrNull', () => {
      const childNode = makeQueryNode(2, 'book', 'author.best_selling', []);
      const parentNode = makeQueryNode(1, 'author', 'author', [], [childNode]);

      const parentCtx = new ResolverContext(parentNode);

      expect(parentCtx.hasChild('best_selling')).toBe(true);
      expect(parentCtx.hasChild('non_existent')).toBe(false);

      const resolvedChild = parentCtx.childOrNull('best_selling');
      expect(resolvedChild).toBeInstanceOf(ResolverContext);
      expect(resolvedChild?.type).toBe('book');

      const nullChild = parentCtx.childOrNull('non_existent');
      expect(nullChild).toBeNull();
    });
  });
});
