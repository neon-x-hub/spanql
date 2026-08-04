import type { QueryNode, SchemaGraph, SchemaNode } from '@spanql/ql-lib';
import { StitchingEngine } from '../src/index.js';

// Helper to build QueryNode structures
function makeQueryNode(
  nodeId: number,
  type: string,
  activePath: string,
  results: any[],
  children: QueryNode[] | null = null
): QueryNode {
  const node: QueryNode = {
    node_id: nodeId,
    type,
    activePath,
    params: [],
    results,
    children,
    status: 'SETTLED',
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

describe('StitchingEngine Pipeline', () => {
  let mockSchemaGraph: SchemaGraph;

  beforeAll(() => {
    const authorNode: SchemaNode = {
      name: 'author',
      attributes: [
        { attr_name: 'name', type: 'string' },
        { attr_name: 'best_selling', type: 'book' },
      ],
      private_key: 'id',
      edges: { data: [], result: [], prune: [] },
    };

    const bookNode: SchemaNode = {
      name: 'book',
      attributes: [
        { attr_name: 'title', type: 'string' },
        { attr_name: 'co_authors', type: '[author]' },
        { attr_name: 'review_feed', type: '[review]' },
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

  it('stitches scalar HAS_ONE relationships successfully', () => {
    const childNode = makeQueryNode(2, 'book', 'author.best_selling', [
      { id: 'b1', title: 'Book One' },
    ]);
    const rootNode = makeQueryNode(
      1,
      'author',
      'author',
      [{ id: 'a1', name: 'John Doe', best_selling: 'b1' }],
      [childNode]
    );

    const stitcher = new StitchingEngine(mockSchemaGraph);
    const results = stitcher.stitch(rootNode);

    expect(results).toHaveLength(1);
    expect(results[0].best_selling).toEqual({ id: 'b1', title: 'Book One' });
  });

  it('stitches array HAS_MANY list relationships successfully', () => {
    const childNode = makeQueryNode(2, 'author', 'book.co_authors', [
      { id: 'a1', name: 'Author A' },
      { id: 'a2', name: 'Author B' },
    ]);
    const rootNode = makeQueryNode(
      1,
      'book',
      'book',
      [{ id: 'b1', title: 'Awesome Book', co_authors: ['a1', 'a2'] }],
      [childNode]
    );

    const stitcher = new StitchingEngine(mockSchemaGraph);
    const results = stitcher.stitch(rootNode);

    expect(results).toHaveLength(1);
    expect(results[0].co_authors).toEqual([
      { id: 'a1', name: 'Author A' },
      { id: 'a2', name: 'Author B' },
    ]);
  });

  it('performs recursive grandchild stitching over a pruned intermediary node', () => {
    // Tree: author (1) -> book (2, pruned) -> review (3)
    // Since book is pruned, it has status 'PRUNED' and no direct results.
    // Instead, the book object is already embedded within author's resolved results.
    // The grandchild review is active, and must stitch its reviews into the embedded book record.
    const grandchildNode = makeQueryNode(3, 'review', 'author.best_selling.review_feed', [
      { id: 'r1', rating: 5 },
      { id: 'r2', rating: 4 },
    ]);

    const childNode = makeQueryNode(2, 'book', 'author.best_selling', [], [grandchildNode]);
    childNode.status = 'PRUNED';

    const rootNode = makeQueryNode(
      1,
      'author',
      'author',
      [
        {
          id: 'a1',
          name: 'Author A',
          best_selling: {
            id: 'b1',
            title: 'Book Title',
            review_feed: ['r1', 'r2'],
          },
        },
      ],
      [childNode]
    );
    childNode.parent = rootNode;
    childNode.pruned_by = rootNode;

    const stitcher = new StitchingEngine(mockSchemaGraph);
    const results = stitcher.stitch(rootNode);

    expect(results).toHaveLength(1);
    expect(results[0].best_selling.review_feed).toEqual([
      { id: 'r1', rating: 5 },
      { id: 'r2', rating: 4 },
    ]);
  });

  it('handles null, undefined, or empty relationship reference values gracefully', () => {
    const childNode = makeQueryNode(2, 'book', 'author.best_selling', [
      { id: 'b1', title: 'Book One' },
    ]);
    const rootNode = makeQueryNode(
      1,
      'author',
      'author',
      [
        { id: 'a1', name: 'John Doe', best_selling: null },
        { id: 'a2', name: 'Jane Doe', best_selling: undefined },
        { id: 'a3', name: 'Bob Smith', best_selling: 'b_missing' },
      ],
      [childNode]
    );

    const stitcher = new StitchingEngine(mockSchemaGraph);
    const results = stitcher.stitch(rootNode);

    expect(results[0].best_selling).toBeNull();
    expect(results[1].best_selling).toBeNull();
    expect(results[2].best_selling).toBeNull();
  });
});
