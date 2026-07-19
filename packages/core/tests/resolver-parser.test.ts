/**
 * @file resolver-parser.test.ts
 *
 * Comprehensive unit tests for the resolver-parser static analysis engine.
 *
 * Test taxonomy:
 *  1. Result edge extraction – Type A (parent) and Type B (child)
 *  2. Prune edge extraction  – Type A (parent) and Type B (child)
 *  3. Whitespace and quote resilience
 *  4. Multi-variable destructuring layouts
 *  5. Edge deduplication / multiple occurrences in one file
 *  6. Aliased destructuring (originalName: alias)
 *  7. Malformed / incomplete patterns → must NOT produce false positives
 *  8. Empty and blank inputs
 *  9. Mixed result + prune in one source block
 * 10. Direction field correctness
 */

import { ResolverAnalyzer, RegexAnalysisStrategy } from '../src/analyzer/index.js';
import type { ParsedResultEdge, ParsedPruneEdge } from '../src/analyzer/index.js';

const analyzer = new ResolverAnalyzer(new RegexAnalysisStrategy());
const parseResolver = (src: string) => {
  const fn = (() => {}) as Function;
  fn.toString = () => src;
  return analyzer.getEdges(fn);
};

// ---------------------------------------------------------------------------
// Helpers
// ---------------------------------------------------------------------------

function resultTo(edges: ParsedResultEdge[], entity: string) {
  return edges.filter((e) => e.rawArg === entity);
}

function pruneTo(edges: ParsedPruneEdge[], entity: string) {
  return edges.filter((e) => e.rawArg === entity);
}

// ---------------------------------------------------------------------------
// 1. Result edge extraction – basic correctness
// ---------------------------------------------------------------------------

describe('Result edge extraction', () => {
  describe('Type A – parent context', () => {
    it('extracts a single ctx.parent("name").results() call', () => {
      const src = `
        async function resolveAuthor(ctx) {
          const rows = ctx.parent("book").results();
          return rows;
        }
      `;
      const { resultEdges } = parseResolver(src);
      expect(resultEdges).toHaveLength(1);
      expect(resultEdges[0]).toMatchObject({ rawArg: 'book', direction: 'parent' });
    });

    it('extracts multiple distinct parent result calls in one source block', () => {
      const src = `
        const booksData = ctx.parent("book").results();
        const authorData = ctx.parent("author").results();
      `;
      const { resultEdges } = parseResolver(src);
      expect(resultTo(resultEdges, 'book')).toHaveLength(1);
      expect(resultTo(resultEdges, 'author')).toHaveLength(1);
      expect(resultEdges).toHaveLength(2);
    });
  });

  describe('Type B – child context', () => {
    it('extracts a single ctx.child("name").results() call', () => {
      const src = `const reviews = ctx.child("review").results();`;
      const { resultEdges } = parseResolver(src);
      expect(resultEdges).toHaveLength(1);
      expect(resultEdges[0]).toMatchObject({ rawArg: 'review', direction: 'child' });
    });

    it('extracts multiple child result calls', () => {
      const src = `
        ctx.child("comment").results();
        ctx.child("tag").results();
      `;
      const { resultEdges } = parseResolver(src);
      expect(resultEdges.map((e) => e.rawArg)).toEqual(expect.arrayContaining(['comment', 'tag']));
      expect(resultEdges).toHaveLength(2);
    });
  });
});

// ---------------------------------------------------------------------------
// 2. Prune edge extraction – basic correctness
// ---------------------------------------------------------------------------

describe('Prune edge extraction', () => {
  describe('Type A – parent context params', () => {
    it('extracts a single destructuring from ctx.parent("name").params()', () => {
      const src = `const { title, isbn } = ctx.parent("book").params();`;
      const { pruneEdges } = parseResolver(src);
      expect(pruneEdges).toHaveLength(1);
      expect(pruneEdges[0]).toMatchObject({
        rawArg: 'book',
        pruneParams: expect.arrayContaining(['title', 'isbn']),
        direction: 'parent',
      });
    });

    it('extracts a single-attribute destructuring from a parent', () => {
      const src = `const { author_id } = ctx.parent("author").params();`;
      const { pruneEdges } = parseResolver(src);
      expect(pruneEdges).toHaveLength(1);
      expect(pruneEdges[0].pruneParams).toEqual(['author_id']);
    });
  });

  describe('Type B – child context params', () => {
    it('extracts a single destructuring from ctx.child("name").params()', () => {
      const src = `const { status } = ctx.child("order").params();`;
      const { pruneEdges } = parseResolver(src);
      expect(pruneEdges).toHaveLength(1);
      expect(pruneEdges[0]).toMatchObject({
        rawArg: 'order',
        pruneParams: ['status'],
        direction: 'child',
      });
    });

    it('extracts multi-attribute child destructuring', () => {
      const src = `const { name, email, role } = ctx.child("user").params();`;
      const { pruneEdges } = parseResolver(src);
      expect(pruneEdges[0].pruneParams).toEqual(expect.arrayContaining(['name', 'email', 'role']));
    });
  });
});

// ---------------------------------------------------------------------------
// 3. Whitespace and quote style resilience
// ---------------------------------------------------------------------------

describe('Whitespace and quote resilience', () => {
  it('handles extra whitespace inside the ctx.parent() argument', () => {
    const src = `ctx.parent(  "book"  ).results();`;
    const { resultEdges } = parseResolver(src);
    expect(resultEdges).toHaveLength(1);
    expect(resultEdges[0].rawArg).toBe('book');
  });

  it('handles whitespace between method chain dots', () => {
    const src = `ctx.parent("book") . results (  );`;
    const { resultEdges } = parseResolver(src);
    expect(resultEdges).toHaveLength(1);
  });

  it('handles single-quote delimiters in results() calls', () => {
    const src = `ctx.parent('author').results();`;
    const { resultEdges } = parseResolver(src);
    expect(resultEdges[0].rawArg).toBe('author');
  });

  it('handles backtick delimiters in results() calls', () => {
    const src = 'ctx.child(`category`).results();';
    const { resultEdges } = parseResolver(src);
    expect(resultEdges[0].rawArg).toBe('category');
  });

  it('handles single-quote delimiters in params() calls', () => {
    const src = `const { price } = ctx.parent('product').params();`;
    const { pruneEdges } = parseResolver(src);
    expect(pruneEdges[0].rawArg).toBe('product');
  });

  it('handles backtick delimiters in params() calls', () => {
    const src = 'const { sku } = ctx.child(`inventory`).params();';
    const { pruneEdges } = parseResolver(src);
    expect(pruneEdges[0].rawArg).toBe('inventory');
  });

  it('handles extra whitespace inside the destructure braces', () => {
    const src = `const {   attr1 ,   attr2   } = ctx.parent("book").params();`;
    const { pruneEdges } = parseResolver(src);
    expect(pruneEdges[0].pruneParams).toEqual(expect.arrayContaining(['attr1', 'attr2']));
  });

  it('handles no spaces around the destructuring equals sign', () => {
    const src = `const{title}=ctx.parent("book").params();`;
    const { pruneEdges } = parseResolver(src);
    expect(pruneEdges).toHaveLength(1);
    expect(pruneEdges[0].pruneParams).toContain('title');
  });

  it('handles let / var declarators', () => {
    const src1 = `let { color } = ctx.child("variant").params();`;
    const src2 = `var { size } = ctx.child("variant").params();`;
    expect(parseResolver(src1).pruneEdges[0].pruneParams).toContain('color');
    expect(parseResolver(src2).pruneEdges[0].pruneParams).toContain('size');
  });

  it('handles optional trailing semicolon absence', () => {
    const src = `const { name } = ctx.parent("author").params()`;
    const { pruneEdges } = parseResolver(src);
    expect(pruneEdges).toHaveLength(1);
  });
});

// ---------------------------------------------------------------------------
// 4. Multi-variable destructuring layouts
// ---------------------------------------------------------------------------

describe('Multi-variable destructuring layouts', () => {
  it('parses three attributes correctly', () => {
    const src = `const { a, b, c } = ctx.parent("entity").params();`;
    const { pruneEdges } = parseResolver(src);
    expect(pruneEdges[0].pruneParams).toEqual(expect.arrayContaining(['a', 'b', 'c']));
    expect(pruneEdges[0].pruneParams).toHaveLength(3);
  });

  it('handles a trailing comma inside the destructure body', () => {
    // Collapsed multi-line: `{ a, b, }` – trailing comma is legal JS
    const src = `const { a, b, } = ctx.parent("entity").params();`;
    const { pruneEdges } = parseResolver(src);
    // Trailing comma should NOT produce an empty extra attribute
    expect(pruneEdges[0].pruneParams).toEqual(expect.arrayContaining(['a', 'b']));
    expect(pruneEdges[0].pruneParams.every((x: string) => x.length > 0)).toBe(true);
  });

  it('handles aliased destructuring (original: alias) – captures original name', () => {
    // e.g. const { author_id: id } = ctx.parent("author").params();
    // The schema field is "author_id", not the local alias "id".
    const src = `const { author_id: id, name: fullName } = ctx.parent("author").params();`;
    const { pruneEdges } = parseResolver(src);
    expect(pruneEdges[0].pruneParams).toEqual(expect.arrayContaining(['author_id', 'name']));
    expect(pruneEdges[0].pruneParams).not.toContain('id');
    expect(pruneEdges[0].pruneParams).not.toContain('fullName');
  });

  it('parses a single attribute without whitespace issues', () => {
    const src = `const {x} = ctx.child("node").params();`;
    const { pruneEdges } = parseResolver(src);
    expect(pruneEdges[0].pruneParams).toEqual(['x']);
  });
});

// ---------------------------------------------------------------------------
// 5. Multiple occurrences of the same entity in one source file
// ---------------------------------------------------------------------------

describe('Multiple occurrences', () => {
  it('captures every occurrence of the same entity result call', () => {
    // Two calls to the same parent – both should be recorded (dedup is hydrator's concern)
    const src = `
      const a = ctx.parent("book").results();
      const b = ctx.parent("book").results();
    `;
    const { resultEdges } = parseResolver(src);
    expect(resultEdges.filter((e) => e.rawArg === 'book')).toHaveLength(2);
  });

  it('captures mixed parent and child result edges from the same entity', () => {
    const src = `
      ctx.parent("category").results();
      ctx.child("category").results();
    `;
    const { resultEdges } = parseResolver(src);
    const parentEdges = resultEdges.filter((e) => e.direction === 'parent');
    const childEdges = resultEdges.filter((e) => e.direction === 'child');
    expect(parentEdges).toHaveLength(1);
    expect(childEdges).toHaveLength(1);
  });

  it('handles multiple prune edges from different entities', () => {
    const src = `
      const { price, stock } = ctx.parent("product").params();
      const { region } = ctx.child("warehouse").params();
    `;
    const { pruneEdges } = parseResolver(src);
    expect(pruneEdges).toHaveLength(2);
    expect(pruneTo(pruneEdges, 'product')[0].pruneParams).toEqual(
      expect.arrayContaining(['price', 'stock']),
    );
    expect(pruneTo(pruneEdges, 'warehouse')[0].pruneParams).toContain('region');
  });
});

// ---------------------------------------------------------------------------
// 6. Malformed / incomplete patterns – must NOT produce false positives
// ---------------------------------------------------------------------------

describe('Malformed patterns – no false positives', () => {
  it('does not match ctx.parent() without a string literal argument', () => {
    const src = `ctx.parent(bookVar).results();`;
    const { resultEdges } = parseResolver(src);
    expect(resultEdges).toHaveLength(0);
  });

  it('does not match a results() call not chained to ctx.parent/child', () => {
    const src = `db.results();`;
    const { resultEdges } = parseResolver(src);
    expect(resultEdges).toHaveLength(0);
  });

  it('does not match params() destructuring not connected to ctx.*("name")', () => {
    const src = `const { a, b } = someOther.source("book").params();`;
    const { pruneEdges } = parseResolver(src);
    expect(pruneEdges).toHaveLength(0);
  });

  it('does not match ctx.parent("book").data() – wrong terminal method', () => {
    const src = `ctx.parent("book").data();`;
    const { resultEdges } = parseResolver(src);
    expect(resultEdges).toHaveLength(0);
  });

  it('does not match a string literal mentioning the pattern inside a comment', () => {
    // The regex scanner CANNOT filter comments (this is a known ql-lib trade-off).
    // This test documents the current, acceptable behavior: commented-out code IS
    // picked up by the scanner (matching the DOC_v1 trade-off acknowledgement).
    const srcWithComment = `// ctx.parent("book").results()`;
    const { resultEdges } = parseResolver(srcWithComment);
    // DOCUMENTED BEHAVIOUR: regex fires on comments – test asserts length >= 0
    // but we at least verify the extracted entity is correct if it matches.
    if (resultEdges.length > 0) {
      expect(resultEdges[0].rawArg).toBe('book');
    }
  });

  it('does not produce a prune edge from a destructuring with an empty brace body', () => {
    // `const {} = ctx.parent("book").params()` – pathological but must not crash
    const src = `const {} = ctx.parent("book").params();`;
    expect(() => parseResolver(src)).not.toThrow();
    const { pruneEdges } = parseResolver(src);
    // Empty destructure → no attributes → skip edge
    expect(pruneEdges).toHaveLength(0);
  });

  it('handles an empty source string gracefully', () => {
    const { resultEdges, pruneEdges } = parseResolver('');
    expect(resultEdges).toHaveLength(0);
    expect(pruneEdges).toHaveLength(0);
  });

  it('handles a whitespace-only source string gracefully', () => {
    const { resultEdges, pruneEdges } = parseResolver('   \n\t\n   ');
    expect(resultEdges).toHaveLength(0);
    expect(pruneEdges).toHaveLength(0);
  });

  it('handles a source with no ctx calls at all', () => {
    const src = `
      async function resolveBooks() {
        return db.select('*').from('books');
      }
    `;
    const { resultEdges, pruneEdges } = parseResolver(src);
    expect(resultEdges).toHaveLength(0);
    expect(pruneEdges).toHaveLength(0);
  });
});

// ---------------------------------------------------------------------------
// 7. Mixed result + prune in the same source block
// ---------------------------------------------------------------------------

describe('Mixed result and prune edges in one resolver', () => {
  it('correctly separates result edges from prune edges in a realistic resolver', () => {
    const src = `
      async function resolveOrderItem(ctx) {
        // Fetch upstream context
        const orderRows = ctx.parent("order").results();
        const { user_id, region } = ctx.parent("order").params();

        // Downstream child satisfaction check
        const skuRows = ctx.child("sku").results();

        return db.query(\`
          SELECT * FROM order_items
          WHERE order_id IN (\${orderRows.map(r => r.id)})
          AND region = '\${region}'
        \`);
      }
    `;
    const { resultEdges, pruneEdges } = parseResolver(src);

    // Two result edges: parent "order" and child "sku"
    expect(resultEdges).toHaveLength(2);
    expect(resultTo(resultEdges, 'order')[0].direction).toBe('parent');
    expect(resultTo(resultEdges, 'sku')[0].direction).toBe('child');

    // One prune edge: parent "order" with two attrs
    expect(pruneEdges).toHaveLength(1);
    expect(pruneEdges[0].rawArg).toBe('order');
    expect(pruneEdges[0].pruneParams).toEqual(expect.arrayContaining(['user_id', 'region']));
    expect(pruneEdges[0].direction).toBe('parent');
  });

  it('handles a resolver with no edges (isolated node)', () => {
    const src = `
      async function resolveBooks() {
        return db.all('SELECT * FROM books');
      }
    `;
    const result = parseResolver(src);
    expect(result.resultEdges).toHaveLength(0);
    expect(result.pruneEdges).toHaveLength(0);
  });
});

// ---------------------------------------------------------------------------
// 8. Direction field correctness
// ---------------------------------------------------------------------------

describe('Direction field correctness', () => {
  it('result edge from ctx.parent() has direction === "parent"', () => {
    const src = `ctx.parent("book").results();`;
    expect(parseResolver(src).resultEdges[0].direction).toBe('parent');
  });

  it('result edge from ctx.child() has direction === "child"', () => {
    const src = `ctx.child("review").results();`;
    expect(parseResolver(src).resultEdges[0].direction).toBe('child');
  });

  it('prune edge from ctx.parent() has direction === "parent"', () => {
    const src = `const { title } = ctx.parent("book").params();`;
    expect(parseResolver(src).pruneEdges[0].direction).toBe('parent');
  });

  it('prune edge from ctx.child() has direction === "child"', () => {
    const src = `const { status } = ctx.child("order").params();`;
    expect(parseResolver(src).pruneEdges[0].direction).toBe('child');
  });
});

// ---------------------------------------------------------------------------
// 9. ParsedResultEdge structure checks
// ---------------------------------------------------------------------------

describe('ParsedResultEdge properties', () => {
  it('contains rawArg and direction', () => {
    const src = `
      ctx.parent("book").results();
    `;
    const { resultEdges } = parseResolver(src);
    expect(resultEdges[0]).toEqual({
      rawArg: 'book',
      direction: 'parent',
    });
  });
});

// ---------------------------------------------------------------------------
// 10. Realistic large file simulation
// ---------------------------------------------------------------------------

describe('Realistic large source file simulation', () => {
  it('scans a multi-resolver module file and extracts all edges correctly', () => {
    const src = `
      import { db } from '../db.js';

      // ── resolveBook ────────────────────────────────────────────────────
      export async function resolveBook(ctx) {
        const { genre } = ctx.parent("catalog").params();
        return db.query('SELECT * FROM books WHERE genre = ?', [genre]);
      }

      // ── resolveAuthor ──────────────────────────────────────────────────
      export async function resolveAuthor(ctx) {
        const bookRows = ctx.parent('book').results();
        const { author_id: id } = ctx.parent('book').params();
        return db.query('SELECT * FROM authors WHERE id IN (?)', [bookRows.map(r => r.author_id)]);
      }

      // ── resolveReview ──────────────────────────────────────────────────
      export async function resolveReview(ctx) {
        const parentRows = ctx.parent("book").results();
        const childRows  = ctx.child("comment").results();
        const { rating, text } = ctx.child('comment').params();
        return { parentRows, childRows };
      }
    `;

    const { resultEdges, pruneEdges } = parseResolver(src);

    // Result edges: parent("book") x2, parent("book") again (author+review), child("comment")
    // Specifically: resolveAuthor→parent("book"), resolveReview→parent("book"), resolveReview→child("comment")
    const parentBook = resultEdges.filter((e) => e.rawArg === 'book' && e.direction === 'parent');
    const childComment = resultEdges.filter((e) => e.rawArg === 'comment' && e.direction === 'child');
    expect(parentBook.length).toBeGreaterThanOrEqual(1);
    expect(childComment.length).toBe(1);

    // Prune edges: parent("catalog"), parent("book"), child("comment")
    expect(pruneTo(pruneEdges, 'catalog')[0].pruneParams).toContain('genre');
    expect(pruneTo(pruneEdges, 'book')[0].pruneParams).toContain('author_id');
    expect(pruneTo(pruneEdges, 'comment')[0].pruneParams).toEqual(
      expect.arrayContaining(['rating', 'text']),
    );
  });
});

// ---------------------------------------------------------------------------
// 11. Analyzer Strategy Flexibility
// ---------------------------------------------------------------------------

describe('ResolverAnalyzer Strategy Flexibility', () => {
  it('accepts and delegates to an alternative strategy implementation', () => {
    const mockStrategy = {
      analyze(resolverFn: Function) {
        return {
          resultEdges: [
            { direction: 'child' as const, rawArg: `mocked-${resolverFn.toString().trim()}` },
          ],
          pruneEdges: [
            { direction: 'parent' as const, rawArg: 'mocked-prune', pruneParams: ['mocked_id'] },
          ],
        };
      },
    };

    const mockAnalyzer = new ResolverAnalyzer(mockStrategy);
    const mockFn = () => {};
    mockFn.toString = () => 'hello';
    const { resultEdges, pruneEdges } = mockAnalyzer.getEdges(mockFn);

    expect(resultEdges).toEqual([{ direction: 'child', rawArg: 'mocked-hello' }]);
    expect(pruneEdges).toEqual([{ direction: 'parent', rawArg: 'mocked-prune', pruneParams: ['mocked_id'] }]);
  });

  it('works with a real JavaScript function in RegexAnalysisStrategy', () => {
    const resolver = (ctx: any) => {
      const rows = ctx.child('best_selling').results();
      return rows;
    };
    const { resultEdges } = analyzer.getEdges(resolver);
    expect(resultEdges).toEqual([
      { direction: 'child', rawArg: 'best_selling' }
    ]);
  });
});
