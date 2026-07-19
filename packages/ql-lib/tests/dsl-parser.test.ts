import { lexSpanQL, parseSpanQL } from '../src/dsl/index.js';

describe('dsl parser', () => {
    // --- BASIC SANITY CHECKS ---
    it('tokenizes and parses indentation-based query blocks', () => {
        const input = `
book:
  name: sim("lorem: ipsum")
  pub_date
  author:
    name: "John Doe"
    _filter: age != 30
  _limit: 20
`;

        const tokens = lexSpanQL(input);
        const doc = parseSpanQL(input);

        expect(tokens.some((token) => token.kind === 'value' && token.value === 'sim("lorem: ipsum")')).toBe(
            true
        );
        expect(doc.root).toBe('book');
        expect(doc.entries.map((entry) => [entry.name, entry.kind])).toEqual([
            ['name', 'predicate'],
            ['pub_date', 'selection'],
            ['author', 'branch'],
            ['_limit', 'modifier'],
        ]);
        expect(doc.entries[2]?.children[0]?.path).toBe('book.author.name');
        expect(doc.entries[2]?.children[1]?.value).toBe('age != 30');
    });

    // --- 1. LEXER EDGE CASES ---
    describe('lexer edge cases', () => {
        it('handles colons inside quoted strings (e.g., URLs)', () => {
            const input = `root:\n  url: "http://example.com:8080/path"`;
            const tokens = lexSpanQL(input);
            const doc = parseSpanQL(input);

            // The colon inside the string should NOT split the token
            const valueToken = tokens.find((t) => t.kind === 'value');
            expect(valueToken?.value).toBe('"http://example.com:8080/path"');
            expect(doc.entries[0]?.value).toBe('http://example.com:8080/path');
        });

        it('ignores comments outside of strings, but preserves hashes inside strings', () => {
            const input = `
root:
  # This whole line is a comment
  name: "John # not a comment" # inline comment
  age: 30 # trailing comment
`;
            const doc = parseSpanQL(input);
            expect(doc.entries.length).toBe(2);
            expect(doc.entries[0]?.name).toBe('name');
            expect(doc.entries[0]?.value).toBe('John # not a comment');
            expect(doc.entries[1]?.name).toBe('age');
            expect(doc.entries[1]?.value).toBe(30);
        });

        it('handles escaped quotes and backslashes inside strings', () => {
            const input = `root:\n  text: "She said \\"Hello\\" and path: C:\\\\Users"`;
            const doc = parseSpanQL(input);
            // If you implemented the JSON.parse fix, this works perfectly.
            // If not, it will still pass for \" and \\ due to the manual replace.
            expect(doc.entries[0]?.value).toBe('She said "Hello" and path: C:\\Users');
        });
    });

    // --- 2. LITERAL PARSING (null, booleans, numbers, unquoted) ---
    describe('literal value parsing', () => {
        it('parses null, boolean, and numeric literals correctly', () => {
            const input = `root:\n  a: null\n  b: true\n  c: false\n  d: 123\n  e: -45.67`;
            const doc = parseSpanQL(input);
            expect(doc.entries[0]?.value).toBe(null);
            expect(doc.entries[1]?.value).toBe(true);
            expect(doc.entries[2]?.value).toBe(false);
            expect(doc.entries[3]?.value).toBe(123);
            expect(doc.entries[4]?.value).toBe(-45.67);
        });

        it('keeps unquoted strings as raw strings', () => {
            const input = `root:\n  status: active\n  code: abc123`;
            const doc = parseSpanQL(input);
            expect(doc.entries[0]?.value).toBe('active');
            expect(doc.entries[1]?.value).toBe('abc123');
        });
    });

    // --- 3. NESTING, PATHS, AND INDENTATION ---
    describe('nesting and path resolution', () => {
        it('builds correct dotted paths for deeply nested structures', () => {
            const input = `
root:
  level1:
    level2:
      level3:
        target: "found"
`;
            const doc = parseSpanQL(input);
            const target = doc.entries[0]?.children[0]?.children[0]?.children[0];
            expect(target?.path).toBe('root.level1.level2.level3.target');
            expect(target?.value).toBe('found');
        });

        it('handles branches with no children (empty branch)', () => {
            const input = `root:\n  empty_branch:\n  sibling: 42`;
            const doc = parseSpanQL(input);
            expect(doc.entries[0]?.kind).toBe('branch');
            expect(doc.entries[0]?.children).toHaveLength(0);
            expect(doc.entries[1]?.name).toBe('sibling');
            expect(doc.entries[1]?.value).toBe(42);
        });

        it('classifies fields starting with "_" as modifiers anywhere', () => {
            const input = `
root:
  nested:
    _internal: true
    name: "test"
  _global: 100
`;
            const doc = parseSpanQL(input);
            expect(doc.entries[0]?.children[0]?.kind).toBe('modifier');
            expect(doc.entries[0]?.children[0]?.name).toBe('_internal');
            expect(doc.entries[1]?.kind).toBe('modifier');
            expect(doc.entries[1]?.name).toBe('_global');
        });
    });

    // --- 4. ERROR HANDLING ---
    describe('error handling & validation', () => {
        it('throws if the document is empty', () => {
            expect(() => parseSpanQL('')).toThrow('SpanQL document is empty.');
            expect(() => parseSpanQL('   \n\n  ')).toThrow('SpanQL document is empty.');
        });

        it('throws if the first line is not a root block (missing colon)', () => {
            expect(() => parseSpanQL('book')).toThrow(
                'SpanQL document must start with a root block.'
            );
            expect(() => parseSpanQL('book\n  name: test')).toThrow(
                'SpanQL document must start with a root block.'
            );
        });

        it('throws if indentation is inconsistent (invalid parent)', () => {
            const input = `
root:
  a: 1
      b: 2
`;
            expect(() => parseSpanQL(input)).toThrow(
                'Invalid indentation before \"b\" at line 4. Cannot indent deeper than a non-branch line.'
            );
        });

        it('throws if there are multiple root-level blocks (indent 0 after root)', () => {
            const input = `
root:
  a: 1
other_root:
  b: 2
`;
            // Because the parser pops back to indent 0 and tries to attach 'other_root'
            // to the root node, but the root node is already closed.
            expect(() => parseSpanQL(input)).toThrow('Invalid indentation before \"other_root\" at line 4.');
        });

        it('throws if a line has a colon but no name (edge case)', () => {
            const input = `root:\n  : "value"`;
            // The lexer will produce a name token with empty string? Let's test if it errors.
            // If not, we should add a guard. For now, we assert it throws something.
            expect(() => parseSpanQL(input)).toThrow();
        });
    });
});
