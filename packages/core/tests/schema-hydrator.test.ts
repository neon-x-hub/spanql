/**
 * @file schema-hydrator.test.ts
 *
 * Integration tests for the schema-hydrator pipeline.
 *
 * Strategy:
 *  - Write ephemeral YAML schema and resolver files to a temporary directory
 *    inside the package (tests/fixtures/hydrator/) before each test.
 *  - Assert that the hydrated SchemaGraph contains the correct result/prune
 *    edge populations.
 *  - Clean up after each test.
 *
 * Test taxonomy:
 *  1. Happy path – fully hydrated graph with result + prune edges
 *  2. Partial resolver map – entities without resolvers stay skeleton
 *  3. Missing resolver file – non-fatal, warning emitted, edges remain empty
 *  4. Empty resolver source – entity node stays skeleton, no crash
 *  5. Invalid YAML schema file – SchemaLoadError propagated correctly
 *  6. Invalid schema shape (array at root) – SchemaLoadError propagated
 *  7. ql-lib SchemaValidationError surfaces on reserved-name violation
 *  8. Result-only resolver (no prune edges)
 *  9. Prune-only resolver (no result edges)
 * 10. Multiple entities resolved concurrently – all edges correct
 */

import { mkdir, writeFile, rm } from 'node:fs/promises';
import { join, resolve } from 'node:path';
import { fileURLToPath } from 'node:url';
import { hydrateSchemaGraph, HydrationValidationError } from '../src/planner/schema-hydrator.js';
import { SchemaLoadError } from '../src/io/schema-loader.js';

// ---------------------------------------------------------------------------
// Path helpers (ESM-compatible __dirname equivalent)
// ---------------------------------------------------------------------------

const __dirname = fileURLToPath(new URL('.', import.meta.url));
const FIXTURE_DIR = resolve(__dirname, 'fixtures', 'hydrator');

// ---------------------------------------------------------------------------
// Test lifecycle helpers
// ---------------------------------------------------------------------------

async function setup(dirSuffix: string): Promise<string> {
  const dir = join(FIXTURE_DIR, dirSuffix);
  await mkdir(dir, { recursive: true });
  return dir;
}

async function teardown(dirSuffix: string): Promise<void> {
  const dir = join(FIXTURE_DIR, dirSuffix);
  await rm(dir, { recursive: true, force: true });
}

// ---------------------------------------------------------------------------
// YAML schema fragments reused across tests
// ---------------------------------------------------------------------------

const MINIMAL_SCHEMA_YAML = `
book:
  book_id: ID
  title: string
  author: author
author:
  author_id: ID
  name: string
  best_selling: book
`.trim();

const ISOLATED_SCHEMA_YAML = `
catalog:
  catalog_id: ID
  name: string
`.trim();

// ---------------------------------------------------------------------------
// 1. Happy path
// ---------------------------------------------------------------------------

describe('hydrateSchemaGraph – happy path', () => {
  const DIR = 'happy-path';

  beforeAll(() => setup(DIR));
  afterAll(() => teardown(DIR));

  it('populates result and prune edges for both entities', async () => {
    const dir = join(FIXTURE_DIR, DIR);

    // Write schema
    const schemaPath = join(dir, 'schema.yml');
    await writeFile(schemaPath, MINIMAL_SCHEMA_YAML, 'utf-8');

    // Write book resolver – depends on author
    const bookResolverPath = join(dir, 'book.resolver.ts');
    await writeFile(
      bookResolverPath,
      `
      async function resolveBook(ctx) {
        const authorRows = ctx.parent("author.best_selling").results();
        const { author_id } = ctx.parent("author.best_selling").params();
        return db.query('SELECT * FROM books WHERE author_id IN (?)', [authorRows.map(r => r.author_id)]);
      }
      `,
      'utf-8',
    );

    // Write author resolver – depends on book (child)
    const authorResolverPath = join(dir, 'author.resolver.ts');
    await writeFile(
      authorResolverPath,
      `
      async function resolveAuthor(ctx) {
        const bookRows = ctx.child("best_selling").results();
        const { title } = ctx.child("best_selling").params();
        return db.query('SELECT * FROM authors');
      }
      `,
      'utf-8',
    );

    const graph = await hydrateSchemaGraph({
      schemaPath,
      resolverFiles: {
        book: bookResolverPath,
        author: authorResolverPath,
      },
    });

    // Book node – result edge to author (since author consumes book via ctx.child("best_selling"))
    const bookNode = graph.get('book')!;
    expect(bookNode.edges.result).toHaveLength(1);
    expect(bookNode.edges.result[0]).toEqual({
      to: 'author',
      type: 'child',
      bound_attrs: ['best_selling'],
    });

    // Book node – prune edge to author (since author resolver called ctx.child("best_selling").params())
    expect(bookNode.edges.prune).toHaveLength(1);
    expect(bookNode.edges.prune[0]).toEqual({
      to: 'author',
      type: 'child',
      bound_attrs: ['best_selling'],
      prune_params: expect.arrayContaining(['title']),
    });

    // Author node – result edge to book (since book consumes author via ctx.parent("author.best_selling"))
    const authorNode = graph.get('author')!;
    expect(authorNode.edges.result).toHaveLength(1);
    expect(authorNode.edges.result[0]).toEqual({
      to: 'book',
      type: 'parent',
      bound_attrs: ['best_selling'],
    });

    // Author node – prune edge to book (since book resolver called ctx.parent("author.best_selling").params())
    expect(authorNode.edges.prune).toHaveLength(1);
    expect(authorNode.edges.prune[0]).toEqual({
      to: 'book',
      type: 'parent',
      bound_attrs: ['best_selling'],
      prune_params: expect.arrayContaining(['author_id']),
    });
  });
});

// ---------------------------------------------------------------------------
// 2. Partial resolver map
// ---------------------------------------------------------------------------

describe('hydrateSchemaGraph – partial resolver map', () => {
  const DIR = 'partial-resolver';

  beforeAll(() => setup(DIR));
  afterAll(() => teardown(DIR));

  it('leaves entities without resolvers as skeletons (empty result/prune)', async () => {
    const dir = join(FIXTURE_DIR, DIR);

    const schemaPath = join(dir, 'schema.yml');
    await writeFile(schemaPath, MINIMAL_SCHEMA_YAML, 'utf-8');

    const bookResolverPath = join(dir, 'book.resolver.ts');
    await writeFile(
      bookResolverPath,
      `const rows = ctx.parent("author.best_selling").results();`,
      'utf-8',
    );

    const graph = await hydrateSchemaGraph({
      schemaPath,
      resolverFiles: { book: bookResolverPath },
      // author is intentionally omitted
    });

    // Since book resolver consumes author, the result edge is stored on the provider (author)
    const authorNode = graph.get('author')!;
    expect(authorNode.edges.result).toHaveLength(1);
    expect(authorNode.edges.result[0]).toEqual({
      to: 'book',
      type: 'parent',
      bound_attrs: ['best_selling'],
    });

    // Book has no incoming result edges
    const bookNode = graph.get('book')!;
    expect(bookNode.edges.result).toHaveLength(0);
    expect(bookNode.edges.prune).toHaveLength(0);
  });
});

// ---------------------------------------------------------------------------
// 3. Missing resolver file (non-fatal)
// ---------------------------------------------------------------------------

describe('hydrateSchemaGraph – missing resolver file', () => {
  const DIR = 'missing-file';

  beforeAll(() => setup(DIR));
  afterAll(() => teardown(DIR));

  it('does not throw when a resolver file path does not exist on disk', async () => {
    const dir = join(FIXTURE_DIR, DIR);

    const schemaPath = join(dir, 'schema.yml');
    await writeFile(schemaPath, ISOLATED_SCHEMA_YAML, 'utf-8');

    const nonExistentPath = join(dir, 'ghost.resolver.ts');

    await expect(
      hydrateSchemaGraph({
        schemaPath,
        resolverFiles: { catalog: nonExistentPath },
      }),
    ).resolves.not.toThrow();

    const graph = await hydrateSchemaGraph({
      schemaPath,
      resolverFiles: { catalog: nonExistentPath },
    });

    const node = graph.get('catalog')!;
    expect(node.edges.result).toHaveLength(0);
    expect(node.edges.prune).toHaveLength(0);
  });
});

// ---------------------------------------------------------------------------
// 4. Empty resolver source
// ---------------------------------------------------------------------------

describe('hydrateSchemaGraph – empty resolver source', () => {
  const DIR = 'empty-resolver';

  beforeAll(() => setup(DIR));
  afterAll(() => teardown(DIR));

  it('leaves the node skeleton when the resolver file is empty', async () => {
    const dir = join(FIXTURE_DIR, DIR);

    const schemaPath = join(dir, 'schema.yml');
    await writeFile(schemaPath, ISOLATED_SCHEMA_YAML, 'utf-8');

    const emptyResolverPath = join(dir, 'catalog.resolver.ts');
    await writeFile(emptyResolverPath, '', 'utf-8');

    const graph = await hydrateSchemaGraph({
      schemaPath,
      resolverFiles: { catalog: emptyResolverPath },
    });

    const node = graph.get('catalog')!;
    expect(node.edges.result).toHaveLength(0);
    expect(node.edges.prune).toHaveLength(0);
  });
});

// ---------------------------------------------------------------------------
// 5. Invalid YAML in schema file
// ---------------------------------------------------------------------------

describe('hydrateSchemaGraph – invalid YAML', () => {
  const DIR = 'invalid-yaml';

  beforeAll(() => setup(DIR));
  afterAll(() => teardown(DIR));

  it('throws SchemaLoadError when the schema YAML is syntactically malformed', async () => {
    const dir = join(FIXTURE_DIR, DIR);

    const schemaPath = join(dir, 'schema.yml');
    await writeFile(schemaPath, ': invalid: yaml: : ::', 'utf-8');

    await expect(
      hydrateSchemaGraph({ schemaPath, resolverFiles: {} }),
    ).rejects.toBeInstanceOf(SchemaLoadError);
  });
});

// ---------------------------------------------------------------------------
// 6. Schema file that is an array at root (structurally invalid)
// ---------------------------------------------------------------------------

describe('hydrateSchemaGraph – root-level array in YAML', () => {
  const DIR = 'array-root';

  beforeAll(() => setup(DIR));
  afterAll(() => teardown(DIR));

  it('throws SchemaLoadError when the YAML document root is an array', async () => {
    const dir = join(FIXTURE_DIR, DIR);

    const schemaPath = join(dir, 'schema.yml');
    await writeFile(schemaPath, '- book\n- author\n', 'utf-8');

    await expect(
      hydrateSchemaGraph({ schemaPath, resolverFiles: {} }),
    ).rejects.toBeInstanceOf(SchemaLoadError);
  });
});

// ---------------------------------------------------------------------------
// 7. ql-lib SchemaValidationError surfaces (reserved name)
// ---------------------------------------------------------------------------

describe('hydrateSchemaGraph – ql-lib validation failure', () => {
  const DIR = 'validation-error';

  beforeAll(() => setup(DIR));
  afterAll(() => teardown(DIR));

  it('propagates SchemaValidationError when entity fields use reserved system modifiers', async () => {
    const dir = join(FIXTURE_DIR, DIR);

    const schemaPath = join(dir, 'schema.yml');
    // `_limit` is a reserved system modifier and must be rejected
    await writeFile(
      schemaPath,
      `
book:
  book_id: ID
  _limit: number
`.trim(),
      'utf-8',
    );

    await expect(
      hydrateSchemaGraph({ schemaPath, resolverFiles: {} }),
    ).rejects.toThrow();
  });
});

// ---------------------------------------------------------------------------
// 8. Result-only resolver
// ---------------------------------------------------------------------------

describe('hydrateSchemaGraph – result-only resolver', () => {
  const DIR = 'result-only';

  beforeAll(() => setup(DIR));
  afterAll(() => teardown(DIR));

  it('populates only result edges when resolver has no params() calls', async () => {
    const dir = join(FIXTURE_DIR, DIR);

    const schemaPath = join(dir, 'schema.yml');
    await writeFile(schemaPath, MINIMAL_SCHEMA_YAML, 'utf-8');

    const resolverPath = join(dir, 'author.resolver.ts');
    await writeFile(
      resolverPath,
      `const rows = ctx.child("best_selling").results();`,
      'utf-8',
    );

    const graph = await hydrateSchemaGraph({
      schemaPath,
      resolverFiles: { author: resolverPath },
    });

    const bookNode = graph.get('book')!;
    expect(bookNode.edges.result).toHaveLength(1);
    expect(bookNode.edges.result[0]).toEqual({
      to: 'author',
      type: 'child',
      bound_attrs: ['best_selling'],
    });
    expect(bookNode.edges.prune).toHaveLength(0);
  });
});

// ---------------------------------------------------------------------------
// 9. Prune-only resolver
// ---------------------------------------------------------------------------

describe('hydrateSchemaGraph – prune-only resolver', () => {
  const DIR = 'prune-only';

  beforeAll(() => setup(DIR));
  afterAll(() => teardown(DIR));

  it('populates only prune edges when resolver has no .results() calls', async () => {
    const dir = join(FIXTURE_DIR, DIR);

    const schemaPath = join(dir, 'schema.yml');
    await writeFile(schemaPath, MINIMAL_SCHEMA_YAML, 'utf-8');

    const resolverPath = join(dir, 'author.resolver.ts');
    await writeFile(
      resolverPath,
      `const { title, book_id } = ctx.child("best_selling").params();`,
      'utf-8',
    );

    const graph = await hydrateSchemaGraph({
      schemaPath,
      resolverFiles: { author: resolverPath },
    });

    const bookNode = graph.get('book')!;
    expect(bookNode.edges.result).toHaveLength(0);
    expect(bookNode.edges.prune).toHaveLength(1);
    expect(bookNode.edges.prune[0]).toEqual({
      to: 'author',
      type: 'child',
      bound_attrs: ['best_selling'],
      prune_params: expect.arrayContaining(['title', 'book_id']),
    });

    const authorNode = graph.get('author')!;
    expect(authorNode.edges.prune).toHaveLength(0);
  });
});

// ---------------------------------------------------------------------------
// 10. Multi-entity concurrent hydration
// ---------------------------------------------------------------------------

describe('hydrateSchemaGraph – concurrent multi-entity hydration', () => {
  const DIR = 'concurrent';

  beforeAll(() => setup(DIR));
  afterAll(() => teardown(DIR));

  it('correctly hydrates all entity nodes when multiple resolvers are processed concurrently', async () => {
    const dir = join(FIXTURE_DIR, DIR);

    const schemaPath = join(dir, 'schema.yml');
    await writeFile(schemaPath, MINIMAL_SCHEMA_YAML, 'utf-8');

    const bookResolverPath = join(dir, 'book.resolver.ts');
    await writeFile(
      bookResolverPath,
      `
      const authorResults = ctx.parent("author.best_selling").results();
      const { author_id, name } = ctx.parent("author.best_selling").params();
      `,
      'utf-8',
    );

    const authorResolverPath = join(dir, 'author.resolver.ts');
    await writeFile(
      authorResolverPath,
      `
      const bookResults = ctx.child("best_selling").results();
      const { title } = ctx.child("best_selling").params();
      `,
      'utf-8',
    );

    const graph = await hydrateSchemaGraph({
      schemaPath,
      resolverFiles: {
        book: bookResolverPath,
        author: authorResolverPath,
      },
    });

    // Book
    const bookNode = graph.get('book')!;
    expect(bookNode.edges.result[0]).toEqual({
      to: 'author',
      type: 'child',
      bound_attrs: ['best_selling'],
    });
    expect(bookNode.edges.prune[0]).toEqual({
      to: 'author',
      type: 'child',
      bound_attrs: ['best_selling'],
      prune_params: ['title'],
    });

    // Author
    const authorNode = graph.get('author')!;
    expect(authorNode.edges.result[0]).toEqual({
      to: 'book',
      type: 'parent',
      bound_attrs: ['best_selling'],
    });
    expect(authorNode.edges.prune[0]).toEqual({
      to: 'book',
      type: 'parent',
      bound_attrs: ['best_selling'],
      prune_params: expect.arrayContaining(['author_id', 'name']),
    });

    // dataEdges preserved from ql-lib skeleton (non-destructive)
    expect(bookNode.edges.data.length).toBeGreaterThan(0);
    expect(authorNode.edges.data.length).toBeGreaterThan(0);
  });
});

// ---------------------------------------------------------------------------
// 11. Hydration Validation Errors
// ---------------------------------------------------------------------------

describe('hydrateSchemaGraph – hydration validation errors', () => {
  const DIR = 'validation-errors';

  beforeAll(() => setup(DIR));
  afterAll(() => teardown(DIR));

  it('throws HydrationValidationError when ctx.child() references an invalid relationship field', async () => {
    const dir = join(FIXTURE_DIR, DIR);
    const schemaPath = join(dir, 'schema.yml');
    await writeFile(schemaPath, MINIMAL_SCHEMA_YAML, 'utf-8');

    const resolverPath = join(dir, 'invalid-child.resolver.ts');
    await writeFile(
      resolverPath,
      `const rows = ctx.child("invalid_field").results();`,
      'utf-8',
    );

    await expect(
      hydrateSchemaGraph({
        schemaPath,
        resolverFiles: { author: resolverPath },
      }),
    ).rejects.toThrow(HydrationValidationError);
  });

  it('throws HydrationValidationError when ctx.parent() references an invalid path format', async () => {
    const dir = join(FIXTURE_DIR, DIR);
    const schemaPath = join(dir, 'schema.yml');
    await writeFile(schemaPath, MINIMAL_SCHEMA_YAML, 'utf-8');

    const resolverPath = join(dir, 'invalid-parent.resolver.ts');
    await writeFile(
      resolverPath,
      `const rows = ctx.parent("author").results();`,
      'utf-8',
    );

    await expect(
      hydrateSchemaGraph({
        schemaPath,
        resolverFiles: { book: resolverPath },
      }),
    ).rejects.toThrow(HydrationValidationError);
  });

  it('throws HydrationValidationError when destructuring attributes not in target entity schema', async () => {
    const dir = join(FIXTURE_DIR, DIR);
    const schemaPath = join(dir, 'schema.yml');
    await writeFile(schemaPath, MINIMAL_SCHEMA_YAML, 'utf-8');

    const resolverPath = join(dir, 'invalid-attr.resolver.ts');
    await writeFile(
      resolverPath,
      `const { title, isbn } = ctx.child("best_selling").params();`,
      'utf-8',
    );

    await expect(
      hydrateSchemaGraph({
        schemaPath,
        resolverFiles: { author: resolverPath },
      }),
    ).rejects.toThrow(HydrationValidationError);
  });
});
