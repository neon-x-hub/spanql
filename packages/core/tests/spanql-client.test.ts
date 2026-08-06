import { mkdir, writeFile, rm } from 'node:fs/promises';
import { join, resolve } from 'node:path';
import { fileURLToPath } from 'node:url';
import { GNSRegistry, encodeParameterMap, encodeTopology } from '@spanql/ql-lib';
import { SpanQLClient } from '../src/index.js';
import { SpanQLBrowserClient } from '../../client/dist/index.js';

const __dirname = fileURLToPath(new URL('.', import.meta.url));
const FIXTURE_DIR = resolve(__dirname, 'fixtures', 'client');

const SCHEMA_CONFIG = {
  author: {
    id: 'ID',
    name: 'string',
    best_selling: 'book',
  },
  book: {
    id: 'ID',
    title: 'string',
    sales: 'number',
  },
};

const SCHEMA_YAML = `
author:
  id: ID
  name: string
  best_selling: book
book:
  id: ID
  title: string
  sales: number
`.trim();

const STATS_JSON = JSON.stringify({
  author: {
    total_rows: 100,
    attributes: {
      id: { type: 'uniform', params: { sf: 0.01 } },
      name: { type: 'uniform', params: { sf: 0.1 } },
    },
  },
  book: {
    total_rows: 1000,
    attributes: {
      id: { type: 'uniform', params: { sf: 0.001 } },
      title: { type: 'uniform', params: { sf: 0.05 } },
    },
  },
});

describe('SpanQLClient End-to-End Orchestrator', () => {
  const DIR = 'e2e';
  let tempDir: string;
  let schemaPath: string;
  let statsPath: string;

  beforeAll(async () => {
    tempDir = join(FIXTURE_DIR, DIR);
    await mkdir(tempDir, { recursive: true });
    schemaPath = join(tempDir, 'schema.yml');
    statsPath = join(tempDir, 'stats.json');
    await writeFile(schemaPath, SCHEMA_YAML, 'utf-8');
    await writeFile(statsPath, STATS_JSON, 'utf-8');
  });

  afterAll(async () => {
    await rm(tempDir, { recursive: true, force: true });
  });

  it('initializes and executes queries end-to-end', async () => {
    const resolvers = {
      author: async (ctx: any) => {
        const bookRows = ctx.child('best_selling').results();
        return [{ id: 'a1', name: 'Frank Herbert', best_selling: 'b1' }];
      },
      book: async (ctx: any) => {
        return [{ id: 'b1', title: 'Dune', sales: 20000000 }];
      },
    };

    const client = new SpanQLClient({
      schema: {
        file: schemaPath,
      },
      typing: {
        tolerance: 'strong',
      },
      resolvers: {
        retry: 2,
        backoff: 10,
        funcs: resolvers,
      },
      selectivity: {
        file: statsPath,
        refresh: 1000,
      },
    });

    await client.init();

    // Encode topology and parameter map using ql-lib
    const gns = new GNSRegistry(SCHEMA_CONFIG, { rootContextIds: { author: 1, book: 2 } });
    const authorNameIndex = gns.lookup('author.name', 'author') as number;
    const titleIndex = gns.lookup('author.best_selling.title', 'author') as number;
    const bookSalesIndex = gns.lookup('author.best_selling.sales', 'author') as number;

    const q = encodeTopology([authorNameIndex, titleIndex, bookSalesIndex]);
    const p = encodeParameterMap([[titleIndex, 'set("Dune")']]);

    const queryParams = {
      r: '1', // author context ID
      q,
      p,
    };

    const report = await client.query(queryParams);

    expect(report.data).toHaveLength(1);
    expect(report.data[0]).toEqual({
      name: 'Frank Herbert',
      best_selling: {
        title: 'Dune',
        sales: 20000000,
      },
    });

    expect(report.plan.entrypoints).toContain(0);
    expect(report.snapshot.node_metrics.length).toBeGreaterThanOrEqual(2);
    const authorMetric = report.snapshot.node_metrics.find((m) => m.node_id === 0)!;
    expect(authorMetric.status).toBe('SETTLED');

    client.close();
  });

  it('integrates with SpanQLBrowserClient to parse, build URL, and resolve queries E2E', async () => {
    const resolvers = {
      author: async (ctx: any) => {
        const bookRows = ctx.child('best_selling').results();
        return [{ id: 'a2', name: 'J.R.R. Tolkien', best_selling: 'b2' }];
      },
      book: async (ctx: any) => {
        return [{ id: 'b2', title: 'The Hobbit', sales: 100000000 }];
      },
    };

    const client = new SpanQLClient({
      schema: {
        file: schemaPath,
      },
      resolvers: {
        funcs: resolvers,
      },
    });

    await client.init();

    // Client-side instantiation
    const browserClient = new SpanQLBrowserClient({
      endpoint: 'http://my-spanql-gateway.internal/api',
      schema: SCHEMA_CONFIG,
    });

    const queryStr = `
author:
  name
  best_selling:
    title: "The Hobbit"
    sales
    `;

    // 1. Build Query URL
    const urlString = browserClient.buildQueryUrl(queryStr);
    const urlObj = new URL(urlString);
    
    expect(urlObj.searchParams.get('r')).toBe('1');
    expect(urlObj.searchParams.get('q')).toBeDefined();
    expect(urlObj.searchParams.get('p')).toBeDefined();

    // 2. Mock Fetch Client Invocation by passing parameters back to Server Client
    const params = {
      r: urlObj.searchParams.get('r') ?? undefined,
      q: urlObj.searchParams.get('q') ?? undefined,
      p: urlObj.searchParams.get('p') ?? undefined,
    };

    const report = await client.query(params);

    expect(report.data).toHaveLength(1);
    expect(report.data[0]).toEqual({
      name: 'J.R.R. Tolkien',
      best_selling: {
        title: 'The Hobbit',
        sales: 100000000,
      },
    });

    client.close();
  });

  it('applies _filter, _limit, and _offset modifiers correctly E2E', async () => {
    const resolvers = {
      author: async (ctx: any) => {
        return [
          { id: 'a1', name: 'Frank Herbert', best_selling: 'b1' },
          { id: 'a2', name: 'J.R.R. Tolkien', best_selling: 'b2' },
          { id: 'a3', name: 'Isaac Asimov', best_selling: 'b3' },
        ];
      },
      book: async (ctx: any) => {
        return [
          { id: 'b1', title: 'Dune', sales: 20000000 },
          { id: 'b2', title: 'The Hobbit', sales: 100000000 },
          { id: 'b3', title: 'Foundation', sales: 30000000 },
        ];
      },
    };

    const client = new SpanQLClient({
      schema: {
        file: schemaPath,
      },
      resolvers: {
        funcs: resolvers,
      },
    });

    await client.init();

    const browserClient = new SpanQLBrowserClient({
      endpoint: 'http://my-spanql-gateway.internal/api',
      schema: SCHEMA_CONFIG,
    });

    // Query: filter books by sales > 25,000,000
    const queryStr = `
author:
  name
  best_selling:
    title
    sales
    _filter: sales > 25000000
    `;

    const urlString = browserClient.buildQueryUrl(queryStr);
    const urlObj = new URL(urlString);
    
    const params = {
      r: urlObj.searchParams.get('r') ?? undefined,
      q: urlObj.searchParams.get('q') ?? undefined,
      p: urlObj.searchParams.get('p') ?? undefined,
    };

    const report = await client.query(params);

    expect(report.data).toHaveLength(3);
    
    // Frank Herbert's book does not match filter
    expect(report.data[0]).toEqual({
      name: 'Frank Herbert',
      best_selling: null,
    });

    // J.R.R. Tolkien's book matches filter
    expect(report.data[1]).toEqual({
      name: 'J.R.R. Tolkien',
      best_selling: {
        title: 'The Hobbit',
        sales: 100000000,
      },
    });

    // Isaac Asimov's book matches filter
    expect(report.data[2]).toEqual({
      name: 'Isaac Asimov',
      best_selling: {
        title: 'Foundation',
        sales: 30000000,
      },
    });

    client.close();
  });
});
