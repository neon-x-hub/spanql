import { ResolverContext, SpanQLClient } from '../core/dist/src/index.js';
import { SpanQLBrowserClient } from '../client/dist/index.js';

const schemaConfig = {
    author: {
        id: 'ID',
        name: 'string',
        best_selling: 'book',
    },
    book: {
        id: 'ID',
        title: 'string',
        sales: 'number',
        author: 'author'
    },
};

// 1. Mock Database Tables
const AUTHOR_DB = [
    { id: '1', name: 'Frank Herbert', best_selling: '101' },
    { id: '2', name: 'J.R.R. Tolkien', best_selling: '102' },
];

const BOOK_DB = [
    { id: '101', title: 'Dune', sales: 20000000, author: '1' },
    { id: '102', title: 'The Hobbit', sales: 100000000, author: '2' },
    { id: '103', title: 'The Lord of the Rings', sales: 150000000, author: '2' },
];

// 2. Resolver Functions simulating DB call delay latency
const resolvers = {
    author: async (ctx) => {
        console.log(' -> [Author Resolver] querying authors table...');
        // simulate overhead
        await new Promise((r) => setTimeout(r, 50)); // 50ms simulation delay
        if (ctx.hasChild("best_selling")) {
            console.log('    -> Child "best_selling" requested, checking for filters...');
            const { title } = ctx.child("best_selling").params();
            if (title.set) {
                console.log(`    -> Filtering authors by best_selling.title = "${title.value}"...`);
                const filteredAuthors = AUTHOR_DB.filter((author) => {
                    const book = BOOK_DB.find((b) => b.id === author.best_selling);
                    return book?.title === title.value;
                }).map((a) => ({ ...a }));
                // resolve also the best_selling child for each filtered author
                // usually all this hassle is handled by the db engine, but here we simulate it manually for the sake of staying sane.
                for (const author of filteredAuthors) {
                    const book = BOOK_DB.find((b) => b.id === author.best_selling);
                    if (book) {
                        // use shallow copes to avoid mutating the original mock db objects
                        author.best_selling = { ...book };
                    }
                }
                return filteredAuthors;
            }
        }
        await new Promise((r) => setTimeout(r, 80)); // 80ms simulation delay
        return AUTHOR_DB.map((a) => ({ ...a }));
    },
    book: async (ctx) => {
        console.log(' -> [Book Resolver] querying books table...');
        await new Promise((r) => setTimeout(r, 50)); // 50ms simulation delay
        return BOOK_DB.map((b) => ({ ...b }));
    },
};

async function run() {
    console.log('==================================================');
    console.log('            SpanQL Client-Server Demo             ');
    console.log('==================================================\n');

    // 3. Initialize Server-Side SpanQL Gateway Client
    const serverClient = new SpanQLClient({
        schema: {
            file: './schema.spql.yml',
        },
        resolvers: {
            retry: 2,
            backoff: 100,
            funcs: resolvers,
        },
        selectivity: {
            file: './stats.json',
        },
    });

    console.log('Initializing Server Gateway Client...');
    await serverClient.init();
    console.log('Initialization complete!\n');

    // 4. Client-Side: Instantiate SpanQLBrowserClient
    const browserClient = new SpanQLBrowserClient({
        endpoint: 'https://api.my-app.com/spanql',
        schema: schemaConfig,
    });

    // Write a real textual SpanQL Query String
    const queryStr = `
author:
  id
  name
  best_selling:
    title: "Dune"
    sales
    author:
      name
`.trim();

    console.log('--- Client-Side SpanQL Query ---');
    console.log(queryStr);
    console.log('--------------------------------\n');

    console.log('Client compiling and building query URL...');
    const queryUrl = browserClient.buildQueryUrl(queryStr);
    console.log(`Generated Gateway URL:\n${queryUrl}\n`);

    // Extract query parameters from URL to simulate HTTP transfer to gateway
    const urlObj = new URL(queryUrl);
    const queryParams = {
        r: urlObj.searchParams.get('r') ?? undefined,
        q: urlObj.searchParams.get('q') ?? undefined,
        p: urlObj.searchParams.get('p') ?? undefined,
    };

    // 5. Server-Side: Process incoming GNS HTTP parameters on Gateway
    console.log('Server Gateway processing request...');
    const report = await serverClient.query(queryParams);

    console.log('\n==================================================');
    console.log('                 Execution Report                 ');
    console.log('==================================================');

    console.log('\n[1] Nested stitched output data:');
    console.log(JSON.stringify(report.data, null, 2));

    console.log('\n[2] Execution Plan:');
    console.log(JSON.stringify(report.plan, null, 2));

    console.log('\n[3] Telemetry Statistics:');
    console.log(`- Total Engine Execution time: ${report.snapshot.total_execution_time_ms}ms`);
    console.log('- Node Metrics:');
    for (const metric of report.snapshot.node_metrics) {
        console.log(
            `  * Node ID: ${metric.node_id} (${metric.status})` +
            ` | Queued: ${metric.queued_at_ms}ms` +
            ` | Executed: ${metric.executed_at_ms}ms` +
            ` | Settled: ${metric.settled_at_ms}ms` +
            ` | Records count: ${metric.records_count}`
        );
    }

    serverClient.close();
}

run().catch(console.error);
