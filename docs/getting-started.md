# Getting Started

This guide walks you through installing SpanQL, designing a schema, writing your first query, and executing it end-to-end.

---

## Prerequisites

- Node.js 18 or later (ESM support required)
- npm 7 or later (workspace support)

---

## Installation

```bash
# Server-side gateway runtime
npm install @spanql/core

# Browser-side query client
npm install @spanql/client

# Wire protocol library (peer dependency; auto-installed with the above)
npm install @spanql/ql-lib
```

All packages are pure ES modules. Your `package.json` must include `"type": "module"` or you must use `.mjs` extensions.

---

## Step 1: Define a Schema

Create a YAML file describing your entities. SpanQL schemas are flat declarations — each entity is a map of field names to types. Relationships between entities are expressed by using another entity's name as a field type.

```yaml
# schema.spql.yml

author:
  id: ID
  name: string
  best_selling: book        # has-one relationship pointing to book

book:
  id: ID
  title: string
  sales: number
  author: author            # back-reference (bidirectional)
```

### Field Types

| Type syntax | Meaning |
| :--- | :--- |
| `string` | UTF-8 string value |
| `number` | Floating-point or integer number |
| `boolean` | `true` or `false` |
| `ID` | Primary/foreign key; accepts string or number |
| `EntityName` | Has-one relationship to another entity |
| `[EntityName]` | Has-many relationship: the field holds an array of IDs |
| `type?` | Nullable; field may be null or undefined |

### Rules and Constraints

- Each entity must have exactly one field typed `ID`. This field becomes the entity's private key for stitching joins. The schema compiler will throw if no `ID` field or multiple `ID` fields are found.
- Field names must match the pattern `[A-Za-z_][A-Za-z0-9_]*`.
- The following field names are reserved and cannot be used: `_limit`, `_offset`, `_filter`.
- Field names must not contain dots.
- Relationships can be circular (e.g., `author -> book -> author`). The framework handles circular schemas by limiting GNS precompilation to a configurable traversal depth (default 4 hops).

---

## Step 2: Write Resolver Functions

A resolver is an async function for each entity that fetches records from your database. It receives a `ResolverContext` describing what the current query requested.

```javascript
const resolvers = {
  author: async (ctx) => {
    // Check what the query requested before hitting the database
    if (ctx.hasChild('best_selling')) {
      const { title } = ctx.child('best_selling').params();
      if (title.set) {
        // title.set is true when the client provided a filter value
        // title.value holds the filter value ("Dune")
        // title.op.fn holds the operator name ("set")
        return await db.authors
          .join('books', 'authors.best_selling = books.id')
          .where('books.title = ?', title.value)
          .selectAll('authors.*');
      }
    }
    return await db.authors.findAll();
  },

  book: async (ctx) => {
    return await db.books.findAll();
  },
};
```

Return flat records where relational fields hold the foreign key ID, not the nested object. The stitching engine does the join.

```javascript
// Correct flat record
{ id: 'a1', name: 'Frank Herbert', best_selling: 'b1' }

// Incorrect: do not nest objects manually in resolvers
{ id: 'a1', name: 'Frank Herbert', best_selling: { id: 'b1', title: 'Dune' } }
```

---

## Step 3: Initialize the Server Gateway

```javascript
import { SpanQLClient } from '@spanql/core';

const server = new SpanQLClient({
  schema: {
    file: './schema.spql.yml',
  },
  resolvers: {
    funcs: resolvers,
  },
});

await server.init();
```

`init()` is asynchronous. It reads and compiles the YAML schema, inspects your resolver functions through static analysis to discover data dependency edges, and initializes the internal engine modules. It must complete before calling `query()`.

---

## Step 4: Write and Compile a Query on the Client

```javascript
import { SpanQLBrowserClient } from '@spanql/client';

const client = new SpanQLBrowserClient({
  endpoint: 'https://api.my-app.com/spanql',
  schema: {
    author: { id: 'ID', name: 'string', best_selling: 'book' },
    book: { id: 'ID', title: 'string', sales: 'number', author: 'author' },
  },
});

const queryStr = `
author:
  name
  best_selling:
    title: "Dune"
    sales
`;

const url = client.buildQueryUrl(queryStr);
// https://api.my-app.com/spanql?r=1&q=FGi&p=[7:"Dune"]
```

The `schema` passed to `SpanQLBrowserClient` must match the schema on the server exactly. Both sides independently compile the same GNS registry, so root context IDs and slot indices must be consistent.

---

## Step 5: Execute the Query on the Server

In your HTTP handler, pass the incoming query string parameters directly to `server.query()`:

```javascript
// Express example
app.get('/spanql', async (req, res) => {
  try {
    const report = await server.query(req.query);
    res.json(report.data);
  } catch (err) {
    res.status(500).json({ error: err.message });
  }
});
```

`server.query()` accepts `Record<string, string | string[] | undefined>`, which matches the shape of Express's `req.query` and the native URL's `searchParams` object directly.

---

## Step 6: Read the Response

The server returns an `ExecutionReport` with three fields:

```javascript
const report = await server.query(queryParams);

console.log(report.data);
// [
//   {
//     "name": "Frank Herbert",
//     "best_selling": { "title": "Dune", "sales": 20000000 }
//   }
// ]

console.log(report.plan);
// { entrypoints: [0, 2], tasks: [...] }

console.log(report.snapshot);
// { total_execution_time_ms: 142, node_metrics: [...] }
```

`report.data` contains the final nested JSON result. Only the fields explicitly requested in the query are included. Unrequested attributes are stripped by the selection pruning pass.

---

## Full End-to-End Example

```javascript
import { SpanQLClient } from '@spanql/core';
import { SpanQLBrowserClient } from '@spanql/client';

// === Server side ===

const resolvers = {
  author: async (ctx) => {
    return [{ id: 'a1', name: 'Frank Herbert', best_selling: 'b1' }];
  },
  book: async (ctx) => {
    return [{ id: 'b1', title: 'Dune', sales: 20000000 }];
  },
};

const server = new SpanQLClient({
  schema: { file: './schema.spql.yml' },
  resolvers: { funcs: resolvers },
});
await server.init();

// === Client side ===

const client = new SpanQLBrowserClient({
  endpoint: 'https://my-gateway/spanql',
  schema: {
    author: { id: 'ID', name: 'string', best_selling: 'book' },
    book: { id: 'ID', title: 'string', sales: 'number' },
  },
});

const queryStr = `
author:
  name
  best_selling:
    title: "Dune"
    sales
`;

// Simulate what a browser would do: compile query to URL params
const url = new URL(client.buildQueryUrl(queryStr));
const params = Object.fromEntries(url.searchParams.entries());

// Simulate what the gateway would do: execute the query
const report = await server.query(params);
console.log(report.data);
// [{ name: "Frank Herbert", best_selling: { title: "Dune", sales: 20000000 } }]

server.close();
```

---

## Next / Previous Pointers

- **Next**: [Architecture and Internals](architecture.md)

---

## Documentation Index

- **1. Getting Started** (Current)
- [2. Architecture and Internals](architecture.md)
- [3. Resolvers and Context API](resolvers-context.md)
- [4. Modifiers, Filtering, and Pruning](modifiers-pruning.md)
- [5. Browser Client](browser-client.md)
