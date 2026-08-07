# @spanql/core

Server-side query compiler, planner, and execution engine for SpanQL.

This package coordinates gateway query decoding, static analysis, cost-based query plan compilation, concurrent resolver execution (with retry/backoff), post-order relationship stitching, and schema validation.

---

## Installation

Install via npm:

```bash
npm install @spanql/core
```

---

## Quick Start (Express Example)

```typescript
import express from 'express';
import { SpanQLClient } from '@spanql/core';

// 1. Initialize the SpanQL server client orchestrator
const server = new SpanQLClient({
  schema: {
    file: './schema.spql.yml', // path to YAML schema definition
  },
  resolvers: {
    retry: 2,        // retry failed resolver operations up to 2 times
    backoff: 100,    // wait 100ms between retries
    funcs: {
      author: async (ctx) => {
        // Access incoming parameters
        const { name } = ctx.params();
        if (name.set) {
          return await db.authors.findMany({ where: { name: name.value } });
        }
        return await db.authors.findMany();
      },
      book: async (ctx) => {
        // Fetch books based on foreign key keys, etc.
        return await db.books.findMany();
      }
    }
  }
});

await server.init();

const app = express();

// 2. Setup HTTP Gateway handler
app.get('/spanql', async (req, res) => {
  try {
    const report = await server.query(req.query as Record<string, string>);
    res.json(report.data);
  } catch (error) {
    res.status(500).json({ error: error.message });
  }
});

app.listen(3000, () => console.log('SpanQL Gateway listening on port 3000'));
```

---

## Main Orchestrator Config: `SpanQLClientConfig`

The [`SpanQLClient`](file:///c:/Users/ASUS/Desktop/prog/spanql/packages/core/src/client.ts) is configured via a structured configuration options object:

| Configuration Option | Type | Default | Description |
| :--- | :--- | :--- | :--- |
| `schema.file` | `string` | **Required** | Absolute or process-relative path to the YAML schema file. |
| `resolvers.funcs` | `Record<string, Function>` | **Required** | User-defined async resolver functions indexed by entity name. |
| `resolvers.retry` | `number` | `1` | Max execution retry attempts for failing resolvers. |
| `resolvers.backoff` | `number` | `50` | Exponential backoff delay factor in milliseconds between retry attempts. |
| `typing.tolerance` | `'strong' \| 'weak'` | `'strong'` | Runtime type validation tolerance mode. |
| `typing.customs` | `Record<string, ValidatorFn>` | `undefined` | Custom type validation function mapping (e.g., custom format regexes). |
| `selectivity.file` | `string` | `undefined` | Absolute or relative path to the selectivity map stats JSON file. |
| `selectivity.refresh` | `number` | `undefined` | Auto-refresh file reload schedule interval in milliseconds. |

---

## Writing Resolvers

Resolvers are async functions that receive a [`ResolverContext`](file:///c:/Users/ASUS/Desktop/prog/spanql/packages/core/src/resolver/resolver-context.ts) instance containing the current context node's status, path metadata, parameters, and children status.

### Example: Handling Child Fields & Filter Predicates

```typescript
const resolvers = {
  author: async (ctx) => {
    // Check if the client requested child selection path
    if (ctx.hasChild('books')) {
      const childCtx = ctx.child('books');
      // Read child parameters to adjust database query (pruning support)
      const { title } = childCtx.params();
      if (title.set) {
        return await db.authors.findWithBooksFilteredByTitle(title.value);
      }
    }
    return await db.authors.findAll();
  }
};
```

---

## Architecture and Core Pipeline Stages

The server-side gateway query execution travels through five pipeline engines:

1. **Query Decoding ([`GatewayQueryDecoder`](file:///c:/Users/ASUS/Desktop/prog/spanql/packages/core/src/gateway/query-decoder.ts))**: Inflates GNS bitmasks and parses deserialized predicate/parameter arguments back to a Query AST.
2. **Cost-Based Query Planning ([`QueryPlanner`](file:///c:/Users/ASUS/Desktop/prog/spanql/packages/core/src/planner/query-planner.ts))**: Evaluates selection pruning, estimates row cardinalities utilizing a Selectivity Factor Map, and compiles an optimal DAG execution task dependency plan.
3. **Execution Engine ([`ExecutionEngine`](file:///c:/Users/ASUS/Desktop/prog/spanql/packages/core/src/resolver/execution-engine.ts))**: Resolves task entry points concurrently and triggers dependent nodes as their prerequisites settle. Resolvers are retried according to retry policies on failures.
4. **Type Validation ([`TypeValidator`](file:///c:/Users/ASUS/Desktop/prog/spanql/packages/core/src/validator/type-validator.ts))**: Enforces schema validation rules after resolvers finish executing (in `strong` mode) to catch database anomalies before stitching.
5. **Stitching Engine ([`StitchingEngine`](file:///c:/Users/ASUS/Desktop/prog/spanql/packages/core/src/stitcher/stitching-engine.ts))**: Traverses the result tree bottom-up to stitch flat lists into nested JSON structures. Applies pagination (`_limit` and `_offset`), filters CEL expressions, and strips out unselected attributes.
