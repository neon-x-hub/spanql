# Browser Client

This guide documents the `@spanql/client` package: query compilation, GNS parameter encoding, URL construction, and HTTP request execution.

---

## Overview

`SpanQLBrowserClient` is a lightweight, isomorphic client that runs in any environment with a global `fetch` (browsers, Deno, Node.js 18+). It accepts a textual SpanQL query, compiles it into compact URL parameters using the GNS wire protocol, and dispatches an HTTP GET request to a gateway endpoint.

---

## Installation

```bash
npm install @spanql/client
```

The package depends on `@spanql/ql-lib` (declared as a peer dependency). Install it alongside if it is not already present.

---

## Initialization

```javascript
import { SpanQLBrowserClient } from '@spanql/client';

const client = new SpanQLBrowserClient({
  endpoint: 'https://api.my-app.com/spanql',
  schema: {
    author: { id: 'ID', name: 'string', best_selling: 'book' },
    book:   { id: 'ID', title: 'string', sales: 'number', author: 'author' },
  },
});
```

### SpanQLBrowserClientOptions

| Option | Type | Required | Description |
| :--- | :--- | :--- | :--- |
| `endpoint` | `string` | yes | Full URL of the SpanQL gateway server |
| `schema` | `SchemaConfigMap` | yes | Schema config map identical to the server's YAML |
| `rootContextIds` | `Record<string, number>` | no | Override the GNS root context ID mapping. By default, entity names are sorted alphabetically and assigned IDs starting at 1. |
| `fetch` | `typeof fetch` | no | Custom fetch implementation. Defaults to `globalThis.fetch`. Inject a custom implementation for testing or environments without a global fetch. |

### Root Context ID Consistency

The `rootContextIds` mapping on the client **must match the server exactly**. If the server assigns entity IDs alphabetically (the default), the client will produce the same assignments automatically since it uses the same algorithm. Only override this if your server uses a custom ID mapping via `GNSRegistry`'s `rootContextIds` option.

---

## Query Syntax

SpanQL queries use an indentation-based syntax similar to YAML. The first line names the root entity followed by a colon. Subsequent lines, indented under it, name the fields being requested.

```
author:
  name
  best_selling:
    title: "Dune"
    sales
    _filter: sales > 10000000
    _limit: 5
```

### Line Classifications

| Pattern | Kind | Effect |
| :--- | :--- | :--- |
| `fieldName` | selection | Select this attribute; no filter |
| `fieldName: value` | predicate | Select and filter this attribute |
| `entityField:` (no value) | branch | Enter this relationship block |
| `_modifierName: value` | modifier | Apply this system modifier to the current block |

### Supported Predicate Value Formats

```
title: "some string"         # quoted string
sales: 20000000              # number
is_active: true              # boolean
```

### Indentation

Two spaces per indentation level is recommended. Tabs are also accepted and normalized to two spaces.

---

## API Reference

### `client.encodeQueryParams(queryStr: string): { r: string; q: string; p: string }`

Parses the query string, resolves every path to a GNS slot index, and returns the three wire format parameters:

- `r` — root context ID as a string (e.g., `"1"`)
- `q` — base64 topology bitmask (e.g., `"FGi"`)
- `p` — indexed parameter map (e.g., `"[7:\"Dune\"]"`)

```javascript
const params = client.encodeQueryParams(`
author:
  name
  best_selling:
    title: "Dune"
    sales
`);

console.log(params);
// { r: "1", q: "FGi", p: '[7:"Dune"]' }
```

Only slots that carry an explicit filter value appear in `p`. Selection-only slots (requested but not filtered) only appear as set bits in `q`.

---

### `client.buildQueryUrl(queryStr: string): string`

Compiles the query to parameters and appends them to the configured endpoint as URL search parameters.

```javascript
const url = client.buildQueryUrl(`
author:
  name
  best_selling:
    title: "Dune"
    sales
`);

console.log(url);
// https://api.my-app.com/spanql?r=1&q=FGi&p=%5B7%3A%22Dune%22%5D
```

The `p` parameter is URL-encoded automatically by the `URL` API.

---

### `client.query(queryStr: string): Promise<any>`

Compiles the query, dispatches an HTTP GET request to the endpoint, and returns the parsed JSON response body.

```javascript
const data = await client.query(`
author:
  name
  best_selling:
    title: "Dune"
    sales
`);

console.log(data);
// [{ name: "Frank Herbert", best_selling: { title: "Dune", sales: 20000000 } }]
```

Throws an `Error` if the server responds with a non-2xx status:

```
SpanQL query failed: Gateway returned status 500 (Internal Server Error)
```

---

## GNS Slot Resolution

When you write a query like:

```
author:
  name
  best_selling:
    title: "Dune"
```

The client performs the following steps internally:

1. `parseSpanQL` converts the text into a `DSLDocument` with a tree of `DSLNode` objects.
2. The tree is flattened into a list of `{ path, value? }` items. Each `path` is the dot-path from root:
   - `{ path: "author.name" }`
   - `{ path: "author.best_selling" }` (branch: no value)
   - `{ path: "author.best_selling.title", value: "Dune" }`
3. `encodeQuery` is called with these items and the `GNSRegistry`. It calls `gns.lookup(path, root)` for each item to obtain its slot index.
4. All slot indices are ORed into a BigInt bitmask: `bitmask |= 1n << BigInt(index)`.
5. The bitmask is base64-encoded into the `q` string using the custom SpanQL alphabet.
6. Items with explicit values are serialized into the `p` map: `[index:encodedValue, ...]`.

The GNS registry on the client and the server both derive their slot indices from the same schema and the same deterministic algorithm. No coordination is required at runtime.

---

## Custom Fetch Injection

Inject a custom fetch for environments that lack a global `fetch`, or for testing:

```javascript
import nodeFetch from 'node-fetch';

const client = new SpanQLBrowserClient({
  endpoint: 'https://api.my-app.com/spanql',
  schema: { /* ... */ },
  fetch: nodeFetch,
});
```

For tests, inject a mock:

```javascript
const mockFetch = async (url) => ({
  ok: true,
  json: async () => [{ name: 'Frank Herbert', best_selling: { title: 'Dune', sales: 20000000 } }],
});

const client = new SpanQLBrowserClient({
  endpoint: 'https://test.endpoint/spanql',
  schema: { /* ... */ },
  fetch: mockFetch,
});

const data = await client.query('author:\n  name\n  best_selling:\n    title\n    sales');
```

---

## Integration with Server-Side Parameters

When your gateway receives a request, the raw URL search parameters can be passed directly to `SpanQLClient.query()`:

```javascript
// Node.js / Express
app.get('/spanql', async (req, res) => {
  // req.query is already a Record<string, string | string[] | undefined>
  const report = await server.query(req.query);
  res.json(report.data);
});
```

```javascript
// Native fetch handler (e.g. Cloudflare Workers)
export default {
  async fetch(request) {
    const url = new URL(request.url);
    const params = Object.fromEntries(url.searchParams.entries());
    const report = await server.query(params);
    return Response.json(report.data);
  }
};
```

`SpanQLClient.query()` accepts `Record<string, string | string[] | undefined>`. If any value is a `string[]` (multi-value parameter), it uses the first element.

---

## Low-Level Query Encoding without the Client Class

The entire encoding pipeline is available as standalone functions in `@spanql/ql-lib` for cases where you need direct control:

```javascript
import {
  GNSRegistry,
  encodeQuery,
  parseSpanQL,
} from '@spanql/ql-lib';

const schema = {
  author: { id: 'ID', name: 'string', best_selling: 'book' },
  book:   { id: 'ID', title: 'string', sales: 'number' },
};

const gns = new GNSRegistry(schema, { rootContextIds: { author: 1, book: 2 } });

// Parse the DSL text into an AST
const dsl = parseSpanQL(`
author:
  name
  best_selling:
    title: "Dune"
    sales
`);

// Flatten the DSL tree into node descriptors
const nodes = [];
function flatten(node) {
  if (['branch', 'selection', 'predicate', 'modifier'].includes(node.kind)) {
    const item = { path: node.path };
    if (node.value !== null && node.value !== undefined) item.value = node.value;
    nodes.push(item);
  }
  for (const child of node.children) flatten(child);
}
for (const entry of dsl.entries) flatten(entry);

// Encode to wire format
const encoded = encodeQuery({ root: dsl.root, nodes }, gns);
console.log(encoded); // { r: 1, q: 'FGi', p: '[7:"Dune"]' }

// Build URL manually
const url = new URL('https://api.my-app.com/spanql');
url.searchParams.set('r', String(encoded.r));
url.searchParams.set('q', encoded.q);
url.searchParams.set('p', encoded.p);
console.log(url.toString());
```

---

## Next / Previous Pointers

- **Previous**: [Modifiers, Filtering, and Pruning](modifiers-pruning.md)
- **Next**: [Root README](../README.md)

---

## Documentation Index

- [1. Getting Started](getting-started.md)
- [2. Architecture and Internals](architecture.md)
- [3. Resolvers and Context API](resolvers-context.md)
- [4. Modifiers, Filtering, and Pruning](modifiers-pruning.md)
- **5. Browser Client** (Current)
