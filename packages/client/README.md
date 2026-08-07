# @spanql/client

Client-side query compiler and HTTP consumer client for SpanQL.

This library parses textual SpanQL DSL queries on the client side, compiles and serializes them into compressed wire parameters (`r`, `q`, `p`), and dispatches them to a SpanQL gateway server.

---

## Installation

Install via npm:

```bash
npm install @spanql/client
```

---

## Getting Started

### 1. Initialize the Client

Instantiate the [`SpanQLBrowserClient`](file:///c:/Users/ASUS/Desktop/prog/spanql/packages/client/src/index.ts) with the schema metadata and gateway endpoint. The schema matching here is used by the internal registry to deterministically map slots.

```typescript
import { SpanQLBrowserClient } from '@spanql/client';

const client = new SpanQLBrowserClient({
  endpoint: 'https://api.example.com/spanql',
  schema: {
    author: {
      id: 'ID',
      name: 'string',
      books: '[book]'
    },
    book: {
      id: 'ID',
      title: 'string',
      sales: 'number',
      author: 'author'
    }
  }
});
```

### 2. Configuration Options

| Option | Type | Required | Description |
| :--- | :--- | :--- | :--- |
| `endpoint` | `string` | **Yes** | The base URL of the SpanQL gateway endpoint (e.g. `https://api.app.com/spanql`). |
| `schema` | `SchemaConfigMap` | **Yes** | The raw JSON structure mapping representing the entities and fields. |
| `rootContextIds` | `Record<string, number>` | No | Custom GNS root context ID overrides. If omitted, assigned dynamically using alphabetical sorting (1-based index). |
| `fetch` | `typeof fetch` | No | Custom `fetch` function injection (ideal for testing, custom interceptors, or SSR environment overrides). |

---

## API Reference

### `.query(queryStr)`

Performs an HTTP GET request, compiles/serializes the query text, fetches data from the gateway endpoint, and returns the deserialized JSON payload.

```typescript
const result = await client.query(`
author:
  name
  books:
    title
    sales
    _filter: sales > 10000
    _limit: 10
`);

console.log(result);
// Output will be the fully-stitched nested query response data structure.
```

### `.encodeQueryParams(queryStr)`

Compiles the textual SpanQL DSL query string and returns the raw URL parameters representation (`r`, `q`, and `p`).

```typescript
const params = client.encodeQueryParams(`
author:
  name
`);

console.log(params);
// Output: { r: "1", q: "FGi", p: "[]" }
```

### `.buildQueryUrl(queryStr)`

Compiles the query and builds a complete URL including query string parameters.

```typescript
const url = client.buildQueryUrl(`
author:
  name
`);

console.log(url);
// Output: "https://api.example.com/spanql?r=1&q=FGi&p=%5B%5D"
```
