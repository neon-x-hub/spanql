# Resolvers and Context API

This guide covers how to write resolver functions, how the framework statically analyzes them to build execution graphs, and a complete reference for the `ResolverContext` API.

---

## What Is a Resolver

A resolver is an async function that fetches records for a single entity from a data source. It receives a `ResolverContext` that describes what the current query requested for this entity and returns a flat array of plain objects.

The framework maps one resolver per entity name. The map is provided under `resolvers.funcs` in `SpanQLClientConfig`.

```javascript
const resolvers = {
  author: async (ctx) => { /* ... */ },
  book:   async (ctx) => { /* ... */ },
};
```

---

## Return Shape

Resolvers must return flat records. Relational fields should contain the foreign key (the ID value of the related entity), not the nested object itself. The stitching engine performs the join after all resolvers have settled.

```javascript
// Correct: flat record with foreign key reference
{ id: 'a1', name: 'Frank Herbert', best_selling: 'b1' }

// Also correct for has-many: array of IDs
{ id: 'a1', name: 'Frank Herbert', published_books: ['b1', 'b2', 'b3'] }
```

**Exception — pruned nodes**: When the query planner determines that a child node can be short-circuited (pruned), its resolver does not run. The parent resolver is expected to return the nested child object already embedded in the parent record. The stitching engine detects this and handles the pruned data accordingly. See [Pruning Patterns](#pruning-patterns) below.

---

## Static Analysis and Edge Discovery

During `SpanQLClient.init()`, the framework calls `.toString()` on each resolver function and passes the source text to the `ResolverAnalyzer`. The analyzer uses a regex-based strategy to detect two kinds of declarations:

### Result Edges

Patterns that match `ctx.child('fieldName').results()` or `ctx.parent('entityName.fieldName').results()` declare a **result edge**: a data dependency indicating that one resolver needs the settled results of another before it can run.

```javascript
const book = async (ctx) => {
  // Declares: book depends on author results being settled first
  const authors = ctx.parent('book.author').results();
  return await db.books.whereIn('author_id', authors.map(a => a.id));
};
```

The planner reads these edges and uses them to orient the execution DAG. The node that `provides` results runs first; the node that `consumes` them runs after.

Patterns that match `const { attrA, attrB } = ctx.child('fieldName').params()` declare a **prune edge**: a short-circuit boundary. The destructured attribute names become `prune_params`. If all of those attributes are present as active filter predicates in the child's query node, the planner marks the child as `PRUNED` and the parent takes full responsibility for fetching the child's data.

> [!NOTE]
> While parent-directed pruning (where a child resolver prunes its parent resolver using `ctx.parent(...).params()`) was originally planned, it has been disabled in the query planner. Implementing bottom-up parent-directed pruning introduces execution complexity and data-structure requirements that require further research to make robustly usable without developer overhead.

```javascript
const author = async (ctx) => {
  // Declares: if 'title' is provided as a filter on best_selling,
  // the book resolver can be pruned and author fetches it inline.
  const { title } = ctx.child('best_selling').params();

  if (title.set) {
    const filtered = await db.authors
      .join('books', 'authors.best_selling = books.id')
      .where('books.title = ?', title.value)
      .selectAll('authors.*, books.*');

    // Return nested book objects directly in the parent record
    return filtered.map(row => ({
      id: row.author_id,
      name: row.author_name,
      best_selling: { id: row.book_id, title: row.title, sales: row.sales },
    }));
  }

  return db.authors.findAll();
};
```

---

## ResolverContext Reference

Every resolver receives a single `ResolverContext` argument. It wraps the node's `QueryNode` capsule and exposes the following API.

### Properties

**`ctx.type: string`**

The entity name for this context node, e.g. `"author"` or `"book"`.

**`ctx.node_id: number`**

The post-order traversal integer identifier assigned to this query task during planning. Unique within a single query execution.

**`ctx.activePath: string`**

The full dot-path from the query root to this node. For the root entity it equals the entity name (e.g. `"author"`). For nested entities it reads as a path (e.g. `"author.best_selling"`).

**`ctx.status: 'PENDING' | 'RESOLVING' | 'SETTLED' | 'PRUNED'`**

Current lifecycle status of this task. The execution engine sets this to `'RESOLVING'` before calling the resolver and to `'SETTLED'` after it returns. Pruned nodes are marked `'PRUNED'` by the planner before execution begins.

**`ctx.dependency_count: number`**

Number of upstream tasks that must settle before this task is eligible to run. The execution engine decrements this as dependencies settle.

**`ctx.pruned_by: QueryNode | null`**

The node that short-circuited this one via a prune edge, or null if the node is active.

---

### Methods

**`ctx.params(): Record<string, ASTValue>`**

Returns a dictionary of all filter predicates declared for this entity in the client query. Each key is an attribute name (not a dot-path); each value is an `ASTValue`.

```javascript
const { title, sales } = ctx.params();

if (title.set) {
  console.log(title.value);      // the filter value, e.g. "Dune"
  console.log(title.op.fn);      // the operator name, e.g. "set", "gt", "rng"
  console.log(title.op.params);  // operator parameters array
}
```

`ASTValue` structure:

```typescript
interface ASTValue {
  set: boolean;                           // true if a filter was provided
  value: string | number | boolean | null | Array<string | number | boolean | null>;
  op: {
    fn: string;        // "set" | "gt" | "lt" | "rng" | "sim" | custom
    params: (string | number)[];
  };
}
```

When a client writes `title: "Dune"` in a query, the `ASTValue` is:
```json
{ "set": true, "value": "Dune", "op": { "fn": "set", "params": ["Dune"] } }
```

When a client writes `sales` (no filter), `set` is `false` and `value` is `null`.

---

**`ctx.results(): any[]`**

Returns the current resolved records array for this node. During execution, this is the array returned by the resolver. Useful when a parent resolver needs to read settled child results (declared via `ctx.child('field').results()`).

---

**`ctx.setResults(results: any[]): void`**

Overwrites the resolved records array. Useful for advanced patterns where a resolver computes and stores results for a child node directly.

---

**`ctx.hasChild(fieldName: string): boolean`**

Returns `true` if the client query included the specified relationship field. Use this to gate database joins that are only needed when the child was requested.

```javascript
const author = async (ctx) => {
  if (ctx.hasChild('best_selling')) {
    // Only perform the join if best_selling was in the query
    return db.authors.joinBooks().findAll();
  }
  return db.authors.findAll();
};
```

---

**`ctx.child(fieldName: string): ResolverContext`**

Traverses to the `ResolverContext` of a requested child relationship node. The path used for lookup is `${ctx.type}.${fieldName}`, e.g. `"author.best_selling"`.

Throws `Error` if the relationship was not requested in the query. Always check `ctx.hasChild(fieldName)` first, or use `ctx.childOrNull(fieldName)` instead.

---

**`ctx.childOrNull(fieldName: string): ResolverContext | null`**

Safe variant of `ctx.child()`. Returns `null` if the child relationship was not requested rather than throwing. Recommended over `ctx.child()` when the resolver needs to handle both cases.

```javascript
const author = async (ctx) => {
  const bestSellingCtx = ctx.childOrNull('best_selling');
  if (bestSellingCtx) {
    const { title } = bestSellingCtx.params();
    // ...
  }
  return db.authors.findAll();
};
```

---

**`ctx.parent(expectedActivePath: string): ResolverContext`**

Traverses to the parent node's `ResolverContext`. The `expectedActivePath` argument is a safety assertion: it must match `ctx.activePath` exactly, or the call throws. This prevents accidentally calling `parent()` from the wrong resolver context.

```javascript
const book = async (ctx) => {
  // Assert we are in the 'book.author' context before reading parent
  const authorCtx = ctx.parent('book.author');
  const authors = authorCtx.results();
  return db.books.whereIn('author_id', authors.map(a => a.id));
};
```

---

## Pruning Patterns

### When Does Pruning Trigger

The planner prunes a child node when:
1. The child node's prune edge (discovered from static analysis) declares a set of `prune_params`.
2. Every attribute in that `prune_params` list is present as an active filter predicate in the child's query node (i.e., `param.value.set === true` for each one).

Pruning indicates that the parent resolver can satisfy the child's data requirements inline — it already has enough filter information to perform the join inside its own query.

### Returning Pruned Data

When a node is pruned, return the child object nested directly inside the parent record:

```javascript
const author = async (ctx) => {
  const { title } = ctx.child('best_selling').params();

  if (title.set) {
    // Return author records with best_selling nested as an object (not an ID)
    const rows = await db.query(`
      SELECT a.id, a.name, b.id as b_id, b.title, b.sales
      FROM authors a JOIN books b ON a.best_selling_id = b.id
      WHERE b.title = ?
    `, [title.value]);

    return rows.map(row => ({
      id: row.id,
      name: row.name,
      // The nested object must contain all fields the query requested from book
      best_selling: { id: row.b_id, title: row.title, sales: row.sales },
    }));
  }

  // No prune trigger: return flat records as normal
  return db.authors.findAll().map(a => ({ ...a }));
};
```

### Object Copies in Tests and Mocks

When using static in-memory arrays as mock databases, always return fresh object copies to prevent cross-query state mutation:

```javascript
// Correct: shallow copy each record
return AUTHOR_DB.map(a => ({ ...a }));

// Wrong: returns references to the same objects
return AUTHOR_DB;
```

Real database drivers (pg, mysql2, mongoose, etc.) always allocate new objects per query, so this is only a concern with in-memory mocks.

---

## Complete Resolver Example

```javascript
import { SpanQLClient } from '@spanql/core';

const resolvers = {
  author: async (ctx) => {
    const { title } = ctx.childOrNull('best_selling')?.params() ?? {};

    if (title?.set) {
      // Prune path: return nested book data directly
      const rows = await db.raw(`
        SELECT a.*, b.id as book_id, b.title as book_title, b.sales
        FROM authors a
        JOIN books b ON a.best_selling = b.id
        WHERE b.title = ?
      `, [title.value]);

      return rows.map(row => ({
        id: row.id,
        name: row.name,
        best_selling: {
          id: row.book_id,
          title: row.book_title,
          sales: row.sales,
        },
      }));
    }

    return db.authors.findAll();
  },

  book: async (ctx) => {
    // Access this node's own filters
    const { sales } = ctx.params();
    if (sales.set) {
      return db.books.where('sales > ?', sales.value);
    }
    return db.books.findAll();
  },
};

const server = new SpanQLClient({
  schema: { file: './schema.spql.yml' },
  resolvers: {
    retry: 3,
    backoff: 200,
    funcs: resolvers,
  },
});

await server.init();
```

---

## Next / Previous Pointers

- **Previous**: [Architecture and Internals](architecture.md)
- **Next**: [Modifiers, Filtering, and Pruning](modifiers-pruning.md)

---

## Documentation Index

- [1. Getting Started](getting-started.md)
- [2. Architecture and Internals](architecture.md)
- **3. Resolvers and Context API** (Current)
- [4. Modifiers, Filtering, and Pruning](modifiers-pruning.md)
- [5. Browser Client](browser-client.md)
