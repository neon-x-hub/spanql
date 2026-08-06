# Modifiers, Filtering, and Selection Pruning

This guide covers the three system modifiers (`_filter`, `_limit`, `_offset`) and the automatic selection pruning pass that strips unrequested fields from the response.

---

## System Modifiers

System modifiers are special fields recognized by the wire protocol that alter how a result set is processed rather than selecting an attribute. They can be applied to any entity or relationship block in a query. Their names are reserved and cannot be used as schema field names.

| Modifier | Value Type | Wire encoding |
| :--- | :--- | :--- |
| `_filter` | CEL expression string | Serialized as a quoted string in the `p` parameter |
| `_limit` | integer | Serialized as a number in the `p` parameter |
| `_offset` | integer | Serialized as a number in the `p` parameter |

All three modifiers are applied in order: filter first, then offset, then limit. This ensures that pagination operates on the post-filter result set.

---

## _filter: CEL Expressions

`_filter` accepts a [Common Expression Language (CEL)](https://github.com/google/cel-spec) expression. The expression is evaluated against each record in the result set, and only records for which the expression returns a truthy value are kept.

### Syntax

```
entity:
  field1
  field2
  _filter: expression
```

### Variable Binding

All fields of the record are available as top-level variables in the expression. There is no namespace prefix.

```
books:
  title
  sales
  _filter: sales > 25000000
```

```
authors:
  name
  _filter: name.startsWith("J") && name.size() > 5
```

### Operators and Functions

CEL supports the standard set of comparison operators, boolean logic, string methods, and arithmetic. Common examples:

```
# Numeric comparison
_filter: sales > 1000000

# String equality
_filter: genre == "science-fiction"

# String methods
_filter: title.contains("Dune")
_filter: author_name.startsWith("Frank")

# Boolean logic
_filter: sales > 5000000 && genre == "fantasy"
_filter: status == "active" || status == "pending"

# Arithmetic
_filter: (price * quantity) > 10000
```

### Error Handling

If CEL evaluation fails for a record (e.g., the expression references a field that is null or a type error occurs), that record is excluded from the result with a warning written to `process.stderr`. The query continues normally.

### Where Filtering Is Applied

- **Active nodes**: `_filter` is applied immediately after the resolver settles, before stitching. The `applyModifiers` function processes the raw records array.
- **Pruned nodes**: Since a pruned node's resolver does not run, `_filter` is applied during the stitching phase by `applyPrunedChildModifiers`, which traverses the nested objects already embedded inside parent records and filters them in place.

---

## _limit and _offset: Pagination

`_limit` caps the number of records returned. `_offset` skips the first N records before applying the limit.

```
authors:
  name
  _offset: 20
  _limit: 10
```

This returns authors 21 through 30 (0-indexed: skip 20, take 10).

### Rules

- Both `_limit` and `_offset` must be non-negative integers. The wire protocol decoder enforces this and throws a `TypeError` if a non-integer value is supplied.
- `_offset` with value `0` is treated as no offset (the slice is skipped).
- `_limit` with value `0` returns an empty array.
- Pagination is applied after CEL filtering, so the count is based on filtered records.
- Like `_filter`, pagination on pruned nodes is applied during stitching.

### Application Order

```
resolver output
      |
      v
  CEL filter (_filter)
      |
      v
  skip N records (_offset)
      |
      v
  take M records (_limit)
      |
      v
  final record set
```

---

## Combining Modifiers

All three modifiers can appear together on any block:

```
author:
  name
  best_selling:
    title
    sales
    _filter: sales > 10000000
    _limit: 5
    _offset: 0
```

Modifiers apply independently to each block. In this example, the filter and pagination are applied to the `best_selling` (book) result set. The `author` block has no modifiers and returns all matched authors.

---

## Selection Pruning

Selection pruning is an automatic post-processing pass performed by the stitching engine after all records have been merged. It strips any fields from the response that were not explicitly requested in the query.

### How It Works

The pruning pass is a top-down recursive traversal of the merged result tree. For each record:

1. If the corresponding query node has at least one selection (any field was explicitly named), only those selected attribute names are kept. All other fields are dropped.
2. If the query node has no selections (the entity block was written with no child fields), all scalar fields from the record are kept. This is the select-all case.
3. Relationship fields that appear in the query as child blocks are recursively pruned using the child node's own selections.
4. Relationship fields that are present in the schema but were not requested in the query are dropped entirely.
5. A relationship field whose value is `null` after stitching is preserved as `null`.

### Example

Schema:
```yaml
author:
  id: ID
  name: string
  age: number
  best_selling: book

book:
  id: ID
  title: string
  sales: number
  genre: string
```

Query:
```
author:
  name
  best_selling:
    title
    sales
```

A resolver might return:
```json
{ "id": "a1", "name": "Frank Herbert", "age": 58, "best_selling": "b1" }
```

After stitching with the book resolver's output:
```json
{ "id": "a1", "name": "Frank Herbert", "age": 58, "best_selling": { "id": "b1", "title": "Dune", "sales": 20000000, "genre": "sci-fi" } }
```

After selection pruning:
```json
{ "name": "Frank Herbert", "best_selling": { "title": "Dune", "sales": 20000000 } }
```

Fields `id` (author), `age`, `id` (book), and `genre` were not requested and are absent from the output.

### Foreign Key Handling

Internal foreign key references (e.g., `best_selling: "b1"` before stitching) are only present in the pre-stitch intermediate state. Pruning runs after stitching, so it never sees raw foreign key strings — it only sees the final nested objects or nulls. The stitching engine temporarily requires these foreign keys for its join operations, but they are naturally removed by the pruning pass if they were not selected.

### Null Relationship Fields

If a parent record holds a foreign key that has no matching record in the child resolver's output, the stitching engine sets the field to `null`. The pruning pass preserves this `null` in the output so the client knows the relationship exists but has no data.

---

## Modifier Wire Encoding

The `SpanQLBrowserClient` automatically encodes modifiers into the `p` parameter when you write them in a query string. The GNS slot indices for `_filter`, `_limit`, and `_offset` are pre-allocated in the static matrix for every entity. The client compiles them the same way as predicate values.

From the wire protocol perspective:
- `_limit` and `_offset` slots carry integer values in the `p` map.
- `_filter` slots carry a quoted string value (the CEL expression).

The server decoder checks the slot kind. When it encounters a slot of kind `system-modifier`, it reads the value into the corresponding `QueryNodeModifiers` field of the decoded `QueryTree` rather than into the selections array.

---

## Modifier Application in Code

The `applyModifiers` function in `@spanql/core` is the single implementation that handles all three modifiers:

```typescript
// packages/core/src/resolver/modifier-applier.ts

import { evaluate } from 'cel-js';

function applyModifiers(node: QueryNode, records: any[]): any[] {
  if (!node.modifiers) return records;

  let result = [...records];
  const { _filter, _offset, _limit } = node.modifiers;

  // 1. CEL filter
  if (_filter) {
    result = result.filter(rec => {
      try { return !!evaluate(_filter, rec); }
      catch { return false; }
    });
  }

  // 2. Offset
  if (_offset !== undefined && _offset > 0) {
    result = result.slice(_offset);
  }

  // 3. Limit
  if (_limit !== undefined) {
    result = result.slice(0, _limit);
  }

  return result;
}
```

This function is called in two places:
- By `ExecutionEngine` for active (non-pruned) nodes immediately after the resolver settles.
- By `StitchingEngine.applyPrunedChildModifiers` for pruned nodes, applied to nested objects inside parent records.

---

## Next / Previous Pointers

- **Previous**: [Resolvers and Context API](resolvers-context.md)
- **Next**: [Browser Client](browser-client.md)

---

## Documentation Index

- [1. Getting Started](getting-started.md)
- [2. Architecture and Internals](architecture.md)
- [3. Resolvers and Context API](resolvers-context.md)
- **4. Modifiers, Filtering, and Pruning** (Current)
- [5. Browser Client](browser-client.md)
