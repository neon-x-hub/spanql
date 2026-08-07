# Architecture and Internals

This document explains every internal component of the SpanQL server-side processing pipeline in depth.

---

## System Architecture

A SpanQL request passes through four sequential stages on the server:

```
HTTP GET ?r=1&q=FGi&p=[7:"Dune"]
                |
                v
    [GatewayQueryDecoder]
     Wire parameter decoding
     QueryNode AST construction
                |
                v
      [QueryPlanner / CBO]
     Prune edge evaluation
     Cardinality estimation
     DAG edge orientation
                |
                v
     [ExecutionEngine]
     Concurrent DAG scheduler
     Resolver invocations
     Type validation
     Telemetry capture
                |
                v
    [StitchingEngine]
     Bottom-up record merging
     Pruned node modifier evaluation
     Selection attribute pruning
                |
                v
         ExecutionReport
          { data, plan, snapshot }
```

---

## 1. Wire Protocol and GNS Registry

### Global Namespace (GNS)

The GNS Registry is the core of the wire protocol. Given a schema config map, the registry performs a depth-first traversal of all entities and relationships up to a configurable depth (default 4 hops) and assigns each discovered attribute, relationship field, and system modifier (`_limit`, `_offset`, `_filter`) a sequential integer slot index.

The traversal visits entity fields in alphabetical order, which makes the index assignment deterministic and schema-version-stable. Both the client and server construct independent GNS registries from the same schema input. Because the assignment algorithm is deterministic, the indices produced on both sides will always match without any synchronization.

Three parameters are transmitted per request:

- `r` — an integer identifying the root entity context. The server maps this integer back to an entity name using `GNSRegistry.getRootName(r)`.
- `q` — a custom base64-encoded BigInt bitmask. Each set bit at position `i` means slot index `i` is active in this query (was requested or filtered).
- `p` — an indexed parameter map of the form `[index:value, index:value, ...]`. Only slots that carry an explicit filter value appear in `p`. Slots selected without a filter value are only present in `q`.

```
Slot allocation example for the author entity (abbreviated):

Index 0  author.id
Index 1  author.name
Index 2  author._filter
Index 3  author._limit
Index 4  author._offset
Index 5  author.best_selling          (relationship)
Index 6  author.best_selling.id
Index 7  author.best_selling.title
Index 8  author.best_selling.sales
Index 9  author.best_selling._filter
...
```

### GNSRegistry Public API

```typescript
class GNSRegistry {
  constructor(schema: SchemaConfigMap, options?: GNSRegistryOptions)

  // Maps entity name to its context ID (r parameter value)
  getRootContextId(root: string): number

  // Maps context ID back to entity name
  getRootName(contextId: number): string

  // Resolves a dot-path like "author.best_selling.title" to a slot index
  lookup(path: string, root?: string): number | null

  // Reverse: resolves a slot index back to its dot-path
  revLookup(index: number, root: string): string | null

  // Returns the full slot descriptor for a given path or index
  getSlot(pathOrIndex: string | number, root: string): GNSSlot | null

  // Batch path resolution
  batchLookup(paths: readonly string[], root?: string): Array<number | null>

  // Returns the exclusive upper bound of slot indices for a root
  getMaxIndexForRoot(root: string): number
}
```

`GNSRegistryOptions`:
- `rootContextIds?: Record<string, number>` — explicit context ID mapping per entity. Defaults to alphabetical 1-based assignment.
- `maxInitialDepth?: number` — maximum traversal depth for static matrix pre-building (default 4). Paths beyond this depth use a deterministic hash formula.

---

## 2. DSL Parser

The `@spanql/ql-lib` package includes a full lexer and parser for the SpanQL textual query syntax.

### Lexer (`dsl/lexer.ts`)

`lexSpanQL(input: string): DSLToken[]`

Converts raw query text into a flat token stream. It handles:
- Indentation measurement (each 2-space level is one indent unit; tab characters are also accepted)
- Comment stripping (`#` to end of line)
- Name, colon, and value token classification

### Parser (`dsl/parser.ts`)

`parseSpanQL(input: string): DSLDocument`

Builds a tree of `DSLNode` objects using an indentation stack. Classifies each node based on its content:

| Node kind | Classification rule |
| :--- | :--- |
| `branch` | Line ends with `:` and has no value; opens a relationship block |
| `predicate` | Line has both a name and an inline value after `:` |
| `selection` | Line has only a name; no colon, no value |
| `modifier` | Line whose name starts with `_` (e.g. `_filter`, `_limit`) |

```typescript
interface DSLDocument {
  root: string;         // root entity name (first top-level key)
  entries: DSLNode[];
}

interface DSLNode {
  name: string;
  path: string;         // full dot-path from root
  kind: 'selection' | 'predicate' | 'branch' | 'modifier';
  value: string | number | boolean | null;
  children: DSLNode[];
}
```

---

## 3. Schema Compiler and Graph Hydration

### Two-Phase Graph Construction

Schema compilation proceeds in two phases managed by `hydrateSchemaGraph`:

**Phase 1 — Skeleton Graph (`io/schema-loader.ts`)**

`loadSchemaGraph` reads the YAML file, parses it with `js-yaml`, validates it with `validateSchemaConfig`, then passes it through `parseSchemaConfig` from `@spanql/ql-lib`. The result is a `SchemaGraph` where every entity node has its `data` edges populated but `result` and `prune` edge arrays are empty.

`SchemaGraph = Map<string, SchemaNode>`

```typescript
interface SchemaNode {
  name: string;
  attributes: SchemaAttribute[];   // non-relational fields
  private_key: string;              // the ID-typed field name
  edges: {
    data: DataEdge[];    // structural topology (from YAML declaration)
    result: ResultEdge[];// data dependency vectors (from static analysis)
    prune: PruneEdge[];  // short-circuit boundaries (from static analysis)
  };
}
```

**Phase 2 — Static Analysis Hydration (`analyzer/`)**

For each entity that has a registered resolver function (or source file), the hydrator calls `resolver.toString()` to obtain the source text and passes it to `ResolverAnalyzer`.

The `RegexAnalysisStrategy` inspects the source text for:

- **Result edges**: Patterns matching `ctx.child('fieldName').results()` or `ctx.parent('path').results()`. These declare data flow dependencies between resolvers.
- **Prune edges**: Patterns matching `const { attrA, attrB } = ctx.child('fieldName').params()`. The destructured attribute names become the `prune_params` that must all be present in the query for the adjacent node to be pruned. (Note: Parent-directed pruning using `ctx.parent(...).params()` was originally planned, but has been omitted in this version. Implementing parent-directed pruning requires further research to ensure robust data stitching and avoid developer-side overhead).

The discovered edges are pushed into the schema node's `result` and `prune` edge arrays. The planner consumes these arrays at query time.

---

## 4. Query Planner and Cost-Based Optimizer

### Execution Plan

`QueryPlanner.generatePlan(root: QueryNode): ExecutionPlan`

The planner operates on the `QueryNode` tree produced by the gateway decoder. It modifies node properties in place and returns a flat `ExecutionPlan`.

```typescript
interface ExecutionPlan {
  entrypoints: number[];     // node IDs that start immediately (no deps)
  tasks: ExecutionNode[];
}

interface ExecutionNode {
  node_id: number;
  type: string;              // entity name
  dependencies: number[];    // must settle before this task runs
  dependents: number[];      // triggered when this task settles
}
```

### Planning Phases

**Phase 1 — Prune Edge Evaluation**

For each parent-child edge in the query tree, the planner checks whether the child entity's `prune` edges declare a boundary with the parent. If all `prune_params` fields are present as active (i.e., `param.value.set === true`) filter parameters in the child query node, the child is marked `status: 'PRUNED'` and assigned `pruned_by` pointing to the parent node.

Pruned nodes do not execute. Their data is expected to be returned pre-nested inside the pruning node's resolver output. The stitching engine handles them separately.

**Phase 2 — Cardinality Estimation and DAG Orientation**

For each remaining active node pair, the planner consults the schema graph's `result` edges to determine the dependency direction:

- If only a `Parent → Child` result edge exists: the parent executes first.
- If only a `Child → Parent` result edge exists: the child executes first.
- If both directions exist (bidirectional): the lower-cardinality node executes first.
- If no result edges exist between the pair: both nodes are independent entrypoints.

Cardinalities are estimated by `calculatePathCardinalities`, which traverses the query tree applying per-node selectivity factors and branching factors from the Selectivity Factor Map.

**Phase 3 — Entrypoints and Dependency Counts**

Active nodes with no dependencies become entrypoints. The `dependency_count` field on each `QueryNode` is updated to reflect how many dependencies must settle before the node becomes eligible.

---

## 5. Selectivity Factor Map (SFMP)

### Statistical Models

Five built-in statistical models estimate the fraction of rows that pass a filter predicate:

**Uniform (`"uniform"`)**: Returns a constant selectivity factor `sf` regardless of filter value. Suitable for evenly distributed columns.

```json
{ "type": "uniform", "params": { "sf": 0.01 } }
```

**Discrete (`"discrete"`)**: Uses a per-value lookup table. Suitable for low-cardinality enum columns.

```json
{ "type": "discrete", "params": { "values": { "active": 0.7, "inactive": 0.3 } } }
```

**Equi-depth histogram (`"equi-depth-histogram"`)**: Bins with `{ min, max, count }`. For range predicates, estimates proportional overlap across bins. For point predicates, uses a discretization delta of `0.001 / (bin.max - bin.min)`.

```json
{
  "type": "equi-depth-histogram",
  "params": {
    "bins": [
      { "min": 0, "max": 100, "count": 500 },
      { "min": 100, "max": 500, "count": 8000 }
    ]
  }
}
```

**Parametric normal (`"parametric-normal"`)**: Normal distribution defined by `mean` and `variance`. Uses a high-precision error function approximation to compute CDF values. Supports point queries, `<`/`<=`, `>`/`>=`, and `rng(min, max)` range filters.

```json
{ "type": "parametric-normal", "params": { "mean": 250.0, "variance": 45.5 } }
```

**Uniform branching factor (`"uniform-branching-factor"`)**: Used for relational fields to express average fan-out. The planner applies the formula `reverse_bf = (childTotal * forwardBf) / parentTotal` when estimating cardinality in the reverse direction.

```json
{ "type": "uniform-branching-factor", "params": { "avg_list_size": 3.5 } }
```

### Cardinality Formula

For each node in the query tree:

```
estimatedRows(node) = total_rows(node.type) * selectivity(node)
estimatedRows(child) = estimatedRows(parent) * branchingFactor * selectivity(child)
```

The planner uses these estimates to orient bidirectional edges: the node with fewer expected rows is scheduled to execute first (it has more selective filter conditions and produces a smaller result set for downstream joins).

### SelectivityMapProvider

The `SelectivityMapProvider` manages the lifecycle of the stats file: loading it from disk on `initialize()`, validating it, and scheduling background reloads via a recurring timer. On reload failure it retains the last valid map and backs off to a 200ms retry.

```typescript
const provider = new SelectivityMapProvider({
  mapPath: './stats.json',
  refreshIntervalMs: 60000,   // reload every 60 seconds
  refreshStrategy: new ScriptRefreshStrategy('./generate-stats.ts'), // optional
});
await provider.initialize(schemaGraph);
const map = provider.getMap();
provider.close(); // stop background timer
```

`ScriptRefreshStrategy` executes an external script (via `npx tsx` or `node`) to regenerate the stats file from the live database before the in-memory map is refreshed.

---

## 6. Execution Engine

`ExecutionEngine.execute()` is a promise-based concurrent task scheduler.

### Concurrency Model

The engine maintains an `activeTasksCount` counter and a `dependencyCountMap` initialized from the execution plan. It fires all entrypoints immediately via `triggerTask(nodeId)`. Each task:

1. Reads the resolver function from the supplied map.
2. Wraps the node in a `ResolverContext`.
3. Calls the resolver in a retry loop (`while (attempt < retry)`), sleeping `backoff` ms between attempts on failure.
4. Calls `applyModifiers(node, results)` on the resolved array.
5. Sets `node.status = 'SETTLED'` and records telemetry.
6. If `typeTolerance === 'strong'`, validates the records via `TypeValidator`.
7. Decrements `dependencyCountMap` for each dependent task. Triggers any that reach zero.
8. Decrements `activeTasksCount`. Resolves the overall promise when it reaches zero.

### Telemetry

Per-node telemetry is recorded in `NodeRuntimeTelemetry`:

```typescript
interface NodeRuntimeTelemetry {
  node_id: number;
  status: 'SETTLED' | 'PRUNED';
  pruned_by_node_id: number | null;
  queued_at_ms: number;          // when triggerTask() was called
  executed_at_ms: number;        // when resolver() was called
  settled_at_ms: number;         // when resolver() returned
  records_count: number;         // length of node.results after resolution
  inbound_filter_keys_count: number; // parent result count at settle time
}
```

---

## 7. Stitching Engine

`StitchingEngine.stitch(rootNode)` performs three operations in sequence:

### 7.1 Bottom-Up Post-Order Traversal

The engine recursively visits children before parents. For each non-pruned child, it calls `stitchChildIntoParent(parent, child)`.

`stitchChildIntoParent` builds a `Map<privateKey, childRecord>` from the child's resolved records (O(n) once), then iterates parent records replacing each foreign key reference with the matching child object. Has-many fields (declared as `[entity]` in the schema) are resolved as arrays; has-one fields are resolved as a single object or null.

### 7.2 Pruned Node Modifier Application

For pruned child nodes (status `'PRUNED'`), `applyPrunedChildModifiers` is called instead of the standard stitching pass. This applies the child node's modifiers (`_filter`, `_offset`, `_limit`) to the nested objects already embedded inside parent records by the parent resolver.

### 7.3 Selection Pruning

After all stitching passes complete, `pruneRecords(rootNode, rootNode.results)` performs a recursive top-down pass stripping unselected fields.

- If the node has explicit selections (at least one field was selected in the query), only selected attribute names are kept.
- If the node has no selections (select-all semantics), all non-relational fields are kept.
- Relationship fields present in `node.children` are recursively pruned using the child node's own selections.
- A `null` relationship value is preserved as `null` rather than omitted.

This pass produces clean JSON objects containing only the data the client asked for.

---

## 8. Type Validator

`TypeValidator` enforces schema type safety in two contexts:

**Initialization** (`verifySchemaTypes`): Checks that every non-relational attribute type declared in the schema has a corresponding validator in the registry. Throws immediately if any type is unregistered, preventing runtime surprises.

**Per-resolver validation** (`validate`): After each resolver settles, validates each record against the entity's declared attribute types. Handles:
- Nullable types (`type?`): null and undefined pass for these fields
- Array relations (`[EntityName]`): validates the field is an array of IDs
- Scalar relations (`EntityName`): validates the field is a single ID
- Nested (pruned) objects: recursively validates using the nested entity's type definition
- Primitive types (`string`, `number`, `boolean`, `ID`): delegates to registered validator functions

Default built-in validators: `number`, `string`, `boolean`, `ID` (string or number). Custom validators extend this registry.

---

## Next / Previous Pointers

- **Previous**: [Getting Started](getting-started.md)
- **Next**: [Resolvers and Context API](resolvers-context.md)

---

## Documentation Index

- [1. Getting Started](getting-started.md)
- **2. Architecture and Internals** (Current)
- [3. Resolvers and Context API](resolvers-context.md)
- [4. Modifiers, Filtering, and Pruning](modifiers-pruning.md)
- [5. Browser Client](browser-client.md)
