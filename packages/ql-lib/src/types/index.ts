/**
 * Shared structural contracts for @spanql/ql-lib.
 *
 * This package is intentionally isomorphic: the types below avoid Node-only
 * concepts and model only the schema, GNS, wire protocol, and hydrated query
 * graph surfaces needed by browser clients, server runtimes, and the CLI.
 */

export type EntityName = string;
export type AttributeName = string;
export type DotPath = string;
export type RootContextId = number;
export type GNSSlotIndex = number;

export type PrimitiveWireValue = string | number | boolean | null;
export type WireValue = PrimitiveWireValue;

export type QueryNodeStatus = 'PENDING' | 'RESOLVING' | 'SETTLED' | 'PRUNED';

export type DataEdgeCardinality = 'HAS_ONE' | 'HAS_MANY';

/**
 * Expresses structural relationships derived natively from schema topology.
 */
export interface DataEdge {
  to: EntityName;
  bound: Array<{
    attr: AttributeName;
    type: DataEdgeCardinality;
  }>;
}

/**
 * Indicates a sequential dependency vector between schema nodes.
 *
 * An edge is stored on the **providing** node (the one whose resolver is the
 * data source) and points `to` the **consuming** node (the one that called
 * `ctx.parent()/ctx.child().results()`).
 *
 * - `type: 'child'`  – the owner of this edge IS the child in the relationship
 *   (consumer wrote `ctx.child('fieldName')`).
 * - `type: 'parent'` – the owner of this edge IS the parent in the relationship
 *   (consumer wrote `ctx.parent('entityName.fieldName')`).
 * - `bound_attrs`    – the schema attribute name(s) that bind the edge (the
 *   field on the owner entity that creates the structural link).
 */
export interface ResultEdge {
  to: EntityName;
  type: 'child' | 'parent';
  bound_attrs: AttributeName[];
}

/**
 * Declares a short-circuit boundary for prunable adjacent nodes.
 */
export interface PruneEdge {
  to: EntityName;
  type: 'child' | 'parent';
  bound_attrs: AttributeName[];
  prune_params: AttributeName[];
}

export interface SchemaAttribute {
  /**
   * Flat attribute name. Nested object fields use dot notation, such as
   * "metrics.pages", after schema compilation.
   */
  attr_name: DotPath;
  type: string;
}

/**
 * Read-only compile-time blueprint for an individual schema entity.
 */
export interface SchemaNode {
  name: EntityName;
  attributes: SchemaAttribute[];
  private_key: AttributeName;
  edges: {
    data: DataEdge[];
    result: ResultEdge[];
    prune: PruneEdge[];
  };
}

export type SchemaGraph = Map<EntityName, SchemaNode>;

/**
 * Raw schema field form consumed by the GNS precompiler before normalization.
 *
 * Examples:
 * - "string"
 * - "number?"
 * - "author"
 * - ["author"]
 * - { pages: "number", print_run: "number" }
 */
export type SchemaFieldConfig = string | readonly [string] | SchemaNestedFieldConfig;

export interface SchemaNestedFieldConfig {
  readonly [fieldName: string]: SchemaFieldConfig;
}

export interface SchemaEntityConfig {
  readonly [fieldName: string]: SchemaFieldConfig;
}

export interface SchemaConfigMap {
  readonly [entityName: string]: SchemaEntityConfig;
}

export type ASTParameter = string | number;

/**
 * Captures advanced query arguments, comparison operators, or complex ranges.
 */
export interface ASTValue {
  /** True if the attribute is explicitly parameterized in this query. */
  set: boolean;
  value: WireValue | WireValue[] | null;
  op: {
    /** Evaluation function identifier, such as "set", "gt", "rng", or "sim". */
    fn: string;
    /** Ordered parameters for scalar or functional predicates. */
    params: ASTParameter[];
  };
}

export interface QueryParam {
  attr: DotPath;
  value: ASTValue;
}

/**
 * Execution capsule tracking an active query node's lifecycle state.
 */
export interface QueryNode {
  /** Post-order traversal identifier calculated during optimization. */
  node_id: number;
  /** Key inside the SchemaGraph registry. */
  type: EntityName;
  /** Filter constraints extracted from the incoming request. */
  params: QueryParam[];
  /** Transient payload collection populated by database resolvers. */
  results: unknown[];
  /** Downstream sub-graph nodes specified in the selection tree. */
  children: QueryNode[] | null;
  status: QueryNodeStatus;
  dependency_count: number;
  pruned_by: QueryNode | null;
  /** Parent query node in the execution graph, or null for the root. */
  parent?: QueryNode | null;
  /** The path from which the node got spanned, e.g. "book.author". */
  activePath?: string;
  /** Query modifiers (limit, offset, filter). */
  modifiers?: QueryNodeModifiers;
}

export interface QuerySelection {
  attr: DotPath;
  isSelectionOnly: boolean;
  predicateValue: WireValue | WireValue[] | null;
  astValue?: ASTValue;
}

export interface QueryNodeModifiers {
  _limit?: number;
  _offset?: number;
  _filter?: string;
}

/**
 * Hydrated tree shape emitted by the wire decoder before CBO compilation.
 */
export interface QueryTree {
  root: EntityName;
  node_id: number;
  selections: QuerySelection[];
  modifiers: QueryNodeModifiers;
  children: QueryTree[];
}

export type SystemModifierName = keyof QueryNodeModifiers;

export type GNSSlotKind =
  | 'field'
  | 'relationship'
  | 'nested-object'
  | 'system-modifier';

export interface GNSSlot {
  index: GNSSlotIndex;
  root: EntityName;
  path: DotPath;
  name: AttributeName | SystemModifierName;
  kind: GNSSlotKind;
  ownerPath: DotPath;
  targetType?: EntityName;
  modifier?: SystemModifierName;
}

export interface GNSRootMatrix {
  root: EntityName;
  rootContextId: RootContextId;
  slots: readonly GNSSlot[];
  pathToIndex: ReadonlyMap<DotPath, GNSSlotIndex>;
  indexToPath: ReadonlyMap<GNSSlotIndex, DotPath>;
  maxIndexExclusive: number;
}

export interface GNSRegistrySnapshot {
  roots: readonly GNSRootMatrix[];
  rootNameToContextId: ReadonlyMap<EntityName, RootContextId>;
  contextIdToRootName: ReadonlyMap<RootContextId, EntityName>;
}

export interface ActiveTopologyNode {
  index: GNSSlotIndex;
  path: DotPath;
  slot?: GNSSlot;
}

export interface WireRequestParts {
  /** Root context ID from ?r=. */
  r: RootContextId;
  /** Base64 topology bitmask from ?q=. */
  q: string;
  /** Optional indexed parameter map from ?p=. */
  p?: string;
}

export interface EncodedQuery {
  r: RootContextId;
  q: string;
  p: string;
}
