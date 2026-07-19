export interface ParsedResultEdge {
  /** Whether this resolver is consuming from a child or parent context. */
  direction: 'child' | 'parent';
  /**
   * The raw string literal extracted from inside the `ctx.child()` or
   * `ctx.parent()` parentheses.
   */
  rawArg: string;
}

export interface ParsedPruneEdge {
  /** Whether the dependency flows from a parent or child context boundary. */
  direction: 'parent' | 'child';
  /**
   * The raw string literal extracted from inside the `ctx.child()` or
   * `ctx.parent()` parentheses.
   */
  rawArg: string;
  /** The destructured attribute names intercepted from the adjacent context. */
  pruneParams: string[];
}
