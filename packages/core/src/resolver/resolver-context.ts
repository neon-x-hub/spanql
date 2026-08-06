import type { QueryNode, ASTValue } from '@spanql/ql-lib';

/**
 * ResolverContext.
 * Wraps an execution QueryNode tree block to expose parameter maps, result sets,
 * and context traversal utilities to user-defined resolver functions.
 */
export class ResolverContext {
  private node: QueryNode;
  private childContexts = new Map<string, ResolverContext>();
  private parentContext: ResolverContext | null = null;

  /**
   * Constructs a ResolverContext wrapper for a given QueryNode.
   *
   * @param node - The QueryNode instance to wrap.
   * @param parentContext - Optional parent ResolverContext.
   */
  constructor(node: QueryNode, parentContext: ResolverContext | null = null) {
    this.node = node;
    this.parentContext = parentContext;
  }

  /**
   * The active traversal path of this query node, e.g. "book" (for root) or "author.best_selling".
   */
  get activePath(): string {
    return this.node.activePath ?? '';
  }

  /**
   * The unique post-order traversal integer identifier of this query task.
   */
  get node_id(): number {
    return this.node.node_id;
  }

  /**
   * The entity schema name key corresponding to this context (e.g. "author" or "book").
   */
  get type(): string {
    return this.node.type;
  }

  /**
   * The physical operational execution status of this task.
   */
  get status(): 'PENDING' | 'RESOLVING' | 'SETTLED' | 'PRUNED' {
    return this.node.status;
  }

  /**
   * Updates the operational status of this task.
   */
  set status(val: 'PENDING' | 'RESOLVING' | 'SETTLED' | 'PRUNED') {
    this.node.status = val;
  }

  /**
   * The remaining execution dependencies this node must wait for.
   */
  get dependency_count(): number {
    return this.node.dependency_count;
  }

  /**
   * The QueryNode responsible for short-circuit pruning this node, or null if active.
   */
  get pruned_by(): QueryNode | null {
    return this.node.pruned_by;
  }

  /**
   * Retrieves a dictionary of all parameter constraints defined in the client request query for this node.
   * Key represents the attribute name; value represents the parsed ASTValue definition containing operator filters.
   *
   * @returns A record mapping query attribute dotpaths to their ASTValue operator filters.
   */
  params(): Record<string, ASTValue> {
    const result: Record<string, ASTValue> = {};
    for (const param of this.node.params) {
      result[param.attr] = param.value;
    }
    return result;
  }

  /**
   * Retrieves the current array of settled database results populated for this context node.
   *
   * @returns The payload results array.
   */
  results(): any[] {
    return this.node.results;
  }

  /**
   * Sets or updates the resolved database payload results array on this node.
   *
   * @param results - The array of database records/objects.
   */
  setResults(results: any[]): void {
    this.node.results = results;
  }

  /**
   * Traverses to the ResolverContext of a child node matched by the relationship fieldName.
   *
   * @param fieldName - The relationship property attribute name on the current entity (e.g. "best_selling").
   * @returns The child node's ResolverContext.
   * @throws An Error if no child with the expected relationship path `${node.type}.${fieldName}` exists.
   */
  child(fieldName: string): ResolverContext {
    const expectedChildPath = `${this.node.type}.${fieldName}`;
    if (!this.node.children) {
      throw new Error(`Child with relationship path "${expectedChildPath}" not found.`);
    }

    const childNode = this.node.children.find((c) => c.activePath === expectedChildPath);
    if (!childNode) {
      throw new Error(`Child with relationship path "${expectedChildPath}" not found.`);
    }

    let childCtx = this.childContexts.get(expectedChildPath);
    if (!childCtx) {
      childCtx = new ResolverContext(childNode, this);
      this.childContexts.set(expectedChildPath, childCtx);
    }
    return childCtx;
  }

  /**
   * Helper that checks if a child relation matched by fieldName was requested in the query tree.
   *
   * @param fieldName - The relationship property attribute name on the current entity (e.g. "best_selling").
   * @returns True if the child relation is present in the query, otherwise false.
   */
  hasChild(fieldName: string): boolean {
    if (!this.node.children) return false;
    const expectedChildPath = `${this.node.type}.${fieldName}`;
    return this.node.children.some((c) => c.activePath === expectedChildPath);
  }

  /**
   * Safe traversal helper that returns the child node's ResolverContext if it exists,
   * or null if the child relation was not requested in the query tree.
   *
   * @param fieldName - The relationship property attribute name on the current entity.
   * @returns The child node's ResolverContext or null.
   */
  childOrNull(fieldName: string): ResolverContext | null {
    if (this.hasChild(fieldName)) {
      return this.child(fieldName);
    }
    return null;
  }

  /**
   * Traverses to the ResolverContext of the parent node.
   *
   * @param expectedActivePath - The expected active path of the current node (e.g. "author.best_selling") to enforce context-safe execution boundaries.
   * @returns The parent node's ResolverContext.
   * @throws An Error if the current node's active path does not match the expected path, or if no parent node is available.
   */
  parent(expectedActivePath: string): ResolverContext {
    if (this.activePath !== expectedActivePath) {
      throw new Error(
        `Parent path mismatch. Expected active path to be "${expectedActivePath}", but got "${this.activePath}".`
      );
    }

    if (!this.parentContext && this.node.parent) {
      this.parentContext = new ResolverContext(this.node.parent);
    }

    if (!this.parentContext) {
      throw new Error(`Parent context not available for node at path "${this.activePath}".`);
    }

    return this.parentContext;
  }
}
