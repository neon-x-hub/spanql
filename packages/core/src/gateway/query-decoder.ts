import {
  decodeQuery,
  GNSRegistry,
  QueryNode,
  QueryTree,
  SchemaGraph,
  ASTValue,
  QueryParam,
} from '@spanql/ql-lib';

export interface GatewayDecoderOptions {
  /** The global GNS registry instance used to look up slot schemas. */
  gns: GNSRegistry;
  /** The schema graph holding entity definitions and data edges. */
  schemaGraph: SchemaGraph;
}

/**
 * Gateway Query Decoder.
 * Decodes raw HTTP query parameters into isomorphic QueryTrees,
 * and translates those trees into executable QueryNode graphs with parsed AST operators.
 */
export class GatewayQueryDecoder {
  private gns: GNSRegistry;
  private schemaGraph: SchemaGraph;

  constructor(options: GatewayDecoderOptions) {
    this.gns = options.gns;
    this.schemaGraph = options.schemaGraph;
  }

  /**
   * Decodes HTTP request parameters into a standard isomorphic QueryTree.
   *
   * @param params - A record of query string parameters (typically r, q, p).
   * @returns The decoded QueryTree.
   */
  decodeToTree(params: Record<string, string | string[] | undefined>): QueryTree {
    const rStr = Array.isArray(params.r) ? params.r[0] : params.r;
    const q = Array.isArray(params.q) ? params.q[0] : params.q;
    const p = Array.isArray(params.p) ? params.p[0] : params.p;

    if (rStr === undefined || q === undefined) {
      throw new Error('Missing required query parameters: "r" and "q" are required.');
    }

    const r = parseInt(rStr, 10);
    if (isNaN(r)) {
      throw new Error('Query parameter "r" must be a valid integer.');
    }

    return decodeQuery({ r, q, p: p ?? undefined }, this.gns);
  }

  /**
   * Translates a decoded QueryTree into a tree of executable QueryNode capsules.
   *
   * @param tree - The isomorphic QueryTree.
   * @returns The root QueryNode of the execution graph.
   */
  translateToNodes(tree: QueryTree): QueryNode {
    return this.buildQueryNode(tree);
  }

  /**
   * Decodes HTTP request parameters and translates them directly into a QueryNode tree.
   *
   * @param params - A record of query string parameters.
   * @returns The root QueryNode of the execution graph.
   */
  decodeRequest(params: Record<string, string | string[] | undefined>): QueryNode {
    const tree = this.decodeToTree(params);
    return this.translateToNodes(tree);
  }

  private buildQueryNode(
    tree: QueryTree,
    parentType?: string,
    parentQueryNode: QueryNode | null = null
  ): QueryNode {
    let type: string;
    if (!parentType) {
      // Root level: QueryTree.root is the root entity name
      type = tree.root;
    } else {
      // Child level: tree.root is the relationship field name on parent
      const parentNode = this.schemaGraph.get(parentType);
      if (!parentNode) {
        throw new Error(`Parent entity "${parentType}" not found in schema graph.`);
      }
      const edge = parentNode.edges.data.find((e) =>
        e.bound.some((b) => b.attr === tree.root)
      );
      if (!edge) {
        throw new Error(`Relationship field "${tree.root}" is not defined on entity "${parentType}".`);
      }
      type = edge.to;
    }

    const params: QueryParam[] = tree.selections.map((selection) => {
      const astValue =
        selection.astValue ?? this.parsePredicateASTValue(selection.predicateValue);
      return {
        attr: selection.attr,
        value: astValue,
      };
    });

    const queryNode: QueryNode = {
      node_id: tree.node_id,
      type,
      params,
      results: [],
      children: null,
      status: 'PENDING',
      dependency_count: 0,
      pruned_by: null,
      parent: parentQueryNode,
      activePath: parentType ? `${parentType}.${tree.root}` : type,
      modifiers: tree.modifiers,
    };

    if (tree.children && tree.children.length > 0) {
      queryNode.children = tree.children.map((childTree) =>
        this.buildQueryNode(childTree, type, queryNode)
      );
    }

    return queryNode;
  }

  private parsePredicateASTValue(predicateValue: any): ASTValue {
    if (predicateValue === null || predicateValue === undefined) {
      return {
        set: false,
        value: null,
        op: { fn: 'none', params: [] },
      };
    }

    if (typeof predicateValue === 'string') {
      const match = /^([a-zA-Z_][a-zA-Z0-9_]*)\((.*)\)$/.exec(predicateValue.trim());
      if (match) {
        const fn = match[1];
        const rawParams = match[2].trim();
        const params: (string | number)[] = [];

        if (rawParams.length > 0) {
          const splitRegex = /(".*?"|[^,\s]+)/g;
          let m: RegExpExecArray | null;
          while ((m = splitRegex.exec(rawParams)) !== null) {
            const token = m[1].trim();
            if (token.startsWith('"') && token.endsWith('"')) {
              params.push(token.slice(1, -1));
            } else if (!isNaN(Number(token))) {
              params.push(Number(token));
            } else {
              params.push(token);
            }
          }
        }

        return {
          set: true,
          value: params.length === 1 ? params[0] : params,
          op: { fn, params },
        };
      }
    }

    return {
      set: true,
      value: predicateValue,
      op: {
        fn: 'set',
        params: [predicateValue],
      },
    };
  }
}
