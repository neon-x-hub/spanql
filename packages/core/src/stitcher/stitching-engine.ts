import type { QueryNode, SchemaGraph } from '@spanql/ql-lib';

/**
 * StitchingEngine.
 * Performs bottom-up post-order merging of resolved query payloads into a single nested JSON tree structure.
 * Correctly accounts for pruned nodes and handles list vs scalar relationship properties.
 */
export class StitchingEngine {
  private schemaGraph: SchemaGraph;

  /**
   * Initializes the StitchingEngine.
   *
   * @param schemaGraph - The compile-time SchemaGraph representation.
   */
  constructor(schemaGraph: SchemaGraph) {
    this.schemaGraph = schemaGraph;
  }

  /**
   * Stitches all node results in the query tree bottom-up.
   * Returns the final nested results array of the root node.
   *
   * @param rootNode - The root QueryNode.
   * @returns The stitched nested JSON results array.
   */
  stitch(rootNode: QueryNode): any[] {
    // 1. Bottom-up post-order traversal to perform stitching
    this.traverseAndStitch(rootNode);

    // 2. Return the fully nested root results
    return rootNode.results;
  }

  /**
   * Post-order traversal helper.
   * Recursively traverses to children first, then stitches child payloads.
   *
   * @param node - The current QueryNode.
   */
  private traverseAndStitch(node: QueryNode): void {
    if (node.children) {
      for (const child of node.children) {
        this.traverseAndStitch(child);
      }
    }

    if (node.children) {
      for (const child of node.children) {
        // Skip child if it is pruned since its payload is already nested within this parent node
        if (child.status === 'PRUNED') {
          continue;
        }

        this.stitchChildIntoParent(node, child);
      }
    }
  }

  /**
   * Merges child results into parent record slots.
   * Matches parent record foreign key IDs with child record private keys.
   *
   * @param parent - The parent QueryNode.
   * @param child - The child QueryNode.
   */
  private stitchChildIntoParent(parent: QueryNode, child: QueryNode): void {
    const parentRecords = this.getNodeRecords(parent);
    if (parentRecords.length === 0) return;

    const childRecords = this.getNodeRecords(child);

    // Get the relation fieldName, e.g. "author.best_selling" -> "best_selling"
    const fieldName = child.activePath ? child.activePath.split('.').pop()! : child.type;

    const parentNodeDef = this.schemaGraph.get(parent.type);
    if (!parentNodeDef) return;

    const attrDef = parentNodeDef.attributes.find((a) => a.attr_name === fieldName);
    const isList = attrDef ? (attrDef.type.startsWith('[') && attrDef.type.endsWith(']')) : false;

    const childNodeDef = this.schemaGraph.get(child.type);
    if (!childNodeDef) return;
    const childKey = childNodeDef.private_key;

    // Map child records by private key for O(1) matching
    const childMap = new Map<any, any>();
    for (const record of childRecords) {
      if (record && record[childKey] !== undefined) {
        childMap.set(record[childKey], record);
      }
    }

    // Stitch child records into parent records
    for (const parentRecord of parentRecords) {
      if (!parentRecord) continue;
      const refVal = parentRecord[fieldName];

      if (isList) {
        const keys = Array.isArray(refVal) ? refVal : (refVal !== undefined && refVal !== null ? [refVal] : []);
        parentRecord[fieldName] = keys
          .map((k) => childMap.get(k))
          .filter((item) => item !== undefined);
      } else {
        parentRecord[fieldName] = childMap.get(refVal) ?? null;
      }
    }
  }

  /**
   * Recursively retrieves all records associated with a query node.
   * If the node is pruned, extracts its records from its active pruner parent's records.
   *
   * @param node - The QueryNode instance.
   * @returns An array of database records for the node.
   */
  private getNodeRecords(node: QueryNode): any[] {
    if (node.status !== 'PRUNED') {
      return node.results;
    }

    if (!node.pruned_by) {
      return [];
    }

    const parentRecords = this.getNodeRecords(node.pruned_by);
    const fieldName = node.activePath ? node.activePath.split('.').pop()! : node.type;

    const childRecords: any[] = [];
    for (const parentRecord of parentRecords) {
      if (!parentRecord) continue;
      const val = parentRecord[fieldName];
      if (val !== undefined && val !== null) {
        if (Array.isArray(val)) {
          childRecords.push(...val);
        } else {
          childRecords.push(val);
        }
      }
    }
    return childRecords;
  }
}
