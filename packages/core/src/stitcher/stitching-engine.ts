import type { QueryNode, SchemaGraph, SchemaNode } from '@spanql/ql-lib';
import { applyModifiers } from '../resolver/modifier-applier.js';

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

    // 2. Recursively prune unrequested fields from results
    rootNode.results = this.pruneRecords(rootNode, rootNode.results);

    // 3. Return the fully nested root results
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
        // Apply modifiers to pruned nodes since they are already nested in parent records
        if (child.status === 'PRUNED') {
          this.applyPrunedChildModifiers(node, child);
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

    const isList = this.isListRelation(parentNodeDef, fieldName);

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

  /**
   * Applies modifiers (filters/pagination) to a pruned child's nested objects inside parent records.
   */
  private applyPrunedChildModifiers(parent: QueryNode, child: QueryNode): void {
    if (!child.modifiers) return;
    const parentRecords = this.getNodeRecords(parent);
    if (parentRecords.length === 0) return;

    const fieldName = child.activePath ? child.activePath.split('.').pop()! : child.type;
    const parentNodeDef = this.schemaGraph.get(parent.type);
    if (!parentNodeDef) return;

    const isList = this.isListRelation(parentNodeDef, fieldName);

    for (const parentRecord of parentRecords) {
      if (!parentRecord) continue;
      const val = parentRecord[fieldName];
      if (val !== undefined && val !== null) {
        if (Array.isArray(val)) {
          parentRecord[fieldName] = applyModifiers(child, val);
        } else {
          const filtered = applyModifiers(child, [val]);
          parentRecord[fieldName] = isList ? filtered : (filtered[0] ?? null);
        }
      }
    }
  }

  /**
   * Determines whether a relationship field on a parent SchemaNode is a list (HAS_MANY).
   * Checks compiled `edges.data` bindings first (produced by `parseSchemaConfig`),
   * falling back to `attributes` type notation (`[entity]`) for manually constructed graphs.
   */
  private isListRelation(parentNodeDef: SchemaNode, fieldName: string): boolean {
    if (parentNodeDef.edges?.data) {
      for (const edge of parentNodeDef.edges.data) {
        const bound = edge.bound.find((b) => b.attr === fieldName);
        if (bound) {
          return bound.type === 'HAS_MANY';
        }
      }
    }
    const attrDef = parentNodeDef.attributes.find((a) => a.attr_name === fieldName);
    return attrDef ? attrDef.type.startsWith('[') && attrDef.type.endsWith(']') : false;
  }

  /**
   * Recursively prunes/omits unrequested fields from resolving result objects.
   * Returns a fresh array of pruned record objects.
   */
  private pruneRecords(node: QueryNode, records: any[]): any[] {
    if (!records || records.length === 0) return records;

    const hasSelections = node.params.length > 0;
    const requestedAttrs = new Set(node.params.map((p) => p.attr.split('.').pop()!));
    const childFieldsMap = new Map<string, QueryNode>();

    if (node.children) {
      for (const child of node.children) {
        const fieldName = child.activePath ? child.activePath.split('.').pop()! : child.type;
        childFieldsMap.set(fieldName, child);
      }
    }

    const pruned: any[] = [];

    for (let i = 0; i < records.length; i++) {
      const record = records[i];
      if (!record || typeof record !== 'object') {
        pruned.push(record);
        continue;
      }

      const filtered: any = {};
      
      if (hasSelections) {
        // Keep only explicitly requested attributes
        for (const attr of requestedAttrs) {
          if (record[attr] !== undefined) {
            filtered[attr] = record[attr];
          }
        }
      } else {
        // Keep all attributes of this record (except child relation fields which are handled below)
        for (const key of Object.keys(record)) {
          if (!childFieldsMap.has(key)) {
            filtered[key] = record[key];
          }
        }
      }

      // Recursively prune child structures
      for (const [fieldName, childNode] of childFieldsMap.entries()) {
        const val = record[fieldName];
        if (val === null) {
          filtered[fieldName] = null;
        } else if (val !== undefined) {
          if (Array.isArray(val)) {
            filtered[fieldName] = this.pruneRecords(childNode, val);
          } else {
            const prunedChild = this.pruneRecords(childNode, [val]);
            filtered[fieldName] = prunedChild[0] ?? null;
          }
        }
      }
      pruned.push(filtered);
    }
    return pruned;
  }
}
