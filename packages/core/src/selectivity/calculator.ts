import type { QueryNode, SchemaGraph } from '@spanql/ql-lib';
import type { SelectivityMap } from '../io/sfmp/types.js';
import { selectivityStrategyRegistry } from './registry.js';

/**
 * Calculates the combined selectivity factor (a value between 0.0 and 1.0)
 * for a query node based on its filter predicates and the selectivity map profiles.
 *
 * Scans all node parameters where `param.value.set === true`, matches the attribute's
 * configured model type inside the selectivity map, delegates estimation to the
 * corresponding strategy, and returns the accumulated product.
 *
 * Unregistered attributes, strings, custom types, or unknown attributes
 * naturally default to a factor of 1.0.
 *
 * @param node - The active query node containing query parameter constraints.
 * @param sfMap - The selectivity factor map loaded in memory.
 * @returns An overall selectivity factor between 0.0 and 1.0.
 */
export function calculateNodeSelectivity(node: QueryNode, sfMap: SelectivityMap): number {
  const entityName = node.type;
  const entityConfig = sfMap[entityName];

  // If there's no configuration for this entity, default to 1.0
  if (!entityConfig) {
    return 1.0;
  }

  let accumulatedSelectivity = 1.0;

  for (const param of node.params) {
    // Only calculate selectivity for parameters that are explicitly set in this query
    if (!param.value.set) {
      continue;
    }

    const attrName = param.attr;
    const attrConfig = entityConfig.attributes[attrName];

    // Default to 1.0 for attributes without explicit selectivity strategy configurations
    if (!attrConfig) {
      continue;
    }

    const strategy = selectivityStrategyRegistry.get(attrConfig.type);
    if (!strategy) {
      continue;
    }

    const factor = strategy.calculate(param.value, attrConfig.params);
    accumulatedSelectivity *= factor;
  }

  return Math.max(0.0, Math.min(1.0, accumulatedSelectivity));
}

/**
 * Propagates expected row count cardinalities recursively down the query node tree.
 * Traces relationship result edges in the SchemaGraph to identify linking attributes,
 * looks up or derives forward/reverse branching factors, and applies node selectivity.
 *
 * @param root - The root of the query node execution tree.
 * @param sfMap - The selectivity factor map containing cardinalities and branching factors.
 * @param schemaGraph - The hydrated static schema graph.
 * @returns A Map matching each node_id to its estimated expected row count.
 */
export function calculatePathCardinalities(
  root: QueryNode,
  sfMap: SelectivityMap,
  schemaGraph: SchemaGraph
): Map<number, number> {
  const cardinalities = new Map<number, number>();

  // 1. Calculate root expected cardinality
  const rootTotal = sfMap[root.type]?.total_rows ?? 1;
  const rootSel = calculateNodeSelectivity(root, sfMap);
  const rootEstimated = rootTotal * rootSel;
  cardinalities.set(root.node_id, rootEstimated);

  // Helper function to traverse children recursively
  function traverse(parent: QueryNode, parentEstimatedRows: number) {
    if (!parent.children) return;

    for (const child of parent.children) {
      let bf = 1.0;
      let foundEdge = false;

      const parentNodeDef = schemaGraph.get(parent.type);
      const childNodeDef = schemaGraph.get(child.type);

      // Check if Parent is the data Provider for the Child
      if (parentNodeDef?.edges?.result) {
        const edge = parentNodeDef.edges.result.find((e) => e.to === child.type);
        if (edge) {
          foundEdge = true;
          const relationField = edge.bound_attrs[0];
          const attrConfig = sfMap[parent.type]?.attributes?.[relationField];
          if (attrConfig?.type === 'uniform-branching-factor' && attrConfig?.params?.avg_list_size) {
            bf = attrConfig.params.avg_list_size;
          }
        }
      }

      // Check if Child is the data Provider for the Parent (traversal is Consumer -> Provider)
      if (!foundEdge && childNodeDef?.edges?.result) {
        const edge = childNodeDef.edges.result.find((e) => e.to === parent.type);
        if (edge) {
          foundEdge = true;
          const relationField = edge.bound_attrs[0];
          const attrConfig = sfMap[child.type]?.attributes?.[relationField];
          let forwardBf = 1.0;
          if (attrConfig?.type === 'uniform-branching-factor' && attrConfig?.params?.avg_list_size) {
            forwardBf = attrConfig.params.avg_list_size;
          }

          const childTotal = sfMap[child.type]?.total_rows ?? 1;
          const parentTotal = sfMap[parent.type]?.total_rows ?? 1;
          // Reverse branching factor formula
          bf = (childTotal * forwardBf) / parentTotal;
        }
      }

      const childSel = calculateNodeSelectivity(child, sfMap);
      const childEstimatedRows = parentEstimatedRows * bf * childSel;
      cardinalities.set(child.node_id, childEstimatedRows);

      traverse(child, childEstimatedRows);
    }
  }

  // 2. Initiate recursive traversal from the root
  traverse(root, rootEstimated);

  return cardinalities;
}
