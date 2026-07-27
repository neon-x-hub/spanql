import type { QueryNode, SchemaGraph } from '@spanql/ql-lib';
import type { SelectivityMap } from '../io/sfmp/types.js';
import { calculatePathCardinalities } from '../selectivity/calculator.js';
import type { ExecutionPlan } from './types.js';

export interface QueryPlannerOptions {
  schemaGraph: SchemaGraph;
  sfMap: SelectivityMap;
}

/**
 * Query Planner.
 * Compiles a recursive QueryNode tree into an optimized, flat, dependency-linked ExecutionPlan
 * based on path-aware cost cardinality estimates.
 */
export class QueryPlanner {
  private schemaGraph: SchemaGraph;
  private sfMap: SelectivityMap;

  constructor(options: QueryPlannerOptions) {
    this.schemaGraph = options.schemaGraph;
    this.sfMap = options.sfMap;
  }

  /**
   * Generates a flat ExecutionPlan from a QueryNode tree.
   * Updates the `dependency_count` property on the QueryNode instances in-place.
   *
   * @param root - The root QueryNode.
   * @returns An ExecutionPlan detailing entrypoints and task dependencies.
   */
  generatePlan(root: QueryNode): ExecutionPlan {
    // 1. Calculate path-aware cardinalities for all query nodes
    const cardinalities = calculatePathCardinalities(root, this.sfMap, this.schemaGraph);

    // 2. Traversal helper to collect all nodes and edges (parent-child links)
    const nodesMap = new Map<number, QueryNode>();
    const edges: Array<{ parent: QueryNode; child: QueryNode }> = [];

    function collect(node: QueryNode) {
      nodesMap.set(node.node_id, node);
      if (node.children) {
        for (const child of node.children) {
          edges.push({ parent: node, child });
          collect(child);
        }
      }
    }
    collect(root);

    // 3. Initialize dependency and dependent mappings
    const dependenciesMap = new Map<number, number[]>();
    const dependentsMap = new Map<number, number[]>();
    for (const node of nodesMap.values()) {
      dependenciesMap.set(node.node_id, []);
      dependentsMap.set(node.node_id, []);
    }

    // 4. Orient edges based on cardinality costs
    for (const edge of edges) {
      const pCard = cardinalities.get(edge.parent.node_id) ?? 1;
      const cCard = cardinalities.get(edge.child.node_id) ?? 1;

      let fromNode = edge.parent;
      let toNode = edge.child;

      // If child expected cardinality is strictly smaller, reverse the execution order
      if (cCard < pCard) {
        fromNode = edge.child;
        toNode = edge.parent;
      }

      // Record directed edge
      dependenciesMap.get(toNode.node_id)!.push(fromNode.node_id);
      dependentsMap.get(fromNode.node_id)!.push(toNode.node_id);
    }

    // 5. In-place update of dependency_count directly on the query nodes
    for (const node of nodesMap.values()) {
      const deps = dependenciesMap.get(node.node_id) || [];
      node.dependency_count = deps.length;
    }

    // 6. Gather entrypoints (tasks with zero dependencies)
    const entrypoints: number[] = [];
    for (const node of nodesMap.values()) {
      if (dependenciesMap.get(node.node_id)!.length === 0) {
        entrypoints.push(node.node_id);
      }
    }
    entrypoints.sort((a, b) => a - b);

    // 7. Compile task dependencies/dependents grid
    const tasks = Array.from(nodesMap.values()).map((node) => {
      const deps = dependenciesMap.get(node.node_id) || [];
      const dependents = dependentsMap.get(node.node_id) || [];
      deps.sort((a, b) => a - b);
      dependents.sort((a, b) => a - b);

      return {
        node_id: node.node_id,
        type: node.type,
        dependencies: deps,
        dependents,
      };
    });

    tasks.sort((a, b) => a.node_id - b.node_id);

    return {
      entrypoints,
      tasks,
    };
  }
}
