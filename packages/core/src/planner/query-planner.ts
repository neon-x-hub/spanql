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
 * based on path-aware cost cardinality estimates and prune/result edge routing rules.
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
   * Updates the `dependency_count`, `status`, and `pruned_by` properties on the QueryNode instances.
   *
   * @param root - The root QueryNode.
   * @returns An ExecutionPlan detailing entrypoints and task dependencies.
   */
  generatePlan(root: QueryNode): ExecutionPlan {
    // Collect all query nodes and parent-child edges in the tree
    const allNodes: QueryNode[] = [];
    const edges: Array<{ parent: QueryNode; child: QueryNode }> = [];

    function collect(node: QueryNode) {
      allNodes.push(node);
      if (node.children) {
        for (const child of node.children) {
          edges.push({ parent: node, child });
          collect(child);
        }
      }
    }
    collect(root);

    // Phase 1: Prune Edge Evaluation
    // Reset all status to PENDING before checking prune status
    for (const node of allNodes) {
      node.status = 'PENDING';
      node.pruned_by = null;
    }

    for (const edge of edges) {
      const parentType = edge.parent.type;
      const childType = edge.child.type;

      // 1. Check if parent prunes child (edge type: 'child')
      // Note: Stored on the child definition, pointing back to the parent.
      const childNodeDef = this.schemaGraph.get(childType);
      if (childNodeDef?.edges?.prune) {
        const pruneEdge = childNodeDef.edges.prune.find(
          (e) => e.to === parentType && e.type === 'child'
        );
        if (pruneEdge) {
          const activeChildFilters = edge.child.params
            .filter((p) => p.value.set)
            .map((p) => p.attr);

          if (activeChildFilters.every((attr) => pruneEdge.prune_params.includes(attr))) {
            edge.child.status = 'PRUNED';
            edge.child.pruned_by = edge.parent;
          }
        }
      }

      // 2. Check if child prunes parent (edge type: 'parent')
      // Note: Stored on the parent definition, pointing back to the child.
      const parentNodeDef = this.schemaGraph.get(parentType);
      if (parentNodeDef?.edges?.prune) {
        const pruneEdge = parentNodeDef.edges.prune.find(
          (e) => e.to === childType && e.type === 'parent'
        );
        if (pruneEdge) {
          const activeParentFilters = edge.parent.params
            .filter((p) => p.value.set)
            .map((p) => p.attr);

          if (activeParentFilters.every((attr) => pruneEdge.prune_params.includes(attr))) {
            edge.parent.status = 'PRUNED';
            edge.parent.pruned_by = edge.child;
          }
        }
      }
    }

    // Helper function to resolve active execution node (recursive parent pruning traversal)
    function getActiveNode(node: QueryNode): QueryNode {
      let current = node;
      while (current.status === 'PRUNED' && current.pruned_by) {
        current = current.pruned_by;
      }
      return current;
    }

    // Map active executing nodes
    const activeNodesMap = new Map<number, QueryNode>();
    for (const node of allNodes) {
      if (node.status !== 'PRUNED') {
        activeNodesMap.set(node.node_id, node);
      }
    }

    // Calculate path-aware expected cardinalities for all query nodes
    const cardinalities = calculatePathCardinalities(root, this.sfMap, this.schemaGraph);

    // Initialize dependency and dependent arrays for active nodes
    const dependenciesMap = new Map<number, number[]>();
    const dependentsMap = new Map<number, number[]>();
    for (const node of activeNodesMap.values()) {
      dependenciesMap.set(node.node_id, []);
      dependentsMap.set(node.node_id, []);
    }

    // Phase 2: DAG Edge Orientation based on result edges
    for (const edge of edges) {
      const activeParent = getActiveNode(edge.parent);
      const activeChild = getActiveNode(edge.child);

      // If they resolve to the same executing node, skip edge construction
      if (activeParent.node_id === activeChild.node_id) {
        continue;
      }

      // Check if ResultEdge exists between the original parent and child types
      const pType = edge.parent.type;
      const cType = edge.child.type;

      const edgePtoC = this.schemaGraph.get(pType)?.edges?.result?.find((e) => e.to === cType);
      const edgeCtoP = this.schemaGraph.get(cType)?.edges?.result?.find((e) => e.to === pType);

      let fromNode: QueryNode | null = null;
      let toNode: QueryNode | null = null;

      if (edgePtoC && !edgeCtoP) {
        // Unidirectional: Parent -> Child only
        fromNode = activeParent;
        toNode = activeChild;
      } else if (!edgePtoC && edgeCtoP) {
        // Unidirectional: Child -> Parent only
        fromNode = activeChild;
        toNode = activeParent;
      } else if (edgePtoC && edgeCtoP) {
        // Bidirectional: Decide based on cardinalities
        const pCard = cardinalities.get(activeParent.node_id) ?? 1;
        const cCard = cardinalities.get(activeChild.node_id) ?? 1;

        if (cCard < pCard) {
          fromNode = activeChild;
          toNode = activeParent;
        } else {
          fromNode = activeParent;
          toNode = activeChild;
        }
      } else {
        // No Result Edges: Async Isolated Nodes. They run independently.
        // No execution dependency between activeParent and activeChild is created.
        continue;
      }

      // Record the directed execution edge
      if (fromNode && toNode) {
        dependenciesMap.get(toNode.node_id)!.push(fromNode.node_id);
        dependentsMap.get(fromNode.node_id)!.push(toNode.node_id);
      }
    }

    // Phase 3: Update dependency_count on all QueryNode instances
    for (const node of allNodes) {
      if (node.status === 'PRUNED') {
        node.dependency_count = 0;
      } else {
        const deps = dependenciesMap.get(node.node_id) || [];
        node.dependency_count = deps.length;
      }
    }

    // 4. Gather entrypoints (active tasks with zero dependencies)
    const entrypoints: number[] = [];
    for (const node of activeNodesMap.values()) {
      const deps = dependenciesMap.get(node.node_id) || [];
      if (deps.length === 0) {
        entrypoints.push(node.node_id);
      }
    }
    entrypoints.sort((a, b) => a - b);

    // 5. Compile task list
    const tasks = Array.from(activeNodesMap.values()).map((node) => {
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
