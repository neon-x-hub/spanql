import type { QueryNode, SchemaGraph } from '@spanql/ql-lib';
import type { ExecutionPlan } from '../planner/types.js';
import { TypeValidator } from '../validator/type-validator.js';
import { applyModifiers } from './modifier-applier.js';
import { ResolverContext } from './resolver-context.js';
import type {
  ExecutionEngineOptions,
  ExecutionReport,
  ExecutionSnapshot,
  NodeRuntimeTelemetry,
  TypeTolerance,
} from './types.js';

/**
 * Concurrency Query Execution Engine.
 * Schedules and dispatches database resolvers following the execution plan's DAG.
 * Applies pruned node short-circuiting, captures telemetry, and runs schema type validations.
 */
export class ExecutionEngine {
  private typeTolerance: TypeTolerance;
  private options: ExecutionEngineOptions;

  /**
   * Initializes the ExecutionEngine.
   *
   * @param options - Config options including typeTolerance ('strong' | 'weak') and custom validators.
   */
  constructor(options: ExecutionEngineOptions = {}) {
    this.options = options;
    this.typeTolerance = options.typeTolerance ?? 'strong';
  }

  /**
   * Concurrently executes resolvers following the dependency plan.
   *
   * @param rootNode - The root QueryNode tree.
   * @param plan - The computed ExecutionPlan.
   * @param resolvers - A dictionary mapping entity types to user-defined resolver functions.
   * @param schemaGraph - The compile-time SchemaGraph mapping entity nodes.
   * @returns An ExecutionReport detailing snapshots, plan, and unstitched record maps.
   * @throws A TypeError if type validation fails (in strong mode), or any error thrown by resolvers.
   */
  async execute(
    rootNode: QueryNode,
    plan: ExecutionPlan,
    resolvers: Record<string, (ctx: ResolverContext) => Promise<any[]>>,
    schemaGraph: SchemaGraph
  ): Promise<ExecutionReport> {
    const startTime = Date.now();
    const typeValidator = new TypeValidator(schemaGraph, this.options.customValidators);

    // 1. Gather all query tree nodes
    const nodesMap = new Map<number, QueryNode>();
    function collect(node: QueryNode) {
      nodesMap.set(node.node_id, node);
      if (node.children) {
        for (const child of node.children) {
          collect(child);
        }
      }
    }
    collect(rootNode);

    // 2. Initialize telemetry map and log pruned nodes
    const telemetryMap = new Map<number, NodeRuntimeTelemetry>();
    for (const node of nodesMap.values()) {
      if (node.status === 'PRUNED') {
        telemetryMap.set(node.node_id, {
          node_id: node.node_id,
          status: 'PRUNED',
          pruned_by_node_id: node.pruned_by ? node.pruned_by.node_id : null,
          queued_at_ms: startTime,
          executed_at_ms: startTime,
          settled_at_ms: startTime,
          records_count: 0,
          raw_records_count: 0,
          inbound_filter_keys_count: 0,
        });
      }
    }

    // 3. Setup active tasks dependency counting
    const dependencyCountMap = new Map<number, number>();
    for (const task of plan.tasks) {
      dependencyCountMap.set(task.node_id, task.dependencies.length);
    }

    // Cache to share ResolverContext wrappers across calls
    const contextMap = new Map<number, ResolverContext>();
    function getResolverContext(n: QueryNode): ResolverContext {
      let ctx = contextMap.get(n.node_id);
      if (!ctx) {
        const parentCtx = n.parent ? getResolverContext(n.parent) : null;
        ctx = new ResolverContext(n, parentCtx);
        contextMap.set(n.node_id, ctx);
      }
      return ctx;
    }

    // 4. Concurrent execution coordinator promise
    return new Promise<ExecutionReport>((resolve, reject) => {
      let activeTasksCount = 0;
      let hasFailed = false;

      const typeTolerance = this.typeTolerance;
      const retry = this.options.retry ?? 1;
      const backoff = this.options.backoff ?? 50;

      function triggerTask(nodeId: number) {
        if (hasFailed) return;
        activeTasksCount++;

        const telemetry: NodeRuntimeTelemetry = {
          node_id: nodeId,
          status: 'SETTLED',
          pruned_by_node_id: null,
          queued_at_ms: Date.now(),
          executed_at_ms: 0,
          settled_at_ms: 0,
          records_count: 0,
          raw_records_count: 0,
          inbound_filter_keys_count: 0,
        };
        telemetryMap.set(nodeId, telemetry);

        Promise.resolve()
          .then(async () => {
            const node = nodesMap.get(nodeId)!;
            telemetry.executed_at_ms = Date.now();

            const resolver = resolvers[node.type];
            if (!resolver) {
              throw new Error(`ExecutionEngine error: Resolver not found for entity type "${node.type}".`);
            }

            const ctx = getResolverContext(node);
            node.status = 'RESOLVING';
            
            let res: any[] | null = null;
            let attempt = 0;
            while (true) {
              try {
                attempt++;
                res = await resolver(ctx);
                break;
              } catch (err) {
                if (attempt < retry) {
                  await new Promise((resolveTimeout) => setTimeout(resolveTimeout, backoff));
                  continue;
                }
                throw err;
              }
            }

            const rawCount = res && Array.isArray(res) ? res.length : 0;
            if (res && Array.isArray(res)) {
              node.results = applyModifiers(node, res);
            }
            node.status = 'SETTLED';

            telemetry.settled_at_ms = Date.now();
            telemetry.records_count = node.results.length;
            telemetry.raw_records_count = rawCount;
            telemetry.inbound_filter_keys_count = node.parent ? node.parent.results.length : 0;

            // Perform strict type validation if tolerance is 'strong'
            if (typeTolerance === 'strong') {
              const attrsToValidate = node.params.map((p) => p.attr);
              const nestedFieldsToValidate: Record<string, string> = {};
              if (node.children) {
                for (const child of node.children) {
                  if (child.status === 'PRUNED' && child.pruned_by === node) {
                    const fieldName = child.activePath ? child.activePath.split('.')[1] : child.type;
                    nestedFieldsToValidate[fieldName] = child.type;
                  }
                }
              }
              typeValidator.validate(node.type, node.results, attrsToValidate, nestedFieldsToValidate);
            }

            // Decrement dependencies for dependents and schedule unlocked tasks
            const taskConfig = plan.tasks.find((t) => t.node_id === nodeId);
            if (taskConfig && taskConfig.dependents) {
              for (const depId of taskConfig.dependents) {
                const currentCount = dependencyCountMap.get(depId)!;
                dependencyCountMap.set(depId, currentCount - 1);
                if (currentCount - 1 === 0) {
                  triggerTask(depId);
                }
              }
            }

            activeTasksCount--;
            if (activeTasksCount === 0) {
              const snapshot: ExecutionSnapshot = {
                snapshot_id: Math.random().toString(36).substring(2, 11),
                total_execution_time_ms: Date.now() - startTime,
                node_metrics: Array.from(telemetryMap.values()),
              };

              const data: Record<number, any[]> = {};
              for (const n of nodesMap.values()) {
                data[n.node_id] = n.results;
              }

              resolve({ data, plan, snapshot });
            }
          })
          .catch((err) => {
            hasFailed = true;
            reject(err);
          });
        }

        // Kicks off scheduler execution starting from initial entrypoints
        if (plan.entrypoints.length === 0) {
          const snapshot: ExecutionSnapshot = {
            snapshot_id: Math.random().toString(36).substring(2, 11),
            total_execution_time_ms: Date.now() - startTime,
            node_metrics: Array.from(telemetryMap.values()),
          };
          const data: Record<number, any[]> = {};
          for (const n of nodesMap.values()) {
            data[n.node_id] = n.results;
          }
          resolve({ data, plan, snapshot });
        } else {
          for (const epId of plan.entrypoints) {
            triggerTask(epId);
          }
        }
    });
  }
}
