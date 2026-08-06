/**
 * @file schema-hydrator.ts
 * @module @spanql/core/planner
 *
 * Orchestrates the two-phase graph construction pipeline:
 *
 *  Phase 1 – Schema Loading (io/schema-loader)
 *    Reads the YAML config, compiles it through ql-lib, and returns a
 *    skeleton SchemaGraph where every node has populated `dataEdges` but
 *    empty `resultEdges` and `pruneEdges`.
 *
 *  Phase 2 – Static Analysis Hydration (analyzer/resolver-analyzer)
 *    For each node in the skeleton graph, reads the node's corresponding
 *    resolver source file from disk, passes it through the static
 *    analyzer, and populates `resultEdges` and `pruneEdges` in place.
 *
 * The result is a **fully hydrated** SchemaGraph that the downstream query
 * planner and CBO optimizer can consume directly.
 */

import type { SchemaGraph } from '@spanql/ql-lib';
import { loadSchemaGraph } from '../io/schema-loader.js';
import { ResolverAnalyzer } from '../analyzer/resolver-analyzer.js';
import { RegexAnalysisStrategy } from '../analyzer/strategies/regex-strategy.js';

import { HydrationValidationError } from './schema-hydrator/errors.js';
import {
  ResolverFileMap,
  HydratorOptions,
  safeReadResolver,
} from './schema-hydrator/resolver-loader.js';
import {
  resolveChildEdge,
  resolveParentEdge,
  validatePruneParams,
} from './schema-hydrator/relation-resolver.js';

// Re-export public types and errors for package boundary completeness
export { HydrationValidationError };
export type { ResolverFileMap, HydratorOptions };

const analyzer = new ResolverAnalyzer(new RegexAnalysisStrategy());

/**
 * Builds and returns a **fully hydrated** {@link SchemaGraph}.
 *
 * Execution flow:
 *  1. `loadSchemaGraph` → skeleton graph (dataEdges only).
 *  2. For each entity that has a resolver path in `resolverFiles`:
 *     a. Read the resolver source asynchronously.
 *     b. Construct a delegate function wrapping the source text.
 *     c. Run the static analyzer on the function wrapper.
 *     d. Map parsed edges to ql-lib types and push them into the node.
 *  3. Return the mutated graph.
 *
 * @param options - Schema path and resolver file map.
 * @returns The hydrated SchemaGraph.
 */
export async function hydrateSchemaGraph(options: HydratorOptions): Promise<SchemaGraph> {
  const { schemaPath, resolverFiles, resolverFuncs } = options;

  // Phase 1 – compile skeleton graph from YAML
  const graph = await loadSchemaGraph({ schemaPath });

  // Phase 2 – hydrate each node with static analysis results
  const entityNames = Array.from(graph.keys());

  await Promise.all(
    entityNames.map(async (entityName) => {
      let sourceText: string | null = null;

      if (resolverFuncs && resolverFuncs[entityName]) {
        sourceText = resolverFuncs[entityName].toString();
      } else if (resolverFiles && resolverFiles[entityName]) {
        const resolverPath = resolverFiles[entityName];
        sourceText = await safeReadResolver(entityName, resolverPath);
      }

      // No resolver registered or read failed – leave edge arrays empty
      if (sourceText === null) return;

      // Convert the loaded source text strictly to a function representation for strategy isolation
      const resolverFn = (() => {}) as Function;
      resolverFn.toString = () => sourceText!;

      // Parse edge declarations from the resolver function
      const { resultEdges: parsedResult, pruneEdges: parsedPrune } =
        analyzer.getEdges(resolverFn);

      // Populate result edges
      for (const parsed of parsedResult) {
        if (parsed.direction === 'child') {
          const resolved = resolveChildEdge(entityName, parsed.rawArg, graph);
          const targetNode = graph.get(resolved.childEntity)!;
          // Add result edge: stored on provider (childEntity), pointing to consumer (entityName)
          targetNode.edges.result.push({
            to: entityName,
            type: 'child',
            bound_attrs: [resolved.fieldName],
          });
        } else if (parsed.direction === 'parent') {
          const resolved = resolveParentEdge(entityName, parsed.rawArg, graph);
          const targetNode = graph.get(resolved.parentEntity)!;
          // Add result edge: stored on provider (parentEntity), pointing to consumer (entityName)
          targetNode.edges.result.push({
            to: entityName,
            type: 'parent',
            bound_attrs: [resolved.fieldName],
          });
        }
      }

      // Populate prune edges
      for (const parsed of parsedPrune) {
        if (parsed.direction === 'child') {
          const resolved = resolveChildEdge(entityName, parsed.rawArg, graph);
          validatePruneParams(resolved.childEntity, parsed.pruneParams, graph);
          const targetNode = graph.get(resolved.childEntity)!;
          // Add prune edge: stored on provider (childEntity), pointing to consumer (entityName)
          targetNode.edges.prune.push({
            to: entityName,
            type: 'child',
            bound_attrs: [resolved.fieldName],
            prune_params: parsed.pruneParams,
          });
        } else if (parsed.direction === 'parent') {
          const resolved = resolveParentEdge(entityName, parsed.rawArg, graph);
          validatePruneParams(resolved.parentEntity, parsed.pruneParams, graph);
          const targetNode = graph.get(resolved.parentEntity)!;
          // Add prune edge: stored on provider (parentEntity), pointing to consumer (entityName)
          targetNode.edges.prune.push({
            to: entityName,
            type: 'parent',
            bound_attrs: [resolved.fieldName],
            prune_params: parsed.pruneParams,
          });
        }
      }
    }),
  );

  return graph;
}
