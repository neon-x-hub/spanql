import type { SchemaGraph } from '@spanql/ql-lib';
import { HydrationValidationError } from './errors.js';

/**
 * Resolves the child entity name and binding field name for a child result call.
 *
 * Scans the current entity's data edges to map:
 *   - Field name strictly: e.g. ctx.child('best_selling') -> entity 'book'
 */
export function resolveChildEdge(
  currentEntity: string,
  rawArg: string,
  graph: SchemaGraph
): { childEntity: string; fieldName: string } {
  const currentNode = graph.get(currentEntity);
  if (!currentNode) {
    throw new HydrationValidationError(
      `Entity "${currentEntity}" not found in schema graph.`
    );
  }

  // Must treat rawArg strictly as the field/attribute name
  const dataEdge = currentNode.edges.data.find((e) =>
    e.bound.some((b) => b.attr === rawArg)
  );
  if (!dataEdge) {
    throw new HydrationValidationError(
      `Field "${rawArg}" is not defined as a relationship on entity "${currentEntity}".`
    );
  }

  return { childEntity: dataEdge.to, fieldName: rawArg };
}

/**
 * Resolves the parent entity name and binding field name for a parent result call.
 *
 * Maps parent calls strictly:
 *   - Dot-path: e.g. ctx.parent('author.best_selling') -> parent 'author', field 'best_selling'
 */
export function resolveParentEdge(
  currentEntity: string,
  rawArg: string,
  graph: SchemaGraph
): { parentEntity: string; fieldName: string } {
  const parts = rawArg.split('.');
  if (parts.length !== 2) {
    throw new HydrationValidationError(
      `Invalid parent context path "${rawArg}". Parent calls must specify the branch in the format "parentEntity.fieldName".`
    );
  }
  const parentEntity = parts[0];
  const fieldName = parts[1];

  const parentNode = graph.get(parentEntity);
  if (!parentNode) {
    throw new HydrationValidationError(
      `Parent entity "${parentEntity}" not found in schema graph.`
    );
  }

  // Verify that the parent entity actually has this field pointing to currentEntity
  const dataEdge = parentNode.edges.data.find((e) => e.to === currentEntity);
  if (!dataEdge || !dataEdge.bound.some((b) => b.attr === fieldName)) {
    throw new HydrationValidationError(
      `Parent entity "${parentEntity}" does not have relationship field "${fieldName}" pointing to "${currentEntity}".`
    );
  }

  return { parentEntity, fieldName };
}

/**
 * Validates that all parameters destructured via ctx.parent()/ctx.child().params()
 * exist as valid attributes on the target entity.
 */
export function validatePruneParams(
  targetEntity: string,
  pruneParams: string[],
  graph: SchemaGraph
): void {
  const targetNode = graph.get(targetEntity);
  if (!targetNode) {
    throw new HydrationValidationError(
      `Entity "${targetEntity}" not found in schema graph.`
    );
  }

  for (const param of pruneParams) {
    const exists = targetNode.attributes.some((attr) => attr.attr_name === param);
    if (!exists) {
      throw new HydrationValidationError(
        `Attribute "${param}" does not exist on entity "${targetEntity}".`
      );
    }
  }
}
