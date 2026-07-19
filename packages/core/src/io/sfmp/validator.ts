import type { SchemaGraph } from '@spanql/ql-lib';
import type { SelectivityMap } from './types.js';
import { SelectivityValidationError } from './errors.js';
import { selectivityStrategyRegistry } from '../../selectivity/index.js';

export const VALID_SELECTIVITY_MODEL_TYPES = new Set<string>([
  'uniform',
  'discrete',
  'equi-depth-histogram',
  'multi-gaussian-mixture',
  'uniform-branching-factor',
]);

/**
 * Validates the structure and attributes of a selectivity map.
 * Ensures the model types are supported and parameters adhere to specifications.
 * If a SchemaGraph is provided, verifies that every schema entity has a map entry.
 */
export function validateSelectivityMap(
  map: any,
  schemaGraph?: SchemaGraph
): asserts map is SelectivityMap {
  if (typeof map !== 'object' || map === null) {
    throw new SelectivityValidationError('Selectivity map must be a non-null object.');
  }

  // 1. If schemaGraph is provided, verify all node types (entities) from the graph are present in the map
  if (schemaGraph) {
    for (const entityName of schemaGraph.keys()) {
      if (!(entityName in map)) {
        throw new SelectivityValidationError(
          `Entity "${entityName}" defined in schema is missing from selectivity map.`
        );
      }
    }
  }

  // 2. Validate the structure of each entry in the map
  for (const [entityName, entityConfig] of Object.entries(map)) {
    if (typeof entityConfig !== 'object' || entityConfig === null) {
      throw new SelectivityValidationError(
        `Selectivity config for entity "${entityName}" must be a non-null object.`
      );
    }

    const { total_rows, attributes } = entityConfig as any;

    if (typeof total_rows !== 'number' || total_rows < 0) {
      throw new SelectivityValidationError(
        `Entity "${entityName}" must have a non-negative "total_rows" cardinality.`
      );
    }

    if (typeof attributes !== 'object' || attributes === null) {
      throw new SelectivityValidationError(
        `Entity "${entityName}" must have an "attributes" object.`
      );
    }

    // Validate attributes
    for (const [attrName, attrConfig] of Object.entries(attributes)) {
      if (typeof attrConfig !== 'object' || attrConfig === null) {
        throw new SelectivityValidationError(
          `Attribute config for "${entityName}.${attrName}" must be a non-null object.`
        );
      }

      const { type, params } = attrConfig as any;

      if (typeof type !== 'string') {
        throw new SelectivityValidationError(
          `Attribute "${entityName}.${attrName}" must have a string "type" specifying its selectivity model.`
        );
      }

      const strategy = selectivityStrategyRegistry.get(type);
      if (!strategy) {
        throw new SelectivityValidationError(
          `Attribute "${entityName}.${attrName}" has invalid selectivity model type "${type}".`
        );
      }

      if (typeof params !== 'object' || params === null) {
        throw new SelectivityValidationError(
          `Attribute "${entityName}.${attrName}" must have a "params" object.`
        );
      }

      // Delegate strategy-specific validation
      try {
        strategy.validateParams(params);
      } catch (err) {
        if (err instanceof Error) {
          throw new SelectivityValidationError(
            `Attribute "${entityName}.${attrName}" configuration error: ${err.message}`
          );
        }
        throw err;
      }
    }
  }
}
