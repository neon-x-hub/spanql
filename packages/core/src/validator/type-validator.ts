import type { SchemaGraph } from '@spanql/ql-lib';

export type ValidatorFn = (val: any) => boolean;
export type ValidatorsRegistry = Record<string, ValidatorFn>;

/**
 * Standard default validators.
 */
export const DEFAULT_VALIDATORS: ValidatorsRegistry = {
  number: (val: any) => typeof val === 'number',
  string: (val: any) => typeof val === 'string',
  boolean: (val: any) => typeof val === 'boolean',
  ID: (val: any) => typeof val === 'string' || typeof val === 'number',
};

/**
 * TypeValidator.
 * Validates database record payloads against schema definitions and custom validator functions.
 * Verifies schema type safety during initialization.
 */
export class TypeValidator {
  private registry: ValidatorsRegistry;
  private schemaGraph: SchemaGraph;

  /**
   * Initializes the TypeValidator.
   *
   * @param schemaGraph - The compile-time SchemaGraph representation.
   * @param customValidators - Optional record of custom type names mapping to validator functions.
   * @throws An Error if any declared type inside the schema graph is not present in the validator registry.
   */
  constructor(schemaGraph: SchemaGraph, customValidators?: ValidatorsRegistry) {
    this.registry = { ...DEFAULT_VALIDATORS, ...customValidators };
    this.schemaGraph = schemaGraph;
    this.verifySchemaTypes();
  }

  /**
   * Verifies that all types defined in the schemaGraph are present in the validator registry,
   * excluding types that denote relationship nodes (entity types in the schemaGraph).
   */
  private verifySchemaTypes(): void {
    for (const node of this.schemaGraph.values()) {
      for (const attr of node.attributes) {
        const cleanType = this.getCleanTypeName(attr.type);

        // If the clean type is an entity in the schema, it is a relation, which is allowed.
        if (this.schemaGraph.has(cleanType)) {
          continue;
        }

        // Otherwise, it must exist in the validator registry.
        if (!(cleanType in this.registry)) {
          throw new Error(
            `Schema validation initialization error: Unknown type "${attr.type}" for attribute "${node.name}.${attr.attr_name}" not found in validator registry.`
          );
        }
      }
    }
  }

  /**
   * Cleans a schema type string by stripping optional suffix "?" and array brackets "[]".
   * E.g. "number?" -> "number", "[author]" -> "author".
   *
   * @param rawType - The raw schema type string.
   * @returns The clean base type name.
   */
  private getCleanTypeName(rawType: string): string {
    let clean = rawType;
    if (clean.endsWith('?')) {
      clean = clean.slice(0, -1);
    }
    if (clean.startsWith('[') && clean.endsWith(']')) {
      clean = clean.slice(1, -1);
    }
    if (clean.endsWith('?')) {
      clean = clean.slice(0, -1);
    }
    return clean;
  }

  /**
   * Validates records of a given entity type against their schema constraints.
   *
   * @param entityType - The entity type name from the schema registry.
   * @param records - The array of database records/objects to validate.
   * @param attrsToValidate - Optional array of specific attributes to validate. If omitted, all attributes are validated.
   * @param nestedFieldsToValidate - Optional map of fieldName to nested entity type (for pruned/nested object fields).
   * @throws A TypeError if any validation rule is violated.
   */
  validate(
    entityType: string,
    records: any[],
    attrsToValidate?: string[],
    nestedFieldsToValidate?: Record<string, string>
  ): void {
    const nodeDef = this.schemaGraph.get(entityType);
    if (!nodeDef) {
      throw new Error(`TypeValidator error: Entity "${entityType}" not found in schema graph.`);
    }

    const attrs = nodeDef.attributes.filter((attr) => {
      if (attrsToValidate) {
        return attrsToValidate.includes(attr.attr_name);
      }
      return true;
    });

    for (const record of records) {
      for (const attr of attrs) {
        const val = record[attr.attr_name];
        const isNullable = attr.type.endsWith('?');
        const cleanType = this.getCleanTypeName(attr.type);

        // If value is null/undefined and type is nullable, it is valid
        if (isNullable && (val === null || val === undefined)) {
          continue;
        }

        // If value is non-nullable but null/undefined, validation fails
        if (!isNullable && (val === null || val === undefined)) {
          throw new TypeError(
            `Type validation failed on "${entityType}.${attr.attr_name}": Expected non-nullable "${attr.type}", but got "${val}".`
          );
        }

        // Check if this attribute is a relationship field
        const isRelation = this.schemaGraph.has(cleanType);

        if (isRelation) {
          const isArrayRelation = attr.type.startsWith('[') && attr.type.endsWith(']');
          const nestedEntity = nestedFieldsToValidate?.[attr.attr_name];

          if (nestedEntity) {
            // Recursive validation of nested objects
            const nestedRecords = isArrayRelation ? (Array.isArray(val) ? val : [val]) : [val];
            // Recursively validate nested records using the nested entity type definition
            this.validate(nestedEntity, nestedRecords);
          } else {
            // Validate as primitive foreign keys (ID = string | number)
            if (isArrayRelation) {
              if (!Array.isArray(val)) {
                throw new TypeError(
                  `Type validation failed on "${entityType}.${attr.attr_name}": Expected array of IDs, but got "${typeof val}".`
                );
              }
              for (const item of val) {
                if (!this.registry.ID(item)) {
                  throw new TypeError(
                    `Type validation failed on "${entityType}.${attr.attr_name}": Expected ID inside array, but got "${typeof item}".`
                  );
                }
              }
            } else {
              if (!this.registry.ID(val)) {
                throw new TypeError(
                  `Type validation failed on "${entityType}.${attr.attr_name}": Expected ID, but got "${typeof val}".`
                );
              }
            }
          }
        } else {
          // Regular attribute validator lookup
          const validator = this.registry[cleanType];
          if (!validator) {
            throw new Error(
              `TypeValidator internal error: Validator for type "${cleanType}" not found in registry.`
            );
          }
          if (!validator(val)) {
            throw new TypeError(
              `Type validation failed on "${entityType}.${attr.attr_name}": Expected type "${attr.type}", but got value "${val}" of type "${typeof val}".`
            );
          }
        }
      }
    }
  }
}
