/**
 * @file schema-loader.ts
 * @module @spanql/core/io
 *
 * Asynchronously reads a SpanQL YAML schema configuration from disk, passes
 * it through the @spanql/ql-lib schema compiler, and returns the resulting
 * skeleton {@link SchemaGraph}.
 *
 * Responsibilities:
 *  - Read file bytes via Node's `fs/promises`.
 *  - Parse the YAML document via `js-yaml`.
 *  - Validate structural conformance through ql-lib's `validateSchemaConfig`.
 *  - Compile the raw config map into a `SchemaGraph` via `parseSchemaConfig`.
 *
 * The returned graph is a **skeleton**: every node has its `dataEdges` fully
 * populated, but `resultEdges` and `pruneEdges` are both empty arrays.  The
 * schema-hydrator layer is responsible for filling those in.
 *
 * @see {@link parseSchemaConfig} from @spanql/ql-lib for the compilation step.
 * @see {@link SchemaGraph} from @spanql/ql-lib for the output type.
 */

import { readFile } from 'node:fs/promises';
import { load as loadYaml } from 'js-yaml';
import { parseSchemaConfig, validateSchemaConfig } from '@spanql/ql-lib';
import type { SchemaConfigMap, SchemaGraph } from '@spanql/ql-lib';

// ---------------------------------------------------------------------------
// Public error types
// ---------------------------------------------------------------------------

/**
 * Thrown when the YAML document could not be parsed (malformed YAML) or when
 * it does not conform to the expected {@link SchemaConfigMap} shape.
 */
export class SchemaLoadError extends Error {
  readonly cause: unknown;

  constructor(message: string, cause: unknown) {
    super(message);
    this.name = 'SchemaLoadError';
    this.cause = cause;
  }
}

// ---------------------------------------------------------------------------
// Internal helpers
// ---------------------------------------------------------------------------

/**
 * Runtime guard that verifies the parsed YAML value is a plain object whose
 * top-level values are also plain objects (the entity config map shape).
 *
 * This is a structural pre-check before handing the value to ql-lib's
 * validator, which provides the detailed field-level error messages.
 */
function assertSchemaConfigMap(value: unknown): asserts value is SchemaConfigMap {
  if (value === null || typeof value !== 'object' || Array.isArray(value)) {
    throw new SchemaLoadError(
      'Schema YAML must be a top-level mapping object, not an array or scalar.',
      value,
    );
  }

  for (const [key, entityConfig] of Object.entries(value as Record<string, unknown>)) {
    if (entityConfig === null || typeof entityConfig !== 'object' || Array.isArray(entityConfig)) {
      throw new SchemaLoadError(
        `Entity "${key}" must be a mapping object containing field definitions.`,
        entityConfig,
      );
    }
  }
}

// ---------------------------------------------------------------------------
// Public API
// ---------------------------------------------------------------------------

/**
 * Options accepted by {@link loadSchemaGraph}.
 */
export interface SchemaLoaderOptions {
  /**
   * Absolute or process-relative path to the `.spql.yml` (or `.yaml`) schema
   * configuration file.
   */
  schemaPath: string;
}

/**
 * Reads the YAML schema at `options.schemaPath`, compiles it through
 * `@spanql/ql-lib`'s schema pipeline, and returns the resulting skeleton
 * {@link SchemaGraph}.
 *
 * The returned map is **mutable**: the hydrator layer will add `resultEdges`
 * and `pruneEdges` to each node in a subsequent pass.
 *
 * @throws {SchemaLoadError} when the file cannot be read, the YAML is
 *   malformed, or the schema config shape is structurally invalid.
 * @throws {SchemaValidationError} (from ql-lib) when field-level validation
 *   rules are violated (reserved keywords, dot-notation names, etc.).
 */
export async function loadSchemaGraph(options: SchemaLoaderOptions): Promise<SchemaGraph> {
  const { schemaPath } = options;

  // 1. Read raw YAML bytes from disk
  let rawYaml: string;
  try {
    rawYaml = await readFile(schemaPath, 'utf-8');
  } catch (cause) {
    throw new SchemaLoadError(
      `Failed to read schema file at path "${schemaPath}": ${(cause as NodeJS.ErrnoException).message}`,
      cause,
    );
  }

  // 2. Parse YAML → raw JS object
  let rawConfig: unknown;
  try {
    rawConfig = loadYaml(rawYaml);
  } catch (cause) {
    throw new SchemaLoadError(
      `YAML parse error in schema file "${schemaPath}": ${(cause as Error).message}`,
      cause,
    );
  }

  // 3. Structural pre-check (catches null / array / scalar YAML documents)
  assertSchemaConfigMap(rawConfig);

  // 4. ql-lib field-level validation (throws SchemaValidationError on failure)
  validateSchemaConfig(rawConfig);

  // 5. Compile into skeleton SchemaGraph (result/prune arrays are empty [])
  return parseSchemaConfig(rawConfig);
}
