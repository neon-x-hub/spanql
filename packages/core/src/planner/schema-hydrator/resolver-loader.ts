import { readFile } from 'node:fs/promises';

/**
 * A mapping from entity name → absolute or process-relative path to the
 * resolver source file for that entity.
 *
 * Entities not present in the map are silently skipped: their result/prune
 * edge arrays remain empty.
 */
export type ResolverFileMap = Record<string, string>;

/** Options accepted by the schema graph hydrator. */
export interface HydratorOptions {
  /** Absolute or process-relative path to the `.spql.yml` schema file. */
  schemaPath: string;
  /**
   * Map of entity name → resolver file path.
   * Entities missing from this map are left with empty result/prune arrays.
   */
  resolverFiles?: ResolverFileMap;
  /**
   * Optional map of entity name → resolver functions.
   */
  resolverFuncs?: Record<string, Function>;
}

/**
 * Reads a resolver source file from disk.
 * Returns the raw string content, or `null` when the file cannot be read
 * (warning is written to stderr).
 */
export async function safeReadResolver(entityName: string, filePath: string): Promise<string | null> {
  try {
    return await readFile(filePath, 'utf-8');
  } catch (cause) {
    process.stderr.write(
      `[spanql/core] Warning: resolver file for entity "${entityName}" ` +
        `could not be read at "${filePath}". ` +
        `Edge arrays will remain empty. ` +
        `(${(cause as NodeJS.ErrnoException).code ?? 'UNKNOWN'})\n`,
    );
    return null;
  }
}
