/**
 * Thrown when the static analysis hydration detects invalid resolver-defined
 * adjacent relationships or referenced attributes not declared in the schema.
 */
export class HydrationValidationError extends Error {
  constructor(message: string) {
    super(message);
    this.name = 'HydrationValidationError';
  }
}
