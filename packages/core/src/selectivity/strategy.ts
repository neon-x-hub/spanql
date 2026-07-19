import type { ASTValue } from '@spanql/ql-lib';

/**
 * Defines a structural contract for query attribute selectivity estimation models.
 * Strategies implement both static validation checks (for map hydration)
 * and runtime estimation algorithms (for query CBO optimizer cost calculations).
 */
export interface SelectivityStrategy {
  /**
   * The unique identifier representing this model (e.g. `'equi-depth-histogram'`).
   * Matches the `type` attribute defined on attributes inside the selectivity map.
   */
  readonly type: string;

  /**
   * Statically validates parameters supplied to this selectivity model.
   * Throws an error (e.g. `SelectivityValidationError`) if configurations
   * contain invalid parameters or incorrect bounds.
   *
   * @param params - The raw params object extracted from the selectivity map.
   */
  validateParams(params: any): void;

  /**
   * Calculates the selectivity factor (probability between 0.0 and 1.0)
   * for a query constraint matching this attribute's profile.
   *
   * @param value - The ASTValue of the query parameter.
   * @param params - The strategy-specific model configuration parameters.
   * @returns A float value representing the estimated selectivity.
   */
  calculate(value: ASTValue, params: any): number;
}
