import type { ASTValue } from '@spanql/ql-lib';
import type { SelectivityStrategy } from '../strategy.js';
import { SelectivityValidationError } from '../../io/sfmp/errors.js';

/**
 * Uniform Selectivity Strategy.
 * Always returns a constant configured factor, serving as a simple fallback model
 * or representing attributes with uniform query distributions.
 */
export class UniformSelectivityStrategy implements SelectivityStrategy {
  readonly type = 'uniform';

  validateParams(params: any): void {
    if (params && params.sf !== undefined) {
      if (typeof params.sf !== 'number' || params.sf < 0 || params.sf > 1) {
        throw new SelectivityValidationError(
          `Uniform strategy "sf" parameter must be a number between 0 and 1.`
        );
      }
    }
  }

  calculate(value: ASTValue, params: any): number {
    if (params && typeof params.sf === 'number') {
      return params.sf;
    }
    return 1.0;
  }
}
