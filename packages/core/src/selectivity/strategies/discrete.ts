import type { ASTValue } from '@spanql/ql-lib';
import type { SelectivityStrategy } from '../strategy.js';
import { SelectivityValidationError } from '../../io/sfmp/errors.js';

/**
 * Discrete Selectivity Strategy.
 * Calculates probability factors for attributes with finite categories (e.g. Booleans or Enums)
 * by looking up stringified query values in a relative probability map.
 */
export class DiscreteSelectivityStrategy implements SelectivityStrategy {
  readonly type = 'discrete';

  validateParams(params: any): void {
    if (typeof params !== 'object' || params === null) {
      throw new SelectivityValidationError('Discrete strategy parameters must be a non-null object.');
    }

    for (const [key, val] of Object.entries(params)) {
      if (typeof val !== 'number' || val < 0 || val > 1) {
        throw new SelectivityValidationError(
          `Discrete value probability for "${key}" must be a number between 0 and 1.`
        );
      }
    }
  }

  calculate(value: ASTValue, params: any): number {
    // Only equality checks ("set") are defined for discrete types in the calculator
    if (value.op.fn !== 'set') {
      return 1.0;
    }

    const queryParam = value.op.params[0];
    if (queryParam === undefined) {
      return 1.0;
    }

    // Lookup stringified value in the probability map
    const stringified = String(queryParam);
    if (stringified in params) {
      return params[stringified];
    }

    return 0.0;
  }
}
