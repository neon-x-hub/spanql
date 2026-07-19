import type { ASTValue } from '@spanql/ql-lib';
import type { SelectivityStrategy } from '../strategy.js';
import { SelectivityValidationError } from '../../io/sfmp/errors.js';

/**
 * Uniform Branching Factor Strategy.
 * Represents average fan-out list sizes for relationship attributes.
 * Returns the average number of target records per owner record.
 */
export class UniformBranchingFactorSelectivityStrategy implements SelectivityStrategy {
  readonly type = 'uniform-branching-factor';

  validateParams(params: any): void {
    if (typeof params !== 'object' || params === null) {
      throw new SelectivityValidationError('Uniform branching factor strategy parameters must be a non-null object.');
    }

    if (typeof params.avg_list_size !== 'number' || params.avg_list_size <= 0) {
      throw new SelectivityValidationError(
        'Uniform branching factor strategy "avg_list_size" parameter must be a positive number.'
      );
    }
  }

  calculate(_value: ASTValue, params: any): number {
    return params.avg_list_size;
  }
}
