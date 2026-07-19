import type { ASTValue } from '@spanql/ql-lib';
import type { SelectivityStrategy } from '../strategy.js';
import { SelectivityValidationError } from '../../io/sfmp/errors.js';

interface HistogramBin {
  min: number;
  max: number;
  count: number;
}

/**
 * Equi-depth Histogram Selectivity Strategy.
 * Approximates selectivity by summing proportional overlap over uniform bins.
 * Equality predicates are discretized using a 0.001 discretization delta factor.
 */
export class EquiDepthHistogramSelectivityStrategy implements SelectivityStrategy {
  readonly type = 'equi-depth-histogram';

  validateParams(params: any): void {
    if (typeof params !== 'object' || params === null) {
      throw new SelectivityValidationError('Histogram strategy parameters must be a non-null object.');
    }

    const { bins } = params;
    if (!Array.isArray(bins)) {
      throw new SelectivityValidationError('Histogram parameters must contain a "bins" array.');
    }

    for (let i = 0; i < bins.length; i++) {
      const bin = bins[i];
      if (typeof bin !== 'object' || bin === null) {
        throw new SelectivityValidationError(`Histogram bin at index ${i} must be a non-null object.`);
      }
      const { min, max, count } = bin;
      if (typeof min !== 'number' || typeof max !== 'number' || typeof count !== 'number') {
        throw new SelectivityValidationError(
          `Histogram bin at index ${i} must specify numeric "min", "max", and "count".`
        );
      }
      if (min > max) {
        throw new SelectivityValidationError(
          `Histogram bin at index ${i} has "min" > "max" (${min} > ${max}).`
        );
      }
      if (count < 0) {
        throw new SelectivityValidationError(`Histogram bin at index ${i} has negative count.`);
      }
    }
  }

  calculate(value: ASTValue, params: any): number {
    const bins: HistogramBin[] = params.bins;
    if (bins.length === 0) {
      return 0.0;
    }

    const totalCount = bins.reduce((sum, bin) => sum + bin.count, 0);
    if (totalCount === 0) {
      return 0.0;
    }

    const { fn, params: opParams } = value.op;

    if (fn === 'set') {
      const val = Number(opParams[0]);
      if (isNaN(val)) return 0.0;

      let accumulatedCount = 0;
      for (const bin of bins) {
        if (val >= bin.min && val <= bin.max) {
          if (bin.max - bin.min === 0) {
            accumulatedCount += bin.count;
          } else {
            // Point probability: PDF height * discretization delta
            accumulatedCount += bin.count * (0.001 / (bin.max - bin.min));
          }
        }
      }
      return Math.max(0.0, Math.min(1.0, accumulatedCount / totalCount));
    }

    if (fn === 'lt' || fn === 'lte') {
      const val = Number(opParams[0]);
      if (isNaN(val)) return 0.0;

      let accumulatedCount = 0;
      for (const bin of bins) {
        if (bin.max <= val) {
          accumulatedCount += bin.count;
        } else if (bin.min > val) {
          // No overlap
        } else {
          // Partial overlap
          if (bin.max - bin.min === 0) {
            accumulatedCount += bin.count;
          } else {
            accumulatedCount += bin.count * ((val - bin.min) / (bin.max - bin.min));
          }
        }
      }
      return Math.max(0.0, Math.min(1.0, accumulatedCount / totalCount));
    }

    if (fn === 'gt' || fn === 'gte') {
      const val = Number(opParams[0]);
      if (isNaN(val)) return 0.0;

      let accumulatedCount = 0;
      for (const bin of bins) {
        if (bin.min >= val) {
          accumulatedCount += bin.count;
        } else if (bin.max < val) {
          // No overlap
        } else {
          // Partial overlap
          if (bin.max - bin.min === 0) {
            accumulatedCount += bin.count;
          } else {
            accumulatedCount += bin.count * ((bin.max - val) / (bin.max - bin.min));
          }
        }
      }
      return Math.max(0.0, Math.min(1.0, accumulatedCount / totalCount));
    }

    if (fn === 'rng') {
      const minVal = Number(opParams[0]);
      const maxVal = Number(opParams[1]);
      if (isNaN(minVal) || isNaN(maxVal) || minVal > maxVal) {
        return 0.0;
      }

      let accumulatedCount = 0;
      for (const bin of bins) {
        if (bin.min >= minVal && bin.max <= maxVal) {
          accumulatedCount += bin.count;
        } else if (bin.max < minVal || bin.min > maxVal) {
          // No overlap
        } else {
          // Partial overlap
          const overlapMin = Math.max(bin.min, minVal);
          const overlapMax = Math.min(bin.max, maxVal);
          if (bin.max - bin.min === 0) {
            accumulatedCount += bin.count;
          } else {
            accumulatedCount += bin.count * ((overlapMax - overlapMin) / (bin.max - bin.min));
          }
        }
      }
      return Math.max(0.0, Math.min(1.0, accumulatedCount / totalCount));
    }

    return 1.0;
  }
}
