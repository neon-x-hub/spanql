import type { ASTValue } from '@spanql/ql-lib';
import type { SelectivityStrategy } from '../strategy.js';
import { SelectivityValidationError } from '../../io/sfmp/errors.js';

interface GaussianComponent {
  mean: number;
  variance: number;
  weight: number;
}

/**
 * High-precision numerical approximation of the error function erf(z).
 * Maximum error is 1.5 * 10^-7.
 */
function erf(z: number): number {
  const sign = z < 0 ? -1 : 1;
  const absZ = Math.abs(z);

  const p = 0.3275911;
  const a1 = 0.254829592;
  const a2 = -0.284496736;
  const a3 = 1.421413741;
  const a4 = -1.453152027;
  const a5 = 1.061405429;

  const t = 1.0 / (1.0 + p * absZ);
  const y = 1.0 - (((((a5 * t + a4) * t) + a3) * t + a2) * t + a1) * t * Math.exp(-absZ * absZ);

  return sign * y;
}

/** Calculates the Cumulative Distribution Function (CDF) for a normal distribution. */
function normalCDF(x: number, mean: number, variance: number): number {
  if (variance <= 0) {
    return x >= mean ? 1.0 : 0.0;
  }
  const stdDev = Math.sqrt(variance);
  return 0.5 * (1.0 + erf((x - mean) / (stdDev * Math.sqrt(2))));
}

/** Calculates the Probability Density Function (PDF) for a normal distribution. */
function normalPDF(x: number, mean: number, variance: number): number {
  if (variance <= 0) {
    return x === mean ? 1.0 : 0.0;
  }
  const stdDev = Math.sqrt(variance);
  return (1.0 / (stdDev * Math.sqrt(2 * Math.PI))) * Math.exp(-Math.pow(x - mean, 2) / (2 * variance));
}

/** Normalizes GMM configuration to a clean components array. */
function normalizeGMMParams(params: any): GaussianComponent[] {
  if (params && Array.isArray(params.components)) {
    return params.components;
  }
  if (params && typeof params.mean === 'number' && typeof params.variance === 'number') {
    return [{ mean: params.mean, variance: params.variance, weight: 1.0 }];
  }
  return [];
}

/**
 * Multi-Gaussian Mixture (GMM) Selectivity Strategy.
 * Computes selectivity for Normal and Gaussian Mixture models over ranges and equality constraints.
 * Equality predicates are discretized using a 0.001 delta factor.
 */
export class MultiGaussianMixtureSelectivityStrategy implements SelectivityStrategy {
  readonly type = 'multi-gaussian-mixture';

  validateParams(params: any): void {
    if (typeof params !== 'object' || params === null) {
      throw new SelectivityValidationError('GMM strategy parameters must be a non-null object.');
    }

    const components = normalizeGMMParams(params);
    if (components.length === 0) {
      throw new SelectivityValidationError(
        'GMM parameters must specify either a "components" array, or a numeric "mean" and "variance" pair.'
      );
    }

    let weightSum = 0;
    for (let i = 0; i < components.length; i++) {
      const comp = components[i];
      if (typeof comp !== 'object' || comp === null) {
        throw new SelectivityValidationError(`GMM component at index ${i} must be a non-null object.`);
      }
      const { mean, variance, weight } = comp;
      if (typeof mean !== 'number' || typeof variance !== 'number' || typeof weight !== 'number') {
        throw new SelectivityValidationError(
          `GMM component at index ${i} must specify numeric "mean", "variance", and "weight".`
        );
      }
      if (variance < 0) {
        throw new SelectivityValidationError(`GMM component at index ${i} has negative variance.`);
      }
      if (weight < 0 || weight > 1) {
        throw new SelectivityValidationError(`GMM component at index ${i} has weight outside [0, 1].`);
      }
      weightSum += weight;
    }

    if (Math.abs(weightSum - 1.0) > 1e-4) {
      throw new SelectivityValidationError(
        `Sum of GMM component weights must be 1.0 (received ${weightSum}).`
      );
    }
  }

  calculate(value: ASTValue, params: any): number {
    const components = normalizeGMMParams(params);
    if (components.length === 0) {
      return 0.0;
    }

    const { fn, params: opParams } = value.op;

    if (fn === 'set') {
      const val = Number(opParams[0]);
      if (isNaN(val)) return 0.0;

      // Sum of weighted normal PDFs at value, multiplied by discretization delta (0.001)
      let pdfSum = 0;
      for (const comp of components) {
        pdfSum += comp.weight * normalPDF(val, comp.mean, comp.variance);
      }
      return Math.max(0.0, Math.min(1.0, pdfSum * 0.001));
    }

    if (fn === 'lt' || fn === 'lte') {
      const val = Number(opParams[0]);
      if (isNaN(val)) return 0.0;

      // Sum of weighted normal CDFs at value
      let cdfSum = 0;
      for (const comp of components) {
        cdfSum += comp.weight * normalCDF(val, comp.mean, comp.variance);
      }
      return Math.max(0.0, Math.min(1.0, cdfSum));
    }

    if (fn === 'gt' || fn === 'gte') {
      const val = Number(opParams[0]);
      if (isNaN(val)) return 0.0;

      // 1 - Sum of weighted normal CDFs at value
      let cdfSum = 0;
      for (const comp of components) {
        cdfSum += comp.weight * normalCDF(val, comp.mean, comp.variance);
      }
      return Math.max(0.0, Math.min(1.0, 1.0 - cdfSum));
    }

    if (fn === 'rng') {
      const minVal = Number(opParams[0]);
      const maxVal = Number(opParams[1]);
      if (isNaN(minVal) || isNaN(maxVal) || minVal > maxVal) {
        return 0.0;
      }

      // Sum of weighted differences in normal CDFs
      let probSum = 0;
      for (const comp of components) {
        const cdfMin = normalCDF(minVal, comp.mean, comp.variance);
        const cdfMax = normalCDF(maxVal, comp.mean, comp.variance);
        probSum += comp.weight * (cdfMax - cdfMin);
      }
      return Math.max(0.0, Math.min(1.0, probSum));
    }

    return 1.0;
  }
}
