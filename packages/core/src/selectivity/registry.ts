import type { SelectivityStrategy } from './strategy.js';

/**
 * Main registry maintaining active selectivity strategies.
 * Facilitates lookup and substitution for validation and calculations.
 */
export class SelectivityStrategyRegistry {
  private strategies = new Map<string, SelectivityStrategy>();

  /**
   * Registers a selectivity strategy.
   * Overwrites if a strategy with the same type already exists.
   */
  register(strategy: SelectivityStrategy): void {
    this.strategies.set(strategy.type, strategy);
  }

  /**
   * Returns the strategy associated with the given selectivity model type.
   */
  get(type: string): SelectivityStrategy | undefined {
    return this.strategies.get(type);
  }

  /**
   * Clears all registered strategies. Primarily used for clean test states.
   */
  clear(): void {
    this.strategies.clear();
  }
}

/** Global singleton registry instance. */
export const selectivityStrategyRegistry = new SelectivityStrategyRegistry();
