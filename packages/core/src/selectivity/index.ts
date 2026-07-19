import { selectivityStrategyRegistry } from './registry.js';
import { UniformSelectivityStrategy } from './strategies/uniform.js';
import { DiscreteSelectivityStrategy } from './strategies/discrete.js';
import { EquiDepthHistogramSelectivityStrategy } from './strategies/histogram.js';
import { MultiGaussianMixtureSelectivityStrategy } from './strategies/gmm.js';
import { UniformBranchingFactorSelectivityStrategy } from './strategies/branching.js';

// Automatically register default strategies
selectivityStrategyRegistry.register(new UniformSelectivityStrategy());
selectivityStrategyRegistry.register(new DiscreteSelectivityStrategy());
selectivityStrategyRegistry.register(new EquiDepthHistogramSelectivityStrategy());
selectivityStrategyRegistry.register(new MultiGaussianMixtureSelectivityStrategy());
selectivityStrategyRegistry.register(new UniformBranchingFactorSelectivityStrategy());

export * from './strategy.js';
export * from './registry.js';
export * from './calculator.js';
