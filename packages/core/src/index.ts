/**
 * @file index.ts
 * @module @spanql/core
 *
 * Public API surface for the @spanql/core package.
 *
 * Exports the foundational schema loading, static analysis, and graph
 * hydration layers.  Query planning, CBO optimization, and execution
 * runtime are out of scope for this module.
 */

// IO layer – YAML schema loading & Selectivity map loading
export { loadSchemaGraph, SchemaLoadError } from './io/schema-loader.js';
export type { SchemaLoaderOptions } from './io/schema-loader.js';
export {
  SelectivityMapProvider,
  ScriptRefreshStrategy,
  validateSelectivityMap,
  SelectivityValidationError,
  VALID_SELECTIVITY_MODEL_TYPES,
} from './io/selectivity-provider.js';
export type {
  SelectivityMap,
  SelectivityModelType,
  RegularSelectivityParams,
  HistogramBin,
  HistogramSelectivityParams,
  ParametricNormalSelectivityParams,
  AttributeSelectivityConfig,
  EntitySelectivityConfig,
  SelectivityRefreshStrategy,
  SelectivityMapProviderOptions,
} from './io/selectivity-provider.js';

// Analyzer layer – resolver static analyzer
export {
  ResolverAnalyzer,
  RegexAnalysisStrategy,
} from './analyzer/index.js';
export type {
  ParsedResultEdge,
  ParsedPruneEdge,
  ResolverParseResult,
  AnalysisStrategy,
} from './analyzer/index.js';

// Planner layer – schema hydration orchestrator & query planner
export { hydrateSchemaGraph, HydrationValidationError } from './planner/schema-hydrator.js';
export type { HydratorOptions, ResolverFileMap } from './planner/schema-hydrator.js';
export { QueryPlanner } from './planner/query-planner.js';
export type { QueryPlannerOptions } from './planner/query-planner.js';
export type { ExecutionPlan, ExecutionNode } from './planner/types.js';
export * from './planner/non-greedy/index.js';

// Selectivity layer – selectivity factor calculation & strategy registry
export {
  selectivityStrategyRegistry,
  SelectivityStrategyRegistry,
  calculateNodeSelectivity,
  calculatePathCardinalities,
} from './selectivity/index.js';
export type {
  SelectivityStrategy,
} from './selectivity/index.js';

// Gateway layer – URL query decoding
export {
  GatewayQueryDecoder,
} from './gateway/index.js';
export type {
  GatewayDecoderOptions,
} from './gateway/index.js';

// Resolver layer – context execution wrappers & execution engine
export {
  ResolverContext,
  ExecutionEngine,
} from './resolver/index.js';
export type {
  ExecutionEngineOptions,
  TypeTolerance,
  NodeRuntimeTelemetry,
  ExecutionSnapshot,
  ExecutionReport,
} from './resolver/index.js';

// Validator layer – type validation pipeline
export {
  TypeValidator,
} from './validator/index.js';
export type {
  ValidatorFn,
  ValidatorsRegistry,
} from './validator/index.js';

// Stitcher layer – bottom-up reference-swap stitching
export {
  StitchingEngine,
} from './stitcher/index.js';

// Client layer – unified engine entry orchestrator
export {
  SpanQLClient,
} from './client.js';
export type {
  SpanQLClientConfig,
} from './client.js';
