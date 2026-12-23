import type { ExecutionPlan } from '../planner/types.js';
import type { ValidatorsRegistry } from '../validator/type-validator.js';

export type TypeTolerance = 'weak' | 'strong';

/**
 * Configuration options for the query execution engine.
 */
export interface ExecutionEngineOptions {
  /**
   * The type tolerance mode of the engine:
   * - 'strong': Performs strict type validation in the execution phase immediately after each resolver settles.
   *             Aborts the request early on type mismatch.
   * - 'weak': Bypasses early type validation during active execution. Left to the downstream stitching/packaging engine.
   */
  typeTolerance?: TypeTolerance;
  /** Optional custom type validators to merge into the registry. */
  customValidators?: ValidatorsRegistry;
  /** Retry times for each resolver to consider that its execution failed. Default: 1. */
  retry?: number;
  /** Delay in milliseconds between each retry attempt. Default: 50ms. */
  backoff?: number;
}

/**
 * High-precision metadata tracked during the live request cycle.
 */
export interface NodeRuntimeTelemetry {
  node_id: number;
  status: 'SETTLED' | 'PRUNED';
  pruned_by_node_id: number | null;
  /** High-precision timestamps (ms) used to calculate queue latency and engine lag */
  queued_at_ms: number;
  executed_at_ms: number;
  settled_at_ms: number;
  /** Post-modifier payload size returned by the query adapter */
  records_count: number;
  /** Pre-modifier raw DB/store record count captured before gateway CEL _filter / _limit */
  raw_records_count?: number;
  /** Number of dynamic IDs injected into the SQL/NoSQL IN-clause filter */
  inbound_filter_keys_count: number;
}

/**
 * An isolated snapshot representing a single complete request sequence.
 */
export interface ExecutionSnapshot {
  snapshot_id: string;
  total_execution_time_ms: number;
  node_metrics: NodeRuntimeTelemetry[];
}

/**
 * The final execution report payload generated at the end of the query loop.
 */
export interface ExecutionReport {
  /** Map of query node node_id to resolved payloads (unstitched) */
  data: Record<number, any[]>;
  /** The static plan array produced by the compiler */
  plan: ExecutionPlan;
  /** The exact runtime telemetry metrics used by the CLI performance advisor */
  snapshot: ExecutionSnapshot;
}
