import { readFile } from 'node:fs/promises';
import { load as loadYaml } from 'js-yaml';
import { GNSRegistry, validateSchemaConfig } from '@spanql/ql-lib';
import type { QueryNode, SchemaGraph } from '@spanql/ql-lib';
import { GatewayQueryDecoder } from './gateway/query-decoder.js';
import { SelectivityMapProvider } from './io/selectivity-provider.js';
import { hydrateSchemaGraph } from './planner/schema-hydrator.js';
import { QueryPlanner } from './planner/query-planner.js';
import { ExecutionEngine } from './resolver/execution-engine.js';
import { StitchingEngine } from './stitcher/stitching-engine.js';
import type { ResolverContext } from './resolver/resolver-context.js';
import type { ExecutionReport } from './resolver/types.js';
import type { ValidatorFn } from './validator/type-validator.js';

/**
 * Structured configuration options for the SpanQL Client orchestrator.
 */
export interface SpanQLClientConfig {
  /** Schema options. */
  schema: {
    /** Absolute or process-relative path to the YAML schema file. */
    file: string;
  };
  /** Type validation settings. */
  typing?: {
    /**
     * Type tolerance mode:
     * - 'strong': performs strict checks after resolver settlement (default).
     * - 'weak': postpones type safety to the stitching/packaging engine.
     */
    tolerance?: 'strong' | 'weak';
    /** Custom type validation functions mapping type names to functions. */
    customs?: Record<string, ValidatorFn>;
  };
  /** Resolver settings. */
  resolvers: {
    /** Retry counts on query failure (default 1). */
    retry?: number;
    /** Backoff delay in milliseconds between retry attempts (default 50ms). */
    backoff?: number;
    /** User-defined resolver functions. */
    funcs: Record<string, (ctx: ResolverContext) => Promise<any[]>>;
  };
  /** Selectivity map settings. */
  selectivity?: {
    /** Path to the JSON selectivity stats map file. */
    file: string;
    /** Optional background file reloading interval in milliseconds. */
    refresh?: number;
  };
}

/**
 * SpanQLClient.
 * The primary unified orchestrator class for SpanQL operations.
 * Coordinates Gateway decoding, hydrated static analysis, Cost-Based compilation, concurrent resolution, and stitching.
 */
export class SpanQLClient {
  private config: SpanQLClientConfig;
  private schemaGraph: SchemaGraph | null = null;
  private decoder: GatewayQueryDecoder | null = null;
  private executionEngine: ExecutionEngine | null = null;
  private stitchingEngine: StitchingEngine | null = null;
  private selectivityProvider: SelectivityMapProvider | null = null;
  private isInitialized = false;

  /**
   * Instantiates the SpanQLClient.
   *
   * @param config - The structured SpanQLClientConfig.
   */
  constructor(config: SpanQLClientConfig) {
    this.config = config;
  }

  /**
   * Initializes the client pipeline:
   * - Parses raw YAML, validates constraints, and constructs the GNS Registry.
   * - Hydrates the schema graph using static analysis of resolver functions.
   * - Compiles the type validator registry and verifies schema types.
   * - Initializes selectivity providers and sets up background reload schedules.
   */
  async init(): Promise<void> {
    if (this.isInitialized) return;

    // 1. Load and parse YAML for GNS Registry compilation
    const rawYaml = await readFile(this.config.schema.file, 'utf-8');
    const rawConfig = loadYaml(rawYaml) as any;
    validateSchemaConfig(rawConfig);

    // Build GNS registry with deterministic 1-based root context IDs
    const rootContextIds: Record<string, number> = {};
    const sortedEntityNames = Object.keys(rawConfig).sort();
    for (let i = 0; i < sortedEntityNames.length; i++) {
      rootContextIds[sortedEntityNames[i]] = i + 1;
    }
    const gns = new GNSRegistry(rawConfig, { rootContextIds });

    // 2. Hydrate the schema graph with direct function analysis
    this.schemaGraph = await hydrateSchemaGraph({
      schemaPath: this.config.schema.file,
      resolverFuncs: this.config.resolvers.funcs,
    });

    // 3. Initialize selectivity statistics provider if configured
    if (this.config.selectivity?.file) {
      this.selectivityProvider = new SelectivityMapProvider({
        mapPath: this.config.selectivity.file,
        refreshIntervalMs: this.config.selectivity.refresh,
      });
      await this.selectivityProvider.initialize(this.schemaGraph);
    }

    // 4. Initialize pipeline engine modules
    this.decoder = new GatewayQueryDecoder({
      gns,
      schemaGraph: this.schemaGraph,
    });
    this.executionEngine = new ExecutionEngine({
      typeTolerance: this.config.typing?.tolerance ?? 'strong',
      customValidators: this.config.typing?.customs,
      retry: this.config.resolvers.retry,
      backoff: this.config.resolvers.backoff,
    });
    this.stitchingEngine = new StitchingEngine(this.schemaGraph);

    this.isInitialized = true;
  }

  /**
   * Process a SpanQL URL query payload.
   * Compiles the dynamic execution plan, resolves resolvers concurrently, and stitches values.
   *
   * @param queryParams - The raw URL request parameters record (holding 'q', 'p', etc.).
   * @returns An ExecutionReport detailing nested records data, compilation plans, and telemetry.
   */
  async query(
    queryParams: Record<string, string | string[] | undefined>
  ): Promise<ExecutionReport> {
    if (!this.isInitialized || !this.schemaGraph || !this.decoder || !this.executionEngine || !this.stitchingEngine) {
      throw new Error('SpanQLClient error: Client has not been initialized. Call init() first.');
    }

    // 1. Decode gateway parameters into AST QueryNode tree
    const rootNode = this.decoder.decodeRequest(queryParams);

    // 2. Extract selectivity map and compile cost-based execution plan
    const sfMap = this.selectivityProvider ? this.selectivityProvider.getMap() : {};
    const planner = new QueryPlanner({
      schemaGraph: this.schemaGraph,
      sfMap,
    });
    const plan = planner.generatePlan(rootNode);

    // 3. Concurrently execute the resolver DAG
    const report = await this.executionEngine.execute(
      rootNode,
      plan,
      this.config.resolvers.funcs,
      this.schemaGraph
    );

    // 4. Merge results bottom-up using the stitching engine
    const nestedData = this.stitchingEngine.stitch(rootNode);

    // Return the report wrapping nested payload
    return {
      data: nestedData,
      plan: report.plan,
      snapshot: report.snapshot,
    };
  }

  /**
   * Cleans up client background timers.
   */
  close(): void {
    if (this.selectivityProvider) {
      this.selectivityProvider.close();
    }
  }
}
