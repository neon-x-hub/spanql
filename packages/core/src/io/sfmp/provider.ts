import { readFile } from 'node:fs/promises';
import type { SchemaGraph } from '@spanql/ql-lib';
import type { SelectivityMap } from './types.js';
import { validateSelectivityMap } from './validator.js';
import type { SelectivityRefreshStrategy } from './strategies.js';

export interface SelectivityMapProviderOptions {
  /** Path to the JSON selectivity map file on disk. */
  mapPath: string;
  /** Optional refresh strategy. If omitted, the map is treated as static. */
  refreshStrategy?: SelectivityRefreshStrategy;
  /** Timeout interval to trigger refreshing the selectivity map. */
  refreshIntervalMs?: number;
}

export class SelectivityMapProvider {
  private map: SelectivityMap | null = null;
  private options: SelectivityMapProviderOptions;
  private timer: NodeJS.Timeout | null = null;
  private isRefreshing = false;

  constructor(options: SelectivityMapProviderOptions) {
    this.options = options;
  }

  /**
   * Initializes the selectivity map provider by loading the map from disk,
   * validating it, and starting the refresh schedule if interval/strategy are configured.
   */
  async initialize(schemaGraph?: SchemaGraph): Promise<void> {
    await this.loadAndValidate(schemaGraph);

    if (this.options.refreshIntervalMs && this.options.refreshStrategy) {
      this.startTimer(schemaGraph);
    }
  }

  /**
   * Retrieves the current selectivity map loaded in memory.
   */
  getMap(): SelectivityMap {
    if (!this.map) {
      throw new Error('SelectivityMapProvider has not been initialized. Call initialize() first.');
    }
    return this.map;
  }

  /**
   * Stops the background refresh timer if running.
   */
  close(): void {
    if (this.timer) {
      clearInterval(this.timer);
      this.timer = null;
    }
  }

  private async loadAndValidate(schemaGraph?: SchemaGraph): Promise<void> {
    const content = await readFile(this.options.mapPath, 'utf-8');
    const parsed = JSON.parse(content);
    validateSelectivityMap(parsed, schemaGraph);
    this.map = parsed;
  }

  private startTimer(schemaGraph?: SchemaGraph): void {
    if (this.timer) {
      clearInterval(this.timer);
    }

    this.timer = setInterval(async () => {
      if (this.isRefreshing) return;
      this.isRefreshing = true;

      try {
        if (this.options.refreshStrategy) {
          const newMap = await this.options.refreshStrategy.refresh(this.options.mapPath);
          validateSelectivityMap(newMap, schemaGraph);
          this.map = newMap;
        }
      } catch (err) {
        process.stderr.write(
          `[spanql/core] Error during selectivity map refresh: ${err}\n`
        );
      } finally {
        this.isRefreshing = false;
      }
    }, this.options.refreshIntervalMs);

    if (this.timer.unref) {
      this.timer.unref();
    }
  }
}
