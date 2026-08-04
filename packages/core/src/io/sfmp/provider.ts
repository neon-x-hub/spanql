import { readFile } from 'node:fs/promises';
import type { SchemaGraph } from '@spanql/ql-lib';
import type { SelectivityMap } from './types.js';
import { validateSelectivityMap } from './validator.js';
import type { SelectivityRefreshStrategy } from './strategies.js';

export interface SelectivityMapProviderOptions {
  /** Path to the JSON selectivity map file on disk. */
  mapPath: string;
  /** Optional refresh strategy. If omitted and refreshIntervalMs is provided, reloads from disk directly. */
  refreshStrategy?: SelectivityRefreshStrategy;
  /** Timeout interval to trigger refreshing the selectivity map. */
  refreshIntervalMs?: number;
}

export class SelectivityMapProvider {
  private map: SelectivityMap | null = null;
  private options: SelectivityMapProviderOptions;
  private timer: any = null;
  private isRefreshing = false;

  constructor(options: SelectivityMapProviderOptions) {
    this.options = options;
  }

  /**
   * Initializes the selectivity map provider by loading the map from disk,
   * validating it, and starting the refresh schedule if interval is configured.
   */
  async initialize(schemaGraph?: SchemaGraph): Promise<void> {
    await this.loadAndValidate(schemaGraph);

    if (this.options.refreshIntervalMs) {
      this.startTimer(this.options.refreshIntervalMs, schemaGraph);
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
      clearTimeout(this.timer);
      this.timer = null;
    }
  }

  private async loadAndValidate(schemaGraph?: SchemaGraph): Promise<void> {
    const content = await readFile(this.options.mapPath, 'utf-8');
    const parsed = JSON.parse(content);
    validateSelectivityMap(parsed, schemaGraph);
    this.map = parsed;
  }

  private startTimer(delayMs: number, schemaGraph?: SchemaGraph): void {
    if (this.timer) {
      clearTimeout(this.timer);
    }

    this.timer = setTimeout(async () => {
      if (this.isRefreshing) return;
      this.isRefreshing = true;

      let nextDelay = this.options.refreshIntervalMs || 1000;

      try {
        let newMap: SelectivityMap;
        if (this.options.refreshStrategy) {
          newMap = await this.options.refreshStrategy.refresh(this.options.mapPath);
        } else {
          // File reload direct fallback
          const content = await readFile(this.options.mapPath, 'utf-8');
          newMap = JSON.parse(content);
        }

        validateSelectivityMap(newMap, schemaGraph);
        this.map = newMap;
      } catch (err) {
        process.stderr.write(
          `[spanql/core] Warning: Selectivity map refresh failed. Keeping current map. Error: ${err}\n`
        );
        // Error path: trigger backoff retry after 200ms
        nextDelay = 200;
      } finally {
        this.isRefreshing = false;
        // Schedule next check recursively
        this.startTimer(nextDelay, schemaGraph);
      }
    }, delayMs);

    if (this.timer && this.timer.unref) {
      this.timer.unref();
    }
  }
}
