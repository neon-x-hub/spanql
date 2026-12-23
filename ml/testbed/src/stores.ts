import http from 'node:http';
import { DatabaseSync } from 'node:sqlite';

export interface StoreMetrics {
  queries: number;
  bytesRead: number;
  rowsReturned: number;
  totalQueueWaitMs: number;
  peakConcurrency: number;
  cacheHits: number;
  cacheMisses: number;
}

class AsyncSemaphore {
  private permits: number;
  private active = 0;
  private peak = 0;
  private waitQueue: Array<() => void> = [];

  constructor(maxPermits: number) {
    this.permits = Math.max(1, maxPermits);
  }

  setMaxPermits(maxPermits: number): void {
    this.permits = Math.max(1, maxPermits);
  }

  getActive(): number {
    return this.active;
  }

  getPeak(): number {
    return this.peak;
  }

  resetPeak(): void {
    this.peak = this.active;
  }

  async acquire(): Promise<number> {
    const t0 = performance.now();
    if (this.active < this.permits) {
      this.active += 1;
      if (this.active > this.peak) this.peak = this.active;
      return 0;
    }
    await new Promise<void>((resolve) => this.waitQueue.push(resolve));
    this.active += 1;
    if (this.active > this.peak) this.peak = this.active;
    return performance.now() - t0;
  }

  release(): void {
    this.active = Math.max(0, this.active - 1);
    const next = this.waitQueue.shift();
    if (next) next();
  }
}

const yieldEventLoop = () => new Promise<void>((r) => setImmediate(r));

async function sleep(ms: number): Promise<void> {
  if (ms <= 0) return;
  const target = performance.now() + ms;
  if (ms >= 18) {
    await new Promise<void>((r) => setTimeout(r, Math.floor(ms - 16)));
  }
  while (performance.now() < target) {
    await yieldEventLoop();
  }
}

/**
 * Relational SQLite store guarded by a real bounded async connection pool.
 * Exhibits authentic queuing & lock-contention latency (H1) when concurrent
 * queries exceed poolCap.
 */
export class PooledSqliteStore {
  public readonly db: DatabaseSync;
  private semaphore: AsyncSemaphore;
  private baseDelayMs: number;
  private contentionFactorMs: number;
  private metrics: StoreMetrics = {
    queries: 0,
    bytesRead: 0,
    rowsReturned: 0,
    totalQueueWaitMs: 0,
    peakConcurrency: 0,
    cacheHits: 0,
    cacheMisses: 0,
  };

  constructor(db: DatabaseSync, options: { poolCap?: number; baseDelayMs?: number; contentionFactorMs?: number } = {}) {
    this.db = db;
    this.semaphore = new AsyncSemaphore(options.poolCap ?? 3);
    this.baseDelayMs = options.baseDelayMs ?? 4;
    this.contentionFactorMs = options.contentionFactorMs ?? 2.5;
  }

  setConfig(opts: { poolCap?: number; baseDelayMs?: number; contentionFactorMs?: number }): void {
    if (opts.poolCap !== undefined) this.semaphore.setMaxPermits(opts.poolCap);
    if (opts.baseDelayMs !== undefined) this.baseDelayMs = opts.baseDelayMs;
    if (opts.contentionFactorMs !== undefined) this.contentionFactorMs = opts.contentionFactorMs;
  }

  resetMetrics(): void {
    this.semaphore.resetPeak();
    this.metrics = {
      queries: 0,
      bytesRead: 0,
      rowsReturned: 0,
      totalQueueWaitMs: 0,
      peakConcurrency: 0,
      cacheHits: 0,
      cacheMisses: 0,
    };
  }

  getMetrics(): StoreMetrics {
    return { ...this.metrics, peakConcurrency: this.semaphore.getPeak() };
  }

  async all<T = Record<string, any>>(
    sql: string,
    params: (string | number | null)[] = [],
    options: { extraWorkMs?: number } = {}
  ): Promise<{ rows: T[]; bytes: number; queueWaitMs: number }> {
    const waitMs = await this.semaphore.acquire();
    try {
      const concurrent = this.semaphore.getActive();
      const lockPenalty = concurrent > 1 ? this.contentionFactorMs * Math.pow(concurrent - 1, 1.4) : 0;
      const delay = this.baseDelayMs + lockPenalty + (options.extraWorkMs ?? 0);
      await sleep(delay);

      const stmt = this.db.prepare(sql);
      let rows: T[];
      try {
        rows = stmt.all(...params) as T[];
      } catch (err) {
        console.error('[PooledSqliteStore SQL Error]', sql, 'PARAMS:', JSON.stringify(params));
        throw err;
      }
      const bytes = Buffer.byteLength(JSON.stringify(rows), 'utf8');

      this.metrics.queries += 1;
      this.metrics.bytesRead += bytes;
      this.metrics.rowsReturned += rows.length;
      this.metrics.totalQueueWaitMs += waitMs;
      return { rows, bytes, queueWaitMs: waitMs };
    } finally {
      this.semaphore.release();
    }
  }
}

/**
 * In-memory LRU Cache backed by a PooledSqliteStore on cache misses.
 * Models H4 cache-hit coupling when hot vs cold predicates shift hit rate.
 */
export class LruCacheStore {
  private cache = new Map<string, any[]>();
  private readonly maxEntries: number;
  private readonly backing: PooledSqliteStore;
  private hitDelayMs: number;
  private metrics: StoreMetrics = {
    queries: 0,
    bytesRead: 0,
    rowsReturned: 0,
    totalQueueWaitMs: 0,
    peakConcurrency: 0,
    cacheHits: 0,
    cacheMisses: 0,
  };

  constructor(backing: PooledSqliteStore, options: { maxEntries?: number; hitDelayMs?: number } = {}) {
    this.backing = backing;
    this.maxEntries = options.maxEntries ?? 256;
    this.hitDelayMs = options.hitDelayMs ?? 0.5;
  }

  flush(): void {
    this.cache.clear();
  }

  resetMetrics(): void {
    this.metrics = {
      queries: 0,
      bytesRead: 0,
      rowsReturned: 0,
      totalQueueWaitMs: 0,
      peakConcurrency: 0,
      cacheHits: 0,
      cacheMisses: 0,
    };
  }

  getMetrics(): StoreMetrics {
    return { ...this.metrics };
  }

  async queryCached<T = Record<string, any>>(
    cacheKey: string,
    sql: string,
    params: (string | number | null)[] = []
  ): Promise<{ rows: T[]; bytes: number; hit: boolean }> {
    this.metrics.queries += 1;
    const existing = this.cache.get(cacheKey);
    if (existing !== undefined) {
      await sleep(this.hitDelayMs);
      // LRU refresh
      this.cache.delete(cacheKey);
      this.cache.set(cacheKey, existing);
      const bytes = Buffer.byteLength(JSON.stringify(existing), 'utf8');
      this.metrics.cacheHits += 1;
      this.metrics.bytesRead += Math.round(bytes * 0.25); // cache bandwidth weight
      this.metrics.rowsReturned += existing.length;
      return { rows: existing as T[], bytes, hit: true };
    }

    this.metrics.cacheMisses += 1;
    const res = await this.backing.all<T>(sql, params);
    if (this.cache.size >= this.maxEntries) {
      const oldest = this.cache.keys().next().value;
      if (oldest) this.cache.delete(oldest);
    }
    this.cache.set(cacheKey, res.rows);
    this.metrics.bytesRead += res.bytes;
    this.metrics.rowsReturned += res.rows.length;
    this.metrics.totalQueueWaitMs += res.queueWaitMs;
    return { rows: res.rows, bytes: res.bytes, hit: false };
  }
}

/**
 * Real loopback HTTP/JSON microservice store with bounded worker queue.
 * Exercises genuine TCP/HTTP serialization and head-of-line socket queuing.
 */
export class RealHttpMicroserviceStore {
  private server: http.Server | null = null;
  private port = 0;
  private semaphore: AsyncSemaphore;
  private baseLatencyMs: number;
  private perKeyMs: number;
  private backingDb: DatabaseSync;
  private metrics: StoreMetrics = {
    queries: 0,
    bytesRead: 0,
    rowsReturned: 0,
    totalQueueWaitMs: 0,
    peakConcurrency: 0,
    cacheHits: 0,
    cacheMisses: 0,
  };

  constructor(
    backingDb: DatabaseSync,
    options: { maxWorkers?: number; baseLatencyMs?: number; perKeyMs?: number } = {}
  ) {
    this.backingDb = backingDb;
    this.semaphore = new AsyncSemaphore(options.maxWorkers ?? 2);
    this.baseLatencyMs = options.baseLatencyMs ?? 24;
    this.perKeyMs = options.perKeyMs ?? 0.08;
  }

  setConfig(opts: { maxWorkers?: number; baseLatencyMs?: number; perKeyMs?: number }): void {
    if (opts.maxWorkers !== undefined) this.semaphore.setMaxPermits(opts.maxWorkers);
    if (opts.baseLatencyMs !== undefined) this.baseLatencyMs = opts.baseLatencyMs;
    if (opts.perKeyMs !== undefined) this.perKeyMs = opts.perKeyMs;
  }

  async start(): Promise<void> {
    if (this.server) return;
    this.server = http.createServer(async (req, res) => {
      if (req.method !== 'POST') {
        res.writeHead(405);
        res.end();
        return;
      }
      const chunks: Buffer[] = [];
      for await (const chunk of req) chunks.push(chunk as Buffer);
      const body = JSON.parse(Buffer.concat(chunks).toString('utf-8')) as {
        sql: string;
        params: (string | number | null)[];
        keyCount: number;
      };

      const waitMs = await this.semaphore.acquire();
      try {
        const delay = this.baseLatencyMs + this.perKeyMs * Math.max(0, body.keyCount);
        await sleep(delay);
        const rows = this.backingDb.prepare(body.sql).all(...body.params);
        const payload = JSON.stringify({ rows, waitMs });
        res.writeHead(200, { 'Content-Type': 'application/json' });
        res.end(payload);
      } catch (err: any) {
        res.writeHead(500, { 'Content-Type': 'application/json' });
        res.end(JSON.stringify({ error: err?.message ?? 'error' }));
      } finally {
        this.semaphore.release();
      }
    });

    await new Promise<void>((resolve) => {
      this.server!.listen(0, '127.0.0.1', () => {
        const addr = this.server!.address();
        if (addr && typeof addr !== 'string') this.port = addr.port;
        resolve();
      });
    });
  }

  async stop(): Promise<void> {
    if (!this.server) return;
    await new Promise<void>((resolve) => this.server!.close(() => resolve()));
    this.server = null;
  }

  resetMetrics(): void {
    this.semaphore.resetPeak();
    this.metrics = {
      queries: 0,
      bytesRead: 0,
      rowsReturned: 0,
      totalQueueWaitMs: 0,
      peakConcurrency: 0,
      cacheHits: 0,
      cacheMisses: 0,
    };
  }

  getMetrics(): StoreMetrics {
    return { ...this.metrics, peakConcurrency: this.semaphore.getPeak() };
  }

  async query<T = Record<string, any>>(
    sql: string,
    params: (string | number | null)[] = [],
    keyCount = 0
  ): Promise<{ rows: T[]; bytes: number; queueWaitMs: number }> {
    const resp = await fetch(`http://127.0.0.1:${this.port}/query`, {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify({ sql, params, keyCount }),
    });
    if (!resp.ok) {
      throw new Error(`HTTP microservice error: ${resp.status}`);
    }
    const text = await resp.text();
    const bytes = Buffer.byteLength(text, 'utf8');
    const parsed = JSON.parse(text) as { rows: T[]; waitMs: number };

    this.metrics.queries += 1;
    this.metrics.bytesRead += bytes;
    this.metrics.rowsReturned += parsed.rows.length;
    this.metrics.totalQueueWaitMs += parsed.waitMs;
    return { rows: parsed.rows, bytes, queueWaitMs: parsed.waitMs };
  }
}
