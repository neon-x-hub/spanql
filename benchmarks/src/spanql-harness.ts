import { mkdtempSync, rmSync, writeFileSync } from 'node:fs';
import { tmpdir } from 'node:os';
import { join } from 'node:path';
import { SpanQLBrowserClient } from '@spanql/client';
import { SpanQLClient, type ExecutionReport, type SelectivityMap } from '../../packages/core/dist/src/index.js';
import type { TrackedDatabase } from './db.js';
import { SCHEMA_CONFIG, SCHEMA_YAML_PATH } from './schema.js';
import { createSpanQLResolvers, type SpanQLProfileName } from './spanql-profiles.js';

export interface SpanQLRunnerInstance {
  profile: SpanQLProfileName;
  withStats: boolean;
  server: SpanQLClient;
  browser: SpanQLBrowserClient;
  encode: (dslQuery: string) => { r: string; q: string; p: string; wireBytes: number };
  executeEncoded: (params: { r: string; q: string; p: string }) => Promise<ExecutionReport>;
  close: () => void;
}

export async function createSpanQLRunner(opts: {
  db: TrackedDatabase;
  profile: SpanQLProfileName;
  sfMap: SelectivityMap | null;
}): Promise<SpanQLRunnerInstance> {
  const { db, profile, sfMap } = opts;
  let tempDir: string | null = null;
  let statsFile: string | undefined;

  if (sfMap) {
    tempDir = mkdtempSync(join(tmpdir(), 'spanql-bench-'));
    statsFile = join(tempDir, 'stats.json');
    writeFileSync(statsFile, JSON.stringify(sfMap), 'utf-8');
  }

  const server = new SpanQLClient({
    schema: { file: SCHEMA_YAML_PATH },
    typing: { tolerance: 'strong' },
    resolvers: {
      retry: 1,
      backoff: 0,
      funcs: createSpanQLResolvers(db, profile),
    },
    selectivity: statsFile ? { file: statsFile } : undefined,
  });

  await server.init();

  const browser = new SpanQLBrowserClient({
    endpoint: 'http://benchmark.local/spanql',
    schema: SCHEMA_CONFIG,
  });

  return {
    profile,
    withStats: Boolean(sfMap),
    server,
    browser,
    encode(dslQuery: string) {
      const encoded = browser.encodeQueryParams(dslQuery);
      const wireStr = `?r=${encoded.r}&q=${encoded.q}&p=${encoded.p}`;
      return {
        ...encoded,
        wireBytes: Buffer.byteLength(wireStr, 'utf8'),
      };
    },
    async executeEncoded(params: { r: string; q: string; p: string }) {
      return server.query(params);
    },
    close() {
      server.close();
      if (tempDir) {
        rmSync(tempDir, { recursive: true, force: true });
      }
    },
  };
}
