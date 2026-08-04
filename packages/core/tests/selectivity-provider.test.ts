import { join, resolve } from 'node:path';
import { mkdir, writeFile, rm } from 'node:fs/promises';
import { fileURLToPath } from 'node:url';
import { loadSchemaGraph } from '../src/io/schema-loader.js';
import {
  SelectivityMapProvider,
  ScriptRefreshStrategy,
  validateSelectivityMap,
  SelectivityValidationError,
  SelectivityMap,
} from '../src/io/selectivity-provider.js';

const __dirname = fileURLToPath(new URL('.', import.meta.url));
const FIXTURE_DIR = resolve(__dirname, 'fixtures', 'selectivity');

const MINIMAL_SCHEMA_YAML = `
book:
  book_id: ID
  title: string
author:
  author_id: ID
  name: string
`.trim();

const VALID_SF_MAP: SelectivityMap = {
  book: {
    total_rows: 14350,
    attributes: {
      title: {
        type: 'uniform',
        params: {
          sf: 0.2,
        },
      },
    },
  },
  author: {
    total_rows: 500,
    attributes: {
      name: {
        type: 'discrete',
        params: {
          John: 0.05,
          Bob: 0.95,
        },
      },
    },
  },
};

describe('SelectivityMapProvider & Validation', () => {
  let providerInstance: SelectivityMapProvider | null = null;

  beforeAll(async () => {
    await mkdir(FIXTURE_DIR, { recursive: true });
  });

  afterAll(async () => {
    await rm(FIXTURE_DIR, { recursive: true, force: true });
  });

  afterEach(() => {
    if (providerInstance) {
      providerInstance.close();
      providerInstance = null;
    }
  });

  // ---------------------------------------------------------------------------
  // Validation Tests
  // ---------------------------------------------------------------------------
  describe('validateSelectivityMap', () => {
    it('passes for a fully valid map', () => {
      expect(() => validateSelectivityMap(VALID_SF_MAP)).not.toThrow();
    });

    it('throws if map is not an object', () => {
      expect(() => validateSelectivityMap(null)).toThrow(SelectivityValidationError);
      expect(() => validateSelectivityMap('string')).toThrow(SelectivityValidationError);
    });

    it('throws if a schema node is missing and schemaGraph is provided', async () => {
      const schemaPath = join(FIXTURE_DIR, 'schema.yml');
      await writeFile(schemaPath, MINIMAL_SCHEMA_YAML, 'utf-8');
      const graph = await loadSchemaGraph({ schemaPath });

      const incompleteMap = {
        book: VALID_SF_MAP.book,
        // author is missing
      };

      expect(() => validateSelectivityMap(incompleteMap, graph)).toThrow(
        /Entity "author" defined in schema is missing/
      );
    });

    it('throws if total_rows is negative', () => {
      const invalidMap = {
        book: {
          total_rows: -1,
          attributes: {},
        },
      };
      expect(() => validateSelectivityMap(invalidMap)).toThrow(
        /must have a non-negative "total_rows" cardinality/
      );
    });

    it('throws if type is invalid', () => {
      const invalidMap = {
        book: {
          total_rows: 100,
          attributes: {
            title: {
              type: 'unknown-model',
              params: {},
            },
          },
        },
      };
      expect(() => validateSelectivityMap(invalidMap)).toThrow(
        /has invalid selectivity model type "unknown-model"/
      );
    });

    it('validates uniform model params', () => {
      const invalidMap = {
        book: {
          total_rows: 100,
          attributes: {
            title: {
              type: 'uniform',
              params: {
                sf: -0.5, // invalid negative
              },
            },
          },
        },
      };
      expect(() => validateSelectivityMap(invalidMap)).toThrow(
        /Uniform strategy "sf" parameter must be a number between 0 and 1/
      );
    });

    it('validates histogram model params', () => {
      const invalidMap = {
        book: {
          total_rows: 100,
          attributes: {
            price: {
              type: 'equi-depth-histogram',
              params: {
                bins: [
                  { min: 100, max: 50, count: 10 }, // min > max
                ],
              },
            },
          },
        },
      };
      expect(() => validateSelectivityMap(invalidMap)).toThrow(
        /has "min" > "max"/
      );
    });

    it('validates GMM model params', () => {
      const invalidMap = {
        book: {
          total_rows: 100,
          attributes: {
            sales: {
              type: 'multi-gaussian-mixture',
              params: {
                mean: 10,
                variance: -5, // negative variance
              },
            },
          },
        },
      };
      expect(() => validateSelectivityMap(invalidMap)).toThrow(
        /has negative variance/
      );
    });
  });

  // ---------------------------------------------------------------------------
  // Provider Caching & Initialization Tests
  // ---------------------------------------------------------------------------
  describe('SelectivityMapProvider Caching', () => {
    it('initializes and caches map in memory without repeated disk reads', async () => {
      const mapPath = join(FIXTURE_DIR, 'sf_map.json');
      await writeFile(mapPath, JSON.stringify(VALID_SF_MAP), 'utf-8');

      providerInstance = new SelectivityMapProvider({ mapPath });

      // getMap before initialize throws
      expect(() => providerInstance!.getMap()).toThrow(/has not been initialized/);

      await providerInstance.initialize();
      expect(providerInstance.getMap()).toEqual(VALID_SF_MAP);

      // Mutate file on disk; getMap should still return cached map
      await writeFile(mapPath, JSON.stringify({}), 'utf-8');
      expect(providerInstance.getMap()).toEqual(VALID_SF_MAP);

      providerInstance.close();
      providerInstance = null;
    });
  });

  // ---------------------------------------------------------------------------
  // Refresh Integration Tests
  // ---------------------------------------------------------------------------
  describe('Asynchronous Refresh Strategy', () => {
    it('runs refresh script and triggers update asynchronously', async () => {
      const mapPath = join(FIXTURE_DIR, 'sf_map_refresh.json');
      await writeFile(mapPath, JSON.stringify(VALID_SF_MAP), 'utf-8');

      // Create a refresh script that updates book total_rows to 99999
      const scriptPath = join(FIXTURE_DIR, 'refresh_script.js');
      const updatedMap = {
        ...VALID_SF_MAP,
        book: {
          ...VALID_SF_MAP.book,
          total_rows: 99999,
        },
      };
      await writeFile(
        scriptPath,
        `
        import fs from 'node:fs';
        fs.writeFileSync('${mapPath.replace(/\\/g, '\\\\')}', JSON.stringify(${JSON.stringify(updatedMap)}));
        `,
        'utf-8'
      );

      const strategy = new ScriptRefreshStrategy(scriptPath);
      providerInstance = new SelectivityMapProvider({
        mapPath,
        refreshStrategy: strategy,
        refreshIntervalMs: 500, // 500ms
      });

      await providerInstance.initialize();
      expect(providerInstance.getMap().book.total_rows).toBe(14350);

      // Wait for refresh interval to trigger
      await new Promise((resolve) => setTimeout(resolve, 850));

      expect(providerInstance.getMap().book.total_rows).toBe(99999);
      providerInstance.close();
      providerInstance = null;
    });

    it('performs direct file reload when refreshStrategy is omitted', async () => {
      const mapPath = join(FIXTURE_DIR, 'sf_map_direct.json');
      await writeFile(mapPath, JSON.stringify(VALID_SF_MAP), 'utf-8');

      providerInstance = new SelectivityMapProvider({
        mapPath,
        refreshIntervalMs: 200,
      });

      await providerInstance.initialize();
      expect(providerInstance.getMap().book.total_rows).toBe(14350);

      // Modify the file on disk directly
      const updatedMap = {
        ...VALID_SF_MAP,
        book: {
          ...VALID_SF_MAP.book,
          total_rows: 88888,
        },
      };
      await writeFile(mapPath, JSON.stringify(updatedMap), 'utf-8');

      // Wait for refresh interval
      await new Promise((resolve) => setTimeout(resolve, 350));

      expect(providerInstance.getMap().book.total_rows).toBe(88888);
      providerInstance.close();
      providerInstance = null;
    });

    it('retains last valid map and retries with backoff if reload fails', async () => {
      const mapPath = join(FIXTURE_DIR, 'sf_map_err.json');
      await writeFile(mapPath, JSON.stringify(VALID_SF_MAP), 'utf-8');

      providerInstance = new SelectivityMapProvider({
        mapPath,
        refreshIntervalMs: 200,
      });

      await providerInstance.initialize();
      expect(providerInstance.getMap().book.total_rows).toBe(14350);

      // Write invalid/corrupt JSON content to disk
      await writeFile(mapPath, 'invalid-json-{::}', 'utf-8');

      // Wait 350ms (interval fires)
      await new Promise((resolve) => setTimeout(resolve, 350));

      // Map should still return the last valid version (14350 total rows)
      expect(providerInstance.getMap().book.total_rows).toBe(14350);

      // Overwrite with a valid map again
      const restoredMap = {
        ...VALID_SF_MAP,
        book: {
          ...VALID_SF_MAP.book,
          total_rows: 77777,
        },
      };
      await writeFile(mapPath, JSON.stringify(restoredMap), 'utf-8');

      // Wait 350ms for backoff / next interval to fire and recover
      await new Promise((resolve) => setTimeout(resolve, 350));

      expect(providerInstance.getMap().book.total_rows).toBe(77777);

      providerInstance.close();
      providerInstance = null;
    });
  });
});
