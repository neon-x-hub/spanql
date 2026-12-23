import { readFileSync } from 'node:fs';
import { dirname, join } from 'node:path';
import { DatabaseSync } from 'node:sqlite';
import { fileURLToPath } from 'node:url';
import { GNSRegistry, type QueryNode, type SchemaConfigMap, type SchemaGraph } from '@spanql/ql-lib';
import { SpanQLBrowserClient } from '@spanql/client';
import {
  AdaptiveQueryPlanner,
  ExecutionEngine,
  GatewayQueryDecoder,
  QueryPlanner,
  StitchingEngine,
  hydrateSchemaGraph,
  type CounterfactualWeights,
  type ResolverContext,
  type SelectivityMap,
} from '../../packages/core/dist/src/index.js';

const __dirname = dirname(fileURLToPath(import.meta.url));
const WEIGHTS_ORIG = join(__dirname, '..', '..', 'ml', 'artifacts', 'counterfactual_weights_platt.json');

const WIDE_SCHEMA_YAML = `
organization:
  id: ID
  name: string
  bio: string
  sector: string
  projects: [project]

project:
  id: ID
  code: string
  organization: organization
`;

function collectSettledBytes(n: QueryNode, m: Map<number, number>) {
  if (n.status === 'SETTLED' && Array.isArray(n.results)) {
    m.set(n.node_id, Buffer.byteLength(JSON.stringify(n.results), 'utf8'));
  }
  n.children?.forEach((c) => collectSettledBytes(c, m));
}

function canonicalNormalize(val: any): any {
  if (Array.isArray(val)) {
    return val.map(canonicalNormalize).sort((a, b) => JSON.stringify(a).localeCompare(JSON.stringify(b)));
  }
  if (val && typeof val === 'object') {
    const out: Record<string, any> = {};
    for (const k of Object.keys(val).sort()) {
      if (val[k] !== undefined) out[k] = canonicalNormalize(val[k]);
    }
    return out;
  }
  return val;
}

async function main() {
  const db = new DatabaseSync(':memory:');
  db.exec(`
    CREATE TABLE organizations (id TEXT PRIMARY KEY, name TEXT, bio TEXT, sector TEXT);
    CREATE TABLE projects (id TEXT PRIMARY KEY, code TEXT, org_id TEXT);
    CREATE INDEX idx_org_sector ON organizations(sector);
    CREATE INDEX idx_proj_org ON projects(org_id);
  `);
  const wideBio = 'X'.repeat(1850);
  db.exec('BEGIN;');
  const insOrg = db.prepare('INSERT INTO organizations VALUES (?, ?, ?, ?)');
  const insProj = db.prepare('INSERT INTO projects VALUES (?, ?, ?)');
  for (let i = 1; i <= 300; i++) {
    const sector = i <= 60 ? 'biotech' : 'retail';
    insOrg.run(`o${i}`, `Org_${i}`, `${wideBio}_${i}`, sector);
    for (let j = 1; j <= 10; j++) {
      const pid = (i - 1) * 10 + j;
      insProj.run(`p${pid}`, `C${pid % 20}`, `o${i}`);
    }
  }
  db.exec('COMMIT;');

  let dbBytesRead = 0;
  let sqlQueries = 0;
  const runSql = (sql: string, params: string[] = []) => {
    const rows = db.prepare(sql).all(...params) as Record<string, any>[];
    sqlQueries += 1;
    dbBytesRead += Buffer.byteLength(JSON.stringify(rows), 'utf8');
    return rows;
  };

  const resolvers = {
    organization: async (ctx: ResolverContext) => {
      const secParam = ctx.params()?.sector;
      const sec = secParam?.set ? (secParam.op?.params?.[0] as string | undefined) : undefined;
      let pruneProj = false;
      let settledProj: any[] | null = null;
      if (ctx.hasChild('projects')) {
        const { code } = ctx.child('projects').params();
        void code;
        if (ctx.child('projects').status === 'PRUNED') pruneProj = true;
        else if (ctx.child('projects').status === 'SETTLED') settledProj = ctx.child('projects').results();
      }
      if (pruneProj) {
        const sql = sec
          ? `SELECT o.id as oid, o.name, o.bio, o.sector, p.id as pid, p.code, p.org_id FROM organizations o LEFT JOIN projects p ON p.org_id = o.id WHERE o.sector = ?`
          : `SELECT o.id as oid, o.name, o.bio, o.sector, p.id as pid, p.code, p.org_id FROM organizations o LEFT JOIN projects p ON p.org_id = o.id`;
        const rows = runSql(sql, sec ? [sec] : []);
        const map = new Map<string, any>();
        for (const r of rows) {
          let o = map.get(r.oid);
          if (!o) {
            o = { id: r.oid, name: r.name, bio: r.bio, sector: r.sector, projects: [] };
            map.set(r.oid, o);
          }
          if (r.pid) o.projects.push({ id: r.pid, code: r.code, organization: r.org_id });
        }
        return [...map.values()];
      }
      let orgs: Record<string, any>[];
      if (settledProj) {
        const oids = [...new Set(settledProj.map((p) => p.organization).filter(Boolean))];
        if (!oids.length) return [];
        const ph = oids.map(() => '?').join(',');
        orgs = sec
          ? runSql(`SELECT * FROM organizations WHERE id IN (${ph}) AND sector = ?`, [...oids, sec])
          : runSql(`SELECT * FROM organizations WHERE id IN (${ph})`, oids);
        const byOrg = new Map<string, string[]>();
        for (const p of settledProj) {
          if (!byOrg.has(p.organization)) byOrg.set(p.organization, []);
          byOrg.get(p.organization)!.push(p.id);
        }
        return orgs.map((o) => ({ ...o, projects: byOrg.get(o.id) ?? [] }));
      }
      orgs = sec
        ? runSql('SELECT * FROM organizations WHERE sector = ?', [sec])
        : runSql('SELECT * FROM organizations');
      const fkRows = orgs.length
        ? runSql(`SELECT id, org_id FROM projects WHERE org_id IN (${orgs.map(() => '?').join(',')})`, orgs.map((o) => o.id))
        : [];
      const fks = new Map<string, string[]>();
      for (const f of fkRows) {
        if (!fks.has(f.org_id)) fks.set(f.org_id, []);
        fks.get(f.org_id)!.push(f.id);
      }
      return orgs.map((o) => ({ ...o, projects: fks.get(o.id) ?? [] }));
    },
    project: async (ctx: ResolverContext) => {
      if (ctx.activePath === 'organization.projects' && ctx.parent('organization.projects').status === 'SETTLED') {
        const parents = ctx.parent('organization.projects').results() ?? [];
        const pids = parents.map((p: any) => p.id);
        if (!pids.length) return [];
        const rows = runSql(`SELECT * FROM projects WHERE org_id IN (${pids.map(() => '?').join(',')})`, pids);
        return rows.map((r) => ({ id: r.id, code: r.code, organization: r.org_id }));
      }
      return runSql('SELECT * FROM projects').map((r) => ({ id: r.id, code: r.code, organization: r.org_id }));
    },
  };

  const { writeFileSync, unlinkSync } = await import('node:fs');
  const tmpYaml = join(__dirname, '..', 'results', '_tmp_wide_schema.yaml');
  writeFileSync(tmpYaml, WIDE_SCHEMA_YAML, 'utf-8');
  const schemaGraph: SchemaGraph = await hydrateSchemaGraph({ schemaPath: tmpYaml, resolverFuncs: resolvers });
  unlinkSync(tmpYaml);

  const schemaCfg: SchemaConfigMap = {
    organization: { id: 'ID', name: 'string', bio: 'string', sector: 'string', projects: ['project'] },
    project: { id: 'ID', code: 'string', organization: 'organization' },
  };
  const sfMap: SelectivityMap = {
    organization: {
      total_rows: 300,
      attributes: {
        sector: { type: 'categorical', params: { probabilities: { biotech: 0.2, retail: 0.8 } } },
        projects: { type: 'uniform-branching-factor', params: { avg_list_size: 10 } },
      },
    },
    project: { total_rows: 3000, attributes: {} },
  };

  const gns = new GNSRegistry(schemaCfg, { rootContextIds: { organization: 1, project: 2 } });
  const browser = new SpanQLBrowserClient({ endpoint: 'http://wide.local/spanql', schema: schemaCfg });
  const decoder = new GatewayQueryDecoder({ gns, schemaGraph });
  const engine = new ExecutionEngine({ typeTolerance: 'strong' });
  const stitcher = new StitchingEngine(schemaGraph);
  const greedy = new QueryPlanner({ schemaGraph, sfMap });

  const queryDsl = `organization:\n  id\n  name\n  bio\n  sector: "biotech"\n  projects:\n    id\n    code`;
  const enc = browser.encodeQueryParams(queryDsl);

  const wOrig = JSON.parse(readFileSync(WEIGHTS_ORIG, 'utf-8')) as CounterfactualWeights;
  const storeMap = { organization: 'sqlite', project: 'sqlite' };

  const mkAdaptive = (strategy: 'analytical_linear' | 'learned_zeroshot', w?: CounterfactualWeights) =>
    new AdaptiveQueryPlanner({
      schemaGraph,
      strategy,
      sfMap,
      greedySfMap: sfMap,
      useSfmpFeatures: true,
      counterfactualWeights: w,
      bypassSafetyGate: true,
      defaultSla: { mode: 'balanced', ioWeightLambda: 0.0005 },
      profilerOptions: { warmupSamplesPerEntity: 2, explicitStoreMap: storeMap },
      banditOptions: { algorithm: 'none' },
    });

  const planners = [
    { name: 'AnalyticalLinear', p: mkAdaptive('analytical_linear') },
    { name: 'CounterfactualNet', p: mkAdaptive('learned_zeroshot', wOrig) },
  ];

  // Warmup
  for (const { p } of planners) {
    for (let i = 0; i < 4; i++) {
      const r = decoder.decodeRequest(enc);
      const pr = p.generatePlan(r);
      const t0 = performance.now();
      const rep = await engine.execute(r, pr.chosen.plan, resolvers, schemaGraph);
      const bm = new Map<number, number>();
      collectSettledBytes(r, bm);
      const st0 = performance.now();
      stitcher.stitch(r);
      p.observeExecution(r, rep, pr, { stitchMs: performance.now() - st0, perNodeDbBytes: bm });
    }
  }

  console.log('\n=== Wide-Parent 1:N SQLite Overfetch Check (1,850B org x 10 projects) ===');
  dbBytesRead = 0; sqlQueries = 0;
  const rg = decoder.decodeRequest(enc);
  const pg = greedy.generatePlan(rg);
  const t0g = performance.now();
  await engine.execute(rg, pg, resolvers, schemaGraph);
  const gData = JSON.stringify(canonicalNormalize(stitcher.stitch(rg)));
  const gMs = performance.now() - t0g;
  console.log(`Greedy          => modes=[PRUNE_JOIN], ms=${gMs.toFixed(2)}, KB=${(dbBytesRead / 1024).toFixed(1)}, sql=${sqlQueries}`);

  for (const { name, p } of planners) {
    dbBytesRead = 0; sqlQueries = 0;
    const rn = decoder.decodeRequest(enc);
    const pr = p.generatePlan(rn);
    const t0 = performance.now();
    await engine.execute(rn, pr.chosen.plan, resolvers, schemaGraph);
    const nData = JSON.stringify(canonicalNormalize(stitcher.stitch(rn)));
    const ms = performance.now() - t0;
    const isParity = nData === gData;
    if (!isParity) {
      const ga = JSON.parse(gData);
      const na = JSON.parse(nData);
      console.log('  [DIFF]', { gLen: ga.length, nLen: na.length, g0: { ...ga[0], bio: '...', proj0: ga[0].projects?.[0] }, n0: { ...na[0], bio: '...', proj0: na[0].projects?.[0] } });
    }
    console.log(
      `${name.padEnd(15)} => modes=[${pr.chosen.edgeModes.join(',')}], ms=${ms.toFixed(2)}, KB=${(dbBytesRead / 1024).toFixed(1)}, sql=${sqlQueries}, parity=${isParity}`
    );
  }
  db.close();
}

main().catch((e) => {
  console.error(e);
  process.exit(1);
});
