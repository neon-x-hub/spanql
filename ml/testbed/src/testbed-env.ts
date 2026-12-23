import { DatabaseSync } from 'node:sqlite';
import {
  GNSRegistry,
  parseSchemaConfig,
  type ASTValue,
  type QueryNode,
  type SchemaGraph,
} from '@spanql/ql-lib';
import { SpanQLBrowserClient } from '@spanql/client';
import {
  AdaptiveQueryPlanner,
  ExecutionEngine,
  GatewayQueryDecoder,
  QueryPlanner,
  ResolverContext,
  StitchingEngine,
  buildExecutionPlanFromModes,
  evaluateEdgeModes,
  extractGraphFeatures,
  type AdaptivePlanResult,
  type EdgeActionMode,
  type ExecutionPlan,
  type ExecutionReport,
  type PlannerStrategy,
  type SLAPolicy,
  type SelectivityMap,
  type TreeMLPWeights,
} from '@spanql/core';
import { toSchemaConfigMap, type MultiStoreSchemaSpec, type RelationSpec } from './schema-specs.js';
import { LruCacheStore, PooledSqliteStore, RealHttpMicroserviceStore } from './stores.js';

function createPrng(seed: number): () => number {
  let s = seed >>> 0;
  return () => {
    s += 0x6d2b79f5;
    let t = s;
    t = Math.imul(t ^ (t >>> 15), t | 1);
    t ^= t + Math.imul(t ^ (t >>> 7), t | 61);
    return ((t ^ (t >>> 14)) >>> 0) / 4294967296;
  };
}

function pickWeighted<T>(rng: () => number, items: readonly T[], weights: readonly number[]): T {
  const r = rng();
  let acc = 0;
  for (let i = 0; i < items.length; i++) {
    acc += weights[i];
    if (r <= acc) return items[i];
  }
  return items[items.length - 1];
}

function unwrapId(val: any): string | null {
  if (val === null || val === undefined) return null;
  if (typeof val === 'object') return val.id ? String(val.id) : null;
  return String(val);
}

function extractPrunedOrSettledRecords(ctx: ResolverContext): any[] {
  if (ctx.status === 'SETTLED') return ctx.results() ?? [];
  if (ctx.status !== 'PRUNED') return [];
  const chain: string[] = [ctx.activePath.split('.').pop() ?? ''];
  let pruner: QueryNode | null = ctx.pruned_by;
  while (pruner && pruner.status === 'PRUNED' && pruner.pruned_by) {
    chain.unshift((pruner.activePath ?? '').split('.').pop() ?? '');
    pruner = pruner.pruned_by;
  }
  if (!pruner || pruner.status !== 'SETTLED') return [];
  let records: any[] = pruner.results ?? [];
  for (const key of chain) {
    const next: any[] = [];
    for (const rec of records) {
      const val = rec?.[key];
      if (Array.isArray(val)) next.push(...val);
      else if (val && typeof val === 'object') next.push(val);
    }
    records = next;
  }
  return records;
}
function chunk<T>(arr: readonly T[], size = 400): T[][] {
  const out: T[][] = [];
  for (let i = 0; i < arr.length; i += size) out.push(arr.slice(i, i + size));
  return out;
}

export interface TestbedQuery {
  id: string;
  category: string;
  rootEntity: string;
  dsl: string;
  isSloCritical?: boolean;
  isEqualityOnly?: boolean;
}

export interface RunQueryOutcome {
  strategy: string;
  queryId: string;
  wallMs: number;
  execMs: number;
  stitchMs: number;
  planningMs: number;
  dbBytesRead: number;
  sqlAndHttpCalls: number;
  rowsReturned: number;
  prunedNodes: number;
  totalNodes: number;
  queueWaitMs: number;
  cacheHits: number;
  cacheMisses: number;
  predictedExecMs?: number;
  predictedStitchMs?: number;
  predictedTotalMs?: number;
  predictedDbBytes?: number;
  abstained?: boolean;
  isExploration?: boolean;
  guardrailTriggered?: boolean;
  cacheHit?: boolean;
  epistemicUncertainty?: number;
  planResult?: AdaptivePlanResult;
  report: ExecutionReport;
  rootNode: QueryNode;
  perNodeDbBytes: Map<number, number>;
}

function buildSqlWhere(
  params: Record<string, ASTValue> | undefined,
  alias: string
): { clauses: string[]; values: (string | number)[] } {
  const clauses: string[] = [];
  const values: (string | number)[] = [];
  if (!params) return { clauses, values };

  for (const attr of ['id', 'label', 'cat', 'score', 'flag']) {
    const v = params[attr];
    if (!v || !v.set) continue;
    const col = `${alias}.${attr}`;
    const { fn, params: opP } = v.op;
    if (fn === 'set' && opP.length >= 1) {
      const rawV: unknown = opP[0];
      const val = attr === 'flag' ? (rawV === true || rawV === 'true' || rawV === 1 ? 1 : 0) : opP[0];
      clauses.push(`${col} = ?`);
      values.push(val);
    } else if (fn === 'gt' && opP.length >= 1) {
      clauses.push(`${col} > ?`);
      values.push(Number(opP[0]));
    } else if (fn === 'gte' && opP.length >= 1) {
      clauses.push(`${col} >= ?`);
      values.push(Number(opP[0]));
    } else if (fn === 'lt' && opP.length >= 1) {
      clauses.push(`${col} < ?`);
      values.push(Number(opP[0]));
    } else if (fn === 'lte' && opP.length >= 1) {
      clauses.push(`${col} <= ?`);
      values.push(Number(opP[0]));
    } else if (fn === 'rng' && opP.length >= 2) {
      clauses.push(`${col} >= ? AND ${col} <= ?`);
      values.push(Number(opP[0]), Number(opP[1]));
    }
  }
  return { clauses, values };
}

export class HeterogeneousTestbedEnv {
  public readonly spec: MultiStoreSchemaSpec;
  public readonly db: DatabaseSync;
  public readonly poolStore: PooledSqliteStore;
  public readonly cacheStore: LruCacheStore;
  public readonly httpStore: RealHttpMicroserviceStore;
  public readonly schemaGraph: SchemaGraph;
  public readonly gns: GNSRegistry;
  public readonly decoder: GatewayQueryDecoder;
  public readonly browser: SpanQLBrowserClient;
  public readonly engine: ExecutionEngine;
  public readonly stitcher: StitchingEngine;
  public readonly sfMap: SelectivityMap;
  public readonly resolvers: Record<string, (ctx: ResolverContext) => Promise<any[]>>;

  private currentPerNodeBytes = new Map<number, number>();

  private constructor(
    spec: MultiStoreSchemaSpec,
    db: DatabaseSync,
    poolStore: PooledSqliteStore,
    cacheStore: LruCacheStore,
    httpStore: RealHttpMicroserviceStore,
    schemaGraph: SchemaGraph,
    gns: GNSRegistry,
    sfMap: SelectivityMap
  ) {
    this.spec = spec;
    this.db = db;
    this.poolStore = poolStore;
    this.cacheStore = cacheStore;
    this.httpStore = httpStore;
    this.schemaGraph = schemaGraph;
    this.gns = gns;
    this.sfMap = sfMap;
    this.decoder = new GatewayQueryDecoder({ gns, schemaGraph });
    const rawConfig = toSchemaConfigMap(spec);
    const rootContextIds: Record<string, number> = {};
    Object.keys(rawConfig)
      .sort()
      .forEach((name, idx) => {
        rootContextIds[name] = idx + 1;
      });
    this.browser = new SpanQLBrowserClient({
      endpoint: 'http://testbed.local/spanql',
      schema: rawConfig,
      rootContextIds,
    });
    this.engine = new ExecutionEngine({ typeTolerance: 'weak', retry: 1, backoff: 0 });
    this.stitcher = new StitchingEngine(schemaGraph);
    this.resolvers = this.buildResolvers();
  }

  static async create(spec: MultiStoreSchemaSpec, seed = 2026): Promise<HeterogeneousTestbedEnv> {
    const db = new DatabaseSync(':memory:');
    seedDatabaseForSpec(db, spec, seed);

    const poolStore = new PooledSqliteStore(db, {
      poolCap: spec.poolCap ?? 3,
      baseDelayMs: spec.poolBaseMs ?? 4,
      contentionFactorMs: spec.poolContentionMs ?? 3.2,
    });
    const cacheStore = new LruCacheStore(poolStore, { maxEntries: 256, hitDelayMs: 0.4 });
    const httpStore = new RealHttpMicroserviceStore(db, {
      maxWorkers: spec.httpWorkers ?? 2,
      baseLatencyMs: spec.httpBaseMs ?? 25,
      perKeyMs: 0.06,
    });
    await httpStore.start();

    const rawConfig = toSchemaConfigMap(spec);
    const rootContextIds: Record<string, number> = {};
    Object.keys(rawConfig)
      .sort()
      .forEach((name, idx) => {
        rootContextIds[name] = idx + 1;
      });
    const gns = new GNSRegistry(rawConfig, { rootContextIds });

    // Compile skeleton SchemaGraph and hydrate result/prune edges from spec
    const schemaGraph = parseSchemaConfig(rawConfig);
    for (const rel of spec.relations) {
      const pNode = schemaGraph.get(rel.parent)!;
      const cNode = schemaGraph.get(rel.child)!;
      pNode.edges.result.push({ to: rel.child, type: 'parent', bound_attrs: [rel.field] });
      if (rel.bidirectional) {
        cNode.edges.result.push({ to: rel.parent, type: 'child', bound_attrs: [rel.backField] });
        cNode.edges.result.push({ to: rel.parent, type: 'parent', bound_attrs: [rel.backField] });
        pNode.edges.result.push({ to: rel.child, type: 'child', bound_attrs: [rel.field] });
      }
      if (rel.canPrune) {
        cNode.edges.prune.push({
          to: rel.parent,
          type: 'child',
          bound_attrs: [rel.field],
          prune_params: ['cat', 'score', 'flag'], // 'label' stays unprunable!
        });
      }
    }

    const sfMap = buildStatsForSpec(db, spec);
    const env = new HeterogeneousTestbedEnv(
      spec,
      db,
      poolStore,
      cacheStore,
      httpStore,
      schemaGraph,
      gns,
      sfMap
    );

    // Pre-warm hot keys in cache stores (first 45% of popular category rows)
    for (const ent of spec.entities) {
      if (ent.store === 'cache') {
        const hotRows = db
          .prepare(`SELECT * FROM tbl_${ent.name} WHERE cat = ? LIMIT 120`)
          .all(ent.categories[0]);
        for (const r of hotRows) {
          await env.cacheStore.queryCached(`${ent.name}:id:${r.id}`, `SELECT * FROM tbl_${ent.name} WHERE id = ?`, [r.id]);
        }
        await env.cacheStore.queryCached(
          `${ent.name}:cat:${ent.categories[0]}`,
          `SELECT * FROM tbl_${ent.name} WHERE cat = ?`,
          [ent.categories[0]]
        );
      }
    }
    env.poolStore.resetMetrics();
    env.cacheStore.resetMetrics();
    env.httpStore.resetMetrics();

    return env;
  }

  async close(): Promise<void> {
    await this.httpStore.stop();
    this.db.close();
  }

  getExplicitStoreMap(): Record<string, string> {
    const out: Record<string, string> = {};
    for (const e of this.spec.entities) {
      out[e.name] = e.store;
    }
    return out;
  }

  private async runStoreQuery(
    entityName: string,
    nodeId: number,
    sql: string,
    params: (string | number | null)[],
    keyCount: number,
    cacheKey?: string
  ): Promise<Record<string, any>[]> {
    const ent = this.spec.entities.find((e) => e.name === entityName)!;
    let rows: Record<string, any>[];
    let bytes = 0;

    if (ent.store === 'cache' && cacheKey) {
      const res = await this.cacheStore.queryCached(cacheKey, sql, params);
      rows = res.rows;
      bytes = res.bytes;
    } else if (ent.store === 'http_api') {
      const res = await this.httpStore.query(sql, params, keyCount);
      rows = res.rows;
      bytes = res.bytes;
    } else {
      const res = await this.poolStore.all(sql, params);
      rows = res.rows;
      bytes = res.bytes;
    }

    this.currentPerNodeBytes.set(nodeId, (this.currentPerNodeBytes.get(nodeId) ?? 0) + bytes);
    return rows;
  }

  private mapEntityRow(entityName: string, r: Record<string, any>): Record<string, any> {
    const out: Record<string, any> = {
      id: r.id,
      label: r.label,
      cat: r.cat,
      score: r.score,
      flag: Boolean(r.flag),
    };
    for (const rel of this.spec.relations) {
      if (rel.child === entityName) {
        out[rel.backField] = r[`fk_${rel.backField}`];
      }
      if (rel.parent === entityName && !rel.isList) {
        out[rel.field] = r[`fk_${rel.field}`];
      }
      if (rel.parent === entityName && rel.isList) {
        out[rel.field] = r[`_fk_list_${rel.field}`]
          ? String(r[`_fk_list_${rel.field}`]).split(',').filter(Boolean)
          : [];
      }
    }
    return out;
  }

  private batchAttachUnprunedListFks(
    records: Record<string, any>[],
    listRels: RelationSpec[]
  ): void {
    if (records.length === 0 || listRels.length === 0) return;
    const pIds = records.map((p) => unwrapId(p.id)).filter(Boolean) as string[];
    if (pIds.length === 0) return;

    for (const uRel of listRels) {
      const byP = new Map<string, string[]>();
      for (const ch of chunk(pIds)) {
        const ph = ch.map(() => '?').join(',');
        const fkRows = this.db
          .prepare(
            `SELECT id, fk_${uRel.backField} as pid FROM tbl_${uRel.child} WHERE fk_${uRel.backField} IN (${ph})`
          )
          .all(...ch) as Array<{ id: string; pid: string }>;
        for (const fr of fkRows) {
          let arr = byP.get(fr.pid);
          if (!arr) {
            arr = [];
            byP.set(fr.pid, arr);
          }
          arr.push(fr.id);
        }
      }
      for (const p of records) {
        p[uRel.field] = byP.get(p.id) ?? [];
      }
    }
  }

  private async hydratePrunedOutgoingChildren(
    parentEntityName: string,
    parentObjs: Record<string, any>[],
    parentCtx: ResolverContext,
    skipPrunedField?: string
  ): Promise<void> {
    if (parentObjs.length === 0) return;
    const parentIds = parentObjs.map((p) => unwrapId(p.id)).filter(Boolean) as string[];
    if (parentIds.length === 0) return;

    const childRels = this.spec.relations.filter(
      (r) => r.parent === parentEntityName && parentCtx.hasChild(r.field)
    );
    if (childRels.length === 0) return;

    // Ensure non-list FK fields exist on parentObjs if any active HAS_ONE child is present
    const nonListRels = childRels.filter((r) => !r.isList && r.field !== skipPrunedField);
    if (nonListRels.length > 0) {
      const cols = nonListRels.map((r) => `fk_${r.field}`).join(', ');
      const fkByParent = new Map<string, Record<string, string | null>>();
      for (const ch of chunk(parentIds)) {
        const ph = ch.map(() => '?').join(',');
        const rows = this.db
          .prepare(`SELECT id, ${cols} FROM tbl_${parentEntityName} WHERE id IN (${ph})`)
          .all(...ch) as Record<string, any>[];
        for (const row of rows) {
          fkByParent.set(row.id, row);
        }
      }
      for (const p of parentObjs) {
        const row = fkByParent.get(p.id);
        if (!row) continue;
        for (const r of nonListRels) {
          if (p[r.field] === undefined) {
            p[r.field] = row[`fk_${r.field}`] ?? null;
          }
        }
      }
    }

    // Attach FK lists for any unpruned HAS_MANY children on this object
    const unprunedLists = childRels.filter(
      (r) => r.isList && r.field !== skipPrunedField && parentCtx.child(r.field).status !== 'PRUNED'
    );
    this.batchAttachUnprunedListFks(parentObjs, unprunedLists);

    // Recursively hydrate any PRUNED child relations (handles multi-hop or sibling PRUNE_JOIN)
    const prunedChildren = childRels.filter(
      (r) => r.field !== skipPrunedField && parentCtx.child(r.field).status === 'PRUNED'
    );
    for (const rel of prunedChildren) {
      const subCtx = parentCtx.child(rel.field);
      const subWhere = buildSqlWhere(subCtx.params(), 't');
      const nextLevelObjs: Record<string, any>[] = [];

      if (rel.isList) {
        const byParent = new Map<string, Record<string, any>[]>();
        for (const ch of chunk(parentIds)) {
          const ph = ch.map(() => '?').join(',');
          const cl = [`t.fk_${rel.backField} IN (${ph})`, ...subWhere.clauses];
          const sql = `SELECT t.* FROM tbl_${rel.child} t WHERE ${cl.join(' AND ')}`;
          const rows = await this.runStoreQuery(rel.child, subCtx.node_id, sql, [...ch, ...subWhere.values], ch.length);
          for (const row of rows) {
            const mapped = this.mapEntityRow(rel.child, row);
            nextLevelObjs.push(mapped);
            const pid = row[`fk_${rel.backField}`];
            let arr = byParent.get(pid);
            if (!arr) {
              arr = [];
              byParent.set(pid, arr);
            }
            arr.push(mapped);
          }
        }
        for (const p of parentObjs) {
          p[rel.field] = byParent.get(p.id) ?? [];
        }
      } else {
        const targetIds = [
          ...new Set(parentObjs.map((p) => unwrapId(p[rel.field])).filter(Boolean) as string[]),
        ];
        const targetById = new Map<string, Record<string, any>>();
        for (const ch of chunk(targetIds)) {
          const ph = ch.map(() => '?').join(',');
          const cl = [`t.id IN (${ph})`, ...subWhere.clauses];
          const sql = `SELECT t.* FROM tbl_${rel.child} t WHERE ${cl.join(' AND ')}`;
          const rows = await this.runStoreQuery(rel.child, subCtx.node_id, sql, [...ch, ...subWhere.values], ch.length);
          for (const row of rows) {
            const mapped = this.mapEntityRow(rel.child, row);
            targetById.set(mapped.id, mapped);
            nextLevelObjs.push(mapped);
          }
        }
        for (const p of parentObjs) {
          const fk = unwrapId(p[rel.field]);
          p[rel.field] = fk ? targetById.get(fk) ?? null : null;
        }
      }

      if (nextLevelObjs.length > 0) {
        await this.hydratePrunedOutgoingChildren(rel.child, nextLevelObjs, subCtx);
      }
    }
  }

  private buildResolvers(): Record<string, (ctx: ResolverContext) => Promise<any[]>> {
    const resolvers: Record<string, (ctx: ResolverContext) => Promise<any[]>> = {};

    for (const ent of this.spec.entities) {
      const entityName = ent.name;
      const incomingRels = this.spec.relations.filter((r) => r.child === entityName);
      const outgoingRels = this.spec.relations.filter((r) => r.parent === entityName);

      resolvers[entityName] = async (ctx: ResolverContext): Promise<any[]> => {
        const selfWhere = buildSqlWhere(ctx.params(), 't');
        let idFilter: { col: string; ids: string[] } | undefined;

        // 1. Check settled parent relation (top-down: forward or reverse traversal)
        for (const rel of incomingRels) {
          const expectedPath = `${rel.parent}.${rel.field}`;
          if (ctx.activePath === expectedPath) {
            const pCtx = ctx.parent(expectedPath);
            if (pCtx.status === 'SETTLED' || pCtx.status === 'PRUNED') {
              const pRows = extractPrunedOrSettledRecords(pCtx);
              if (pCtx.status === 'SETTLED' || pRows.length > 0) {
                if (rel.isList) {
                  idFilter = { col: `fk_${rel.backField}`, ids: pRows.map((p: any) => unwrapId(p.id)).filter(Boolean) as string[] };
                } else {
                  idFilter = { col: 'id', ids: pRows.map((p: any) => unwrapId(p[rel.field])).filter(Boolean) as string[] };
                }
              }
            }
          }
        }
        if (!idFilter) {
          for (const rel of outgoingRels) {
            // Reverse traversal: query child (rel.child) is parent of current entity (rel.parent) via rel.backField
            const expectedPath = `${rel.child}.${rel.backField}`;
            if (ctx.activePath === expectedPath) {
              const pCtx = ctx.parent(expectedPath);
              if (pCtx.status === 'SETTLED' || pCtx.status === 'PRUNED') {
                const pRows = extractPrunedOrSettledRecords(pCtx);
                if (pCtx.status === 'SETTLED' || pRows.length > 0) {
                  idFilter = {
                    col: 'id',
                    ids: pRows.map((c: any) => unwrapId(c[rel.backField])).filter(Boolean) as string[],
                  };
                }
              }
            }
          }
        }

        // 2. Check settled child relations (bottom-up: forward or reverse)
        if (!idFilter) {
          for (const rel of outgoingRels) {
            if (ctx.hasChild(rel.field) && ctx.child(rel.field).status === 'SETTLED') {
              const cRows = ctx.child(rel.field).results() ?? [];
              if (rel.isList) {
                idFilter = {
                  col: 'id',
                  ids: cRows.map((c: any) => unwrapId(c[rel.backField])).filter(Boolean) as string[],
                };
              } else {
                idFilter = {
                  col: `fk_${rel.field}`,
                  ids: cRows.map((c: any) => unwrapId(c.id)).filter(Boolean) as string[],
                };
              }
              break;
            }
          }
        }
        if (!idFilter) {
          for (const rel of incomingRels) {
            if (ctx.hasChild(rel.backField) && ctx.child(rel.backField).status === 'SETTLED') {
              const pRows = ctx.child(rel.backField).results() ?? [];
              if (rel.isList) {
                idFilter = { col: `fk_${rel.backField}`, ids: pRows.map((p: any) => unwrapId(p.id)).filter(Boolean) as string[] };
              } else {
                idFilter = { col: 'id', ids: pRows.map((p: any) => unwrapId(p[rel.field])).filter(Boolean) as string[] };
              }
              break;
            }
          }
        }

        // 3. Check PRUNED child relation (SQL JOIN inlining)
        const prunedRel: RelationSpec | undefined = outgoingRels.find(
          (r) => ctx.hasChild(r.field) && ctx.child(r.field).status === 'PRUNED'
        );

        // Identify unpruned HAS_MANY children that need FK IDs for StitchingEngine
        const unprunedListRels = outgoingRels.filter(
          (r) => r.isList && ctx.hasChild(r.field) && ctx.child(r.field).status !== 'PRUNED'
        );

        if (prunedRel) {
          const childCtx = ctx.child(prunedRel.field);
          const childWhere = buildSqlWhere(childCtx.params(), 'c');
          const joinCond = prunedRel.isList
            ? `c.fk_${prunedRel.backField} = t.id`
            : `t.fk_${prunedRel.field} = c.id`;
          const joinType = childWhere.clauses.length > 0 ? 'INNER JOIN' : 'LEFT JOIN';

          const allClauses = [...selfWhere.clauses, ...childWhere.clauses];
          const allVals = [...selfWhere.values, ...childWhere.values];

          const selectSql = `SELECT t.*,
            c.id as c_id, c.label as c_label, c.cat as c_cat, c.score as c_score, c.flag as c_flag,
            c.fk_${prunedRel.backField} as c_fk_back
            FROM tbl_${entityName} t ${joinType} tbl_${prunedRel.child} c ON ${joinCond}`;

          let joinedRows: Record<string, any>[] = [];
          if (idFilter) {
            const uniq = [...new Set(idFilter.ids.filter(Boolean))];
            for (const ch of chunk(uniq)) {
              const ph = ch.map(() => '?').join(',');
              const cl = [`t.${idFilter.col} IN (${ph})`, ...allClauses];
              const part = await this.runStoreQuery(
                entityName,
                ctx.node_id,
                `${selectSql} WHERE ${cl.join(' AND ')}`,
                [...ch, ...allVals],
                ch.length
              );
              joinedRows.push(...part);
            }
          } else {
            const w = allClauses.length > 0 ? ` WHERE ${allClauses.join(' AND ')}` : '';
            joinedRows = await this.runStoreQuery(entityName, ctx.node_id, `${selectSql}${w}`, allVals, 0);
          }

          const parentMap = new Map<string, any>();
          const allChildObjs: Record<string, any>[] = [];
          for (const r of joinedRows) {
            let pObj = parentMap.get(r.id);
            if (!pObj) {
              pObj = this.mapEntityRow(entityName, r);
              pObj[prunedRel.field] = prunedRel.isList ? [] : null;
              parentMap.set(r.id, pObj);
            }
            if (r.c_id) {
              const childObj: Record<string, any> = {
                id: r.c_id,
                label: r.c_label,
                cat: r.c_cat,
                score: r.c_score,
                flag: Boolean(r.c_flag),
                [prunedRel.backField]: r.c_fk_back,
              };
              allChildObjs.push(childObj);

              if (prunedRel.isList) {
                pObj[prunedRel.field].push(childObj);
              } else {
                pObj[prunedRel.field] = childObj;
              }
            }
          }

          const resultList = [...parentMap.values()];
          // Attach unpruned sibling list FKs and hydrate any extra pruned sibling edges on parent
          await this.hydratePrunedOutgoingChildren(entityName, resultList, ctx, prunedRel.field);
          // Recursively hydrate child's own outgoing FKs, unpruned list FKs, and nested PRUNE_JOIN grandchildren
          if (allChildObjs.length > 0) {
            await this.hydratePrunedOutgoingChildren(prunedRel.child, allChildObjs, childCtx);
          }
          return resultList;
        }

        // Standard (unpruned) query execution
        let fkSelect = '';
        let fkJoin = '';
        let groupBy = '';
        if (unprunedListRels.length > 0) {
          const uRel = unprunedListRels[0];
          fkSelect = `, GROUP_CONCAT(fkc.id) as _fk_list_${uRel.field}`;
          fkJoin = ` LEFT JOIN tbl_${uRel.child} fkc ON fkc.fk_${uRel.backField} = t.id`;
          groupBy = ` GROUP BY t.id`;
        }

        let rawRows: Record<string, any>[] = [];
        if (idFilter) {
          const uniq = [...new Set(idFilter.ids.filter(Boolean))];
          for (const ch of chunk(uniq)) {
            const ph = ch.map(() => '?').join(',');
            const cl = [`t.${idFilter.col} IN (${ph})`, ...selfWhere.clauses];
            const sql = `SELECT t.*${fkSelect} FROM tbl_${entityName} t${fkJoin} WHERE ${cl.join(' AND ')}${groupBy}`;
            const ck =
              ent.store === 'cache' && ch.length === 1 && selfWhere.clauses.length === 0 && !fkJoin
                ? `${entityName}:id:${ch[0]}`
                : undefined;
            const part = await this.runStoreQuery(entityName, ctx.node_id, sql, [...ch, ...selfWhere.values], ch.length, ck);
            rawRows.push(...part);
          }
        } else {
          const w = selfWhere.clauses.length > 0 ? ` WHERE ${selfWhere.clauses.join(' AND ')}` : '';
          const sql = `SELECT t.*${fkSelect} FROM tbl_${entityName} t${fkJoin}${w}${groupBy}`;
          const catParam = ctx.params().cat;
          const ck =
            ent.store === 'cache' &&
            selfWhere.clauses.length === 1 &&
            catParam?.set &&
            catParam.op.fn === 'set' &&
            !fkJoin
              ? `${entityName}:cat:${catParam.op.params[0]}`
              : undefined;
          rawRows = await this.runStoreQuery(entityName, ctx.node_id, sql, selfWhere.values, 0, ck);
        }

        const mapped = rawRows.map((r) => this.mapEntityRow(entityName, r));
        if (unprunedListRels.length > 1) {
          this.batchAttachUnprunedListFks(mapped, unprunedListRels.slice(1));
        }
        return mapped;
      };
    }

    return resolvers;
  }

  private collectStoreMetrics() {
    const p = this.poolStore.getMetrics();
    const c = this.cacheStore.getMetrics();
    const h = this.httpStore.getMetrics();
    return {
      dbBytesRead: p.bytesRead + c.bytesRead + h.bytesRead,
      calls: p.queries + c.queries + h.queries,
      rowsReturned: p.rowsReturned + c.rowsReturned + h.rowsReturned,
      queueWaitMs: p.totalQueueWaitMs + c.totalQueueWaitMs + h.totalQueueWaitMs,
      cacheHits: c.cacheHits,
      cacheMisses: c.cacheMisses,
    };
  }

  private resetAllStoreMetrics(): void {
    this.poolStore.resetMetrics();
    this.cacheStore.resetMetrics();
    this.httpStore.resetMetrics();
    this.currentPerNodeBytes = new Map();
  }

  async runWithGreedy(query: TestbedQuery, useStats = true): Promise<RunQueryOutcome> {
    this.resetAllStoreMetrics();
    const encoded = this.browser.encodeQueryParams(query.dsl);
    const t0 = performance.now();
    const rootNode = this.decoder.decodeRequest(encoded);
    const planner = new QueryPlanner({
      schemaGraph: this.schemaGraph,
      sfMap: useStats ? this.sfMap : {},
    });
    const plan = planner.generatePlan(rootNode);
    const tPlanDone = performance.now();

    const report = await this.engine.execute(rootNode, plan, this.resolvers, this.schemaGraph);
    const tStitchStart = performance.now();
    this.stitcher.stitch(rootNode);
    const tEnd = performance.now();

    const m = this.collectStoreMetrics();
    return {
      strategy: useStats ? 'greedy_stats' : 'greedy_nostats',
      queryId: query.id,
      wallMs: tEnd - t0,
      execMs: report.snapshot.total_execution_time_ms,
      stitchMs: tEnd - tStitchStart,
      planningMs: tPlanDone - t0,
      dbBytesRead: m.dbBytesRead,
      sqlAndHttpCalls: m.calls,
      rowsReturned: m.rowsReturned,
      prunedNodes: report.snapshot.node_metrics.filter((x) => x.status === 'PRUNED').length,
      totalNodes: report.snapshot.node_metrics.length,
      queueWaitMs: m.queueWaitMs,
      cacheHits: m.cacheHits,
      cacheMisses: m.cacheMisses,
      report,
      rootNode,
      perNodeDbBytes: new Map(this.currentPerNodeBytes),
    };
  }

  async runWithAdaptive(
    query: TestbedQuery,
    planner: AdaptiveQueryPlanner,
    sla?: SLAPolicy,
    opts?: { observe?: boolean; bypassCache?: boolean }
  ): Promise<RunQueryOutcome> {
    this.resetAllStoreMetrics();
    const encoded = this.browser.encodeQueryParams(query.dsl);
    const t0 = performance.now();
    const rootNode = this.decoder.decodeRequest(encoded);
    const planResult = planner.generatePlan(rootNode, sla, {
      isSloCritical: query.isSloCritical,
      bypassCache: opts?.bypassCache,
    });
    const tPlanDone = performance.now();

    const report = await this.engine.execute(
      rootNode,
      planResult.chosen.plan,
      this.resolvers,
      this.schemaGraph
    );
    const tStitchStart = performance.now();
    this.stitcher.stitch(rootNode);
    const tEnd = performance.now();
    const stitchMs = tEnd - tStitchStart;

    const m = this.collectStoreMetrics();
    let guardrailTriggered = false;
    if (opts?.observe !== false) {
      const obsRes = planner.observeExecution(rootNode, report, planResult, {
        stitchMs,
        perNodeDbBytes: this.currentPerNodeBytes,
        totalDbBytes: m.dbBytesRead,
        totalWallMs: tEnd - t0,
      });
      guardrailTriggered = obsRes.guardrailTriggered;
    }

    return {
      strategy: planResult.strategyUsed,
      queryId: query.id,
      wallMs: tEnd - t0,
      execMs: report.snapshot.total_execution_time_ms,
      stitchMs,
      planningMs: tPlanDone - t0,
      dbBytesRead: m.dbBytesRead,
      sqlAndHttpCalls: m.calls,
      rowsReturned: m.rowsReturned,
      prunedNodes: report.snapshot.node_metrics.filter((x) => x.status === 'PRUNED').length,
      totalNodes: report.snapshot.node_metrics.length,
      queueWaitMs: m.queueWaitMs,
      cacheHits: m.cacheHits,
      cacheMisses: m.cacheMisses,
      predictedExecMs: planResult.chosen.predictedExecMs,
      predictedStitchMs: planResult.chosen.predictedStitchMs,
      predictedTotalMs: planResult.chosen.predictedTotalMs,
      predictedDbBytes: planResult.chosen.predictedDbBytes,
      abstained: planResult.abstainedToAnalytical,
      isExploration: planResult.isExploration,
      guardrailTriggered,
      cacheHit: planResult.cacheHit,
      epistemicUncertainty: planResult.epistemicUncertainty,
      planResult,
      report,
      rootNode,
      perNodeDbBytes: new Map(this.currentPerNodeBytes),
    };
  }

  /**
   * Executes every enumerated valid edge-mode assignment (up to maxCandidates) averaged over `oracleIters`
   * runs to determine the true empirical Pareto front and Oracle winners.
   */
  async runEmpiricalOracle(
    query: TestbedQuery,
    maxCandidates = 64,
    oracleIters = 2
  ): Promise<{
    bestLatency: RunQueryOutcome & { edgeModes: EdgeActionMode[] };
    bestParetoBalanced: RunQueryOutcome & { edgeModes: EdgeActionMode[] };
    empiricalParetoFront: Array<RunQueryOutcome & { edgeModes: EdgeActionMode[] }>;
    bestForLambda: (lambda: number) => RunQueryOutcome & { edgeModes: EdgeActionMode[] };
    allOutcomes: Array<RunQueryOutcome & { edgeModes: EdgeActionMode[] }>;
  }> {
    const encoded = this.browser.encodeQueryParams(query.dsl);
    const probeRoot = this.decoder.decodeRequest(encoded);
    const dummyProfiler = new AdaptiveQueryPlanner({ schemaGraph: this.schemaGraph }).profiler;
    const features = extractGraphFeatures(probeRoot, this.schemaGraph, dummyProfiler);

    const E = features.edges.length;
    const combos: EdgeActionMode[][] = [];
    const cur: EdgeActionMode[] = new Array(E);
    const gen = (d: number) => {
      if (combos.length >= maxCandidates) return;
      if (d === E) {
        if (
          evaluateEdgeModes(
            features,
            {
              nodeStandalone: features.nodes.map(() => ({ baseMs: 1, contentionSlopeMs: 0, dbBytes: 1, rows: 1 })),
              nodeUnderParentChain: features.nodes.map(() => ({ baseMs: 1, contentionSlopeMs: 0, dbBytes: 1, rows: 1 })),
              nodeUnderChildChain: features.nodes.map(() => ({ baseMs: 1, contentionSlopeMs: 0, dbBytes: 1, rows: 1 })),
              edgeCosts: features.edges.map(() => ({
                pruneJoinParentExtraMs: 0,
                pruneJoinBytesMultiplier: 1,
                stitchMs: 0,
                speculatePenaltyBytes: 0,
              })),
              epistemicUncertainty: 0,
              inferenceMs: 0,
            },
            cur
          ) !== null
        ) {
          combos.push([...cur]);
        }
        return;
      }
      for (const m of features.edges[d].eligibleModes) {
        cur[d] = m;
        gen(d + 1);
      }
    };
    gen(0);

    let bestLatency: (RunQueryOutcome & { edgeModes: EdgeActionMode[] }) | null = null;
    let bestBalanced: (RunQueryOutcome & { edgeModes: EdgeActionMode[] }) | null = null;
    let bestBalScore = Infinity;
    const allOutcomes: Array<RunQueryOutcome & { edgeModes: EdgeActionMode[] }> = [];

    for (const modes of combos) {
      let sumWall = 0;
      let sumExec = 0;
      let sumStitch = 0;
      let sumPlan = 0;
      let sumBytes = 0;
      let lastOutcome!: RunQueryOutcome & { edgeModes: EdgeActionMode[] };

      for (let it = 0; it < Math.max(1, oracleIters); it++) {
        this.resetAllStoreMetrics();
        const rootNode = this.decoder.decodeRequest(encoded);
        const t0 = performance.now();
        const subFeatures = extractGraphFeatures(rootNode, this.schemaGraph, dummyProfiler);
        const plan: ExecutionPlan = buildExecutionPlanFromModes(subFeatures, modes);
        const tPlan = performance.now();

        const report = await this.engine.execute(rootNode, plan, this.resolvers, this.schemaGraph);
        const tStitch = performance.now();
        this.stitcher.stitch(rootNode);
        const tEnd = performance.now();

        const m = this.collectStoreMetrics();
        sumWall += tEnd - t0;
        sumExec += report.snapshot.total_execution_time_ms;
        sumStitch += tEnd - tStitch;
        sumPlan += tPlan - t0;
        sumBytes += m.dbBytesRead;
        lastOutcome = {
          strategy: 'oracle',
          queryId: query.id,
          edgeModes: modes,
          wallMs: tEnd - t0,
          execMs: report.snapshot.total_execution_time_ms,
          stitchMs: tEnd - tStitch,
          planningMs: tPlan - t0,
          dbBytesRead: m.dbBytesRead,
          sqlAndHttpCalls: m.calls,
          rowsReturned: m.rowsReturned,
          prunedNodes: report.snapshot.node_metrics.filter((x) => x.status === 'PRUNED').length,
          totalNodes: report.snapshot.node_metrics.length,
          queueWaitMs: m.queueWaitMs,
          cacheHits: m.cacheHits,
          cacheMisses: m.cacheMisses,
          report,
          rootNode,
          perNodeDbBytes: new Map(this.currentPerNodeBytes),
        };
      }

      const avgOutcome: RunQueryOutcome & { edgeModes: EdgeActionMode[] } = {
        ...lastOutcome,
        wallMs: sumWall / oracleIters,
        execMs: sumExec / oracleIters,
        stitchMs: sumStitch / oracleIters,
        planningMs: sumPlan / oracleIters,
        dbBytesRead: sumBytes / oracleIters,
      };
      allOutcomes.push(avgOutcome);

      if (!bestLatency || avgOutcome.wallMs < bestLatency.wallMs) {
        bestLatency = avgOutcome;
      }
      const balScore = avgOutcome.wallMs + 0.00005 * avgOutcome.dbBytesRead;
      if (!bestBalanced || balScore < bestBalScore) {
        bestBalScore = balScore;
        bestBalanced = avgOutcome;
      }
    }

    // Compute exact non-dominated empirical Pareto front across (wallMs, dbBytesRead)
    const sorted = [...allOutcomes].sort((a, b) => a.wallMs - b.wallMs || a.dbBytesRead - b.dbBytesRead);
    const empiricalParetoFront: Array<RunQueryOutcome & { edgeModes: EdgeActionMode[] }> = [];
    let bestBytesSoFar = Infinity;
    for (const cand of sorted) {
      if (cand.dbBytesRead < bestBytesSoFar - 1e-6) {
        empiricalParetoFront.push(cand);
        bestBytesSoFar = cand.dbBytesRead;
      }
    }

    const bestForLambda = (lambda: number) => {
      let winner = allOutcomes[0];
      let wScore = Infinity;
      for (const c of allOutcomes) {
        const s = c.wallMs + lambda * c.dbBytesRead;
        if (s < wScore) {
          wScore = s;
          winner = c;
        }
      }
      return winner;
    };

    return {
      bestLatency: bestLatency!,
      bestParetoBalanced: bestBalanced!,
      empiricalParetoFront,
      bestForLambda,
      allOutcomes,
    };
  }

  /**
   * Executes a single explicit edge-mode assignment averaged over `iters` runs.
   */
  async measureEdgeModes(
    query: TestbedQuery,
    modes: EdgeActionMode[],
    iters = 2
  ): Promise<{ wallMs: number; dbBytesRead: number }> {
    const encoded = this.browser.encodeQueryParams(query.dsl);
    const dummyProfiler = new AdaptiveQueryPlanner({ schemaGraph: this.schemaGraph }).profiler;
    let sumWall = 0;
    let sumBytes = 0;
    const n = Math.max(1, iters);
    for (let it = 0; it < n; it++) {
      this.resetAllStoreMetrics();
      const rootNode = this.decoder.decodeRequest(encoded);
      const t0 = performance.now();
      const subFeatures = extractGraphFeatures(rootNode, this.schemaGraph, dummyProfiler);
      const plan: ExecutionPlan = buildExecutionPlanFromModes(subFeatures, modes);
      await this.engine.execute(rootNode, plan, this.resolvers, this.schemaGraph);
      this.stitcher.stitch(rootNode);
      const tEnd = performance.now();
      const m = this.collectStoreMetrics();
      sumWall += tEnd - t0;
      sumBytes += m.dbBytesRead;
    }
    return {
      wallMs: sumWall / n,
      dbBytesRead: sumBytes / n,
    };
  }
}

function seedDatabaseForSpec(db: DatabaseSync, spec: MultiStoreSchemaSpec, seed: number): void {
  const rng = createPrng(seed);
  db.exec('PRAGMA journal_mode = OFF; PRAGMA synchronous = OFF; PRAGMA temp_store = MEMORY;');

  for (const ent of spec.entities) {
    const inRels = spec.relations.filter((r) => r.child === ent.name);
    const outScalarRels = spec.relations.filter((r) => r.parent === ent.name && !r.isList);
    const outListRels = spec.relations.filter((r) => r.parent === ent.name && r.isList);
    const hasWideParentPayload = outListRels.some((r) => r.avgFanout >= 4);
    const fkCols = [
      ...inRels.map((r) => `fk_${r.backField} TEXT`),
      ...outScalarRels.map((r) => `fk_${r.field} TEXT`),
    ];
    const extraCols = hasWideParentPayload ? ', bio TEXT NOT NULL' : '';
    const fkDef = fkCols.length > 0 ? `, ${fkCols.join(', ')}` : '';
    db.exec(`
      CREATE TABLE tbl_${ent.name} (
        id TEXT PRIMARY KEY,
        label TEXT NOT NULL,
        cat TEXT NOT NULL,
        score REAL NOT NULL,
        flag INTEGER NOT NULL${extraCols}
        ${fkDef}
      );
      CREATE INDEX idx_${ent.name}_cat ON tbl_${ent.name}(cat);
      CREATE INDEX idx_${ent.name}_score ON tbl_${ent.name}(score);
    `);
    for (const r of inRels) {
      db.exec(`CREATE INDEX idx_${ent.name}_fk_${r.backField} ON tbl_${ent.name}(fk_${r.backField});`);
    }
    for (const r of outScalarRels) {
      db.exec(`CREATE INDEX idx_${ent.name}_fk_${r.field} ON tbl_${ent.name}(fk_${r.field});`);
    }
  }

  db.exec('BEGIN TRANSACTION;');
  const insertedIds = new Map<string, string[]>();
  const rowCats = new Map<string, string>();

  for (const ent of spec.entities) {
    const inRels = spec.relations.filter((r) => r.child === ent.name);
    const outScalarRels = spec.relations.filter((r) => r.parent === ent.name && !r.isList);
    const outListRels = spec.relations.filter((r) => r.parent === ent.name && r.isList);
    const hasWideParentPayload = outListRels.some((r) => r.avgFanout >= 4);
    const cols = [
      'id',
      'label',
      'cat',
      'score',
      'flag',
      ...(hasWideParentPayload ? ['bio'] : []),
      ...inRels.map((r) => `fk_${r.backField}`),
      ...outScalarRels.map((r) => `fk_${r.field}`),
    ];
    const stmt = db.prepare(`INSERT INTO tbl_${ent.name} (${cols.join(',')}) VALUES (${cols.map(() => '?').join(',')})`);
    const bioPad = 'metadata_profile_segment_'.repeat(16); // ~400B parent payload to expose genuine 1:N JOIN overfetch

    const ids: string[] = [];
    for (let i = 1; i <= ent.rows; i++) {
      const id = `${ent.name.slice(0, 3)}_${i}`;
      ids.push(id);
      const inVals = inRels.map((rel) => {
        const pIds = insertedIds.get(rel.parent) ?? [];
        if (pIds.length === 0) return null;
        return pIds[(i - 1) % pIds.length]; // balanced ownership + random jitter
      });

      // H3 correlated category generation with parent
      let cat = pickWeighted(rng, ent.categories, ent.categoryWeights);
      if (inRels.length > 0 && inVals[0]) {
        const pCat = rowCats.get(`${inRels[0].parent}:${inVals[0]}`);
        const bias = inRels[0].correlationBias ?? 0.3;
        if (pCat === spec.entities.find((e) => e.name === inRels[0].parent)!.categories[0] && rng() < bias) {
          cat = ent.categories[ent.categories.length - 1]; // rare category correlates with parent
        }
      }
      rowCats.set(`${ent.name}:${id}`, cat);

      const [sMin, sMax] = ent.scoreRange;
      const score = Math.round((sMin + (sMax - sMin) * Math.pow(rng(), 2.2)) * 100) / 100;
      const flag = cat === ent.categories[ent.categories.length - 1] ? 1 : rng() < 0.55 ? 1 : 0;

      const outScalarVals = outScalarRels.map(() => null);
      const bioArgs = hasWideParentPayload ? [`${bioPad}${id}`] : [];
      stmt.run(id, `${ent.name}_lbl_${i}`, cat, score, flag, ...bioArgs, ...inVals, ...outScalarVals);
    }
    insertedIds.set(ent.name, ids);
  }

  // Link HAS_ONE forward pointers (parent.fk_field -> child.id) and child back pointers
  for (const rel of spec.relations) {
    if (!rel.isList) {
      const pIds = insertedIds.get(rel.parent) ?? [];
      const cIds = insertedIds.get(rel.child) ?? [];
      const updP = db.prepare(`UPDATE tbl_${rel.parent} SET fk_${rel.field} = ? WHERE id = ?`);
      const updC = db.prepare(`UPDATE tbl_${rel.child} SET fk_${rel.backField} = ? WHERE id = ?`);
      for (let i = 0; i < pIds.length; i++) {
        const cId = cIds[i % Math.max(1, cIds.length)];
        updP.run(cId, pIds[i]);
        updC.run(pIds[i], cId);
      }
    }
  }

  db.exec('COMMIT;');
}

function buildStatsForSpec(db: DatabaseSync, spec: MultiStoreSchemaSpec): SelectivityMap {
  const sfMap: SelectivityMap = {};
  for (const ent of spec.entities) {
    const total = (db.prepare(`SELECT COUNT(*) as c FROM tbl_${ent.name}`).get() as { c: number }).c;
    const catRows = db.prepare(`SELECT cat, COUNT(*) as cnt FROM tbl_${ent.name} GROUP BY cat`).all() as Array<{
      cat: string;
      cnt: number;
    }>;
    const catParams: Record<string, number> = {};
    for (const r of catRows) catParams[r.cat] = Number((r.cnt / Math.max(1, total)).toFixed(6));

    const scoreRows = db.prepare(`SELECT score FROM tbl_${ent.name} ORDER BY score ASC`).all() as Array<{
      score: number;
    }>;
    const bins: Array<{ min: number; max: number; count: number }> = [];
    const step = Math.max(1, Math.ceil(scoreRows.length / 8));
    for (let i = 0; i < scoreRows.length; i += step) {
      const sl = scoreRows.slice(i, i + step);
      bins.push({ min: sl[0].score, max: sl[sl.length - 1].score, count: sl.length });
    }

    const attrs: Record<string, any> = {
      id: { type: 'uniform', params: { sf: 1 / Math.max(1, total) } },
      label: { type: 'uniform', params: { sf: 1 / Math.max(1, total) } },
      cat: { type: 'discrete', params: catParams },
      score: { type: 'equi-depth-histogram', params: { bins } },
      flag: { type: 'discrete', params: { true: 0.55, false: 0.45 } },
    };

    for (const rel of spec.relations) {
      if (rel.parent === ent.name) {
        attrs[rel.field] = {
          type: 'uniform-branching-factor',
          params: { avg_list_size: rel.avgFanout },
        };
      }
      if (rel.child === ent.name) {
        attrs[rel.backField] = {
          type: 'uniform-branching-factor',
          params: { avg_list_size: 1.0 },
        };
      }
    }

    sfMap[ent.name] = { total_rows: total, attributes: attrs };
  }
  return sfMap;
}

export function buildSchemaWorkload(spec: MultiStoreSchemaSpec, db: DatabaseSync): TestbedQuery[] {
  const e0 = spec.entities[0];
  const e1 = spec.entities[1];
  const e2 = spec.entities[2];
  const e3 = spec.entities[3];
  const e4 = spec.entities[4]; // may be undefined on 4-entity calibration schemas

  const r01 = spec.relations.find((r) => r.parent === e0.name && r.child === e1.name)!;
  const r12 = spec.relations.find((r) => r.parent === e1.name && r.child === e2.name)!;
  const r23 = spec.relations.find((r) => r.parent === e2.name && r.child === e3.name)!;
  const r34 = e4 ? spec.relations.find((r) => r.parent === e3.name && r.child === e4.name) : undefined;

  const sampleRow = db
    .prepare(`SELECT label FROM tbl_${e2.name} WHERE cat = ? LIMIT 1`)
    .get(e2.categories[e2.categories.length - 1]) as { label: string } | undefined;
  const targetLbl = sampleRow?.label ?? `${e2.name}_lbl_1`;

  const s1Mid = Math.round((e1.scoreRange[0] + e1.scoreRange[1]) * 0.4);
  const s2High = Math.round((e2.scoreRange[0] + e2.scoreRange[1]) * 0.55);

  const queries: TestbedQuery[] = [
    // Q1: Deep 4-level root-filtered (tests pruning + latency + 1:N join overfetch)
    {
      id: 'W1_deep_root_sel',
      category: 'deep_root_selective',
      rootEntity: e0.name,
      isEqualityOnly: true,
      dsl: `
${e0.name}:
  id
  label
  cat: "${e0.categories[e0.categories.length - 1]}"
  ${r01.field}:
    id
    label
    ${r12.field}:
      id
      label
      ${r23.field}:
        id
        score
`.trim(),
    },
    // Q2: Selective child filter (CBO inversion / pruning win)
    {
      id: 'W2_child_selective',
      category: 'child_selective',
      rootEntity: e1.name,
      isEqualityOnly: false,
      dsl: `
${e1.name}:
  id
  label
  cat
  ${r12.field}:
    id
    label
    cat: "${e2.categories[e2.categories.length - 1]}"
    score: gt(${s2High})
`.trim(),
    },
    // Q3: Unselective 1:N fan-out (greedy JOIN overfetch trap!)
    {
      id: 'W3_1n_overfetch',
      category: 'unselective_1n',
      rootEntity: e0.name,
      isEqualityOnly: true,
      isSloCritical: true,
      dsl: `
${e0.name}:
  id
  label
  cat: "${e0.categories[1]}"
  ${r01.field}:
    id
    label
    cat
    score
`.trim(),
    },
    // Q4: Unprunable child point-filter (label is not in prune_params!)
    {
      id: 'W4_unprunable_invert',
      category: 'unprunable_inversion',
      rootEntity: e1.name,
      isEqualityOnly: true,
      dsl: `
${e1.name}:
  id
  label
  cat: "${e1.categories[0]}"
  ${r12.field}:
    id
    label: "${targetLbl}"
    score
`.trim(),
    },
    // Q5: Correlated multi-attribute filter (H3)
    {
      id: 'W5_correlated_pred',
      category: 'correlated_h3',
      rootEntity: e0.name,
      isEqualityOnly: true,
      dsl: `
${e0.name}:
  id
  cat: "${e0.categories[0]}"
  ${r01.field}:
    id
    cat: "${e1.categories[e1.categories.length - 1]}"
    ${r12.field}:
      id
      cat: "${e2.categories[e2.categories.length - 1]}"
`.trim(),
    },
    // Q6: Shared-store concurrent fan-out + multi-branch (H1 contention!)
    {
      id: 'W6_shared_pool_branch',
      category: 'contention_h1',
      rootEntity: e1.name,
      isEqualityOnly: false,
      dsl: `
${e1.name}:
  id
  label
  score: gte(${s1Mid})
  ${r01.backField}:
    id
    label
    cat
  ${r12.field}:
    id
    label
    ${r23.field}:
      id
      score
`.trim(),
    },
    // Q7: Reverse 3-hop from HTTP/leaf back to cache/pool (H4 cache coupling)
    {
      id: 'W7_reverse_cache_h4',
      category: 'cache_coupling_h4',
      rootEntity: e2.name,
      isEqualityOnly: true,
      dsl: `
${e2.name}:
  id
  label
  cat: "${e2.categories[0]}"
  ${r12.backField}:
    id
    label
  ${r23.field}:
    id
    cat: "${e3.categories[e3.categories.length - 1]}"
`.trim(),
    },
    // Q8: CEL _filter + _limit (H2 stitching amplification)
    {
      id: 'W8_cel_limit_h2',
      category: 'cel_limit_h2',
      rootEntity: e0.name,
      isEqualityOnly: false,
      dsl: `
${e0.name}:
  id
  label
  ${r01.field}:
    id
    score
    _filter: score > ${s1Mid}
    _limit: 12
`.trim(),
    },
  ];

  if (e4 && r34) {
    queries.push({
      id: 'W9_5node_full_chain',
      category: 'full_5node',
      rootEntity: e1.name,
      isEqualityOnly: true,
      dsl: `
${e1.name}:
  id
  cat: "${e1.categories[1]}"
  ${r12.field}:
    id
    cat
    ${r23.field}:
      id
      score
      ${r34.field}:
        id
        cat
`.trim(),
    });
  }

  return queries;
}
