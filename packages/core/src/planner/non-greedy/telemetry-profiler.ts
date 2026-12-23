import type { QueryNode } from '@spanql/ql-lib';
import type { ExecutionReport, NodeRuntimeTelemetry } from '../../resolver/types.js';
import type { SelectivityMap } from '../../io/sfmp/types.js';
import { getOperatorSignature } from './feature-extractor.js';

export interface EntityTelemetrySnapshot {
  ewmaBaseMs: number;
  ewmaKeySlopeMs: number;
  ewmaContentionSlopeMs: number;
  ewmaRows: number;
  ewmaRowsVar: number;
  ewmaBytesPerRow: number;
  ewmaWidthVar: number;
  selectivityQuantile: number;
  dbSelectivityQuantile: number;
  modRetentionRatio: number;
  sampleCount: number;
  isWarmedUp: boolean;
}

export interface EdgeTelemetrySnapshot {
  ewmaFanout: number;
  joinOverfetchRatio: number;
  ewmaJoinExtraMs: number;
  sampleCount: number;
}

export interface DriftReport {
  driftedEntities: Set<string>;
  driftedStores: Set<string>;
}

interface EntityRecord {
  fastMs: number;
  slowMs: number;
  fastRows: number;
  slowRows: number;
  ewmaRowsVar: number;
  ewmaKeySlopeMs: number;
  ewmaContentionSlopeMs: number;
  ewmaBytesPerRow: number;
  ewmaWidthVar: number;
  ewmaScanRows: number; // baseline unfiltered rows when scan runs
  sampleCount: number;
  // Page-Hinkley / ADWIN state with hysteresis
  phSum: number;
  phMin: number;
  lastDriftQueryIdx: number;
  opSelectivities: Map<string, { ewmaRows: number; count: number }>;
  modRetentions: Map<string, { ewmaRatio: number; count: number }>;
}

interface EdgeRecord {
  ewmaFanout: number;
  joinOverfetchRatio: number;
  ewmaJoinExtraMs: number;
  unprunedTotalBytesBaseline: number;
  sampleCount: number;
}

interface StoreDriftRecord {
  fastMs: number;
  slowMs: number;
  phSum: number;
  phMin: number;
  sampleCount: number;
  lastDriftQueryIdx: number;
}

interface CovariationState {
  n: number;
  meanX: number;
  meanY: number;
  cXY: number;
  m2X: number;
  m2Y: number;
}

export interface ProfilerOptions {
  warmupSamplesPerEntity?: number;
  fastAlpha?: number;
  slowAlpha?: number;
  driftThresholdMs?: number;
  driftCooldownQueries?: number;
  explicitStoreMap?: Record<string, string>;
  defaultBytesPerRow?: number;
}

export class OnlineTelemetryProfiler {
  private readonly warmupMin: number;
  private readonly fastAlpha: number;
  private readonly slowAlpha: number;
  private readonly driftDeltaFactor: number;
  private readonly cooldownQueries: number;
  private readonly defaultBytesPerRow: number;
  private readonly explicitStoreMap: Record<string, string>;

  private entities = new Map<string, EntityRecord>();
  private edges = new Map<string, EdgeRecord>();
  private stores = new Map<string, StoreDriftRecord>();
  private covariations = new Map<string, CovariationState>();
  private inferredStoreGroups = new Map<string, string>();
  private ewmaStitchMsPerRecord = 0.004;
  private queryCounter = 0;

  constructor(options: ProfilerOptions = {}) {
    this.warmupMin = options.warmupSamplesPerEntity ?? 20;
    this.fastAlpha = options.fastAlpha ?? 0.25;
    this.slowAlpha = options.slowAlpha ?? 0.05;
    this.driftDeltaFactor = options.driftThresholdMs ?? 0.25; // relative threshold
    this.cooldownQueries = options.driftCooldownQueries ?? 50;
    this.defaultBytesPerRow = options.defaultBytesPerRow ?? 120;
    this.explicitStoreMap = options.explicitStoreMap ?? {};
  }

  private getOrCreateEntity(entityType: string): EntityRecord {
    let rec = this.entities.get(entityType);
    if (!rec) {
      rec = {
        fastMs: 5.0,
        slowMs: 5.0,
        fastRows: 50,
        slowRows: 50,
        ewmaRowsVar: 0,
        ewmaKeySlopeMs: 0.02,
        ewmaContentionSlopeMs: 0.5,
        ewmaBytesPerRow: this.defaultBytesPerRow,
        ewmaWidthVar: 0,
        ewmaScanRows: 100,
        sampleCount: 0,
        phSum: 0,
        phMin: 0,
        lastDriftQueryIdx: -1000,
        opSelectivities: new Map(),
        modRetentions: new Map(),
      };
      this.entities.set(entityType, rec);
    }
    return rec;
  }

  private getOrCreateEdge(parentType: string, childType: string, fieldName: string): EdgeRecord {
    const key = `${parentType}.${fieldName}->${childType}`;
    let rec = this.edges.get(key);
    if (!rec) {
      rec = {
        ewmaFanout: 2.0,
        joinOverfetchRatio: 1.5,
        ewmaJoinExtraMs: 1.5,
        unprunedTotalBytesBaseline: 0,
        sampleCount: 0,
      };
      this.edges.set(key, rec);
    }
    return rec;
  }

  getResolvedStoreTag(entityType: string): string {
    if (this.explicitStoreMap[entityType]) {
      return this.explicitStoreMap[entityType];
    }
    return this.inferredStoreGroups.get(entityType) ?? `store:${entityType}`;
  }

  areSameStore(entityA: string, entityB: string): boolean {
    if (entityA === entityB) return true;
    if (this.explicitStoreMap[entityA] && this.explicitStoreMap[entityB]) {
      return this.explicitStoreMap[entityA] === this.explicitStoreMap[entityB];
    }
    return this.getResolvedStoreTag(entityA) === this.getResolvedStoreTag(entityB);
  }

  getEntitySnapshot(
    entityType: string,
    dbOpKey = 'scan',
    modKey = 'none',
    node?: QueryNode
  ): EntityTelemetrySnapshot {
    const rec = this.entities.get(entityType);
    if (!rec || rec.sampleCount === 0) {
      let coldModRet = 1.0;
      if (node?.modifiers?._limit !== undefined && node.modifiers._limit !== null) {
        coldModRet = Math.max(0.01, Math.min(1.0, Number(node.modifiers._limit) / 50));
      } else if (modKey !== 'none') {
        coldModRet = 0.35;
      }
      const coldSel = dbOpKey === 'scan' ? 1.0 : 0.25;
      return {
        ewmaBaseMs: 5.0,
        ewmaKeySlopeMs: 0.02,
        ewmaContentionSlopeMs: 0.5,
        ewmaRows: dbOpKey === 'scan' ? 50 : 12.5,
        ewmaRowsVar: 0,
        ewmaBytesPerRow: this.defaultBytesPerRow,
        ewmaWidthVar: 0,
        selectivityQuantile: coldSel,
        dbSelectivityQuantile: coldSel,
        modRetentionRatio: coldModRet,
        sampleCount: 0,
        isWarmedUp: false,
      };
    }

    const opStat = rec.opSelectivities.get(dbOpKey);
    const estDbRows = opStat && opStat.count > 0 ? opStat.ewmaRows : rec.fastRows;
    const scanBase = Math.max(1, rec.ewmaScanRows);
    const dbSelQuantile = dbOpKey === 'scan' ? 1.0 : Math.max(0.001, Math.min(1.0, estDbRows / scanBase));

    let modRet = 1.0;
    if (modKey !== 'none') {
      const modStat = rec.modRetentions.get(modKey);
      if (modStat && modStat.count > 0) {
        modRet = Math.max(0.001, Math.min(1.0, modStat.ewmaRatio));
      } else if (node?.modifiers?._limit !== undefined && node.modifiers._limit !== null) {
        const lim = Math.max(0, Number(node.modifiers._limit));
        modRet = Math.max(0.001, Math.min(1.0, lim / Math.max(1, estDbRows)));
      } else if (modKey.includes('cel')) {
        modRet = 0.35;
      }
    }

    return {
      ewmaBaseMs: rec.fastMs,
      ewmaKeySlopeMs: rec.ewmaKeySlopeMs,
      ewmaContentionSlopeMs: rec.ewmaContentionSlopeMs,
      ewmaRows: estDbRows,
      ewmaRowsVar: rec.ewmaRowsVar,
      ewmaBytesPerRow: rec.ewmaBytesPerRow,
      ewmaWidthVar: rec.ewmaWidthVar,
      selectivityQuantile: dbSelQuantile,
      dbSelectivityQuantile: dbSelQuantile,
      modRetentionRatio: modRet,
      sampleCount: rec.sampleCount,
      isWarmedUp: rec.sampleCount >= this.warmupMin,
    };
  }

  getEdgeSnapshot(parentType: string, childType: string, fieldName: string): EdgeTelemetrySnapshot {
    const key = `${parentType}.${fieldName}->${childType}`;
    const rec = this.edges.get(key);
    if (!rec || rec.sampleCount === 0) {
      return {
        ewmaFanout: 2.0,
        joinOverfetchRatio: 1.4,
        ewmaJoinExtraMs: 1.5,
        sampleCount: 0,
      };
    }
    return {
      ewmaFanout: rec.ewmaFanout,
      joinOverfetchRatio: rec.joinOverfetchRatio,
      ewmaJoinExtraMs: rec.ewmaJoinExtraMs,
      sampleCount: rec.sampleCount,
    };
  }

  getStitchMsPerRecord(): number {
    return this.ewmaStitchMsPerRecord;
  }

  getWarmupMin(): number {
    return this.warmupMin;
  }

  /**
   * Builds a schema-agnostic SelectivityMap synthesized from online telemetry
   * so the Greedy QueryPlanner fallback operates cleanly without static stats.json.
   */
  toSelectivityMap(): SelectivityMap {
    const sfMap: SelectivityMap = {};
    for (const [entName, rec] of this.entities.entries()) {
      const scanRows = Math.max(1, rec.ewmaScanRows);
      const discreteCats: Record<string, number> = {};
      const attrs: Record<string, any> = {};
      for (const [opKey, st] of rec.opSelectivities.entries()) {
        if (opKey.startsWith('eq:cat:')) {
          const val = opKey.slice('eq:cat:'.length);
          discreteCats[val] = Math.max(0.001, Math.min(1.0, st.ewmaRows / scanRows));
        } else if (opKey.startsWith('eq:')) {
          const attr = opKey.split(':')[1];
          attrs[attr] = { type: 'uniform', params: { sf: Math.max(0.001, Math.min(1.0, st.ewmaRows / scanRows)) } };
        } else if (opKey.startsWith('range:')) {
          const attr = opKey.split(':')[1];
          attrs[attr] = { type: 'uniform', params: { sf: Math.max(0.005, Math.min(1.0, st.ewmaRows / scanRows)) } };
        }
      }
      if (Object.keys(discreteCats).length >= 3) {
        attrs.cat = { type: 'discrete', params: discreteCats };
      } else if (Object.keys(discreteCats).length > 0) {
        const avgCatSf =
          Object.values(discreteCats).reduce((a, b) => a + b, 0) /
          Object.keys(discreteCats).length;
        attrs.cat = { type: 'uniform', params: { sf: avgCatSf } };
      }
      sfMap[entName] = { total_rows: Math.round(scanRows), attributes: attrs };
    }
    for (const [edgeKey, eRec] of this.edges.entries()) {
      const dot = edgeKey.indexOf('.');
      const arrow = edgeKey.indexOf('->');
      if (dot > 0 && arrow > dot) {
        const parentType = edgeKey.slice(0, dot);
        const field = edgeKey.slice(dot + 1, arrow);
        if (!sfMap[parentType]) sfMap[parentType] = { total_rows: 100, attributes: {} };
        sfMap[parentType].attributes[field] = {
          type: 'uniform-branching-factor',
          params: { avg_list_size: Math.max(0.5, eRec.ewmaFanout) },
        };
      }
    }
    return sfMap;
  }

  isQueryWarmedUp(root: QueryNode): boolean {
    let warmed = true;
    const check = (n: QueryNode) => {
      const rec = this.entities.get(n.type);
      if (!rec || rec.sampleCount < this.warmupMin) warmed = false;
      if (n.children) {
        for (const c of n.children) check(c);
      }
    };
    check(root);
    return warmed;
  }

  /**
   * Records observed execution telemetry + optional measured stitch/DB byte breakdown,
   * updating dual-timescale EWMAs, online same_store covariation, and ADWIN drift detectors.
   */
  recordExecution(
    rootNode: QueryNode,
    report: ExecutionReport,
    extra?: {
      stitchMs?: number;
      perNodeDbBytes?: Map<number, number>;
    }
  ): DriftReport {
    this.queryCounter += 1;
    const driftedEntities = new Set<string>();
    const driftedStores = new Set<string>();

    const nodesById = new Map<number, QueryNode>();
    const collect = (n: QueryNode) => {
      nodesById.set(n.node_id, n);
      if (n.children) n.children.forEach(collect);
    };
    collect(rootNode);

    const metricsById = new Map<number, NodeRuntimeTelemetry>();
    for (const m of report.snapshot.node_metrics) {
      metricsById.set(m.node_id, m);
    }

    // 1. Identify concurrent intervals per settled node to estimate contention + same_store covariation
    const settledMetrics = report.snapshot.node_metrics.filter((m) => m.status === 'SETTLED');
    const residuals: Array<{ entity: string; residual: number; start: number; end: number }> = [];

    for (const m of settledMetrics) {
      const qNode = nodesById.get(m.node_id);
      if (!qNode) continue;

      const execMs = Math.max(0.05, m.settled_at_ms - m.executed_at_ms);
      const rec = this.getOrCreateEntity(qNode.type);
      const prevFast = rec.fastMs;

      // Identify whether this execution embedded one or more PRUNE_JOIN children;
      // joined executions must not corrupt standalone per-entity latency/row estimates.
      const prunedChildren = (qNode.children ?? []).filter(
        (c) => metricsById.get(c.node_id)?.status === 'PRUNED'
      );
      const hasPrunedChild = prunedChildren.length > 0;

      // Count how many other settled tasks overlapped on the same store
      let concurrentSameStore = 0;
      for (const other of settledMetrics) {
        if (other.node_id === m.node_id) continue;
        const otherNode = nodesById.get(other.node_id);
        if (!otherNode) continue;
        const overlaps =
          other.executed_at_ms <= m.settled_at_ms && other.settled_at_ms >= m.executed_at_ms;
        if (overlaps && this.areSameStore(qNode.type, otherNode.type)) {
          concurrentSameStore += 1;
        }
      }

      const alpha = rec.sampleCount === 0 ? 1.0 : this.fastAlpha;
      const slowA = rec.sampleCount === 0 ? 1.0 : this.slowAlpha;

      // Update key-scaling slope via normalized stochastic gradient step (standalone runs only)
      const predMs =
        rec.fastMs +
        rec.ewmaKeySlopeMs * m.inbound_filter_keys_count +
        rec.ewmaContentionSlopeMs * concurrentSameStore;
      const err = execMs - predMs;
      if (!hasPrunedChild || rec.sampleCount === 0) {
        if (rec.sampleCount > 0) {
          if (m.inbound_filter_keys_count > 0) {
            const step = 0.05 * (err / (1 + m.inbound_filter_keys_count));
            rec.ewmaKeySlopeMs = Math.max(0, Math.min(5.0, rec.ewmaKeySlopeMs + step));
          }
          if (concurrentSameStore > 0) {
            const cStep = 0.08 * (err / (1 + concurrentSameStore));
            rec.ewmaContentionSlopeMs = Math.max(0, Math.min(200.0, rec.ewmaContentionSlopeMs + cStep));
          }
        }

        // Base latency update (residual after subtracting key/contention effects)
        const baseTarget = hasPrunedChild ? Math.max(0.05, execMs * 0.55) : execMs;
        const impliedBase = Math.max(
          0.05,
          baseTarget -
            rec.ewmaKeySlopeMs * m.inbound_filter_keys_count -
            rec.ewmaContentionSlopeMs * concurrentSameStore
        );
        rec.fastMs = (1 - alpha) * rec.fastMs + alpha * impliedBase;
        rec.slowMs = (1 - slowA) * rec.slowMs + slowA * impliedBase;

        // Use pre-modifier DB rows (`raw_records_count`) so CEL `_filter` and `_limit` never
        // corrupt DB selectivity or `bytes / row` estimates.
        const rawRows = Math.max(0, m.raw_records_count ?? m.records_count);
        const postRows = Math.max(0, m.records_count);
        const rowDiff = rawRows - rec.fastRows;
        rec.ewmaRowsVar =
          rec.sampleCount === 0 ? 0 : 0.85 * rec.ewmaRowsVar + 0.15 * rowDiff * rowDiff;
        rec.fastRows = (1 - alpha) * rec.fastRows + alpha * rawRows;
        rec.slowRows = (1 - slowA) * rec.slowRows + slowA * rawRows;

        const ops = getOperatorSignature(qNode);
        if (ops.dbOpKey === 'scan' && m.inbound_filter_keys_count === 0) {
          rec.ewmaScanRows =
            rec.sampleCount === 0
              ? Math.max(1, rawRows)
              : 0.9 * rec.ewmaScanRows + 0.1 * Math.max(1, rawRows);
        } else if (rawRows > rec.ewmaScanRows) {
          rec.ewmaScanRows = 0.8 * rec.ewmaScanRows + 0.2 * rawRows;
        }

        const prevOp = rec.opSelectivities.get(ops.dbOpKey) ?? { ewmaRows: rawRows, count: 0 };
        const opA = prevOp.count === 0 ? 1.0 : 0.2;
        rec.opSelectivities.set(ops.dbOpKey, {
          ewmaRows: (1 - opA) * prevOp.ewmaRows + opA * rawRows,
          count: prevOp.count + 1,
        });

        if (ops.modKey !== 'none' && rawRows > 0) {
          const obsRet = Math.max(0.0, Math.min(1.0, postRows / rawRows));
          const prevMod = rec.modRetentions.get(ops.modKey) ?? { ewmaRatio: obsRet, count: 0 };
          const modA = prevMod.count === 0 ? 1.0 : 0.2;
          rec.modRetentions.set(ops.modKey, {
            ewmaRatio: (1 - modA) * prevMod.ewmaRatio + modA * obsRet,
            count: prevMod.count + 1,
          });
        }

        const nodeBytes = extra?.perNodeDbBytes?.get(m.node_id);
        if (!hasPrunedChild && nodeBytes !== undefined && rawRows > 0) {
          const bpr = nodeBytes / rawRows;
          const wDiff = bpr - rec.ewmaBytesPerRow;
          rec.ewmaWidthVar =
            rec.sampleCount === 0 ? 0 : 0.85 * rec.ewmaWidthVar + 0.15 * wDiff * wDiff;
          const wA = rec.sampleCount === 0 ? 1.0 : 0.15;
          rec.ewmaBytesPerRow = (1 - wA) * rec.ewmaBytesPerRow + wA * bpr;
        }

        if (!hasPrunedChild) {
          rec.sampleCount += 1;
        }
      } else {
        // Attribute incremental latency beyond standalone parent time across all transitive
        // PRUNED edges in qNode's subtree, normalized by joined-row scale so large-fanout
        // queries do not over-penalize small-cardinality parents.
        const prunedSubtreeEdges: Array<{ parentType: string; child: QueryNode }> = [];
        const walkPruned = (curParent: QueryNode) => {
          for (const ch of curParent.children ?? []) {
            if (metricsById.get(ch.node_id)?.status === 'PRUNED') {
              prunedSubtreeEdges.push({ parentType: curParent.type, child: ch });
              walkPruned(ch);
            }
          }
        };
        walkPruned(qNode);
        const incrementalMs = Math.max(
          0.1,
          execMs -
            rec.fastMs -
            rec.ewmaKeySlopeMs * m.inbound_filter_keys_count -
            rec.ewmaContentionSlopeMs * concurrentSameStore
        );
        const perEdgeExtra = incrementalMs / Math.max(1, prunedSubtreeEdges.length);
        const pObsRows = Math.max(1, m.records_count);
        for (const pe of prunedSubtreeEdges) {
          const fieldName = pe.child.activePath ? pe.child.activePath.split('.').pop()! : pe.child.type;
          const eRec = this.getOrCreateEdge(pe.parentType, pe.child.type, fieldName);
          const scaleObs = 1.0 + Math.min(12.0, Math.max(0, (pObsRows * Math.max(1, eRec.ewmaFanout) - 40) / 160));
          const normExtra = perEdgeExtra / scaleObs;
          eRec.ewmaJoinExtraMs =
            eRec.sampleCount === 0 ? normExtra : 0.8 * eRec.ewmaJoinExtraMs + 0.2 * normExtra;
        }
      }

      // Entity-level ADWIN / Page-Hinkley drift check with hysteresis (guarded against sub-4ms timer jitter)
      const absGap = Math.abs(rec.fastMs - rec.slowMs);
      const relGap = absGap / Math.max(1.0, rec.slowMs);
      if (
        !hasPrunedChild &&
        rec.sampleCount >= 15 &&
        this.queryCounter - rec.lastDriftQueryIdx >= this.cooldownQueries &&
        absGap > 4.0 &&
        relGap > Math.max(this.driftDeltaFactor, 0.45)
      ) {
        const pctChange = Math.abs(rec.fastMs - prevFast) / Math.max(1.0, prevFast);
        if (pctChange >= 0.05 || relGap > this.driftDeltaFactor) {
          driftedEntities.add(qNode.type);
          rec.lastDriftQueryIdx = this.queryCounter;
          rec.slowMs = rec.fastMs;
          rec.slowRows = rec.fastRows;
        }
      }

      // Store-level ADWIN drift detector
      const storeTag = this.getResolvedStoreTag(qNode.type);
      let sRec = this.stores.get(storeTag);
      if (!sRec) {
        sRec = {
          fastMs: execMs,
          slowMs: execMs,
          phSum: 0,
          phMin: 0,
          sampleCount: 0,
          lastDriftQueryIdx: -1000,
        };
        this.stores.set(storeTag, sRec);
      }
      if (!hasPrunedChild) {
        const sA = sRec.sampleCount === 0 ? 1.0 : this.fastAlpha;
        const sSlowA = sRec.sampleCount === 0 ? 1.0 : this.slowAlpha;
        sRec.fastMs = (1 - sA) * sRec.fastMs + sA * execMs;
        sRec.slowMs = (1 - sSlowA) * sRec.slowMs + sSlowA * execMs;
        sRec.sampleCount += 1;
      }

      const storeAbsGap = Math.abs(sRec.fastMs - sRec.slowMs);
      const storeGap = storeAbsGap / Math.max(1.0, sRec.slowMs);
      if (
        !hasPrunedChild &&
        sRec.sampleCount >= 15 &&
        this.queryCounter - sRec.lastDriftQueryIdx >= this.cooldownQueries &&
        storeAbsGap > 5.0 &&
        storeGap > Math.max(this.driftDeltaFactor, 0.55)
      ) {
        driftedStores.add(storeTag);
        sRec.lastDriftQueryIdx = this.queryCounter;
        sRec.slowMs = sRec.fastMs;
      }

      residuals.push({
        entity: qNode.type,
        residual: err,
        start: m.executed_at_ms,
        end: m.settled_at_ms,
      });
    }

    // 2. Online same_store inference via concurrent latency-residual co-variation
    for (let i = 0; i < residuals.length; i++) {
      for (let j = i + 1; j < residuals.length; j++) {
        const a = residuals[i];
        const b = residuals[j];
        if (a.entity === b.entity) continue;
        const overlaps = a.start <= b.end && b.start <= a.end;
        if (!overlaps) continue;

        const [first, second] = a.entity < b.entity ? [a, b] : [b, a];
        const pairKey = `${first.entity}|${second.entity}`;
        let cov = this.covariations.get(pairKey);
        if (!cov) {
          cov = { n: 0, meanX: 0, meanY: 0, cXY: 0, m2X: 0, m2Y: 0 };
          this.covariations.set(pairKey, cov);
        }
        cov.n += 1;
        const dx = first.residual - cov.meanX;
        cov.meanX += dx / cov.n;
        const dy = second.residual - cov.meanY;
        cov.meanY += dy / cov.n;
        cov.cXY += dx * (second.residual - cov.meanY);
        cov.m2X += dx * (first.residual - cov.meanX);
        cov.m2Y += dy * (second.residual - cov.meanY);

        if (cov.n >= 8 && cov.m2X > 0 && cov.m2Y > 0) {
          const corr = cov.cXY / Math.sqrt(cov.m2X * cov.m2Y);
          if (corr > 0.45) {
            const gA = this.inferredStoreGroups.get(first.entity) ?? `inferred:${first.entity}`;
            this.inferredStoreGroups.set(first.entity, gA);
            this.inferredStoreGroups.set(second.entity, gA);
          }
        }
      }
    }

    // 3. Edge-level fan-out, pruning overfetch statistics & pruned child sample warmup
    const markPrunedSubtreeWarmup = (pNode: QueryNode, pObjs: any[]) => {
      if (!pNode.children) return;
      for (const ch of pNode.children) {
        const cMet = metricsById.get(ch.node_id);
        if (!cMet || cMet.status !== 'PRUNED') continue;
        const fName = ch.activePath ? ch.activePath.split('.').pop()! : ch.type;
        const nestedObjs: any[] = [];
        for (const pRow of pObjs) {
          const val = (pRow as Record<string, any>)?.[fName];
          if (Array.isArray(val)) nestedObjs.push(...val);
          else if (val && typeof val === 'object') nestedObjs.push(val);
        }
        const cEnt = this.getOrCreateEntity(ch.type);
        if (cEnt.sampleCount === 0 && nestedObjs.length > 0) {
          cEnt.fastRows = nestedObjs.length;
          cEnt.slowRows = nestedObjs.length;
          const bprEst = Buffer.byteLength(JSON.stringify(nestedObjs[0]), 'utf8');
          if (bprEst > 0) cEnt.ewmaBytesPerRow = bprEst;
        }
        cEnt.sampleCount += 1;
        markPrunedSubtreeWarmup(ch, nestedObjs);
      }
    };

    const updateEdges = (parent: QueryNode) => {
      if (!parent.children) return;
      const pMetric = metricsById.get(parent.node_id);
      if (pMetric && pMetric.status === 'SETTLED') {
        markPrunedSubtreeWarmup(parent, Array.isArray(parent.results) ? parent.results : []);
      }
      for (const child of parent.children) {
        const cMetric = metricsById.get(child.node_id);
        const fieldName = child.activePath ? child.activePath.split('.').pop()! : child.type;
        const eRec = this.getOrCreateEdge(parent.type, child.type, fieldName);

        if (pMetric && cMetric) {
          const pPostRows = Math.max(0, pMetric.records_count);
          const cRawRows = Math.max(0, cMetric.raw_records_count ?? cMetric.records_count);
          if (cMetric.status === 'SETTLED' && pMetric.status === 'SETTLED' && pPostRows > 0) {
            const obsFanout = cRawRows / Math.max(1, pPostRows);
            eRec.ewmaFanout =
              eRec.sampleCount === 0 ? obsFanout : 0.8 * eRec.ewmaFanout + 0.2 * obsFanout;
            eRec.sampleCount += 1;
          } else if (cMetric.status === 'PRUNED' && pMetric.status === 'SETTLED') {
            // Count nested records embedded in parent
            let embeddedCount = 0;
            for (const pRow of parent.results ?? []) {
              const nested = (pRow as Record<string, any>)?.[fieldName];
              if (Array.isArray(nested)) embeddedCount += nested.length;
              else if (nested && typeof nested === 'object') embeddedCount += 1;
            }
            const obsFanout =
              pPostRows > 0 ? embeddedCount / pPostRows : eRec.ewmaFanout;
            eRec.ewmaFanout =
              eRec.sampleCount === 0 ? obsFanout : 0.8 * eRec.ewmaFanout + 0.2 * obsFanout;
            // Denormalized 1:N join transfers parent columns alongside each child row.
            const pEnt = this.getOrCreateEntity(parent.type);
            const cEnt = this.getOrCreateEntity(child.type);
            const pBpr = Math.max(16, pEnt.ewmaBytesPerRow);
            const cBpr = Math.max(16, cEnt.ewmaBytesPerRow);
            const overfetchEst =
              obsFanout > 1.05 ? Math.max(1.0, 1.0 + 0.65 * (pBpr / cBpr)) : 1.0;
            eRec.joinOverfetchRatio = 0.8 * eRec.joinOverfetchRatio + 0.2 * overfetchEst;
            eRec.sampleCount += 1;
          }
        }
        updateEdges(child);
      }
    };
    updateEdges(rootNode);

    // 4. Stitching overhead telemetry
    if (extra?.stitchMs !== undefined) {
      const totalStitchedRows = settledMetrics.reduce((s, m) => s + m.records_count, 0);
      if (totalStitchedRows > 0) {
        const obs = extra.stitchMs / totalStitchedRows;
        this.ewmaStitchMsPerRecord = 0.85 * this.ewmaStitchMsPerRecord + 0.15 * obs;
      }
    }

    return { driftedEntities, driftedStores };
  }
}
