import type { QueryNode, SchemaGraph } from '@spanql/ql-lib';
import type { SelectivityMap } from '../../io/sfmp/types.js';
import { calculateNodeSelectivity } from '../../selectivity/calculator.js';
import {
  EDGE_FEAT_DIM,
  NODE_FEAT_DIM,
  type EdgeActionMode,
  type ExtractedGraphFeatures,
  type QueryEdgeInfo,
  type SfmpNodePrior,
} from './types.js';
import type { OnlineTelemetryProfiler } from './telemetry-profiler.js';

function isRelationList(schemaGraph: SchemaGraph, parentType: string, fieldName: string): boolean {
  const nodeDef = schemaGraph.get(parentType);
  if (!nodeDef) return false;
  if (nodeDef.edges?.data) {
    for (const edge of nodeDef.edges.data) {
      const bound = edge.bound.find((b) => b.attr === fieldName);
      if (bound) return bound.type === 'HAS_MANY';
    }
  }
  const attrDef = nodeDef.attributes.find((a) => a.attr_name === fieldName);
  return attrDef ? attrDef.type.startsWith('[') && attrDef.type.endsWith(']') : false;
}

function canParentPruneChild(schemaGraph: SchemaGraph, parentType: string, child: QueryNode): boolean {
  const childDef = schemaGraph.get(child.type);
  if (!childDef?.edges?.prune) return false;
  const pruneEdge = childDef.edges.prune.find((e) => e.to === parentType && e.type === 'child');
  if (!pruneEdge) return false;
  const activeFilters = child.params.filter((p) => p.value.set).map((p) => p.attr);
  return activeFilters.every((attr) => pruneEdge.prune_params.includes(attr));
}

export function extractQueryTopology(
  root: QueryNode,
  schemaGraph: SchemaGraph
): {
  nodes: QueryNode[];
  edges: QueryEdgeInfo[];
  depths: Map<number, number>;
  subtreeSizes: Map<number, number>;
  maxDepth: number;
} {
  const nodes: QueryNode[] = [];
  const edges: QueryEdgeInfo[] = [];
  const depths = new Map<number, number>();
  const subtreeSizes = new Map<number, number>();
  let maxDepth = 1;

  function visit(node: QueryNode, depth: number): number {
    nodes.push(node);
    depths.set(node.node_id, depth);
    if (depth > maxDepth) maxDepth = depth;
    let size = 1;
    if (node.children) {
      for (const child of node.children) {
        const fieldName = child.activePath ? child.activePath.split('.').pop()! : child.type;
        const isList = isRelationList(schemaGraph, node.type, fieldName);
        const canPrune = canParentPruneChild(schemaGraph, node.type, child);
        const hasPtoC = Boolean(
          schemaGraph.get(node.type)?.edges?.result?.some((e) => e.to === child.type)
        );
        const hasCtoP = Boolean(
          schemaGraph.get(child.type)?.edges?.result?.some((e) => e.to === node.type)
        );

        const eligibleModes: EdgeActionMode[] = [];
        if (canPrune) eligibleModes.push('PRUNE_JOIN');
        if (hasPtoC) eligibleModes.push('CHAIN_TOP_DOWN');
        if (hasCtoP) eligibleModes.push('CHAIN_BOTTOM_UP');
        // SPECULATE_PARALLEL is always valid whenever resolvers handle unlinked parents/children
        eligibleModes.push('SPECULATE_PARALLEL');

        edges.push({
          edgeKey: `${node.node_id}->${child.node_id}`,
          parent: node,
          child,
          fieldName,
          isList,
          canPrune,
          hasPtoC,
          hasCtoP,
          eligibleModes,
        });
        size += visit(child, depth + 1);
      }
    }
    subtreeSizes.set(node.node_id, size);
    return size;
  }

  visit(root, 1);
  return { nodes, edges, depths, subtreeSizes, maxDepth };
}

export function getOperatorSignature(node: QueryNode): {
  hasActive: number;
  opEq: number;
  opRange: number;
  opOther: number;
  hasCel: number;
  hasLimit: number;
  dbOpKey: string;
  modKey: string;
  primaryOpKey: string;
} {
  let hasActive = 0;
  let opEq = 0;
  let opRange = 0;
  let opOther = 0;
  const dbTags: string[] = [];

  for (const p of node.params) {
    if (!p.value.set) continue;
    hasActive = 1;
    const fn = p.value.op.fn;
    if (fn === 'set') {
      opEq = 1;
      const rawVal = p.value.op.params[0];
      const disc =
        p.attr !== 'id' &&
        p.attr !== 'label' &&
        (typeof rawVal === 'string' || typeof rawVal === 'boolean') &&
        String(rawVal).length <= 16
          ? String(rawVal)
          : '*';
      dbTags.push(`eq:${p.attr}:${disc}`);
    } else if (fn === 'gt' || fn === 'gte' || fn === 'lt' || fn === 'lte' || fn === 'rng') {
      opRange = 1;
      const rawNum = Number(p.value.op.params[0]);
      const bucket = Number.isFinite(rawNum) ? Math.round(Math.log1p(Math.abs(rawNum)) * 2) : 0;
      dbTags.push(`range:${p.attr}:${fn}:b${bucket}`);
    } else {
      opOther = 1;
      dbTags.push(`${fn}:${p.attr}`);
    }
  }

  const hasCel = node.modifiers?._filter ? 1 : 0;
  const hasLimit =
    (node.modifiers?._limit !== undefined && node.modifiers?._limit !== null) ||
    (node.modifiers?._offset !== undefined && node.modifiers?._offset !== null)
      ? 1
      : 0;

  const uniqueDb = [...new Set(dbTags)].sort();
  const modParts: string[] = [];
  if (hasCel) modParts.push('cel');
  if (hasLimit) {
    const lim = node.modifiers?._limit;
    modParts.push(lim !== undefined && lim !== null ? `limit:${Math.round(Math.log1p(Math.max(0, Number(lim))) * 2)}` : 'limit');
  }

  const dbOpKey = uniqueDb.length > 0 ? uniqueDb.join('+') : 'scan';
  const modKey = modParts.length > 0 ? modParts.join('+') : 'none';
  const primaryOpKey = modKey === 'none' ? dbOpKey : `${dbOpKey}|${modKey}`;

  return {
    hasActive,
    opEq,
    opRange,
    opOther,
    hasCel,
    hasLimit,
    dbOpKey,
    modKey,
    primaryOpKey,
  };
}

function getSchemaTypeSummary(
  node: QueryNode,
  schemaGraph: SchemaGraph
): {
  activeIsString: number;
  activeIsNumber: number;
  activeIsBoolean: number;
  activeIsId: number;
  fracListAttrs: number;
} {
  const def = schemaGraph.get(node.type);
  if (!def) {
    return { activeIsString: 0, activeIsNumber: 0, activeIsBoolean: 0, activeIsId: 0, fracListAttrs: 0 };
  }
  const attrTypeMap = new Map<string, string>();
  let listCount = 0;
  for (const attr of def.attributes) {
    const clean = attr.type.replace(/\?$/, '');
    attrTypeMap.set(attr.attr_name, clean);
    if (clean.startsWith('[') && clean.endsWith(']')) listCount += 1;
  }
  let activeIsString = 0;
  let activeIsNumber = 0;
  let activeIsBoolean = 0;
  let activeIsId = 0;
  for (const p of node.params) {
    if (!p.value.set) continue;
    const t = attrTypeMap.get(p.attr);
    if (t === 'string') activeIsString = 1;
    else if (t === 'number') activeIsNumber = 1;
    else if (t === 'boolean') activeIsBoolean = 1;
    else if (t === 'ID') activeIsId = 1;
  }
  return {
    activeIsString,
    activeIsNumber,
    activeIsBoolean,
    activeIsId,
    fracListAttrs: listCount / Math.max(1, def.attributes.length),
  };
}

export function extractGraphFeatures(
  root: QueryNode,
  schemaGraph: SchemaGraph,
  profiler: OnlineTelemetryProfiler,
  sfMap?: SelectivityMap
): ExtractedGraphFeatures {
  const { nodes, edges, depths, subtreeSizes, maxDepth } = extractQueryTopology(root, schemaGraph);
  const totalNodes = Math.max(1, nodes.length);
  const nodeIndexById = new Map<number, number>();
  nodes.forEach((n, idx) => nodeIndexById.set(n.node_id, idx));

  const nodeFeatures: Float32Array[] = [];
  const sfmpNodePriors: SfmpNodePrior[] = [];
  const nodeModRetentions: number[] = [];
  const storeIds: number[] = [];
  const storeGroupMap = new Map<string, number>();

  for (let i = 0; i < nodes.length; i++) {
    const node = nodes[i];
    const depth = depths.get(node.node_id) ?? 1;
    const subtree = subtreeSizes.get(node.node_id) ?? 1;
    const deg = (node.parent ? 1 : 0) + (node.children?.length ?? 0);
    const ops = getOperatorSignature(node);
    const stats = profiler.getEntitySnapshot(node.type, ops.dbOpKey, ops.modKey, node);
    const typeSum = getSchemaTypeSummary(node, schemaGraph);

    const entSfmp = sfMap?.[node.type];
    const hasSfmpPrior = Boolean(entSfmp && entSfmp.total_rows > 0);
    const sfmpSel = hasSfmpPrior ? calculateNodeSelectivity(node, sfMap!) : stats.dbSelectivityQuantile;
    const sfmpTotalRows = hasSfmpPrior ? Math.max(1, entSfmp!.total_rows) : 0;
    const effDbSel = hasSfmpPrior ? sfmpSel : stats.dbSelectivityQuantile;
    const effDbRows = hasSfmpPrior ? Math.max(1, sfmpTotalRows * sfmpSel) : stats.ewmaRows;

    sfmpNodePriors.push({
      hasPrior: hasSfmpPrior,
      selectivity: effDbSel,
      totalRows: sfmpTotalRows,
    });
    nodeModRetentions.push(stats.modRetentionRatio);

    const vec = new Float32Array(NODE_FEAT_DIM);
    vec[0] = depth / Math.max(1, maxDepth); // relative depth [0,1]
    vec[1] = depth === 1 ? 1 : 0;
    vec[2] = depth === 2 ? 1 : 0;
    vec[3] = depth === 3 ? 1 : 0;
    vec[4] = depth >= 4 ? 1 : 0;
    vec[5] = subtree / totalNodes;
    vec[6] = Math.min(1, deg / 4);
    vec[7] = ops.hasActive;
    vec[8] = ops.opEq;
    vec[9] = ops.opRange;
    vec[10] = ops.opOther;
    vec[11] = ops.hasCel;
    vec[12] = ops.hasLimit;
    vec[13] = effDbSel;
    vec[14] = Math.log1p(Math.max(0, stats.ewmaBaseMs)) / 6.0;
    vec[15] = Math.log1p(Math.max(0, stats.ewmaKeySlopeMs * 100)) / 6.0;
    vec[16] = Math.log1p(Math.max(0, effDbRows)) / 12.0;
    vec[17] = Math.min(1, stats.sampleCount / 50.0);
    // Explicit row width & variance features for 1:N overfetch ratio estimation
    vec[18] = Math.log1p(Math.max(1, stats.ewmaBytesPerRow)) / 8.0;
    vec[19] = Math.log1p(Math.max(0, Math.sqrt(stats.ewmaWidthVar))) / 8.0;
    vec[20] = Math.log1p(Math.max(0, Math.sqrt(stats.ewmaRowsVar))) / 12.0;
    vec[21] = Math.log1p(Math.max(0, stats.ewmaContentionSlopeMs)) / 5.0;
    // SFMP priors, server modifier retention, and SpanQL primitive-type priors
    vec[22] = hasSfmpPrior ? 1 : 0;
    vec[23] = hasSfmpPrior ? Math.log1p(sfmpTotalRows) / 12.0 : 0;
    vec[24] = stats.modRetentionRatio;
    vec[25] = typeSum.activeIsString;
    vec[26] = typeSum.activeIsNumber;
    vec[27] = typeSum.activeIsBoolean;
    vec[28] = typeSum.activeIsId;
    vec[29] = typeSum.fracListAttrs;

    nodeFeatures.push(vec);

    const storeTag = profiler.getResolvedStoreTag(node.type);
    let sid = storeGroupMap.get(storeTag);
    if (sid === undefined) {
      sid = storeGroupMap.size;
      storeGroupMap.set(storeTag, sid);
    }
    storeIds.push(sid);
  }

  const sameStorePairs: Array<[number, number]> = [];
  for (let i = 0; i < nodes.length; i++) {
    for (let j = i + 1; j < nodes.length; j++) {
      if (profiler.areSameStore(nodes[i].type, nodes[j].type)) {
        sameStorePairs.push([i, j]);
      }
    }
  }

  // Track incoming parent edge index for each node to condition edge contexts locally
  const incomingEdgeIdx = new Int32Array(nodes.length).fill(-1);
  edges.forEach((edge, eIdx) => {
    const cIdx = nodeIndexById.get(edge.child.node_id)!;
    incomingEdgeIdx[cIdx] = eIdx;
  });

  const parentEdgeIndices: number[] = [];
  const edgeFeatures: Float32Array[] = [];
  const sfmpEdgeBranching: number[] = [];

  for (let eIdx = 0; eIdx < edges.length; eIdx++) {
    const edge = edges[eIdx];
    const pIdx = nodeIndexById.get(edge.parent.node_id)!;
    const cIdx = nodeIndexById.get(edge.child.node_id)!;
    const pEdgeIdx = incomingEdgeIdx[pIdx];
    parentEdgeIndices.push(pEdgeIdx);

    const pOps = getOperatorSignature(edge.parent);
    const cOps = getOperatorSignature(edge.child);
    const pStats = profiler.getEntitySnapshot(edge.parent.type, pOps.dbOpKey, pOps.modKey, edge.parent);
    const cStats = profiler.getEntitySnapshot(edge.child.type, cOps.dbOpKey, cOps.modKey, edge.child);
    const eStats = profiler.getEdgeSnapshot(edge.parent.type, edge.child.type, edge.fieldName);

    const pPrior = sfmpNodePriors[pIdx];
    const cPrior = sfmpNodePriors[cIdx];
    const bfCfg = sfMap?.[edge.parent.type]?.attributes?.[edge.fieldName];
    const hasEdgeSfmp = Boolean(
      bfCfg?.type === 'uniform-branching-factor' && bfCfg.params?.avg_list_size > 0
    );
    const sfmpBf = hasEdgeSfmp ? Number(bfCfg!.params!.avg_list_size) : 0;
    sfmpEdgeBranching.push(sfmpBf);

    const effFanout = hasEdgeSfmp ? sfmpBf : eStats.ewmaFanout;
    const pDbRows = pPrior.hasPrior ? Math.max(1, pPrior.totalRows * pPrior.selectivity) : pStats.ewmaRows;
    const cDbRows = cPrior.hasPrior ? Math.max(1, cPrior.totalRows * cPrior.selectivity) : cStats.ewmaRows;

    const pWidth = Math.max(1, pStats.ewmaBytesPerRow);
    const cWidth = Math.max(1, cStats.ewmaBytesPerRow);

    const vec = new Float32Array(EDGE_FEAT_DIM);
    vec[0] = edge.isList ? 1 : 0;
    vec[1] = edge.canPrune ? 1 : 0;
    vec[2] = edge.hasPtoC ? 1 : 0;
    vec[3] = edge.hasCtoP ? 1 : 0;
    vec[4] = edge.hasPtoC && edge.hasCtoP ? 1 : 0;
    vec[5] = Math.log1p(Math.max(0, effFanout)) / 5.0;
    vec[6] = Math.log1p(Math.max(0, eStats.joinOverfetchRatio)) / 3.0;
    vec[7] = profiler.areSameStore(edge.parent.type, edge.child.type) ? 1 : 0;
    vec[8] = pPrior.selectivity;
    vec[9] = cPrior.selectivity;
    vec[10] = Math.log1p(Math.max(0, pDbRows)) / 12.0;
    vec[11] = Math.log1p(Math.max(0, cDbRows)) / 12.0;
    // Explicit parent_width, child_width, overfetch ratio log(1 + p_w/c_w), root-incident flag
    vec[12] = Math.log1p(pWidth) / 8.0;
    vec[13] = Math.log1p(cWidth) / 8.0;
    vec[14] = Math.min(4.0, Math.log1p(pWidth / cWidth)) / 2.0;
    vec[15] = pEdgeIdx === -1 ? 1.0 : 0.0;
    // SFMP edge branching factor + parent/child post-modifier retention ratios
    vec[16] = hasEdgeSfmp ? 1 : 0;
    vec[17] = hasEdgeSfmp ? Math.log1p(sfmpBf) / 5.0 : 0;
    vec[18] = nodeModRetentions[pIdx];
    vec[19] = nodeModRetentions[cIdx];
    edgeFeatures.push(vec);
  }

  return {
    nodes,
    edges,
    parentEdgeIndices,
    nodeIndexById,
    nodeFeatures,
    edgeFeatures,
    sameStorePairs,
    storeIds,
    sfmpNodePriors,
    sfmpEdgeBranching,
  };
}
