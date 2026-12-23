import type {
  CostPredictionTable,
  EdgeActionMode,
  EdgeModeCost,
  ExtractedGraphFeatures,
  NodeModeCost,
  ParetoPlanCandidate,
  ResidualLookupTable,
} from './types.js';
import type { OnlineTelemetryProfiler } from './telemetry-profiler.js';
import { getOperatorSignature } from './feature-extractor.js';
import { modeToCandIdx, modeToContextIdx } from './pareto-search.js';

export interface CostModel {
  readonly name: string;
  predictCostTable(
    features: ExtractedGraphFeatures,
    profiler: OnlineTelemetryProfiler
  ): CostPredictionTable;
}

/**
 * Primary fair non-ML baseline: uses the exact same online EWMA telemetry,
 * empirical joint selectivity quantiles, and `same_store` tags with additive
 * linear cost formulas.
 */
export class AnalyticalLinearCostModel implements CostModel {
  readonly name = 'analytical_linear';

  predictCostTable(
    features: ExtractedGraphFeatures,
    profiler: OnlineTelemetryProfiler
  ): CostPredictionTable {
    const t0 = performance.now();
    const { nodes, edges } = features;

    const nodeStandalone: NodeModeCost[] = [];
    const nodeUnderParentChain: NodeModeCost[] = [];
    const nodeUnderChildChain: NodeModeCost[] = [];

    let minSamples = Infinity;

    for (let i = 0; i < nodes.length; i++) {
      const n = nodes[i];
      const ops = getOperatorSignature(n);
      const snap = profiler.getEntitySnapshot(n.type, ops.dbOpKey, ops.modKey, n);
      if (snap.sampleCount < minSamples) minSamples = snap.sampleCount;

      const scanSnap = profiler.getEntitySnapshot(n.type, 'scan');
      const sfmpPrior = features.sfmpNodePriors?.[i];
      const fullRows = Math.max(1, sfmpPrior?.hasPrior ? sfmpPrior.totalRows : scanSnap.ewmaRows);
      const estDbSel = sfmpPrior?.hasPrior ? sfmpPrior.selectivity : snap.dbSelectivityQuantile;
      const filteredDbRows = sfmpPrior?.hasPrior
        ? Math.max(1, fullRows * estDbSel)
        : Math.max(1, snap.ewmaRows);
      const retainedRows = Math.max(1, filteredDbRows * snap.modRetentionRatio);
      const bytesPerRow = snap.ewmaBytesPerRow;

      // Standalone (no upstream key filter): DB scans pre-modifier rows, downstream receives post-modifier retained rows
      nodeStandalone.push({
        baseMs: snap.ewmaBaseMs,
        contentionSlopeMs: snap.ewmaContentionSlopeMs,
        dbBytes: filteredDbRows * bytesPerRow,
        rows: retainedRows,
      });

      // Under parent chain: keys bounded by parent's upstream-constrained retained rows.
      // Root node has no incoming parent edge, so its parent-chain cost equals standalone cost.
      const pEdgeIdx = edges.findIndex((e) => e.child.node_id === n.node_id);
      const pEdge = pEdgeIdx >= 0 ? edges[pEdgeIdx] : undefined;
      if (!pEdge) {
        nodeUnderParentChain.push({ ...nodeStandalone[i] });
      } else {
        const pIdx = features.nodeIndexById.get(pEdge.parent.node_id);
        const estInboundKeys =
          pIdx !== undefined && pIdx < nodeUnderParentChain.length
            ? Math.max(1, nodeUnderParentChain[pIdx].rows)
            : (() => {
                const pOps = getOperatorSignature(pEdge.parent);
                const pSnap = profiler.getEntitySnapshot(pEdge.parent.type, pOps.dbOpKey, pOps.modKey, pEdge.parent);
                const pPrior = pIdx !== undefined ? features.sfmpNodePriors?.[pIdx] : undefined;
                const pDb = pPrior?.hasPrior ? Math.max(1, pPrior.totalRows * pPrior.selectivity) : Math.max(1, pSnap.ewmaRows);
                return Math.max(1, pDb * pSnap.modRetentionRatio);
              })();
        const sfmpEdgeBf = features.sfmpEdgeBranching?.[pEdgeIdx] ?? -1;
        const edgeFanout =
          sfmpEdgeBf > 0
            ? sfmpEdgeBf
            : profiler.getEdgeSnapshot(pEdge.parent.type, n.type, pEdge.fieldName).ewmaFanout;
        const parentChainDbRows = Math.min(filteredDbRows, Math.max(1, estInboundKeys * edgeFanout * estDbSel));
        const parentChainRetained = Math.max(1, parentChainDbRows * snap.modRetentionRatio);

        nodeUnderParentChain.push({
          baseMs: snap.ewmaBaseMs + snap.ewmaKeySlopeMs * Math.min(250, estInboundKeys),
          contentionSlopeMs: snap.ewmaContentionSlopeMs,
          dbBytes: parentChainDbRows * bytesPerRow,
          rows: parentChainRetained,
        });
      }

      // Under child chain: constrained by most selective child's retained rows
      const cEdges = edges.filter((e) => e.parent.node_id === n.node_id);
      let childRowsFactor = 1.0;
      let estChildKeys = 10;
      if (cEdges.length > 0) {
        let minChildRows = Infinity;
        for (const ce of cEdges) {
          const cIdx = features.nodeIndexById.get(ce.child.node_id);
          const cPrior = cIdx !== undefined ? features.sfmpNodePriors?.[cIdx] : undefined;
          const cOps = getOperatorSignature(ce.child);
          const cSnap = profiler.getEntitySnapshot(ce.child.type, cOps.dbOpKey, cOps.modKey, ce.child);
          const cDbRows = cPrior?.hasPrior ? Math.max(1, cPrior.totalRows * cPrior.selectivity) : Math.max(1, cSnap.ewmaRows);
          const cRetRows = Math.max(1, cDbRows * cSnap.modRetentionRatio);
          if (cRetRows < minChildRows) {
            minChildRows = cRetRows;
            estChildKeys = Math.max(1, cRetRows);
          }
        }
        childRowsFactor = Math.min(1.0, estChildKeys / fullRows);
      }
      const childChainDbRows = Math.max(1, filteredDbRows * childRowsFactor);
      nodeUnderChildChain.push({
        baseMs: snap.ewmaBaseMs + snap.ewmaKeySlopeMs * Math.min(250, estChildKeys),
        contentionSlopeMs: snap.ewmaContentionSlopeMs,
        dbBytes: childChainDbRows * bytesPerRow,
        rows: Math.max(1, childChainDbRows * snap.modRetentionRatio),
      });
    }

    const edgeCosts: EdgeModeCost[] = [];
    const stitchPerRow = profiler.getStitchMsPerRecord();

    for (let eIdx = 0; eIdx < edges.length; eIdx++) {
      const edge = edges[eIdx];
      const pIdx = features.nodeIndexById.get(edge.parent.node_id)!;
      const cIdx = features.nodeIndexById.get(edge.child.node_id)!;
      const pRows = nodeUnderParentChain[pIdx].rows;
      const cRows = nodeUnderParentChain[cIdx].rows;
      const eSnap = profiler.getEdgeSnapshot(edge.parent.type, edge.child.type, edge.fieldName);
      const sfmpEdgeBf = features.sfmpEdgeBranching?.[eIdx] ?? -1;
      const effFanout = sfmpEdgeBf > 0 ? sfmpEdgeBf : eSnap.ewmaFanout;
      const pOps = getOperatorSignature(edge.parent);
      const cOps = getOperatorSignature(edge.child);
      const pBpr = Math.max(
        16,
        profiler.getEntitySnapshot(edge.parent.type, pOps.dbOpKey, pOps.modKey, edge.parent).ewmaBytesPerRow
      );
      const cBpr = Math.max(
        16,
        profiler.getEntitySnapshot(edge.child.type, cOps.dbOpKey, cOps.modKey, edge.child).ewmaBytesPerRow
      );
      const widthOverfetch = 1.0 + 0.65 * (pBpr / cBpr);
      const widthBasedRatio =
        edge.isList && effFanout > 1.05 ? Math.max(1.0, widthOverfetch) : 1.0;
      const joinOverfetchRatio =
        sfmpEdgeBf > 0 || eSnap.sampleCount === 0
          ? widthBasedRatio
          : 0.5 * widthBasedRatio + 0.5 * eSnap.joinOverfetchRatio;

      // Analytical join estimate: account for child-side filter selectivity on INNER JOIN row count
      const cHasFilter = features.nodeFeatures[cIdx][7] > 0.5;
      const cSel = cHasFilter ? Math.max(0.02, Math.min(1.0, features.edgeFeatures[eIdx][9])) : 1.0;
      const estJoinedRows = pRows * cSel * Math.max(1, effFanout);
      const joinScale = 1.0 + Math.max(0, (estJoinedRows - 40) / 160);
      const extraMs =
        eSnap.sampleCount === 0
          ? edge.isList
            ? eSnap.ewmaJoinExtraMs * Math.log1p(effFanout)
            : eSnap.ewmaJoinExtraMs * 0.5
          : eSnap.ewmaJoinExtraMs * Math.min(12.0, joinScale);
      const pruneBytesMult = edge.isList ? joinOverfetchRatio : 1.0;
      const stitchMs = (pRows + cRows) * stitchPerRow;

      edgeCosts.push({
        pruneJoinParentExtraMs: extraMs,
        pruneJoinBytesMultiplier: pruneBytesMult,
        stitchMs,
        speculatePenaltyBytes: Math.max(0, nodeStandalone[cIdx].dbBytes - nodeUnderParentChain[cIdx].dbBytes),
      });
    }

    const wMin = Math.max(1, profiler.getWarmupMin());
    const uncertainty =
      minSamples === Infinity ? 1.0 : minSamples >= wMin ? 0.0 : Math.max(0, 1.0 - minSamples / wMin);
    return {
      nodeStandalone,
      nodeUnderParentChain,
      nodeUnderChildChain,
      edgeCosts,
      epistemicUncertainty: uncertainty,
      inferenceMs: performance.now() - t0,
    };
  }
}

/**
 * Secondary non-linear analytical ablation: adds closed-form power-law fanout scaling,
 * non-linear stitching amplification, and quadratic concurrency penalty.
 */
export class AnalyticalNonLinearCostModel implements CostModel {
  readonly name = 'analytical_nonlinear';
  private linear = new AnalyticalLinearCostModel();

  predictCostTable(
    features: ExtractedGraphFeatures,
    profiler: OnlineTelemetryProfiler
  ): CostPredictionTable {
    const t0 = performance.now();
    const base = this.linear.predictCostTable(features, profiler);

    for (let i = 0; i < base.nodeStandalone.length; i++) {
      base.nodeStandalone[i].contentionSlopeMs *= 1.35;
      base.nodeUnderParentChain[i].contentionSlopeMs *= 1.35;
      base.nodeUnderChildChain[i].contentionSlopeMs *= 1.35;
    }

    for (let eIdx = 0; eIdx < features.edges.length; eIdx++) {
      const edge = features.edges[eIdx];
      const eSnap = profiler.getEdgeSnapshot(edge.parent.type, edge.child.type, edge.fieldName);
      const sfmpBf = features.sfmpEdgeBranching?.[eIdx] ?? -1;
      if (edge.isList) {
        const fan = Math.max(1, sfmpBf > 0 ? sfmpBf : eSnap.ewmaFanout);
        base.edgeCosts[eIdx].pruneJoinBytesMultiplier = Math.pow(fan, 0.72);
        base.edgeCosts[eIdx].pruneJoinParentExtraMs *= Math.pow(fan, 0.45);
        base.edgeCosts[eIdx].stitchMs *= 1.0 + 0.15 * Math.log1p(fan);
      }
    }

    base.inferenceMs = performance.now() - t0;
    return base;
  }
}

export interface TreeMLPWeights {
  nodeFeatDim: number;
  edgeFeatDim: number;
  hiddenDim: number;
  // Layer weights stored row-major as flat arrays
  nodeIn1W: number[];
  nodeIn1B: number[];
  nodeIn2W: number[];
  nodeIn2B: number[];
  edgeIn1W: number[];
  edgeIn1B: number[];
  msgP2cW: number[];
  msgP2cB: number[];
  msgC2pW: number[];
  msgC2pB: number[];
  msgStoreW: number[];
  msgStoreB: number[];
  nodeUpdW: number[];
  nodeUpdB: number[];
  nodeHead1W: number[];
  nodeHead1B: number[];
  nodeHead2W: number[];
  nodeHead2B: number[];
  edgeHead1W: number[];
  edgeHead1B: number[];
  edgeHead2W: number[];
  edgeHead2B: number[];
  // SNGP / Mahalanobis calibration prototypes in hidden space
  prototypes: number[]; // [numPrototypes * hiddenDim]
  numPrototypes: number;
  uncertaintyThreshold: number;
  calScaleMs?: number;
  calScaleBytes?: number;
}

function matVecAdd(
  w: Float32Array,
  b: Float32Array,
  input: Float32Array,
  out: Float32Array,
  inDim: number,
  outDim: number,
  relu: boolean
): void {
  for (let o = 0; o < outDim; o++) {
    let sum = b[o];
    const rowOff = o * inDim;
    for (let i = 0; i < inDim; i++) {
      sum += w[rowOff + i] * input[i];
    }
    out[o] = relu && sum < 0 ? 0 : sum;
  }
}

/**
 * Pure TypeScript Float32Array Tree-MLP with sparse parent-child & same-store
 * message passing (Option A: single batched forward pass over the query graph).
 */
export class TreeMLPCostModel implements CostModel {
  readonly name = 'learned_zeroshot';
  private readonly nodeFeatDim: number;
  private readonly edgeFeatDim: number;
  private readonly H: number;
  private readonly nodeIn1W: Float32Array;
  private readonly nodeIn1B: Float32Array;
  private readonly nodeIn2W: Float32Array;
  private readonly nodeIn2B: Float32Array;
  private readonly edgeIn1W: Float32Array;
  private readonly edgeIn1B: Float32Array;
  private readonly msgP2cW: Float32Array;
  private readonly msgP2cB: Float32Array;
  private readonly msgC2pW: Float32Array;
  private readonly msgC2pB: Float32Array;
  private readonly msgStoreW: Float32Array;
  private readonly msgStoreB: Float32Array;
  private readonly nodeUpdW: Float32Array;
  private readonly nodeUpdB: Float32Array;
  private readonly nodeHead1W: Float32Array;
  private readonly nodeHead1B: Float32Array;
  private readonly nodeHead2W: Float32Array;
  private readonly nodeHead2B: Float32Array;
  private readonly edgeHead1W: Float32Array;
  private readonly edgeHead1B: Float32Array;
  private readonly edgeHead2W: Float32Array;
  private readonly edgeHead2B: Float32Array;
  private readonly prototypes: Float32Array;
  private readonly numPrototypes: number;
  public readonly uncertaintyThreshold: number;
  private readonly linearFallback = new AnalyticalLinearCostModel();

  constructor(weights: TreeMLPWeights) {
    this.nodeFeatDim = weights.nodeFeatDim ?? 18;
    this.edgeFeatDim = weights.edgeFeatDim ?? 12;
    this.H = weights.hiddenDim;
    this.nodeIn1W = new Float32Array(weights.nodeIn1W);
    this.nodeIn1B = new Float32Array(weights.nodeIn1B);
    this.nodeIn2W = new Float32Array(weights.nodeIn2W);
    this.nodeIn2B = new Float32Array(weights.nodeIn2B);
    this.edgeIn1W = new Float32Array(weights.edgeIn1W);
    this.edgeIn1B = new Float32Array(weights.edgeIn1B);
    this.msgP2cW = new Float32Array(weights.msgP2cW);
    this.msgP2cB = new Float32Array(weights.msgP2cB);
    this.msgC2pW = new Float32Array(weights.msgC2pW);
    this.msgC2pB = new Float32Array(weights.msgC2pB);
    this.msgStoreW = new Float32Array(weights.msgStoreW);
    this.msgStoreB = new Float32Array(weights.msgStoreB);
    this.nodeUpdW = new Float32Array(weights.nodeUpdW);
    this.nodeUpdB = new Float32Array(weights.nodeUpdB);
    this.nodeHead1W = new Float32Array(weights.nodeHead1W);
    this.nodeHead1B = new Float32Array(weights.nodeHead1B);
    this.nodeHead2W = new Float32Array(weights.nodeHead2W);
    this.nodeHead2B = new Float32Array(weights.nodeHead2B);
    this.edgeHead1W = new Float32Array(weights.edgeHead1W);
    this.edgeHead1B = new Float32Array(weights.edgeHead1B);
    this.edgeHead2W = new Float32Array(weights.edgeHead2W);
    this.edgeHead2B = new Float32Array(weights.edgeHead2B);
    this.prototypes = new Float32Array(weights.prototypes);
    this.numPrototypes = weights.numPrototypes;
    this.uncertaintyThreshold = weights.uncertaintyThreshold;
  }

  predictCostTable(
    features: ExtractedGraphFeatures,
    profiler: OnlineTelemetryProfiler
  ): CostPredictionTable {
    const t0 = performance.now();
    // Anchor on online linear base quantities so predicted multipliers stay strictly calibrated
    const anchor = this.linearFallback.predictCostTable(features, profiler);

    const H = this.H;
    const V = features.nodes.length;
    const E = features.edges.length;
    const nodeInDim = Math.min(this.nodeFeatDim, features.nodeFeatures[0]?.length ?? this.nodeFeatDim);
    const edgeInDim = Math.min(this.edgeFeatDim, features.edgeFeatures[0]?.length ?? this.edgeFeatDim);

    // 1. Encode nodes and edges
    let hNodes: Float32Array[] = [];
    const tmpH = new Float32Array(H);
    for (let i = 0; i < V; i++) {
      const h1 = new Float32Array(H);
      matVecAdd(this.nodeIn1W, this.nodeIn1B, features.nodeFeatures[i], tmpH, nodeInDim, H, true);
      matVecAdd(this.nodeIn2W, this.nodeIn2B, tmpH, h1, H, H, true);
      hNodes.push(h1);
    }

    const hEdges: Float32Array[] = [];
    for (let e = 0; e < E; e++) {
      const he = new Float32Array(H);
      matVecAdd(this.edgeIn1W, this.edgeIn1B, features.edgeFeatures[e], he, edgeInDim, H, true);
      hEdges.push(he);
    }

    // 2. Two rounds of sparse parent-child + same-store message passing
    const buf3H = new Float32Array(3 * H);
    const buf2H = new Float32Array(2 * H);
    const buf4H = new Float32Array(4 * H);
    const msgBuf = new Float32Array(H);

    for (let round = 0; round < 2; round++) {
      const aggP2c = Array.from({ length: V }, () => new Float32Array(H));
      const aggC2p = Array.from({ length: V }, () => new Float32Array(H));
      const aggStore = Array.from({ length: V }, () => new Float32Array(H));

      for (let e = 0; e < E; e++) {
        const edge = features.edges[e];
        const pIdx = features.nodeIndexById.get(edge.parent.node_id)!;
        const cIdx = features.nodeIndexById.get(edge.child.node_id)!;

        // parent -> child message
        buf3H.set(hNodes[pIdx], 0);
        buf3H.set(hNodes[cIdx], H);
        buf3H.set(hEdges[e], 2 * H);
        matVecAdd(this.msgP2cW, this.msgP2cB, buf3H, msgBuf, 3 * H, H, true);
        for (let k = 0; k < H; k++) aggP2c[cIdx][k] += msgBuf[k];

        // child -> parent message
        buf3H.set(hNodes[cIdx], 0);
        buf3H.set(hNodes[pIdx], H);
        buf3H.set(hEdges[e], 2 * H);
        matVecAdd(this.msgC2pW, this.msgC2pB, buf3H, msgBuf, 3 * H, H, true);
        for (let k = 0; k < H; k++) aggC2p[pIdx][k] += msgBuf[k];
      }

      for (const [i, j] of features.sameStorePairs) {
        buf2H.set(hNodes[i], 0);
        buf2H.set(hNodes[j], H);
        matVecAdd(this.msgStoreW, this.msgStoreB, buf2H, msgBuf, 2 * H, H, true);
        for (let k = 0; k < H; k++) {
          aggStore[i][k] += msgBuf[k];
          aggStore[j][k] += msgBuf[k];
        }
      }

      const nextNodes: Float32Array[] = [];
      for (let i = 0; i < V; i++) {
        buf4H.set(hNodes[i], 0);
        buf4H.set(aggP2c[i], H);
        buf4H.set(aggC2p[i], 2 * H);
        buf4H.set(aggStore[i], 3 * H);
        const hNext = new Float32Array(H);
        matVecAdd(this.nodeUpdW, this.nodeUpdB, buf4H, hNext, 4 * H, H, true);
        // Residual connection
        for (let k = 0; k < H; k++) hNext[k] += hNodes[i][k];
        nextNodes.push(hNext);
      }
      hNodes = nextNodes;
    }

    // 3. Node head predictions (bounded positive multipliers around analytical anchors)
    const headHidden = new Float32Array(32);
    const nodeOut = new Float32Array(7);
    let maxProtoDist = 0;

    for (let i = 0; i < V; i++) {
      matVecAdd(this.nodeHead1W, this.nodeHead1B, hNodes[i], headHidden, H, 32, true);
      matVecAdd(this.nodeHead2W, this.nodeHead2B, headHidden, nodeOut, 32, 7, false);

      // Clamped exp residual multipliers for stability across extreme zero-shot shifts
      const mStandMs = Math.exp(Math.max(-2.0, Math.min(2.5, nodeOut[0])));
      const mCont = Math.exp(Math.max(-2.0, Math.min(2.5, nodeOut[1])));
      const mParMs = Math.exp(Math.max(-2.0, Math.min(2.5, nodeOut[2])));
      const mParRows = Math.exp(Math.max(-2.0, Math.min(2.0, nodeOut[3])));
      const mChildMs = Math.exp(Math.max(-2.0, Math.min(2.5, nodeOut[4])));
      const mChildRows = Math.exp(Math.max(-2.0, Math.min(2.0, nodeOut[5])));
      const mBytes = Math.exp(Math.max(-1.5, Math.min(2.0, nodeOut[6])));

      anchor.nodeStandalone[i].baseMs *= mStandMs;
      anchor.nodeStandalone[i].contentionSlopeMs =
        Math.max(0.5, anchor.nodeStandalone[i].contentionSlopeMs) * mCont;
      anchor.nodeStandalone[i].dbBytes *= mBytes;

      anchor.nodeUnderParentChain[i].baseMs *= mParMs;
      anchor.nodeUnderParentChain[i].contentionSlopeMs =
        Math.max(0.5, anchor.nodeUnderParentChain[i].contentionSlopeMs) * mCont;
      anchor.nodeUnderParentChain[i].rows *= mParRows;
      anchor.nodeUnderParentChain[i].dbBytes *= mParRows * mBytes;

      anchor.nodeUnderChildChain[i].baseMs *= mChildMs;
      anchor.nodeUnderChildChain[i].contentionSlopeMs =
        Math.max(0.5, anchor.nodeUnderChildChain[i].contentionSlopeMs) * mCont;
      anchor.nodeUnderChildChain[i].rows *= mChildRows;
      anchor.nodeUnderChildChain[i].dbBytes *= mChildRows * mBytes;

      // Nearest-prototype SNGP/RBF distance in hidden embedding space
      if (this.numPrototypes > 0) {
        let minDist = Infinity;
        for (let p = 0; p < this.numPrototypes; p++) {
          const pOff = p * H;
          let sq = 0;
          for (let k = 0; k < H; k++) {
            const d = hNodes[i][k] - this.prototypes[pOff + k];
            sq += d * d;
          }
          if (sq < minDist) minDist = sq;
        }
        const distNorm = Math.sqrt(minDist / H);
        if (distNorm > maxProtoDist) maxProtoDist = distNorm;
      }
    }

    // 4. Edge head predictions
    const edgeOut = new Float32Array(4);
    for (let e = 0; e < E; e++) {
      const edge = features.edges[e];
      const pIdx = features.nodeIndexById.get(edge.parent.node_id)!;
      const cIdx = features.nodeIndexById.get(edge.child.node_id)!;
      buf3H.set(hNodes[pIdx], 0);
      buf3H.set(hNodes[cIdx], H);
      buf3H.set(hEdges[e], 2 * H);

      matVecAdd(this.edgeHead1W, this.edgeHead1B, buf3H, headHidden, 3 * H, 32, true);
      matVecAdd(this.edgeHead2W, this.edgeHead2B, headHidden, edgeOut, 32, 4, false);

      anchor.edgeCosts[e].pruneJoinParentExtraMs *= Math.exp(Math.max(-2.0, Math.min(2.5, edgeOut[0])));
      anchor.edgeCosts[e].pruneJoinBytesMultiplier *= Math.exp(Math.max(-1.5, Math.min(2.0, edgeOut[1])));
      anchor.edgeCosts[e].stitchMs *= Math.exp(Math.max(-1.5, Math.min(2.0, edgeOut[2])));
      anchor.edgeCosts[e].speculatePenaltyBytes *= Math.exp(Math.max(-1.5, Math.min(2.0, edgeOut[3])));
    }

    // Combine feature-space prototype distance with cold-start telemetry confidence
    const combinedUncertainty = Math.max(anchor.epistemicUncertainty, maxProtoDist);
    return {
      ...anchor,
      epistemicUncertainty: combinedUncertainty,
      inferenceMs: performance.now() - t0,
    };
  }
}

export interface SchemaAdapterWeights {
  bottleneckDim: number;
  nodeRes1W: number[]; // [bottleneckDim * H]
  nodeRes1B: number[]; // [bottleneckDim]
  nodeRes2W: number[]; // [H * bottleneckDim]
  nodeRes2B: number[]; // [H]
  ctxScale: number[]; // [3]
  ctxBias: number[];  // [3]
  domBias?: number;
}

export interface CounterfactualWeights {
  nodeFeatDim: number;
  edgeFeatDim: number;
  hiddenDim: number;
  paramCount?: number;
  // Factored trunk + explicit cardinality/width predictor
  nodeIn1W: number[];
  nodeIn1B: number[];
  nodeIn2W: number[];
  nodeIn2B: number[];
  nodeCW1W: number[];
  nodeCW1B: number[];
  nodeCW2W: number[];
  nodeCW2B: number[];
  msgP2cW: number[];
  msgP2cB: number[];
  msgC2pW: number[];
  msgC2pB: number[];
  msgStoreW: number[];
  msgStoreB: number[];
  nodeUpdW: number[];
  nodeUpdB: number[];
  edgeIn1W: number[];
  edgeIn1B: number[];
  // Local context residual head: [h_u, h_v, h_e, parentMode(5), candMode(4)] -> 24 -> 3 (r_T, r_B, unc)
  ctxHead1W: number[];
  ctxHead1B: number[];
  ctxHead2W: number[];
  ctxHead2B: number[];
  // Dominance classifier head: 10D summary -> 16 -> 1 logit
  domHead1W: number[];
  domHead1B: number[];
  domHead2W: number[];
  domHead2B: number[];
  // Optional lightweight frozen-trunk per-schema residual adapter (~300-450 params)
  adapter?: SchemaAdapterWeights;
  // Recalibrated SNGP prototypes
  prototypes: number[];
  numPrototypes: number;
  uncertaintyThreshold: number;
}

/**
 * Factored Cardinality/Width + Local-Context Counterfactual Residual Cost Model
 * + Plan Dominance Classifier.
 *
 * Precomputes all valid `(parentEdgeMode, edgeMode)` residual deltas in one batched
 * Float32Array pass *before* B&B search starts (`~0.25 ms`), then feeds O(1) lookup
 * tables into `evaluateEdgeModes` inside the wave `max(...)` loop (`~3 us/plan`).
 * Sibling H1 concurrency contention remains modeled analytically inside `evaluateEdgeModes`.
 */
export class CounterfactualResidualCostModel implements CostModel {
  readonly name = 'learned_zeroshot';
  private readonly nodeFeatDim: number;
  private readonly edgeFeatDim: number;
  private readonly H: number;
  private readonly nodeIn1W: Float32Array;
  private readonly nodeIn1B: Float32Array;
  private readonly nodeIn2W: Float32Array;
  private readonly nodeIn2B: Float32Array;
  private readonly nodeCW1W: Float32Array;
  private readonly nodeCW1B: Float32Array;
  private readonly nodeCW2W: Float32Array;
  private readonly nodeCW2B: Float32Array;
  private readonly msgP2cW: Float32Array;
  private readonly msgP2cB: Float32Array;
  private readonly msgC2pW: Float32Array;
  private readonly msgC2pB: Float32Array;
  private readonly msgStoreW: Float32Array;
  private readonly msgStoreB: Float32Array;
  private readonly nodeUpdW: Float32Array;
  private readonly nodeUpdB: Float32Array;
  private readonly edgeIn1W: Float32Array;
  private readonly edgeIn1B: Float32Array;
  private readonly ctxHead1W: Float32Array;
  private readonly ctxHead1B: Float32Array;
  private readonly ctxHead2W: Float32Array;
  private readonly ctxHead2B: Float32Array;
  private readonly domHead1W: Float32Array;
  private readonly domHead1B: Float32Array;
  private readonly domHead2W: Float32Array;
  private readonly domHead2B: Float32Array;
  private readonly prototypes: Float32Array;
  private readonly numPrototypes: number;
  public readonly uncertaintyThreshold: number;
  private readonly adapter?: {
    bottleneckDim: number;
    nodeRes1W: Float32Array;
    nodeRes1B: Float32Array;
    nodeRes2W: Float32Array;
    nodeRes2B: Float32Array;
    ctxScale: Float32Array;
    ctxBias: Float32Array;
    domBias: number;
  };
  private readonly linearFallback = new AnalyticalLinearCostModel();

  constructor(weights: CounterfactualWeights) {
    this.nodeFeatDim = weights.nodeFeatDim ?? 30;
    this.edgeFeatDim = weights.edgeFeatDim ?? 20;
    this.H = weights.hiddenDim;
    this.nodeIn1W = new Float32Array(weights.nodeIn1W);
    this.nodeIn1B = new Float32Array(weights.nodeIn1B);
    this.nodeIn2W = new Float32Array(weights.nodeIn2W);
    this.nodeIn2B = new Float32Array(weights.nodeIn2B);
    this.nodeCW1W = new Float32Array(weights.nodeCW1W);
    this.nodeCW1B = new Float32Array(weights.nodeCW1B);
    this.nodeCW2W = new Float32Array(weights.nodeCW2W);
    this.nodeCW2B = new Float32Array(weights.nodeCW2B);
    this.msgP2cW = new Float32Array(weights.msgP2cW);
    this.msgP2cB = new Float32Array(weights.msgP2cB);
    this.msgC2pW = new Float32Array(weights.msgC2pW);
    this.msgC2pB = new Float32Array(weights.msgC2pB);
    this.msgStoreW = new Float32Array(weights.msgStoreW);
    this.msgStoreB = new Float32Array(weights.msgStoreB);
    this.nodeUpdW = new Float32Array(weights.nodeUpdW);
    this.nodeUpdB = new Float32Array(weights.nodeUpdB);
    this.edgeIn1W = new Float32Array(weights.edgeIn1W);
    this.edgeIn1B = new Float32Array(weights.edgeIn1B);
    this.ctxHead1W = new Float32Array(weights.ctxHead1W);
    this.ctxHead1B = new Float32Array(weights.ctxHead1B);
    this.ctxHead2W = new Float32Array(weights.ctxHead2W);
    this.ctxHead2B = new Float32Array(weights.ctxHead2B);
    this.domHead1W = new Float32Array(weights.domHead1W);
    this.domHead1B = new Float32Array(weights.domHead1B);
    this.domHead2W = new Float32Array(weights.domHead2W);
    this.domHead2B = new Float32Array(weights.domHead2B);
    this.prototypes = new Float32Array(weights.prototypes);
    this.numPrototypes = weights.numPrototypes;
    this.uncertaintyThreshold = weights.uncertaintyThreshold;
    if (weights.adapter) {
      this.adapter = {
        bottleneckDim: weights.adapter.bottleneckDim,
        nodeRes1W: new Float32Array(weights.adapter.nodeRes1W),
        nodeRes1B: new Float32Array(weights.adapter.nodeRes1B),
        nodeRes2W: new Float32Array(weights.adapter.nodeRes2W),
        nodeRes2B: new Float32Array(weights.adapter.nodeRes2B),
        ctxScale: new Float32Array(weights.adapter.ctxScale),
        ctxBias: new Float32Array(weights.adapter.ctxBias),
        domBias: weights.adapter.domBias ?? 0,
      };
    }
  }

  predictCostTable(
    features: ExtractedGraphFeatures,
    profiler: OnlineTelemetryProfiler
  ): CostPredictionTable {
    const t0 = performance.now();
    const anchor = this.linearFallback.predictCostTable(features, profiler);

    const H = this.H;
    const V = features.nodes.length;
    const E = features.edges.length;
    const nodeInDim = Math.min(this.nodeFeatDim, features.nodeFeatures[0]?.length ?? this.nodeFeatDim);
    const edgeInDim = Math.min(this.edgeFeatDim, features.edgeFeatures[0]?.length ?? this.edgeFeatDim);

    // 1. Node trunk encoding + Explicit Card/Width predictor + SNGP distance
    let hNodes: Float32Array[] = [];
    const tmpH = new Float32Array(H);
    const cwHidden = new Float32Array(16);
    const cwOut = new Float32Array(4);
    const predLogCards = new Float32Array(V);
    const predLogWidths = new Float32Array(V);

    for (let i = 0; i < V; i++) {
      const h1 = new Float32Array(H);
      matVecAdd(this.nodeIn1W, this.nodeIn1B, features.nodeFeatures[i], tmpH, nodeInDim, H, true);
      matVecAdd(this.nodeIn2W, this.nodeIn2B, tmpH, h1, H, H, true);
      hNodes.push(h1);

      matVecAdd(this.nodeCW1W, this.nodeCW1B, h1, cwHidden, H, 16, true);
      matVecAdd(this.nodeCW2W, this.nodeCW2B, cwHidden, cwOut, 16, 4, false);
      predLogCards[i] = Math.max(-2.0, Math.min(2.0, cwOut[0]));
      predLogWidths[i] = Math.max(-1.5, Math.min(1.5, cwOut[2]));
    }

    // 2. Embed edges concatenated with explicit predicted card/width residuals (edgeInDim + 4 -> H)
    const edgeCatIn = new Float32Array(edgeInDim + 4);
    const hEdges: Float32Array[] = [];
    for (let e = 0; e < E; e++) {
      const edge = features.edges[e];
      const pIdx = features.nodeIndexById.get(edge.parent.node_id)!;
      const cIdx = features.nodeIndexById.get(edge.child.node_id)!;
      edgeCatIn.set(features.edgeFeatures[e].subarray(0, edgeInDim), 0);
      edgeCatIn[edgeInDim] = predLogCards[pIdx];
      edgeCatIn[edgeInDim + 1] = predLogWidths[pIdx];
      edgeCatIn[edgeInDim + 2] = predLogCards[cIdx];
      edgeCatIn[edgeInDim + 3] = predLogWidths[cIdx];
      const he = new Float32Array(H);
      matVecAdd(this.edgeIn1W, this.edgeIn1B, edgeCatIn, he, edgeInDim + 4, H, true);
      hEdges.push(he);
    }

    // 3. One sparse message-passing round (parent<->child + same_store) for graph propagation
    const buf3H = new Float32Array(3 * H);
    const buf2H = new Float32Array(2 * H);
    const buf4H = new Float32Array(4 * H);
    const msgBuf = new Float32Array(H);
    const aggP2c = Array.from({ length: V }, () => new Float32Array(H));
    const aggC2p = Array.from({ length: V }, () => new Float32Array(H));
    const aggStore = Array.from({ length: V }, () => new Float32Array(H));

    for (let e = 0; e < E; e++) {
      const edge = features.edges[e];
      const pIdx = features.nodeIndexById.get(edge.parent.node_id)!;
      const cIdx = features.nodeIndexById.get(edge.child.node_id)!;

      buf3H.set(hNodes[pIdx], 0);
      buf3H.set(hNodes[cIdx], H);
      buf3H.set(hEdges[e], 2 * H);
      matVecAdd(this.msgP2cW, this.msgP2cB, buf3H, msgBuf, 3 * H, H, true);
      for (let k = 0; k < H; k++) aggP2c[cIdx][k] += msgBuf[k];

      buf3H.set(hNodes[cIdx], 0);
      buf3H.set(hNodes[pIdx], H);
      buf3H.set(hEdges[e], 2 * H);
      matVecAdd(this.msgC2pW, this.msgC2pB, buf3H, msgBuf, 3 * H, H, true);
      for (let k = 0; k < H; k++) aggC2p[pIdx][k] += msgBuf[k];
    }

    for (const [i, j] of features.sameStorePairs) {
      buf2H.set(hNodes[i], 0);
      buf2H.set(hNodes[j], H);
      matVecAdd(this.msgStoreW, this.msgStoreB, buf2H, msgBuf, 2 * H, H, true);
      for (let k = 0; k < H; k++) {
        aggStore[i][k] += msgBuf[k];
        aggStore[j][k] += msgBuf[k];
      }
    }

    let maxProtoDist = 0;
    const updatedNodes: Float32Array[] = [];
    const adpHid = this.adapter ? new Float32Array(this.adapter.bottleneckDim) : null;
    const adpDelta = this.adapter ? new Float32Array(H) : null;
    for (let i = 0; i < V; i++) {
      buf4H.set(hNodes[i], 0);
      buf4H.set(aggP2c[i], H);
      buf4H.set(aggC2p[i], 2 * H);
      buf4H.set(aggStore[i], 3 * H);
      const hNext = new Float32Array(H);
      matVecAdd(this.nodeUpdW, this.nodeUpdB, buf4H, hNext, 4 * H, H, true);
      for (let k = 0; k < H; k++) hNext[k] += hNodes[i][k];
      if (this.adapter && adpHid && adpDelta) {
        matVecAdd(this.adapter.nodeRes1W, this.adapter.nodeRes1B, hNext, adpHid, H, this.adapter.bottleneckDim, true);
        matVecAdd(this.adapter.nodeRes2W, this.adapter.nodeRes2B, adpHid, adpDelta, this.adapter.bottleneckDim, H, false);
        for (let k = 0; k < H; k++) hNext[k] += adpDelta[k];
      }
      updatedNodes.push(hNext);

      if (this.numPrototypes > 0) {
        let minDist = Infinity;
        for (let p = 0; p < this.numPrototypes; p++) {
          const pOff = p * H;
          let sq = 0;
          for (let k = 0; k < H; k++) {
            const d = hNext[k] - this.prototypes[pOff + k];
            sq += d * d;
          }
          if (sq < minDist) minDist = sq;
        }
        const distNorm = Math.sqrt(minDist / H);
        if (distNorm > maxProtoDist) maxProtoDist = distNorm;
      }
    }
    hNodes = updatedNodes;

    // 4. Precompute valid (parentMode, candMode) residual lookup table before B&B search
    const residualData = new Float32Array(E * 5 * 4 * 3);
    const ctxIn = new Float32Array(3 * H + 9);
    const ctxHid = new Float32Array(24);
    const ctxOut = new Float32Array(3);

    for (let e = 0; e < E; e++) {
      const edge = features.edges[e];
      const pIdx = features.nodeIndexById.get(edge.parent.node_id)!;
      const cIdx = features.nodeIndexById.get(edge.child.node_id)!;
      const pEdgeIdx = features.parentEdgeIndices?.[e] ?? -1;

      const parentCtxList =
        pEdgeIdx === -1
          ? [0]
          : features.edges[pEdgeIdx].eligibleModes.map((m) => modeToContextIdx(m));

      const baseScaleMs = Math.max(1.0, anchor.nodeUnderParentChain[cIdx].baseMs);
      const baseScaleBytes = Math.max(512, anchor.nodeUnderParentChain[cIdx].dbBytes);

      ctxIn.set(hNodes[pIdx], 0);
      ctxIn.set(hNodes[cIdx], H);
      ctxIn.set(hEdges[e], 2 * H);

      for (const pCtx of parentCtxList) {
        ctxIn.fill(0, 3 * H);
        ctxIn[3 * H + pCtx] = 1.0;

        for (const candMode of edge.eligibleModes) {
          const cIdxMode = modeToCandIdx(candMode);
          ctxIn.fill(0, 3 * H + 5);
          ctxIn[3 * H + 5 + cIdxMode] = 1.0;

          matVecAdd(this.ctxHead1W, this.ctxHead1B, ctxIn, ctxHid, 3 * H + 9, 24, true);
          matVecAdd(this.ctxHead2W, this.ctxHead2B, ctxHid, ctxOut, 24, 3, false);

          if (this.adapter) {
            ctxOut[0] = ctxOut[0] * this.adapter.ctxScale[0] + this.adapter.ctxBias[0];
            ctxOut[1] = ctxOut[1] * this.adapter.ctxScale[1] + this.adapter.ctxBias[1];
            ctxOut[2] = ctxOut[2] * this.adapter.ctxScale[2] + this.adapter.ctxBias[2];
          }

          // Scale-invariant relative residual multipliers anchored on scheduler's analytical base
          const rT = Math.max(-0.35, Math.min(0.75, ctxOut[0]));
          const rB = Math.max(-0.85, Math.min(2.0, ctxOut[1]));
          const resMs = baseScaleMs * rT;
          const resBytes = baseScaleBytes * rB;
          const resUnc = Math.max(0, ctxOut[2]);

          const outOff = ((e * 5 + pCtx) * 4 + cIdxMode) * 3;
          residualData[outOff] = resMs;
          residualData[outOff + 1] = resBytes;
          residualData[outOff + 2] = resUnc;
        }
      }
    }

    const residualLookup: ResidualLookupTable = { edgeCount: E, data: residualData };
    const combinedUncertainty = Math.max(anchor.epistemicUncertainty, maxProtoDist);

    return {
      ...anchor,
      epistemicUncertainty: combinedUncertainty,
      residualLookup,
      predictedCards: predLogCards,
      predictedWidths: predLogWidths,
      inferenceMs: performance.now() - t0,
    };
  }

  predictDominanceProb(
    features: ExtractedGraphFeatures,
    learned: ParetoPlanCandidate,
    greedy: ParetoPlanCandidate,
    epistemicUnc: number
  ): number {
    const E = Math.max(1, features.edges.length);
    const countMode = (modes: EdgeActionMode[], target: EdgeActionMode) =>
      modes.reduce((s, m) => s + (m === target ? 1 : 0), 0) / E;

    const lT = Math.max(0.1, learned.predictedTotalMs);
    const gT = Math.max(0.1, greedy.predictedTotalMs);
    const lB = Math.max(64, learned.predictedDbBytes);
    const gB = Math.max(64, greedy.predictedDbBytes);

    const domIn = new Float32Array(10);
    domIn[0] = Math.min(3.0, lT / gT);
    domIn[1] = Math.min(4.0, lB / gB);
    domIn[2] = Math.max(-1.0, Math.min(1.0, (gT - lT) / gT));
    domIn[3] = Math.max(-2.0, Math.min(1.0, (gB - lB) / gB));
    domIn[4] = Math.min(3.0, epistemicUnc);
    domIn[5] = countMode(learned.edgeModes, 'PRUNE_JOIN');
    domIn[6] = countMode(learned.edgeModes, 'SPECULATE_PARALLEL');
    domIn[7] = countMode(greedy.edgeModes, 'PRUNE_JOIN');
    domIn[8] = countMode(greedy.edgeModes, 'SPECULATE_PARALLEL');
    domIn[9] = Math.min(1.0, features.edges.length / 8.0);

    const hid = new Float32Array(16);
    const logit = new Float32Array(1);
    matVecAdd(this.domHead1W, this.domHead1B, domIn, hid, 10, 16, true);
    matVecAdd(this.domHead2W, this.domHead2B, hid, logit, 16, 1, false);
    const rawLogit = logit[0] + (this.adapter?.domBias ?? 0);
    const x = Math.max(-15, Math.min(15, rawLogit));
    return 1.0 / (1.0 + Math.exp(-x));
  }
}
