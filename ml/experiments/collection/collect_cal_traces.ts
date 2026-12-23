import { mkdirSync, writeFileSync } from 'node:fs';
import { join } from 'node:path';
import {
  AdaptiveQueryPlanner,
  AnalyticalLinearCostModel,
  extractGraphFeatures,
  type EdgeActionMode,
} from '@spanql/core';
import { buildCalibrationSpecs } from '../../testbed/src/schema-specs.js';
import { getMlDirs } from '../../testbed/src/paths.js';
import { buildSchemaWorkload, HeterogeneousTestbedEnv } from '../../testbed/src/testbed-env.js';

const { artifactsDir: ARTIFACTS_DIR } = getMlDirs(import.meta.url);

function clampLog(ratio: number, lo: number, hi: number): number {
  return Math.log(Math.max(Math.exp(lo), Math.min(Math.exp(hi), ratio)));
}

async function main() {
  const calSpecs = buildCalibrationSpecs();
  const realTraces: any[] = [];
  const linearModel = new AnalyticalLinearCostModel();

  const regimePerturbations = [
    { suffix: 'nominal', seed: 3030, poolCapOverride: undefined as number | undefined },
    { suffix: 'tight_pool', seed: 4040, poolCapOverride: 2 },
  ];

  for (const baseSpec of calSpecs) {
    for (const reg of regimePerturbations) {
      const spec = {
        ...baseSpec,
        poolCap: reg.poolCapOverride ?? baseSpec.poolCap,
      };
      console.log(`Collecting Stage 2 real calibration traces on: ${spec.label} [${reg.suffix}]...`);
      const env = await HeterogeneousTestbedEnv.create(spec, reg.seed);
      const workload = buildSchemaWorkload(spec, env.db);
      const planner = new AdaptiveQueryPlanner({
        schemaGraph: env.schemaGraph,
        strategy: 'analytical_linear',
        profilerOptions: {
          warmupSamplesPerEntity: 15,
          explicitStoreMap: env.getExplicitStoreMap(),
        },
      });

      // Warm up profiler on 24 queries
      for (let w = 0; w < 24; w++) {
        await env.runWithAdaptive(workload[w % workload.length], planner, { mode: 'balanced' });
      }

      // Collect real execution outcomes across multiple mode combinations per query
      for (const q of workload) {
        const encoded = env.browser.encodeQueryParams(q.dsl);
        const probeRoot = env.decoder.decodeRequest(encoded);
        const features = extractGraphFeatures(probeRoot, env.schemaGraph, planner.profiler);
        const anchor = linearModel.predictCostTable(features, planner.profiler);

        const oracle = await env.runEmpiricalOracle(q, 24);

        const specOutcome =
          oracle.allOutcomes.find((o) => o.edgeModes.every((m) => m === 'SPECULATE_PARALLEL')) ??
          oracle.bestLatency;
        const chainTopOutcome =
          oracle.allOutcomes.find((o) => o.edgeModes.every((m) => m === 'CHAIN_TOP_DOWN')) ??
          oracle.bestParetoBalanced;

        const V = features.nodes.length;
        const E = features.edges.length;
        const nodeTargets: number[][] = Array.from({ length: V }, () => [0, 0, 0, 0, 0, 0, 0]);
        const edgeTargets: number[][] = Array.from({ length: E }, () => [0, 0, 0, 0]);

        // Same-store degree count per node in this query
        const sameStoreDeg = new Array<number>(V).fill(0);
        for (const [a, b] of features.sameStorePairs) {
          sameStoreDeg[a]++;
          sameStoreDeg[b]++;
        }

        // Extract measured per-node latency & byte ratios relative to AnalyticalLinear anchors
        for (let i = 0; i < V; i++) {
          const nid = features.nodes[i].node_id;
          const specM = specOutcome.report.snapshot.node_metrics.find((m) => m.node_id === nid);
          const chainM = chainTopOutcome.report.snapshot.node_metrics.find((m) => m.node_id === nid);
          const bestM = oracle.bestParetoBalanced.report.snapshot.node_metrics.find((m) => m.node_id === nid);

          if (specM && specM.status === 'SETTLED') {
            const obsMs = Math.max(0.1, specM.settled_at_ms - specM.executed_at_ms);
            const ancMs = Math.max(0.1, anchor.nodeStandalone[i].baseMs);
            nodeTargets[i][0] = clampLog(obsMs / ancMs, -1.2, 1.5);
            const expectedWithCont =
              anchor.nodeStandalone[i].baseMs +
              anchor.nodeStandalone[i].contentionSlopeMs * Math.max(1, sameStoreDeg[i]);
            nodeTargets[i][1] = clampLog(obsMs / Math.max(0.1, expectedWithCont), -1.2, 1.8);
            const obsBytes = specOutcome.perNodeDbBytes.get(nid) ?? anchor.nodeStandalone[i].dbBytes;
            nodeTargets[i][6] = clampLog(obsBytes / Math.max(1, anchor.nodeStandalone[i].dbBytes), -1.2, 1.4);
          }
          if (chainM && chainM.status === 'SETTLED') {
            const obsMs = Math.max(0.1, chainM.settled_at_ms - chainM.executed_at_ms);
            nodeTargets[i][2] = clampLog(obsMs / Math.max(0.1, anchor.nodeUnderParentChain[i].baseMs), -1.2, 1.6);
            nodeTargets[i][3] = clampLog(
              Math.max(1, chainM.records_count) / Math.max(1, anchor.nodeUnderParentChain[i].rows),
              -2.0,
              1.4
            );
          }
          const refM = bestM && bestM.status === 'SETTLED' ? bestM : chainM;
          if (refM && refM.status === 'SETTLED') {
            const obsMs = Math.max(0.1, refM.settled_at_ms - refM.executed_at_ms);
            nodeTargets[i][4] = clampLog(obsMs / Math.max(0.1, anchor.nodeUnderChildChain[i].baseMs), -1.2, 1.6);
            nodeTargets[i][5] = clampLog(
              Math.max(1, refM.records_count) / Math.max(1, anchor.nodeUnderChildChain[i].rows),
              -1.4,
              1.4
            );
          }
        }

        for (let e = 0; e < E; e++) {
          const edge = features.edges[e];
          const pIdx = features.nodeIndexById.get(edge.parent.node_id)!;
          const cIdx = features.nodeIndexById.get(edge.child.node_id)!;
          const pruneMode: EdgeActionMode[] = features.edges.map((_, idx) =>
            idx === e && features.edges[idx].canPrune ? 'PRUNE_JOIN' : 'CHAIN_TOP_DOWN'
          );
          const matchPrune = oracle.allOutcomes.find(
            (o) => JSON.stringify(o.edgeModes) === JSON.stringify(pruneMode)
          );
          if (matchPrune) {
            const pChainM = chainTopOutcome.report.snapshot.node_metrics.find(
              (m) => m.node_id === edge.parent.node_id
            );
            const pPruneM = matchPrune.report.snapshot.node_metrics.find(
              (m) => m.node_id === edge.parent.node_id
            );
            const pChainMs = pChainM ? Math.max(0.1, pChainM.settled_at_ms - pChainM.executed_at_ms) : anchor.nodeStandalone[pIdx].baseMs;
            const pPruneMs = pPruneM ? Math.max(0.1, pPruneM.settled_at_ms - pPruneM.executed_at_ms) : pChainMs;
            const obsExtraMs = Math.max(0.2, pPruneMs - pChainMs);
            edgeTargets[e][0] = clampLog(
              obsExtraMs / Math.max(0.2, anchor.edgeCosts[e].pruneJoinParentExtraMs),
              -1.2,
              1.6
            );

            const chainPairBytes =
              (chainTopOutcome.perNodeDbBytes.get(edge.parent.node_id) ?? anchor.nodeStandalone[pIdx].dbBytes) +
              (chainTopOutcome.perNodeDbBytes.get(edge.child.node_id) ?? anchor.nodeUnderParentChain[cIdx].dbBytes);
            const pruneParentBytes =
              matchPrune.perNodeDbBytes.get(edge.parent.node_id) ?? matchPrune.dbBytesRead;
            const obsBytesMult = pruneParentBytes / Math.max(1, chainPairBytes);
            edgeTargets[e][1] = clampLog(
              obsBytesMult / Math.max(0.2, anchor.edgeCosts[e].pruneJoinBytesMultiplier),
              -1.2,
              1.4
            );
          }
          edgeTargets[e][2] = clampLog(
            Math.max(0.02, chainTopOutcome.stitchMs) /
              Math.max(0.05, anchor.edgeCosts.reduce((s, x) => s + x.stitchMs, 0)),
            -1.0,
            1.2
          );
          const specNodeBytes = specOutcome.perNodeDbBytes.get(edge.child.node_id) ?? anchor.nodeStandalone[cIdx].dbBytes;
          const chainNodeBytes =
            chainTopOutcome.perNodeDbBytes.get(edge.child.node_id) ?? anchor.nodeUnderParentChain[cIdx].dbBytes;
          const obsSpecPen = Math.max(1, specNodeBytes - chainNodeBytes);
          edgeTargets[e][3] = clampLog(
            obsSpecPen / Math.max(1, anchor.edgeCosts[e].speculatePenaltyBytes),
            -1.0,
            1.2
          );
        }

        realTraces.push({
          schemaId: `${spec.id}_${reg.suffix}`,
          queryId: q.id,
          nodeFeats: features.nodeFeatures.map((v) => Array.from(v)),
          edgeFeats: features.edgeFeatures.map((v) => Array.from(v)),
          edgePairs: features.edges.map((ed) => [
            features.nodeIndexById.get(ed.parent.node_id)!,
            features.nodeIndexById.get(ed.child.node_id)!,
          ]),
          sameStorePairs: features.sameStorePairs,
          nodeTargets,
          edgeTargets,
        });
      }

      await env.close();
    }
  }

  mkdirSync(ARTIFACTS_DIR, { recursive: true });
  const outPath = join(ARTIFACTS_DIR, 'stage2_real_traces.json');
  writeFileSync(outPath, JSON.stringify(realTraces), 'utf-8');
  console.log(`Saved ${realTraces.length} real calibration traces to ${outPath}`);
}

main().catch((err) => {
  console.error(err);
  process.exit(1);
});
