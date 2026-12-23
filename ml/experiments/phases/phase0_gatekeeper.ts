import { mkdirSync, writeFileSync } from 'node:fs';
import { join } from 'node:path';
import { AdaptiveQueryPlanner } from '@spanql/core';
import { getMlDirs } from '../../testbed/src/paths.js';
import { buildHeldOutZeroShotSpecs } from '../../testbed/src/schema-specs.js';
import { buildSchemaWorkload, HeterogeneousTestbedEnv } from '../../testbed/src/testbed-env.js';

const { resultsDir: RESULTS_DIR } = getMlDirs(import.meta.url);

async function main() {
  const spec = buildHeldOutZeroShotSpecs()[0]; // Book-Author-Review heterogeneous schema
  console.log(`\n=== Phase 0 Gatekeeper Experiment on ${spec.label} ===`);
  console.log(
    `Stores: pool_db (poolCap=${spec.poolCap}, base=${spec.poolBaseMs}ms), cache (hit=0.4ms), http_api (workers=${spec.httpWorkers}, base=${spec.httpBaseMs}ms)`
  );

  const env = await HeterogeneousTestbedEnv.create(spec, 2026);
  const workload = buildSchemaWorkload(spec, env.db);

  const heftPlanner = new AdaptiveQueryPlanner({
    schemaGraph: env.schemaGraph,
    strategy: 'heft_analytical',
    profilerOptions: { warmupSamplesPerEntity: 15, explicitStoreMap: env.getExplicitStoreMap() },
  });
  const analPlanner = new AdaptiveQueryPlanner({
    schemaGraph: env.schemaGraph,
    strategy: 'analytical_linear',
    profilerOptions: { warmupSamplesPerEntity: 15, explicitStoreMap: env.getExplicitStoreMap() },
  });
  const heftSfPlanner = new AdaptiveQueryPlanner({
    schemaGraph: env.schemaGraph,
    strategy: 'heft_analytical',
    sfMap: env.sfMap,
    profilerOptions: { warmupSamplesPerEntity: 15, explicitStoreMap: env.getExplicitStoreMap() },
  });
  const analSfPlanner = new AdaptiveQueryPlanner({
    schemaGraph: env.schemaGraph,
    strategy: 'analytical_linear',
    sfMap: env.sfMap,
    profilerOptions: { warmupSamplesPerEntity: 15, explicitStoreMap: env.getExplicitStoreMap() },
  });

  // Warm up online analytical planners with 30 queries
  for (let i = 0; i < 30; i++) {
    const q = workload[i % workload.length];
    await env.runWithAdaptive(q, heftPlanner);
    await env.runWithAdaptive(q, analPlanner);
    await env.runWithAdaptive(q, heftSfPlanner);
    await env.runWithAdaptive(q, analSfPlanner);
  }

  const rows: any[] = [];
  const ITERS = 3;

  for (const q of workload) {
    // 1. Greedy (NoStats & Stats)
    const gNoStats: number[] = [];
    const gStats: number[] = [];
    let gBytes = 0;
    let gStatsBytes = 0;
    for (let i = 0; i < ITERS; i++) {
      const r1 = await env.runWithGreedy(q, false);
      const r2 = await env.runWithGreedy(q, true);
      gNoStats.push(r1.wallMs);
      gStats.push(r2.wallMs);
      gBytes = r1.dbBytesRead;
      gStatsBytes = r2.dbBytesRead;
    }

    // 2. HEFT & Analytical-Linear (No-SFMP vs +SFMP symmetric parity)
    const heftLat: number[] = [];
    const analLat: number[] = [];
    const heftSfLat: number[] = [];
    const analSfLat: number[] = [];
    let heftBytes = 0;
    let analBytes = 0;
    let heftSfBytes = 0;
    let analSfBytes = 0;
    for (let i = 0; i < ITERS; i++) {
      const rh = await env.runWithAdaptive(q, heftPlanner, { mode: 'balanced' }, { observe: false });
      const ra = await env.runWithAdaptive(q, analPlanner, { mode: 'balanced' }, { observe: false });
      const rhs = await env.runWithAdaptive(q, heftSfPlanner, { mode: 'balanced' }, { observe: false });
      const ras = await env.runWithAdaptive(q, analSfPlanner, { mode: 'balanced' }, { observe: false });
      heftLat.push(rh.wallMs);
      analLat.push(ra.wallMs);
      heftSfLat.push(rhs.wallMs);
      analSfLat.push(ras.wallMs);
      heftBytes = rh.dbBytesRead;
      analBytes = ra.dbBytesRead;
      heftSfBytes = rhs.dbBytesRead;
      analSfBytes = ras.dbBytesRead;
    }

    // 3. Empirical Real Execution Oracle (all enumerated plans up to 64, averaged over 3 runs)
    const oracle = await env.runEmpiricalOracle(q, 64, 3);

    const mean = (xs: number[]) => xs.reduce((a, b) => a + b, 0) / xs.length;
    const gStatsMean = mean(gStats);
    const gNoStatsMean = mean(gNoStats);
    const heftMean = mean(heftLat);
    const analMean = mean(analLat);
    const heftSfMean = mean(heftSfLat);
    const analSfMean = mean(analSfLat);

    // True strict Pareto dominance: exists an empirical candidate faster (>=5%) AND <= I/O bytes (+2% tolerance)
    // OR strictly smaller DB I/O (>=10%) AND <= latency (+5% tolerance)
    const strictlyParetoDominated = oracle.allOutcomes.some(
      (o) =>
        (o.wallMs <= gStatsMean * 0.95 && o.dbBytesRead <= gStatsBytes * 1.02) ||
        (o.dbBytesRead <= gStatsBytes * 0.90 && o.wallMs <= gStatsMean * 1.05)
    );
    const strictDualDom = oracle.allOutcomes.some(
      (o) => o.wallMs < gStatsMean && o.dbBytesRead < gStatsBytes
    );
    const both10PctDominated = oracle.allOutcomes.some(
      (o) => o.wallMs <= gStatsMean * 0.90 && o.dbBytesRead <= gStatsBytes * 0.90
    );
    const one10PctNoLoss = oracle.allOutcomes.some(
      (o) =>
        (o.wallMs <= gStatsMean * 0.90 && o.dbBytesRead <= gStatsBytes * 1.02) ||
        (o.dbBytesRead <= gStatsBytes * 0.90 && o.wallMs <= gStatsMean * 1.02)
    );

    rows.push({
      queryId: q.id,
      category: q.category,
      greedyNoStatsMs: Number(gNoStatsMean.toFixed(2)),
      greedyStatsMs: Number(gStatsMean.toFixed(2)),
      heftAnalyticalMs: Number(heftMean.toFixed(2)),
      analyticalLinearMs: Number(analMean.toFixed(2)),
      heftSfMs: Number(heftSfMean.toFixed(2)),
      analSfMs: Number(analSfMean.toFixed(2)),
      oracleLatencyMs: Number(oracle.bestLatency.wallMs.toFixed(2)),
      oracleBalancedMs: Number(oracle.bestParetoBalanced.wallMs.toFixed(2)),
      greedyNoStatsKB: Number((gBytes / 1024).toFixed(1)),
      greedyStatsKB: Number((gStatsBytes / 1024).toFixed(1)),
      heftKB: Number((heftBytes / 1024).toFixed(1)),
      analyticalKB: Number((analBytes / 1024).toFixed(1)),
      heftSfKB: Number((heftSfBytes / 1024).toFixed(1)),
      analSfKB: Number((analSfBytes / 1024).toFixed(1)),
      oracleLatencyKB: Number((oracle.bestLatency.dbBytesRead / 1024).toFixed(1)),
      oracleBalancedKB: Number((oracle.bestParetoBalanced.dbBytesRead / 1024).toFixed(1)),
      oracleModes: oracle.bestParetoBalanced.edgeModes.join(','),
      strictlyParetoDominated,
      strictDualDom,
      both10PctDominated,
      one10PctNoLoss,
      paretoMissed:
        gStatsMean > oracle.bestParetoBalanced.wallMs * 1.15 ||
        gStatsBytes > oracle.bestParetoBalanced.dbBytesRead * 1.25,
      _byLambda: [1e-6, 1e-5, 3e-5, 5e-5, 1e-4, 3e-4, 1e-3].map((lam) => {
        const w = oracle.bestForLambda(lam);
        return { lam, ms: w.wallMs, bytes: w.dbBytesRead };
      }),
    });
  }

  await env.close();

  const totGreedyNoStats = rows.reduce((s, r) => s + r.greedyNoStatsMs, 0);
  const totGreedyStats = rows.reduce((s, r) => s + r.greedyStatsMs, 0);
  const totHeft = rows.reduce((s, r) => s + r.heftAnalyticalMs, 0);
  const totAnal = rows.reduce((s, r) => s + r.analyticalLinearMs, 0);
  const totHeftSf = rows.reduce((s, r) => s + r.heftSfMs, 0);
  const totAnalSf = rows.reduce((s, r) => s + r.analSfMs, 0);
  const totOracleLat = rows.reduce((s, r) => s + r.oracleLatencyMs, 0);
  const totOracleBal = rows.reduce((s, r) => s + r.oracleBalancedMs, 0);

  const totGreedyNoStatsKB = rows.reduce((s, r) => s + r.greedyNoStatsKB, 0);
  const totGreedyKB = rows.reduce((s, r) => s + r.greedyStatsKB, 0);
  const totAnalKB = rows.reduce((s, r) => s + r.analyticalKB, 0);
  const totAnalSfKB = rows.reduce((s, r) => s + r.analSfKB, 0);
  const totOracleBalKB = rows.reduce((s, r) => s + r.oracleBalancedKB, 0);

  const latencyGapPct = ((totGreedyStats - totOracleLat) / totGreedyStats) * 100;
  const strictParetoDominatedPct =
    (rows.filter((r) => r.strictlyParetoDominated).length / rows.length) * 100;
  const both10PctRate =
    (rows.filter((r) => r.both10PctDominated).length / rows.length) * 100;
  const one10PctNoLossRate =
    (rows.filter((r) => r.one10PctNoLoss).length / rows.length) * 100;
  const scalarizedMissPct = (rows.filter((r) => r.paretoMissed).length / rows.length) * 100;

  // Lambda sensitivity sweep over J = Latency_ms + lambda * DB_bytes
  const lambdas = [1e-6, 1e-5, 3e-5, 5e-5, 1e-4, 3e-4, 1e-3];
  const lambdaSweep = lambdas.map((lam, idx) => {
    const oMs = rows.reduce((s, r) => s + r._byLambda[idx].ms, 0);
    const oKB = rows.reduce((s, r) => s + r._byLambda[idx].bytes / 1024, 0);
    const jGreedy = totGreedyStats + lam * (totGreedyKB * 1024);
    const jOracle = oMs + lam * (oKB * 1024);
    const weightedGapPct = ((jGreedy - jOracle) / jGreedy) * 100;
    const latGapAtLamPct = ((totGreedyStats - oMs) / totGreedyStats) * 100;
    return {
      lambda: lam,
      oracleMs: Number(oMs.toFixed(1)),
      oracleKB: Number(oKB.toFixed(1)),
      latGapPct: Number(latGapAtLamPct.toFixed(1)),
      weightedGapPct: Number(weightedGapPct.toFixed(1)),
      goAtLambda: weightedGapPct >= 15 || latGapAtLamPct >= 25,
    };
  });

  const cleanRows = rows.map(({ _byLambda, ...rest }) => rest);

  console.table(
    cleanRows.map((r) => ({
      Query: r.queryId,
      GreedyMs: r.greedyStatsMs,
      HEFTMs: r.heftAnalyticalMs,
      AnalLinMs: r.analyticalLinearMs,
      OracleMs: r.oracleLatencyMs,
      GreedyKB: r.greedyStatsKB,
      OracleBalKB: r.oracleBalancedKB,
      StrictDom: r.strictlyParetoDominated,
    }))
  );
  console.log('\n--- Phase 0 Lambda Sensitivity Sweep ---');
  console.table(lambdaSweep);

  console.log('\n--- Phase 0 Gatekeeper Summary (Symmetric No-SFMP vs +SFMP) ---');
  console.log(`Total Latency (ms): Greedy(NoSF)=${totGreedyNoStats.toFixed(1)}, Greedy(+SF)=${totGreedyStats.toFixed(1)}, Anal(NoSF)=${totAnal.toFixed(1)}, Anal(+SF)=${totAnalSf.toFixed(1)}, HEFT(+SF)=${totHeftSf.toFixed(1)}, Oracle-Lat=${totOracleLat.toFixed(1)}, Oracle-Bal=${totOracleBal.toFixed(1)}`);
  console.log(`Total DB I/O (KB):  Greedy(NoSF)=${totGreedyNoStatsKB.toFixed(1)}, Greedy(+SF)=${totGreedyKB.toFixed(1)}, Anal(NoSF)=${totAnalKB.toFixed(1)}, Anal(+SF)=${totAnalSfKB.toFixed(1)}, Oracle-Bal=${totOracleBalKB.toFixed(1)}`);
  console.log(`Greedy-vs-Oracle Latency Gap: ${latencyGapPct.toFixed(1)}% (Threshold >= 25%)`);
  console.log(`Strict Pareto-Dominated Rate: ${strictParetoDominatedPct.toFixed(1)}% | Scalarized Miss (lam=5e-5): ${scalarizedMissPct.toFixed(1)}%`);
  console.log(
    `Gatekeeper Verdict:           ${latencyGapPct >= 25 || strictParetoDominatedPct >= 30 ? 'GO (Proceed to ML Optimizer)' : 'PIVOT (Characterization/Cache)'}`
  );

  // Multi-schema Oracle Ceiling Audit (Phase 0.5) across all 4 held-out schemas
  const allSpecs = buildHeldOutZeroShotSpecs();
  const perSchemaCeilings: Array<{
    schemaId: string;
    label: string;
    queries: number;
    strictDualDomPct: number;
    both10PctCeiling: number;
    one10PctNoLossPct: number;
    perQuery: Array<{
      queryId: string;
      greedyMs: number;
      greedyKB: number;
      oracleBalMs: number;
      oracleBalKB: number;
      strictDom: boolean;
      both10Pct: boolean;
      one10PctNoLoss: boolean;
    }>;
  }> = [];

  for (let i = 0; i < allSpecs.length; i++) {
    const s = allSpecs[i];
    const sEnv = await HeterogeneousTestbedEnv.create(s, 2026 + i * 37);
    const sWork = buildSchemaWorkload(s, sEnv.db);
    const sPerQ: any[] = [];
    for (const sq of sWork) {
      let gSum = 0;
      let gBSum = 0;
      for (let it = 0; it < 2; it++) {
        const rg = await sEnv.runWithGreedy(sq, true);
        gSum += rg.wallMs;
        gBSum += rg.dbBytesRead;
      }
      const gM = gSum / 2;
      const gB = gBSum / 2;
      const sOra = await sEnv.runEmpiricalOracle(sq, 64, 2);
      const sd = sOra.allOutcomes.some((o) => o.wallMs < gM && o.dbBytesRead < gB);
      const b10 = sOra.allOutcomes.some((o) => o.wallMs <= gM * 0.90 && o.dbBytesRead <= gB * 0.90);
      const o10 = sOra.allOutcomes.some(
        (o) =>
          (o.wallMs <= gM * 0.90 && o.dbBytesRead <= gB * 1.02) ||
          (o.dbBytesRead <= gB * 0.90 && o.wallMs <= gM * 1.02)
      );
      sPerQ.push({
        queryId: sq.id,
        greedyMs: Number(gM.toFixed(2)),
        greedyKB: Number((gB / 1024).toFixed(1)),
        oracleBalMs: Number(sOra.bestParetoBalanced.wallMs.toFixed(2)),
        oracleBalKB: Number((sOra.bestParetoBalanced.dbBytesRead / 1024).toFixed(1)),
        strictDom: sd,
        both10Pct: b10,
        one10PctNoLoss: o10,
      });
    }
    await sEnv.close();
    const nQ = Math.max(1, sPerQ.length);
    perSchemaCeilings.push({
      schemaId: s.id,
      label: s.label,
      queries: sPerQ.length,
      strictDualDomPct: Number(((sPerQ.filter((x) => x.strictDom).length / nQ) * 100).toFixed(1)),
      both10PctCeiling: Number(((sPerQ.filter((x) => x.both10Pct).length / nQ) * 100).toFixed(1)),
      one10PctNoLossPct: Number(((sPerQ.filter((x) => x.one10PctNoLoss).length / nQ) * 100).toFixed(1)),
      perQuery: sPerQ,
    });
  }

  console.log('\n--- Phase 0.5 Per-Schema Empirical Oracle Ceilings (4 Held-Out Schemas) ---');
  console.table(
    perSchemaCeilings.map((c) => ({
      Schema: c.label,
      Queries: c.queries,
      StrictDomPct: c.strictDualDomPct,
      Both10PctCeiling: c.both10PctCeiling,
      One10PctNoLossPct: c.one10PctNoLossPct,
    }))
  );

  mkdirSync(RESULTS_DIR, { recursive: true });
  writeFileSync(
    join(RESULTS_DIR, 'phase0_gatekeeper.json'),
    JSON.stringify(
      {
        summary: {
          totGreedyNoStats,
          totGreedyStats,
          totHeft,
          totAnal,
          totHeftSf,
          totAnalSf,
          totOracleLat,
          totOracleBal,
          totGreedyNoStatsKB,
          totGreedyKB,
          totAnalKB,
          totAnalSfKB,
          totOracleBalKB,
          latencyGapPct,
          strictParetoDominatedPct,
          both10PctRate,
          one10PctNoLossRate,
          paretoMissPct: scalarizedMissPct,
          go: latencyGapPct >= 25 || strictParetoDominatedPct >= 30,
        },
        lambdaSweep,
        perSchemaCeilings,
        perQuery: cleanRows,
      },
      null,
      2
    ),
    'utf-8'
  );
}

main().catch((err) => {
  console.error(err);
  process.exit(1);
});
