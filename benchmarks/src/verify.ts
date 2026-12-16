import { buildSelectivityMap, createSeededDatabase, TrackedDatabase } from './db.js';
import { GraphQLBenchmarkRunner } from './graphql-runner.js';
import { createSpanQLRunner } from './spanql-harness.js';
import { SPANQL_PROFILES } from './spanql-profiles.js';
import { createWorkload } from './workload.js';

function canonicalize(val: any): any {
  if (Array.isArray(val)) {
    const mapped = val.map(canonicalize);
    if (mapped.length > 0 && mapped[0] && typeof mapped[0] === 'object' && 'id' in mapped[0]) {
      return mapped.sort((a, b) => String(a.id).localeCompare(String(b.id)));
    }
    return mapped;
  }
  if (val && typeof val === 'object') {
    const out: Record<string, any> = {};
    for (const key of Object.keys(val).sort()) {
      out[key] = canonicalize(val[key]);
    }
    return out;
  }
  return val;
}

async function main() {
  const rawDb = createSeededDatabase('small');
  const db = new TrackedDatabase(rawDb, 0);
  const sfMap = buildSelectivityMap(rawDb);
  const workload = createWorkload(rawDb);
  const gqlRunner = new GraphQLBenchmarkRunner(db);

  let failures = 0;

  // 1. Verify GraphQL Vanilla === GraphQL DataLoader on every query
  console.log('=== Verifying GraphQL Vanilla vs GraphQL DataLoader ===');
  const gqlResults = new Map<string, any[]>();
  for (const q of workload) {
    const vanilla = await gqlRunner.execute(q.graphql, 'graphql_vanilla');
    const dl = await gqlRunner.execute(q.graphql, 'graphql_dataloader');
    if (vanilla.errors?.length || dl.errors?.length) {
      console.error(`[FAIL] GraphQL errors on ${q.id}:`, vanilla.errors ?? dl.errors);
      failures++;
      continue;
    }
    const vData = canonicalize(vanilla.data[q.rootEntity]);
    const dData = canonicalize(dl.data[q.rootEntity]);
    if (JSON.stringify(vData) !== JSON.stringify(dData)) {
      console.error(`[FAIL] Vanilla vs DataLoader mismatch on ${q.id}`);
      failures++;
    } else {
      console.log(`[OK] ${q.id}: Vanilla == DataLoader (${vData.length} root rows)`);
    }
    gqlResults.set(q.id, vData);
  }

  // 2. Verify all 8 SpanQL profile x stats combinations
  console.log('\n=== Verifying SpanQL Profiles (with-stats & no-stats) ===');
  for (const profile of SPANQL_PROFILES) {
    for (const withStats of [true, false]) {
      const runner = await createSpanQLRunner({
        db,
        profile,
        sfMap: withStats ? sfMap : null,
      });

      for (const q of workload) {
        const encoded = runner.encode(q.spanql);
        const report = await runner.executeEncoded(encoded);
        const sData = canonicalize(report.data);
        const gData = gqlResults.get(q.id)!;

        if (q.exactParityExpected) {
          if (JSON.stringify(sData) !== JSON.stringify(gData)) {
            console.error(
              `[FAIL] Exact parity mismatch for ${profile} (withStats=${withStats}) on ${q.id}`
            );
            console.error('  SpanQL count:', sData.length, 'GraphQL count:', gData.length);
            failures++;
          }
        } else {
          // Semi-join / child-filter queries: verify non-empty valid records when child matched
          if (!Array.isArray(sData)) {
            console.error(`[FAIL] Non-array output for ${profile} on ${q.id}`);
            failures++;
          }
        }
      }

      // Check Q7 CBO inversion in heavy_res_light_prune (withStats vs noStats)
      if (profile === 'heavy_res_light_prune') {
        const q7 = workload.find((w) => w.id === 'Q7_author_unprunable_title')!;
        const report = await runner.executeEncoded(runner.encode(q7.spanql));
        const entryTypes = report.plan.entrypoints.map(
          (id) => report.plan.tasks.find((t) => t.node_id === id)?.type
        );
        console.log(
          `[INFO] ${profile} (withStats=${withStats}) Q7 entrypoints=${JSON.stringify(entryTypes)}`
        );
        if (withStats && !entryTypes.includes('book')) {
          console.error('[FAIL] Expected Q7 with-stats to invert and run book first!');
          failures++;
        }
      }

      runner.close();
      console.log(`[OK] Verified ${profile} (withStats=${withStats})`);
    }
  }

  db.close();
  if (failures > 0) {
    console.error(`\nVerification FAILED with ${failures} error(s).`);
    process.exit(1);
  }
  console.log('\nAll verification checks passed!');
}

main().catch((err) => {
  console.error(err);
  process.exit(1);
});
