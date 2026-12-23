import { basename, dirname, join, resolve } from 'node:path';
import { fileURLToPath } from 'node:url';

export function resolveMlRoot(metaUrl: string): string {
  let cur = resolve(dirname(fileURLToPath(metaUrl)));
  while (cur && basename(cur) !== 'ml') {
    const up = dirname(cur);
    if (up === cur) break;
    cur = up;
  }
  return cur;
}

export function getMlDirs(metaUrl: string) {
  const root = resolveMlRoot(metaUrl);
  return {
    root,
    artifactsDir: process.env.ML_ARTIFACTS_DIR || join(root, 'artifacts'),
    resultsDir: process.env.ML_RESULTS_DIR || join(root, 'results'),
  };
}
