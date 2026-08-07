import type { ParsedPruneEdge } from '../../types.js';

const PRUNE_EDGE_REGEX =
  /(?:const|let|var)\s*\{\s*([^}]+?)\s*\}\s*=\s*ctx\.child\s*\(\s*['"`]([^'"`]+)['"`]\s*\)\s*\.\s*params\s*\(\s*\)\s*;?/g;

function parseDestructuredAttributes(rawBody: string): string[] {
  return rawBody
    .split(',')
    .map((token) => {
      const colonIdx = token.indexOf(':');
      const name = colonIdx !== -1 ? token.slice(0, colonIdx) : token;
      return name.trim();
    })
    .filter((name) => name.length > 0);
}

export function parsePruneEdges(sourceText: string): ParsedPruneEdge[] {
  const pruneEdges: ParsedPruneEdge[] = [];
  PRUNE_EDGE_REGEX.lastIndex = 0;
  let match: RegExpExecArray | null;

  while ((match = PRUNE_EDGE_REGEX.exec(sourceText)) !== null) {
    const rawBody = match[1];
    const direction = 'child';
    const rawArg = match[2].trim();

    if (rawArg.length === 0) continue;

    const pruneParams = parseDestructuredAttributes(rawBody);

    if (pruneParams.length === 0) continue;

    pruneEdges.push({ direction, rawArg, pruneParams });
  }

  return pruneEdges;
}
