import type { ParsedResultEdge } from '../../types.js';

const RESULT_EDGE_REGEX =
  /ctx\.(parent|child)\s*\(\s*['"`]([^'"`]+)['"`]\s*\)\s*\.\s*results\s*\(\s*\)/g;

export function parseResultEdges(sourceText: string): ParsedResultEdge[] {
  const resultEdges: ParsedResultEdge[] = [];
  RESULT_EDGE_REGEX.lastIndex = 0;
  let match: RegExpExecArray | null;

  while ((match = RESULT_EDGE_REGEX.exec(sourceText)) !== null) {
    const direction = match[1] as 'parent' | 'child';
    const rawArg = match[2].trim();

    if (rawArg.length === 0) continue;

    resultEdges.push({ direction, rawArg });
  }

  return resultEdges;
}
