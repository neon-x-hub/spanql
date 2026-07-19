import type { AnalysisStrategy, ResolverParseResult } from '../resolver-analyzer.js';
import { parseResultEdges } from './regex/result-edge-parser.js';
import { parsePruneEdges } from './regex/prune-edge-parser.js';

export class RegexAnalysisStrategy implements AnalysisStrategy {
  analyze(resolverFn: Function): ResolverParseResult {
    const sourceText = resolverFn.toString();
    return {
      resultEdges: parseResultEdges(sourceText),
      pruneEdges: parsePruneEdges(sourceText),
    };
  }
}
