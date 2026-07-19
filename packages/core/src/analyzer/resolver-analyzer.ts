import type { ParsedResultEdge, ParsedPruneEdge } from './types.js';

export interface ResolverParseResult {
  resultEdges: ParsedResultEdge[];
  pruneEdges: ParsedPruneEdge[];
}

export interface AnalysisStrategy {
  analyze(resolverFn: Function): ResolverParseResult;
}

export class ResolverAnalyzer {
  private strategy: AnalysisStrategy;

  constructor(strategy: AnalysisStrategy) {
    this.strategy = strategy;
  }

  getEdges(resolverFn: Function): ResolverParseResult {
    return this.strategy.analyze(resolverFn);
  }
}
