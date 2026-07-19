import { encodeTopology } from './bitmask.js';
import { encodeParameterMap } from './parameter-map.js';
import type { DotPath, EncodedQuery, WireValue } from '../types/index.js';
import type { GNSRegistry } from '../gns/registry.js';

export interface QueryInputNode {
  path: DotPath;
  value?: WireValue;
}

export interface EncodeQueryInput {
  root: string;
  nodes: readonly QueryInputNode[];
}

export function encodeQuery(input: EncodeQueryInput, gns: GNSRegistry): EncodedQuery {
  const indices: number[] = [];
  const params = new Map<number, WireValue>();

  for (const node of input.nodes) {
    const index = gns.lookup(node.path, input.root);
    if (index === null) {
      throw new Error(`Unknown GNS path "${node.path}" for root "${input.root}".`);
    }
    indices.push(index);
    if ('value' in node) {
      params.set(index, node.value ?? null);
    }
  }

  return {
    r: gns.getRootContextId(input.root),
    q: encodeTopology(indices),
    p: encodeParameterMap(params),
  };
}

export * from './bitmask.js';
export * from './parameter-map.js';
