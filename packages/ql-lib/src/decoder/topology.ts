import { base64ToBigInt } from '../utils/base64.js';
import type { ActiveTopologyNode } from '../types/index.js';
import type { GNSRegistry } from '../gns/registry.js';

export function inflateTopology(base64Q: string, gns: GNSRegistry, root: string): ActiveTopologyNode[] {
  const bitmask = base64ToBigInt(base64Q);
  const activeNodes: ActiveTopologyNode[] = [];
  const maxIndex = gns.getMaxIndexForRoot(root);

  for (let index = 0; index < maxIndex; index += 1) {
    if ((bitmask & (1n << BigInt(index))) === 0n) {
      continue;
    }

    const path = gns.revLookup(index, root);
    if (path) {
      activeNodes.push({
        index,
        path,
        slot: gns.getSlot(index, root) ?? undefined,
      });
    }
  }

  return activeNodes;
}
