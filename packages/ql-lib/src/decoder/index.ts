import { SYSTEM_MODIFIER_FILTER, SYSTEM_MODIFIER_LIMIT, SYSTEM_MODIFIER_OFFSET } from '../gns/constants.js';
import type {
  ActiveTopologyNode,
  QuerySelection,
  QueryTree,
  WireRequestParts,
  WireValue,
} from '../types/index.js';
import type { GNSRegistry } from '../gns/registry.js';
import { deconstructIndexedWireMap } from './lookahead-parser.js';
import { inflateTopology } from './topology.js';

export function decodeQuery(parts: WireRequestParts, gns: GNSRegistry): QueryTree {
  const root = gns.getRootName(parts.r);
  return hydrateQueryGraph(root, inflateTopology(parts.q, gns, root), parts.p);
}

export function hydrateQueryGraph(
  root: string,
  activeNodes: readonly ActiveTopologyNode[],
  rawPString?: string,
): QueryTree {
  const paramMap = deconstructIndexedWireMap(rawPString);
  const rootTree = createQueryTree(root, 0);
  const treeByPath = new Map<string, QueryTree>([[root, rootTree]]);

  for (const node of activeNodes) {
    const slot = node.slot;
    const ownerPath = slot?.ownerPath ?? parentPathOf(node.path);
    const ownerTree = ensureTree(rootTree, treeByPath, ownerPath);
    const hasParam = paramMap.has(node.index);
    const value = hasParam ? paramMap.get(node.index)! : null;
    const leaf = leafName(node.path);

    if (leaf === SYSTEM_MODIFIER_LIMIT) {
      ownerTree.modifiers._limit = coerceIntegerModifier(value, node.path);
      continue;
    }
    if (leaf === SYSTEM_MODIFIER_OFFSET) {
      ownerTree.modifiers._offset = coerceIntegerModifier(value, node.path);
      continue;
    }
    if (leaf === SYSTEM_MODIFIER_FILTER) {
      ownerTree.modifiers._filter = coerceStringModifier(value, node.path);
      continue;
    }

    if (slot?.kind === 'relationship') {
      ensureTree(rootTree, treeByPath, node.path);
      continue;
    }

    ownerTree.selections.push({
      attr: node.path.slice(ownerPath.length + 1),
      isSelectionOnly: !hasParam,
      predicateValue: value,
    } satisfies QuerySelection);
  }

  assignPostOrderIds(rootTree);
  return rootTree;
}

function createQueryTree(root: string, nodeId: number): QueryTree {
  return {
    root,
    node_id: nodeId,
    selections: [],
    modifiers: {},
    children: [],
  };
}

function ensureTree(rootTree: QueryTree, treeByPath: Map<string, QueryTree>, path: string): QueryTree {
  const existing = treeByPath.get(path);
  if (existing) return existing;

  const parentPath = parentPathOf(path);
  const parent = ensureTree(rootTree, treeByPath, parentPath);
  const tree = createQueryTree(leafName(path), 0);
  parent.children.push(tree);
  treeByPath.set(path, tree);
  return tree;
}

function assignPostOrderIds(tree: QueryTree): number {
  let next = 0;
  const visit = (node: QueryTree): void => {
    for (const child of node.children) visit(child);
    node.node_id = next;
    next += 1;
  };
  visit(tree);
  return next;
}

function parentPathOf(path: string): string {
  const lastDot = path.lastIndexOf('.');
  return lastDot === -1 ? path : path.slice(0, lastDot);
}

function leafName(path: string): string {
  return path.slice(path.lastIndexOf('.') + 1);
}

function coerceIntegerModifier(value: WireValue, path: string): number {
  if (typeof value !== 'number' || !Number.isInteger(value)) {
    throw new TypeError(`Modifier "${path}" requires an integer value.`);
  }
  return value;
}

function coerceStringModifier(value: WireValue, path: string): string {
  if (typeof value !== 'string') {
    throw new TypeError(`Modifier "${path}" requires a string value.`);
  }
  return value;
}

export * from './topology.js';
export * from './lookahead-parser.js';
