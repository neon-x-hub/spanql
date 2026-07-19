import type { DotPath, WireValue } from '../types/index.js';

export interface DSLDocument {
  root: string;
  entries: DSLNode[];
}

export type DSLNodeKind = 'selection' | 'predicate' | 'branch' | 'modifier';

export interface DSLNode {
  name: string;
  path: DotPath;
  kind: DSLNodeKind;
  value: WireValue;
  children: DSLNode[];
}

export type DSLTokenKind = 'indent' | 'name' | 'colon' | 'value' | 'newline';

export interface DSLToken {
  kind: DSLTokenKind;
  value: string;
  line: number;
  column: number;
}
