import type { QueryNodeModifiers, SystemModifierName } from '../types/index.js';

export const PATH_SEPARATOR = '.' as const;

export const ROOT_CONTEXT_PARAM = 'r' as const;
export const TOPOLOGY_PARAM = 'q' as const;
export const PARAMETER_MAP_PARAM = 'p' as const;

export const WIRE_PARAMETER_OPEN = '[' as const;
export const WIRE_PARAMETER_CLOSE = ']' as const;
export const WIRE_PARAMETER_SEPARATOR = ',' as const;
export const WIRE_PARAMETER_ASSIGN = ':' as const;
export const WIRE_STRING_QUOTE = '"' as const;
export const WIRE_ESCAPE = '\\' as const;

export const BASE64_ALPHABET =
  'ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz0123456789+/' as const;

export const SYSTEM_MODIFIER_LIMIT = '_limit' as const;
export const SYSTEM_MODIFIER_OFFSET = '_offset' as const;
export const SYSTEM_MODIFIER_FILTER = '_filter' as const;

/**
 * Slot order is part of the wire protocol. GNS allocation must append these
 * names contiguously and in this exact order for every modifier-capable node.
 */
export const SYSTEM_MODIFIERS = [
  SYSTEM_MODIFIER_LIMIT,
  SYSTEM_MODIFIER_OFFSET,
  SYSTEM_MODIFIER_FILTER,
] as const satisfies readonly SystemModifierName[];

export const SYSTEM_MODIFIER_SET: ReadonlySet<SystemModifierName> = new Set(
  SYSTEM_MODIFIERS,
);

export type SystemModifierValueKind = 'integer' | 'expression';

export interface SystemModifierDefinition<Name extends SystemModifierName = SystemModifierName> {
  name: Name;
  valueKind: SystemModifierValueKind;
  defaultValue: QueryNodeModifiers[Name] | undefined;
}

export const SYSTEM_MODIFIER_DEFINITIONS = [
  {
    name: SYSTEM_MODIFIER_LIMIT,
    valueKind: 'integer',
    defaultValue: undefined,
  },
  {
    name: SYSTEM_MODIFIER_OFFSET,
    valueKind: 'integer',
    defaultValue: undefined,
  },
  {
    name: SYSTEM_MODIFIER_FILTER,
    valueKind: 'expression',
    defaultValue: undefined,
  },
] as const satisfies readonly SystemModifierDefinition[];

export const RESERVED_SCHEMA_FIELD_NAMES = SYSTEM_MODIFIERS;

export const MIN_ROOT_CONTEXT_ID = 0 as const;
export const FIRST_GNS_SLOT_INDEX = 0 as const;

export const DEFAULT_AST_OPERATOR = 'set' as const;
export const SELECTION_ONLY_VALUE = null;
