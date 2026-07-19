import { RESERVED_SCHEMA_FIELD_NAMES } from '../../gns/constants.js';

export const RESERVED_WORDS = RESERVED_SCHEMA_FIELD_NAMES;

export function isReservedSchemaName(name: string): boolean {
  return RESERVED_WORDS.includes(name as (typeof RESERVED_WORDS)[number]);
}
