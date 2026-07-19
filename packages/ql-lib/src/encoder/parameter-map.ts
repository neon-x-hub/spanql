import type { WireValue } from '../types/index.js';
import { escapeWireString } from '../utils/string.js';

export type EncodedParameterEntries = ReadonlyMap<number, WireValue> | readonly [number, WireValue][];

export function encodeParameterMap(entries: EncodedParameterEntries): string {
  const pairs = entries instanceof Map ? [...entries.entries()] : [...entries];

  return `[${pairs
    .sort(([left], [right]) => left - right)
    .map(([index, value]) => `${index}:${encodeWireValue(value)}`)
    .join(',')}]`;
}

export function encodeWireValue(value: WireValue): string {
  if (typeof value === 'string') {
    return `"${escapeWireString(value)}"`;
  }
  if (typeof value === 'number') {
    if (!Number.isFinite(value)) {
      throw new RangeError('Wire numbers must be finite.');
    }
    return String(value);
  }
  if (typeof value === 'boolean') {
    return value ? 'true' : 'false';
  }
  return 'null';
}
