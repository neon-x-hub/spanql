import {
  WIRE_ESCAPE,
  WIRE_STRING_QUOTE,
} from '../gns/constants.js';

export function escapeWireString(value: string): string {
  let out = '';

  for (let i = 0; i < value.length; i += 1) {
    const char = value[i];
    if (char === WIRE_ESCAPE || char === WIRE_STRING_QUOTE) {
      out += WIRE_ESCAPE;
    }
    out += char;
  }

  return out;
}

export function unescapeWireString(value: string): string {
  let out = '';
  let escaped = false;

  for (let i = 0; i < value.length; i += 1) {
    const char = value[i];
    if (escaped) {
      out += char;
      escaped = false;
      continue;
    }

    if (char === WIRE_ESCAPE) {
      escaped = true;
      continue;
    }

    out += char;
  }

  if (escaped) {
    throw new SyntaxError('Unterminated escape sequence in wire string.');
  }

  return out;
}

export function isPlainRecord(value: unknown): value is Record<string, unknown> {
  return typeof value === 'object' && value !== null && !Array.isArray(value);
}
