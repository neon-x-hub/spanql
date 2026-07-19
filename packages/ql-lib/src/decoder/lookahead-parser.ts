import {
  WIRE_ESCAPE,
  WIRE_PARAMETER_ASSIGN,
  WIRE_PARAMETER_CLOSE,
  WIRE_PARAMETER_OPEN,
  WIRE_PARAMETER_SEPARATOR,
  WIRE_STRING_QUOTE,
} from '../gns/constants.js';
import type { WireValue } from '../types/index.js';
import { unescapeWireString } from '../utils/string.js';

export function deconstructIndexedWireMap(raw: string | undefined | null): Map<number, WireValue> {
  const params = new Map<number, WireValue>();
  if (raw === undefined || raw === null || raw.trim() === '' || raw.trim() === '[]') {
    return params;
  }

  const text = raw.trim();
  if (!text.startsWith(WIRE_PARAMETER_OPEN) || !text.endsWith(WIRE_PARAMETER_CLOSE)) {
    throw new SyntaxError('Indexed wire map must be wrapped in brackets.');
  }

  let keyBuffer = '';
  let valueBuffer = '';
  let readingKey = true;
  let inString = false;
  let escaped = false;

  const commit = (offset: number): void => {
    const keyText = keyBuffer.trim();
    if (keyText.length === 0) {
      throw new SyntaxError(`Missing parameter index before offset ${offset}.`);
    }
    if (!/^\d+$/.test(keyText)) {
      throw new SyntaxError(`Invalid parameter index "${keyText}".`);
    }
    if (readingKey) {
      throw new SyntaxError(`Missing value assignment for index "${keyText}".`);
    }

    params.set(Number(keyText), parseWireValue(valueBuffer.trim()));
    keyBuffer = '';
    valueBuffer = '';
    readingKey = true;
  };

  for (let i = 1; i < text.length - 1; i += 1) {
    const char = text[i] as string;

    if (escaped) {
      valueBuffer += char;
      escaped = false;
      continue;
    }

    if (!readingKey && inString && char === WIRE_ESCAPE) {
      valueBuffer += char;
      escaped = true;
      continue;
    }

    if (!readingKey && char === WIRE_STRING_QUOTE) {
      inString = !inString;
      valueBuffer += char;
      continue;
    }

    if (!inString && readingKey && char === WIRE_PARAMETER_ASSIGN) {
      readingKey = false;
      continue;
    }

    if (!inString && !readingKey && char === WIRE_PARAMETER_SEPARATOR) {
      commit(i);
      continue;
    }

    if (readingKey) {
      keyBuffer += char;
    } else {
      valueBuffer += char;
    }
  }

  if (inString) {
    throw new SyntaxError('Unterminated string literal in indexed wire map.');
  }

  if (keyBuffer.trim().length > 0 || valueBuffer.trim().length > 0 || !readingKey) {
    commit(text.length - 1);
  }

  return params;
}

function parseWireValue(raw: string): WireValue {
  if (raw.startsWith(WIRE_STRING_QUOTE)) {
    if (!raw.endsWith(WIRE_STRING_QUOTE) || raw.length === 1) {
      throw new SyntaxError('Unterminated wire string value.');
    }
    return unescapeWireString(raw.slice(1, -1));
  }

  if (raw === 'true') return true;
  if (raw === 'false') return false;
  if (raw === 'null') return null;
  if (/^-?\d+(?:\.\d+)?$/.test(raw)) return Number(raw);

  throw new SyntaxError(`Unsupported wire value "${raw}".`);
}
