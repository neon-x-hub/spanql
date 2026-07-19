import { BASE64_ALPHABET } from '../gns/constants.js';

const BASE = 64n;

export function bigIntToBase64(value: bigint): string {
  if (value < 0n) {
    throw new RangeError('Cannot encode a negative BigInt topology bitmask.');
  }

  if (value === 0n) {
    return '0';
  }

  let current = value;
  let encoded = '';

  while (current > 0n) {
    const remainder = Number(current % BASE);
    encoded = BASE64_ALPHABET[remainder] + encoded;
    current /= BASE;
  }

  return encoded;
}

export function base64ToBigInt(encoded: string): bigint {
  if (encoded.length === 0 || encoded === '0') {
    return 0n;
  }

  let value = 0n;

  for (let i = 0; i < encoded.length; i += 1) {
    const index = BASE64_ALPHABET.indexOf(encoded[i] ?? '');
    if (index === -1) {
      throw new SyntaxError(`Invalid base64 topology character at offset ${i}.`);
    }
    value = value * BASE + BigInt(index);
  }

  return value;
}
